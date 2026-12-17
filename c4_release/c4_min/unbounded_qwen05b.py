"""Bounded-KV decode of the llmvm-qwen2.5-0.5b v5 candidate (docs/REBUILD_05B_V5_UNBOUNDED.md).

Same function as the stock Qwen2 forward (the lean sparse runner's arithmetic: RMSNorm, q/k/v/o,
HF-style fp32 RoPE  angle = fl(inv_freq * fl(position)),  grouped causal softmax attention, SwiGLU,
tied head, argmax), but every (layer, kv-group) keeps its own cache of (row, K, V) and the host
evicts entries between tokens.  Cached keys keep the RoPE rotation of the position they were written
at; every new token is rotated at its own position.  No value is computed by the host: it only
decides, from the emitted token stream and the program (as the compaction driver does), which
cached rows stay.

Eviction policy (applied after every frame's END row; `policy()` returns the kept rows per group):
  * every group:              BOS (row 0) and the TAIL (rows at most W_TAIL tokens old);
  * L1 g0, L9 g0 (readouts):  + the 32 anchor rows (prompt rows 1..32); L9 g0 keeps nothing else
                              but BOS (its only head is the readout);
  * L2 g0, L2 g1 (fetch):     + every prompt row (the instruction keys);
  * L22 g1 (memory CAM):      + the latest-writer key row of every written byte (no other store key);
                              no prompt rows.
The cache then holds  O(prompt) + O(live bytes) + O(tail)  entries, independent of run length.

`jump` adds a constant to the position of every row from the seed frame on (the prompt's program part
stays at 0..P-37): a run then starts at absolute position ~jump with the program `jump` tokens back,
which is exactly the cache geometry of a long run after eviction (tests of position dependence
without running `jump` tokens; never used by the gates' token counts).
"""
from __future__ import annotations

import math
import os
import pickle
import time
import numpy as np
import torch
import torch.nn.functional as F

from . import fast_qwen05b as FQ
from . import isa

NL, NKV, HD, D, GROUP = FQ.NL, FQ.NKV, FQ.HD, FQ.D, FQ.GROUP
W_TAIL = 70
N_ANCHORS = 32
FRAME = 35


class GroupCache:
    def __init__(self, nk, nv, device, dtype, cap=256):
        self.Kp = torch.zeros(cap, HD, dtype=dtype, device=device)   # pre-RoPE key (for rebasing)
        self.K = torch.zeros(cap, nk, dtype=dtype, device=device)
        self.V = torch.zeros(cap, nv, dtype=dtype, device=device)
        self.rows = np.zeros(cap, dtype=np.int64)
        self.n = 0

    def append(self, k, v, rows, kp=None):
        m = k.shape[0]
        if self.n + m > self.K.shape[0]:
            cap = max(2 * self.K.shape[0], self.n + m)
            for name in ('K', 'V', 'Kp'):
                old = getattr(self, name)
                new = old.new_zeros(cap, old.shape[1])
                new[:self.n] = old[:self.n]
                setattr(self, name, new)
            r = np.zeros(cap, dtype=np.int64)
            r[:self.n] = self.rows[:self.n]
            self.rows = r
        self.K[self.n:self.n + m] = k
        if kp is not None:
            self.Kp[self.n:self.n + m] = kp
        self.V[self.n:self.n + m] = v
        self.rows[self.n:self.n + m] = rows
        self.n += m

    def keep(self, mask):
        idx = np.nonzero(mask[:self.n])[0]
        if len(idx) == self.n:
            return 0
        t = torch.from_numpy(idx).to(self.K.device)
        m = len(idx)
        self.K[:m] = self.K.index_select(0, t)
        self.Kp[:m] = self.Kp.index_select(0, t)
        self.V[:m] = self.V.index_select(0, t)
        self.rows[:m] = self.rows[idx]
        dropped = self.n - m
        self.n = m
        return dropped


class RowPos:
    """absolute position of every row id: a growable int64 array (a Python list made every frame's
    np.asarray O(run length), i.e. quadratic over long runs)."""

    def __init__(self):
        self.a = np.zeros(1024, dtype=np.int64)
        self.n = 0

    def extend(self, xs):
        xs = np.asarray(list(xs), dtype=np.int64)
        if self.n + len(xs) > len(self.a):
            b = np.zeros(max(2 * len(self.a), self.n + len(xs)), dtype=np.int64)
            b[:self.n] = self.a[:self.n]
            self.a = b
        self.a[self.n:self.n + len(xs)] = xs
        self.n += len(xs)

    def __len__(self):
        return self.n

    def __bool__(self):
        return self.n > 0

    def __getitem__(self, i):
        if isinstance(i, slice):
            return self.a[:self.n][i]
        if i < 0:
            i += self.n
        if not 0 <= i < self.n:
            raise IndexError(i)
        return int(self.a[i])

    def __delitem__(self, sl):
        assert isinstance(sl, slice) and sl.stop is None and sl.step is None
        self.n = min(self.n, sl.start)

    def __array__(self, dtype=None, copy=None):
        v = self.a[:self.n]
        return v if dtype is None else v.astype(dtype, copy=False)


class BoundedVM:
    def __init__(self, vm: FQ.LeanVM, A, evict=True, jump=0, w_tail=W_TAIL, every=FRAME):
        self.vm, self.A = vm, A
        self.evict_on, self.jump, self.w_tail, self.every = evict, jump, w_tail, every
        self.T_MST = A.T_MST
        self.record = None
        self.rebase_above = 0        # rebase when a frame ends above this position (0 = never)
        self.rebase_to = 0
        self.blocks = None           # I/O: stdin blocks answering READ requests (mid-run input)
        self.tool_runner = None      # I/O tool mode: io05b_run.ToolRunner answering T_TOOL_CALL frames
        self.relative = None         # delivery-relative input (None: io05b_oracle.RELATIVE_DEFAULT)
        self.bos_early = False      # option: evict BOS (and the policy's prompt rows) right after the prefill
        self.paging = None           # code paging (§12.5): dict(page=32); prompt holds code[:n] at natural slots

    # ------------------------------------------------------------------ state
    def reset(self, prompt, code):
        vm = self.vm
        self.code = code
        self.P = len(prompt)
        self.seed0 = self.P - (FRAME + 1)          # first T_SEED of the seed frame
        # instruction-entry rows (fetch keys): last immediate byte of each 8-token instruction
        n_res = len(code) if not self.paging else self.paging['prompt_code']
        self.n_prompt_code = n_res
        self.entry_rows = np.array([1 + N_ANCHORS + 8 * i + 7 for i in range(n_res)], dtype=np.int64)
        self.slot = {i: (i, 1 + N_ANCHORS + 8 * i) for i in range(n_res)}   # low16 slot -> (instr, first row id)
        self.page_loads = 0
        self.caches = [[GroupCache(len(ly['kd'][g]), len(ly['vd'][g]), vm.device, vm.dtype)
                        for g in range(NKV)] for ly in vm.layers]
        self.tokens = []
        self.latest = {}                            # byte address -> row id of its latest key
        self.key_addr = {}                          # registered key row -> byte address
        self.input_start = self.seed0
        self.row_pos = RowPos()                     # absolute (un-rebased) position of every row id
        self.appends = []                           # (generated rows before it, first row id, count)
        self.n_extra = 0
        self.input_rows = []
        self.n_input = 0
        self.pending_pos = None
        self.tmem = {}                              # token memory: what the model's own tokens wrote
        self.deliveries = 0
        self.input_total = 0
        self.seed_gap = 0
        self._register_input_rows(prompt)
        if self.paging:
            # code region = the 65,536 natural slots (positions 33 + 8 j ..); the input window after it; frames
            # after that.  Every page and every delivery then sits where a prompt would have put it.
            assert 1 + N_ANCHORS + 8 * self.n_prompt_code == self.seed0, 'paging mode: no input section in the prompt'
            self.input_start = 1 + N_ANCHORS + 8 * 65536
            self.seed_gap = self.input_start + 1024 - self.seed0
        self.dead_keys = set()
        self.frames_done = 0
        self.base = 0
        self.rebases = 0
        self.max_cached = 0
        self.timeline = []

    def _register_input_rows(self, prompt):
        """I/O builds (docs/IO_05B.md): input-section row i (between the program and the seed) is a
        one-byte store key at 0x10000 + i (T_IB), 0xC00000 + i (T_IS) or 0xE00000 + i (T_IE/T_IEOF).
        They enter the latest-writer map like any store (later stores to the address supersede them)."""
        io = getattr(self, 'io', None)
        if io is None:
            return
        start = 1 + N_ANCHORS + 8 * self.n_prompt_code
        self.input_start = start
        section = prompt[start:self.seed0]
        for i, t in enumerate(section):
            a = self._input_addr(t, i)
            self.latest[a] = start + i
            self.key_addr[start + i] = a
            self.input_rows.append(start + i)
            self.tmem[a] = self._input_byte(t)
        self.n_input = len(self.input_rows)
        from . import io05b_oracle as _O
        if self.relative is None:
            self.relative = _O.RELATIVE_DEFAULT
        self.dlen = _O.data_rows(section)
        self.delivery = [start + i for i in range(self.dlen, len(section))]     # rows of the current delivery
        if self.relative:
            # every delivery lies at rows DLEN.. of the input section, i.e. at positions input_start + DLEN + j
            # (exactly where that delivery would sit in a prompt that carried it); the seed frame and every
            # later row are moved behind the whole N_MAX-row window.
            self.seed_gap = max(0, start + io.N_MAX - self.seed0)

    def _input_addr(self, t, i):
        io = self.io
        if io.T_IB0 <= t < io.T_IB0 + 256:
            return io.IN_BASE + i
        if io.T_IS0 <= t < io.T_IS0 + 256:
            return io.STDIN_BASE + i
        if t in (io.T_IE, io.T_IEOF):
            return io.FLAG_BASE + i
        raise ValueError(t)

    def _input_byte(self, t):
        io = self.io
        if io.T_IB0 <= t < io.T_IB0 + 256:
            return t - io.T_IB0
        if io.T_IS0 <= t < io.T_IS0 + 256:
            return t - io.T_IS0
        return io.FLAG_IE if t == io.T_IE else io.FLAG_EOF

    def position(self, t):
        if t < len(getattr(self, 'row_pos', ())):
            return self.row_pos[t] - self.base
        return t - getattr(self, 'n_extra', 0) + (self.jump + getattr(self, 'seed_gap', 0) if t >= self.seed0 else 0) - self.base

    def _gen_index(self, t):
        """generated-row index of row t (appended input rows excluded)."""
        extra = self.n_extra
        for _gb, r0, c in reversed(self.appends):        # appends are in row order; recent rows first
            if r0 < t:
                break
            extra -= c
        return t - self.P - extra

    def _row_of(self, g):
        """row id of generated row g (host-appended rows -- deliveries, code pages -- may sit inside a frame)."""
        extra = self.n_extra
        for gb, _r0, c in reversed(self.appends):
            if gb <= g:
                break
            extra -= c
        return self.P + g + extra

    def _gtok(self, g):
        return self.tokens[self._row_of(g)]

    def _frame_row0(self, f):
        return self._row_of((f - 1) * FRAME)

    def _maybe_answer(self, out):
        """neural-mode READ request: the frame's END is T_TOOL_CALL (emitted, not yet fed).  The host
        appends the next stdin block (or [T_IEOF]) as input rows, then the END row is fed."""
        io = getattr(self, 'io', None)
        if io is None or not self._answering() or out[-1] != io.T_TOOL_CALL:
            return
        if getattr(self, '_answered', None) == len(out):
            return
        self._answered = len(out)
        if self.tool_runner is not None:
            f = self.frames_done + 1                    # the request frame (END not fed yet)
            pc = self._prev_pc(f) & (0xFFFFFFFF if self.paging else 0xFFFF)
            ins = self.code[pc]
            g0 = (f - 1) * FRAME
            sp = sum((self._gtok(g0 + self.A.OFF['SP'] + 1 + j) - self.A.VBASE) << (8 * j) for j in range(4))
            kw = {}
            if getattr(self.tool_runner, 'wants_bp', False):
                kw['bp'] = sum((self._gtok(g0 + self.A.OFF['BP'] + 1 + j) - self.A.VBASE) << (8 * j) for j in range(4))
            self.append_input(self.tool_runner.handle(ins.op, ins.imm, sp, self.tmem, **kw))
        else:
            self.append_input(self.blocks.pop(0) if self.blocks else [io.T_IEOF])
        self.requests = getattr(self, 'requests', 0) + 1

    def _answering(self):
        return self.blocks is not None or self.tool_runner is not None

    def append_input(self, tokens):
        """Mid-run input (neural READ request / tool result): the rows go where a re-prefill would
        have put them -- positions input_start + n_input + j, i.e. the end of the input section --
        without re-prefilling anything.  Attention is causal by POSITION, so they see the program and
        the earlier input rows and none of the frames.  They become store keys (index n_input + j)
        and stay cached in L0 g0 for the input counter."""
        io = self.io
        t0 = len(self.tokens)
        g = len(self.tokens) - self.P - self.n_extra
        if self.relative:
            # the new delivery replaces the previous one: its rows leave the input counter's group and the
            # latest-writer map (their keys go from the memory CAM), then the new rows take rows DLEN..
            assert self.dlen + len(tokens) <= io.N_MAX, ('delivery beyond the input bank', self.dlen, len(tokens))
            gone = set(self.delivery)
            for r in self.delivery:
                a = self.key_addr.get(r)
                if a is not None and self.latest.get(a) == r:
                    del self.latest[a]
                    self.tmem.pop(a, None)
                    self.dead_keys.add(r)
            self.input_rows = [r for r in self.input_rows if r not in gone]
            if self.evict_on:
                self.evict()
            first = self.dlen
        else:
            first = self.n_input
        pos = [self.base + self.input_start + first + j for j in range(len(tokens))]
        t0 = self._append_rows(tokens, pos)
        self.delivery = []
        for j, t in enumerate(tokens):
            i = first + j
            a = self._input_addr(t, i)
            old = self.latest.get(a)
            if old is not None:
                self.dead_keys.add(old)
            self.latest[a] = t0 + j
            self.key_addr[t0 + j] = a
            self.input_rows.append(t0 + j)
            self.delivery.append(t0 + j)
            self.tmem[a] = self._input_byte(t)
        self.n_input += len(tokens)
        self.deliveries = getattr(self, 'deliveries', 0) + 1
        self.input_total = getattr(self, 'input_total', 0) + len(tokens)
        if self.evict_on:
            self.evict()

    def rebase(self, delta):
        """Shift the position origin by `delta`: every cached key is re-rotated from its stored
        pre-RoPE value at (its position - delta), exactly as the stock forward would rotate it had the
        run started `delta` positions earlier; new tokens get positions - delta.  Relative distances
        are unchanged, so in exact arithmetic nothing changes; in fp32 every angle is now computed at a
        smaller |position|.  (A host-side RoPE application to the model's own keys.)"""
        vm = self.vm
        self.base += delta
        self.rebases += 1
        for L, ly in enumerate(vm.layers):
            for g in range(NKV):
                c = self.caches[L][g]
                if c.n == 0:
                    continue
                pos = torch.tensor((np.asarray(self.row_pos)[c.rows[:c.n]] - self.base).astype(np.float64), dtype=torch.float32,
                                   device=vm.device)
                fr = pos[:, None] * vm.inv_freq[None, :]
                emb = torch.cat((fr, fr), dim=-1)
                cs, sn = emb.cos().to(vm.dtype), emb.sin().to(vm.dtype)
                t = c.Kp[:c.n]
                half = torch.cat((-t[..., HD // 2:], t[..., :HD // 2]), dim=-1)
                c.K[:c.n] = ((t * cs) + (half * sn)).index_select(-1, ly['kd'][g]) * vm.sf

    def cached_rows(self):
        return sum(c.n for lay in self.caches for c in lay)

    def cached_floats(self):
        return sum(c.n * (c.K.shape[1] + c.V.shape[1]) for lay in self.caches for c in lay)

    # ---------------------------------------------------------------- forward
    @torch.no_grad()
    def forward(self, ids, all_positions=False):
        vm = self.vm
        t0 = len(self.tokens)
        S = len(ids)
        rows = np.arange(t0, t0 + S)
        x = vm.embed([ids])                                             # [S, D]
        if self.pending_pos is not None:
            abspos = list(self.pending_pos)
        else:
            abspos = [self.position(int(t)) + self.base for t in rows]
        self.row_pos.extend(abspos)
        if self.pending_pos is None:
            self.gen_hi = max(abspos)       # the tail is measured from the newest prompt/generated row, never
                                            # from host-placed rows (deliveries, pages sit far behind the frames)
        qpos = np.asarray(abspos, dtype=np.int64)
        pos = torch.tensor([float(p - self.base) for p in abspos], dtype=torch.float32, device=vm.device)
        freqs = pos[:, None] * vm.inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos().to(vm.dtype), emb.sin().to(vm.dtype)

        def rope(t):                                                    # [..., S, HD]
            half = torch.cat((-t[..., HD // 2:], t[..., :HD // 2]), dim=-1)
            return (t * cos) + (half * sin)

        for L, ly in enumerate(vm.layers):
            h = vm.rms(x, ly['ln1'])
            nh, nq = len(ly['heads']), ly['nq']
            qkv = ly['qkv'](h)
            kpre = qkv[:, nq:nq + NKV * HD]
            k = rope(kpre.reshape(S, NKV, HD).transpose(0, 1))     # [2,S,HD]
            v = qkv[:, nq + NKV * HD:].reshape(S, NKV, HD).transpose(0, 1)
            for g in range(NKV):
                kd, vd = ly['kd'][g], ly['vd'][g]
                if len(kd) or len(vd):
                    self.caches[L][g].append(k[g].index_select(-1, kd) * vm.sf, v[g].index_select(-1, vd), rows,
                                             kp=kpre[:, g * HD:(g + 1) * HD])
            if nh:
                q = rope(qkv[:, :nq].reshape(S, nh, HD).transpose(0, 1))              # [nh,S,HD]
                a = vm._z(S, nh, HD)
                for g, members, kd, vd in ly['groups']:
                    if len(vd) == 0:
                        continue
                    c = self.caches[L][g]
                    Kg, Vg = c.K[:c.n], c.V[:c.n]
                    m = len(members)
                    qg = q.index_select(0, members).index_select(-1, kd) * vm.sf          # [m,S,nk]
                    sc = torch.matmul(qg.reshape(m * S, -1), Kg.t())                    # [m*S, n]
                    if S > 1:
                        cp = np.asarray(self.row_pos, dtype=np.int64)[c.rows[:c.n]]
                        hidden = torch.from_numpy((cp[None, :] > qpos[:, None]) |
                                                  ((cp[None, :] == qpos[:, None]) & (c.rows[:c.n][None, :] > rows[:, None]))).to(vm.device)
                        sc = sc.view(m, S, -1).masked_fill(hidden[None], float('-inf')).view(m * S, -1)
                    w = torch.softmax(sc, dim=-1)
                    if self.record is not None:
                        self.record.append((L, g, members.tolist(), c.rows[:c.n].copy(), w.view(m, S, -1).cpu().numpy()))
                    og = torch.matmul(w, Vg).view(m, S, -1)
                    a[:, members[:, None], vd[None, :]] = og.transpose(0, 1)
                x = x + ly['o'](a.reshape(S, nh * HD))
            h = vm.rms(x, ly['ln2'])
            gu = ly['gu'](h)
            x = x + ly['down'](F.silu(gu[:, :ly['nu']]) * gu[:, ly['nu']:])
        self.tokens.extend(int(i) for i in ids)
        logits = vm.head(vm.rms(x if all_positions else x[-1:], vm.norm))
        am = logits.argmax(dim=-1)
        if vm.head_mode == 'dedup':
            am = vm.cand_t[am]
        am = am.tolist()
        return am if all_positions else am[-1]

    # --------------------------------------------------------------- eviction
    def _frame_tokens(self, f):
        """tokens of generated frame f (1-based); generated frame 1 starts right after the prompt."""
        g0 = (f - 1) * FRAME
        if not self.appends or self.appends[-1][0] <= g0:          # no host rows inside this frame
            s = self._frame_row0(f)
            return self.tokens[s:s + FRAME]
        return [self._gtok(g0 + k) for k in range(FRAME)]

    def _prev_pc(self, f):
        prev = self._frame_tokens(f - 1) if f > 1 else self.tokens[self.seed0 + 1:self.seed0 + 1 + FRAME]
        return sum((prev[1 + j] - self.A.VBASE) << (8 * j) for j in range(4))

    def _account_frame(self, f):
        """update the latest-writer map with generated frame f (emitted tokens + the program)."""
        tok = self._frame_tokens(f)
        if tok[self.A.O_MEMM] != self.T_MST:
            return
        op = self._frame_op(f)
        width = 1 if op == isa.SC else 4
        addr = sum((tok[self.A.O_A0 + j] - self.A.VBASE) << (8 * j) for j in range(4))
        g0 = (f - 1) * FRAME
        for k in range(width):
            a = (addr + k) & 0xFFFFFFFF
            old = self.latest.get(a)
            if old is not None:
                self.dead_keys.add(old)
            r = self._row_of(g0 + self.A.O_V0 + k)
            self.latest[a] = r
            self.key_addr[r] = a
            self.tmem[a] = tok[self.A.O_V0 + k] - self.A.VBASE

    def evict(self, late=False):
        """Keep, per (layer, kv group), only the rows the policy names (module docstring).
        late=True: the state of a long run (every prompt row older than the tail); used once by the
        jump emulation before the seed frame is prefilled."""
        now = len(self.tokens) - 1 + (10 ** 12 if late else 0)
        nowpos = getattr(self, 'gen_hi', self.row_pos[-1] if self.row_pos else 0) + (10 ** 12 if late else 0)
        rp = np.asarray(self.row_pos, dtype=np.int64)
        inrows = np.asarray(self.input_rows, dtype=np.int64)
        live = np.fromiter(self.latest.values(), dtype=np.int64) if self.latest else np.zeros(0, np.int64)
        dropped = 0
        for L in range(NL):
            for g in range(NKV):
                c = self.caches[L][g]
                if c.n == 0:
                    continue
                r = c.rows[:c.n]
                keep = (nowpos - rp[r] <= self.w_tail) & ~np.isin(r, inrows[inrows >= self.seed0])
                if not self.bos_early and now <= self.P + 2 * FRAME:   # BOS parks prompt rows / frames 1-2
                    keep |= r == 0
                if (L, g) == (9, 0):
                    keep = (r >= 1) & (r <= N_ANCHORS)
                elif (L, g) == (self.readout_group if hasattr(self, "readout_group") else (1, 0)):
                    keep |= (r >= 1) & (r <= N_ANCHORS)
                elif L == 2:
                    keep |= np.isin(r, self.entry_rows)
                elif (L, g) == (0, 0) and (getattr(self, 'in_prefill', False) or getattr(self, 'keep_input_rows', False)):
                    keep |= np.isin(r, inrows)                              # the I/O input counter
                    if getattr(self, 'keep_input_rows', False):
                        keep |= r == 0                                      # BOS is in the counter's class
                elif (L, g) == (22, 1):
                    # a superseded store key goes even inside the tail; the latest key of every byte stays
                    keep = (keep & ~np.isin(r, self._dead_array())) | np.isin(r, live)
                dropped += c.keep(keep)
        return dropped

    def truncate(self, n_rows):
        """drop every row with index >= n_rows (rejected speculative inputs)."""
        for lay in self.caches:
            for c in lay:
                if c.n and c.rows[c.n - 1] >= n_rows:
                    c.keep(c.rows < n_rows)
        del self.tokens[n_rows:]
        del self.row_pos[n_rows:]
        if hasattr(self, 'gen_hi') and self.row_pos:
            self.gen_hi = self.row_pos[-1]          # speculation rows (generated) are the newest rows

    def _frame_op(self, f):
        pc = self._prev_pc(f) & (0xFFFFFFFF if self.paging else 0xFFFF)
        return self.code[pc].op if pc < len(self.code) else None

    def _ensure_page(self, pc, protect=None):
        """code paging (§12.5): before the frame that executes code[pc] is fed, the page holding pc must
        occupy its natural slots (positions 33 + 8 (i & 0xFFFF) ..).  A missing page is prefilled there,
        verbatim build_prompt entries; the entry rows it replaces leave the fetch groups."""
        if pc >= len(self.code):
            return
        j = pc & 0xFFFF
        if self.slot.get(j, (None,))[0] == pc:
            return
        P = self.paging['page']
        i0 = pc - pc % P
        # `protect` = the instruction the current frame executes: its slot is read by the frame's remaining
        # rows too, so a page load never replaces it (the skipped neighbour loads when it is needed)
        if protect is not None and (protect & 0xFFFF) == j and protect != pc:
            raise RuntimeError(f'consecutive instructions {protect} and {pc} share code slot {j}: not pageable')
        idx = [i for i in range(i0, min(i0 + P, len(self.code)))
               if protect is None or (i & 0xFFFF) != (protect & 0xFFFF) or i == protect]
        toks, pos = [], []
        A = self.A
        for i in idx:
            ins = self.code[i]
            toks += [A.T_MIN, A.T_BYTE(i & 0xFF), A.T_BYTE((i >> 8) & 0xFF), A.T_OP(ins.op)]
            toks += [A.T_BYTE((ins.imm >> (8 * k)) & 0xFF) for k in range(4)]
            # natural slot in the CURRENT origin (after rebasing, base > 0): the row's effective position is
            # its slot, exactly as in a prompt at the current origin
            pos += [self.base + 1 + N_ANCHORS + 8 * (i & 0xFFFF) + k for k in range(8)]
        old = {self.slot[i & 0xFFFF][1] + 7 for i in idx if (i & 0xFFFF) in self.slot}
        # the replaced entries leave the fetch groups BEFORE the page is forwarded: the new rows reuse the
        # old rows' positions, so after the append the tail rule (position-based) would keep the old rows
        # as "recent" and the fetch would see two entries for one slot.
        self.entry_rows = np.array([r for r in self.entry_rows.tolist() if r not in old], dtype=np.int64)
        if self.evict_on and old:
            self.evict()
        t0 = self._append_rows(toks, pos)
        for n, i in enumerate(idx):
            self.slot[i & 0xFFFF] = (i, t0 + 8 * n)
        self.entry_rows = np.concatenate([self.entry_rows, np.array([t0 + 8 * n + 7 for n in range(len(idx))], dtype=np.int64)])
        self.page_loads += 1
        if self.evict_on:
            self.evict()

    def check_host_rows(self):
        """regression monitor (§12.7): host-placed rows (code pages, deliveries) may stay cached only where
        the policy keeps them -- page entry rows in L2, delivery rows in L0 g0 (counter) and L22 g1 (latest
        keys) -- never in another group as 'tail'; and every code slot has at most one entry row in L2."""
        host = set()
        for _gb, r0, c in self.appends:
            host.update(range(r0, r0 + c))
        inrows = set(self.input_rows)
        entry = set(self.entry_rows.tolist())
        live = set(self.latest.values())
        for L in range(NL):
            for g in range(NKV):
                c = self.caches[L][g]
                for r in c.rows[:c.n].tolist():
                    if r not in host:
                        continue
                    ok = (L == 2 and r in entry) or ((L, g) == (0, 0) and r in inrows) or ((L, g) == (22, 1) and r in live)
                    if not ok:
                        raise RuntimeError(f'host row {r} lingers in L{L} g{g}')
        if self.paging:
            current = {r0 + 7 for _i, r0 in self.slot.values()}
            for g in range(NKV):
                c = self.caches[2][g]
                for r in c.rows[:c.n].tolist():
                    if r in host and r not in current:
                        raise RuntimeError(f'L2 g{g} still caches replaced entry row {r}: two entries for one code slot')

    def _append_rows(self, tokens, positions):
        """forward host-placed rows (input deliveries, code pages) at the given positions; they are not
        generated rows (frame bookkeeping skips them)."""
        t0 = len(self.tokens)
        g = len(self.tokens) - self.P - self.n_extra
        self.pending_pos = list(positions)
        self.forward(list(tokens))
        self.pending_pos = None
        self.appends.append((g, t0, len(tokens)))
        self.n_extra += len(tokens)
        return t0

    def _early_point(self, g):
        """True if generated row g is the last early-key row of an SI/SC frame (offset 9 / 6): the
        frame's own later rows read memory (the popped stack top), so a key superseded by the early
        key must go before them."""
        f, off = g // FRAME + 1, g % FRAME
        op = self._frame_op(f)
        return (op == isa.SI and off == 9) or (op == isa.SC and off == 6)

    def _account_early(self, f):
        """early keys of SI/SC frame f: rows 6..9 (SC: 6) carry predecessor STK + k -> own AX byte k."""
        op = self._frame_op(f)
        width = 1 if op == isa.SC else 4
        prev = self._frame_tokens(f - 1) if f > 1 else self.tokens[self.seed0 + 1:self.seed0 + 1 + FRAME]
        stk = sum((prev[self.A.OFF['STK'] + 1 + j] - self.A.VBASE) << (8 * j) for j in range(4))
        g0 = (f - 1) * FRAME
        for k in range(width):
            a = (stk + k) & 0xFFFFFFFF
            old = self.latest.get(a)
            if old is not None:
                self.dead_keys.add(old)
            r = self._row_of(g0 + 6 + k)
            self.latest[a] = r
            self.key_addr[r] = a
        c = self.caches[22][1]
        live = np.fromiter(self.latest.values(), dtype=np.int64)
        now = len(self.tokens) - 1
        r = c.rows[:c.n]
        c.keep(((now - r <= self.w_tail) & ~np.isin(r, self._dead_array())) | np.isin(r, live))

    def _dead_array(self):
        """superseded key rows still cached in L22 g1 (the set is pruned to what is cached)."""
        c = self.caches[22][1]
        if self.dead_keys:
            cached = set(c.rows[:c.n].tolist())
            self.dead_keys &= cached
        return np.fromiter(self.dead_keys, dtype=np.int64) if self.dead_keys else np.zeros(0, np.int64)

    def check_invariant(self):
        """monitor: the registered store-key rows cached in L22 g1 have pairwise distinct addresses."""
        rows = self.caches[22][1].rows[:self.caches[22][1].n] if hasattr(self, 'caches') else self.rows[22]
        addrs = [self.key_addr[r] for r in rows.tolist() if r in self.key_addr]
        if len(addrs) != len(set(addrs)):
            raise RuntimeError(f'eviction invariant violated: duplicate key addresses at row {len(self.tokens)}')
        # prune the map to cached rows
        cached = set(rows.tolist())
        self.key_addr = {r: a for r, a in self.key_addr.items() if r in cached or r >= len(self.tokens) - FRAME}

    def _after_row(self, t, log_every):
        g = self._gen_index(t)
        if g >= 0 and self.evict_on and self._early_point(g):
            self._account_early(g // FRAME + 1)
        if g >= 0 and self.paging and g % FRAME == 4:
            # the frame's PC bytes (offsets 1..4) are in: the rows that follow fetch code[PC] (the next
            # instruction), so its page must be resident before the next row is fed
            g0 = g - 4
            self._ensure_page(sum((self._gtok(g0 + 1 + j) - self.A.VBASE) << (8 * j) for j in range(4)),
                              protect=self._prev_pc(g // FRAME + 1))
        if g >= 0 and g % FRAME == FRAME - 1:
            self.frames_done += 1
            self._account_frame(self.frames_done)
            if self.evict_on:
                self.evict()
                if self.frames_done % getattr(self, 'invariant_every', 1) == 0:
                    self.check_invariant()
            if getattr(self, 'check_rows', False):
                self.check_host_rows()
            if self.rebase_above and self.position(t) > self.rebase_above:
                self.rebase(self.position(t) - self.rebase_to)
            if self.paging:
                self._ensure_page(self._prev_pc(self.frames_done + 1))
            cr = self.cached_rows()
            self.max_cached = max(self.max_cached, cr)
            if log_every and self.frames_done % log_every == 0:
                self.timeline.append((len(self.tokens), cr, self.cached_floats()))
                if getattr(self, 'progress', False):
                    import sys as _s, time as _t
                    print(f'progress tokens={len(self.tokens)} pos={self.position(len(self.tokens) - 1)} '
                          f'cached_rows={cr} live_bytes={len(self.latest)} t={_t.time():.0f}', file=_s.stderr, flush=True)

    def _prefill(self, prompt):
        """Prefill, then evict once before frame 1: BOS (the prompt rows' park target) and every prompt
        row outside the policy go, so frame 1's dead queries park on the seed's T_SEED rows and its
        selectors see only the tail, exactly like every later frame."""
        ch = getattr(self, 'prefill_chunk', 0)
        if ch and len(prompt) > ch and not self.jump:
            # chunked prefill with eviction between chunks (prompts longer than the readout's
            # 900k-age suppression bound, or simply too long to attend all at once): prompt rows
            # then see only the tail, the policy's kept rows and (L0 g0) the input section.
            self.in_prefill = True
            for s0 in range(0, len(prompt) - 1, ch):
                piece = prompt[s0:min(len(prompt) - 1, s0 + ch)]
                self.forward(piece)
                if self.evict_on:
                    self.evict()
            self.in_prefill = False
            out = [self.forward(prompt[-1:])]
            return out
        if self.jump:
            self.forward(prompt[:self.seed0])
            self.evict(late=True)
            if self.rebase_above and self.jump > self.rebase_above:
                self.rebase(self.jump - self.rebase_to)
            out = [self.forward(prompt[self.seed0:])]
        else:
            out = [self.forward(prompt)]
        if self.evict_on and self.bos_early:
            self.evict()
        return out

    # ------------------------------------------------------------ checkpoint
    _NOSAVE = ('vm', 'A', 'io', 'code', 'record', 'checkpoint', 'checkpoint_every')

    def save_state(self, path, out):
        """everything but the weights: caches, token/position bookkeeping, latest-writer map, host I/O
        state (pending stdin blocks, tool runner), the emitted tokens.  Atomic rename."""
        st = {k: v for k, v in self.__dict__.items() if k not in self._NOSAVE}
        tmp = path + '.tmp'
        with open(tmp, 'wb') as f:
            pickle.dump(dict(state=st, out=out), f, protocol=4)
        os.replace(tmp, path)

    def load_state(self, path, code):
        with open(path, 'rb') as f:
            d = pickle.load(f)
        self.__dict__.update(d['state'])
        dev = self.vm.device                                 # a checkpoint may move between CPU and GPU
        for lay in self.caches:
            for c in lay:
                c.K, c.V, c.Kp = c.K.to(dev), c.V.to(dev), c.Kp.to(dev)
        if isinstance(self.row_pos, list):                  # checkpoints written before RowPos
            rp = RowPos()
            rp.extend(self.row_pos)
            self.row_pos = rp
        self.code = code
        self.resumed_from = len(d['out'])
        return d['out']

    # ------------------------------------------------------------------ loops
    def run(self, prompt, code, max_new, halt, log_every=0):
        """plain greedy loop: one forward per emitted token."""
        self.reset(prompt, code)
        out = self._prefill(prompt)
        while len(out) < max_new and out[-1] != halt:
            self._maybe_answer(out)
            t = len(self.tokens)                      # index of the row we are about to add
            out.append(self.forward([out[-1]]))
            self._after_row(t, log_every)
        return out

    def run_spec(self, prompt, code, draft, max_new, halt, log_every=0):
        """Greedy chunked draft->verify (docs/SPECULATION_ALL_MODELS.md §2): every emitted token is
        the model's own argmax given its own previous tokens; the draft (any token list, here the
        reference trace) only decides how many tokens one forward yields.  A round never crosses a
        frame END, so eviction runs exactly where the plain loop runs it."""
        ck = getattr(self, 'checkpoint', None)
        if ck and os.path.exists(ck):
            out = self.load_state(ck, code)
        else:
            self.reset(prompt, code)
            out = self._prefill(prompt)
            self.rounds = 0
        last_ck = time.time()
        while len(out) < max_new and out[-1] != halt:
            if ck and time.time() - last_ck > getattr(self, 'checkpoint_every', 900):
                self.save_state(ck, out)
                last_ck = time.time()
            self._maybe_answer(out)
            t = len(self.tokens)
            g = self._gen_index(t)
            k = min(FRAME - (g % FRAME), max_new - len(out))
            for kk in range(1, k + 1):                # stop at an SI/SC early-key eviction point
                if self._early_point(g + kk - 1) or (self.paging and (g + kk - 1) % FRAME == 4):
                    k = kk
                    break
            i0 = len(out)
            inputs = [out[-1]] + [draft[i] if i < len(draft) else 0 for i in range(i0, i0 + k - 1)]
            io = getattr(self, 'io', None)
            if io is not None and self._answering() and io.T_TOOL_CALL in inputs[1:]:
                k = inputs[1:].index(io.T_TOOL_CALL) + 1      # never feed a request END before it is answered
                inputs = inputs[:k]
            ys = self.forward(inputs, all_positions=True)
            self.rounds += 1
            j = 0
            while j + 1 < k and inputs[j + 1] == ys[j] and ys[j] != halt:
                j += 1
            self.truncate(t + j + 1)
            out.extend(ys[:j + 1])
            if getattr(self, 'stop_on_diverge', False) and len(out) <= len(draft) and out[-1] != draft[len(out) - 1]:
                for r in range(t, t + j + 1):
                    self._after_row(r, log_every)
                break
            for r in range(t, t + j + 1):
                self._after_row(r, log_every)
        return out[:max_new]
