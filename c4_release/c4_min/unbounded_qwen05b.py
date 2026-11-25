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
        self.K = torch.zeros(cap, nk, dtype=dtype, device=device)
        self.V = torch.zeros(cap, nv, dtype=dtype, device=device)
        self.rows = np.zeros(cap, dtype=np.int64)
        self.n = 0

    def append(self, k, v, rows):
        m = k.shape[0]
        if self.n + m > self.K.shape[0]:
            cap = max(2 * self.K.shape[0], self.n + m)
            for name in ('K', 'V'):
                old = getattr(self, name)
                new = old.new_zeros(cap, old.shape[1])
                new[:self.n] = old[:self.n]
                setattr(self, name, new)
            r = np.zeros(cap, dtype=np.int64)
            r[:self.n] = self.rows[:self.n]
            self.rows = r
        self.K[self.n:self.n + m] = k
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
        self.V[:m] = self.V.index_select(0, t)
        self.rows[:m] = self.rows[idx]
        dropped = self.n - m
        self.n = m
        return dropped


class BoundedVM:
    def __init__(self, vm: FQ.LeanVM, A, evict=True, jump=0, w_tail=W_TAIL, every=FRAME):
        self.vm, self.A = vm, A
        self.evict_on, self.jump, self.w_tail, self.every = evict, jump, w_tail, every
        self.T_MST = A.T_MST
        self.record = None

    # ------------------------------------------------------------------ state
    def reset(self, prompt, code):
        vm = self.vm
        self.code = code
        self.P = len(prompt)
        self.seed0 = self.P - (FRAME + 1)          # first T_SEED of the seed frame
        self.caches = [[GroupCache(len(ly['kd'][g]), len(ly['vd'][g]), vm.device, vm.dtype)
                        for g in range(NKV)] for ly in vm.layers]
        self.tokens = []
        self.latest = {}                            # byte address -> row id of its latest key
        self.dead_keys = set()
        self.frames_done = 0
        self.max_cached = 0
        self.timeline = []

    def position(self, t):
        return t + (self.jump if t >= self.seed0 else 0)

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
        pos = torch.tensor([float(self.position(int(t))) for t in rows], dtype=torch.float32,
                           device=vm.device)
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
            k = rope(qkv[:, nq:nq + NKV * HD].reshape(S, NKV, HD).transpose(0, 1))     # [2,S,HD]
            v = qkv[:, nq + NKV * HD:].reshape(S, NKV, HD).transpose(0, 1)
            for g in range(NKV):
                kd, vd = ly['kd'][g], ly['vd'][g]
                if len(kd) or len(vd):
                    self.caches[L][g].append(k[g].index_select(-1, kd) * vm.sf, v[g].index_select(-1, vd), rows)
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
                        hidden = torch.from_numpy(c.rows[:c.n][None, :] > rows[:, None]).to(vm.device)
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
        s = self.P + (f - 1) * FRAME
        return self.tokens[s:s + FRAME]

    def _prev_pc(self, f):
        prev = self._frame_tokens(f - 1) if f > 1 else self.tokens[self.seed0 + 1:self.seed0 + 1 + FRAME]
        return sum((prev[1 + j] - self.A.VBASE) << (8 * j) for j in range(4))

    def _account_frame(self, f):
        """update the latest-writer map with generated frame f (emitted tokens + the program)."""
        tok = self._frame_tokens(f)
        if tok[self.A.O_MEMM] != self.T_MST:
            return
        op = self.code[self._prev_pc(f) & 0xFFFF].op if (self._prev_pc(f) & 0xFFFF) < len(self.code) else None
        width = 1 if op == isa.SC else 4
        addr = sum((tok[self.A.O_A0 + j] - self.A.VBASE) << (8 * j) for j in range(4))
        base = self.P + (f - 1) * FRAME
        for k in range(width):
            a = (addr + k) & 0xFFFFFFFF
            old = self.latest.get(a)
            if old is not None:
                self.dead_keys.add(old)
            self.latest[a] = base + self.A.O_V0 + k

    def evict(self, late=False):
        """late=True: the state of a long run (every prompt row older than the tail); used once by
        the jump emulation before the seed frame is prefilled.  L0 g0 then keeps its prompt rows so
        that the uniform head's count stays >= 36 (as the >= 70-row tail guarantees in a real run)."""
        now = len(self.tokens) - 1 + (10 ** 12 if late else 0)
        live = np.fromiter(self.latest.values(), dtype=np.int64) if self.latest else np.zeros(0, np.int64)
        dropped = 0
        for L in range(NL):
            for g in range(NKV):
                c = self.caches[L][g]
                if c.n == 0:
                    continue
                r = c.rows[:c.n]
                keep = (r == 0) | (now - r <= self.w_tail)
                if (L, g) == (9, 0):
                    keep = (r == 0) | ((r >= 1) & (r <= N_ANCHORS))
                elif (L, g) == (1, 0):
                    keep |= (r >= 1) & (r <= N_ANCHORS)
                elif L == 2:
                    keep |= r < self.P
                elif (L, g) == (22, 1):
                    keep |= np.isin(r, live)
                elif late and (L, g) == (0, 0):
                    keep |= r < self.P
                dropped += c.keep(keep)
        return dropped

    # ------------------------------------------------------------------ loop
    def run(self, prompt, code, max_new, halt, log_every=0):
        self.reset(prompt, code)
        if self.jump:
            self.forward(prompt[:self.seed0])
            self.evict(late=True)
            out = [self.forward(prompt[self.seed0:])]
        else:
            out = [self.forward(prompt)]
        while len(out) < max_new and out[-1] != halt:
            t = len(self.tokens)                      # index of the row we are about to add
            nxt = self.forward([out[-1]])
            out.append(nxt)
            g = t - self.P                            # generated-row index of that row
            if g >= 0 and g % FRAME == FRAME - 1:
                self.frames_done += 1
                self._account_frame(self.frames_done)
                if self.evict_on:
                    self.evict()
                cr = self.cached_rows()
                self.max_cached = max(self.max_cached, cr)
                if log_every and self.frames_done % log_every == 0:
                    self.timeline.append((len(self.tokens), cr, self.cached_floats()))
        return out
