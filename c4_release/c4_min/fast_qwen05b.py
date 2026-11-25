"""OPT-IN fast execution of the canonical stock-shape 0.5B VM (llmvm-qwen2.5-0.5b).

Nothing here changes a stored weight or the package's default path.  The runner
loads the SAME non-zero weights from the package's sparse export
(`weights/llmvm_qwen05b.sparse.npz`, 881,546 non-zero of 494,032,768) and
evaluates the SAME function as the stock `Qwen2ForCausalLM` forward (RMSNorm,
q/k/v/o projections, RoPE, grouped-query causal attention with a KV cache,
SwiGLU MLP, tied LM head, greedy argmax), one forward per emitted token, with
`input_ids` as the only input.  No value is taken from the reference VM; the
reference trace is used only AFTER generation, by the gate.

What is skipped is work that multiplies an exact zero:
  * linear maps are applied through their non-zero entries (`--linear csr`) or
    through the dense sub-matrix of their non-zero rows (`--linear dense`);
  * query heads whose o_proj columns are all zero are not evaluated;
  * MLP units with an all-zero gate row, up row or down column are not evaluated;
  * `--head dedup`: vocabulary rows that are bit-identical (the ~151K tokens the
    VM never uses carry only the three normalisation-anchor columns) are scored
    once; the argmax is taken over the distinct rows in token-id order.
  * the dense model is never materialised (RSS well under 1 GB on CPU).

Float summation order differs from the stock dense forward, and this model is
exact only at float32-ulp resolution (docs/A5_CANONICAL_05B_BASIN.md), so each
configuration is only as good as its gate: `--stage gate` compares every
emitted token with the reference VM's serialised trace (PC, AX, SP, BP, STK,
MEM marker/address/value, END per step, plus HALT) and, with
`--compare-plain N`, with the package's plain `run_ar` token stream.
"""
from __future__ import annotations
import argparse, json, math, os, subprocess, sys, time
from pathlib import Path

if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, *sys.argv],
              {**os.environ, 'PYTHONHASHSEED': '0'})
for _k, _v in [('USE_TF', '0'), ('USE_FLAX', '0'), ('HF_HUB_OFFLINE', '1')]:
    os.environ.setdefault(_k, _v)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'c4_release'))
sys.path.insert(0, str(ROOT / 'hf_release/c4-vm-minflop'))
sys.path.insert(0, str(ROOT / 'c4_release/tests'))

import numpy as np          # noqa: E402
import torch                # noqa: E402
import torch.nn.functional as F  # noqa: E402

PKG = ROOT / 'hf_release/llmvm-qwen2.5-0.5b'
# LLMVM_05B_NPZ: gate another sparse export (e.g. the v1 weights as a negative control).
NPZ = Path(os.environ.get('LLMVM_05B_NPZ', PKG / 'weights/llmvm_qwen05b.sparse.npz'))
DEFAULT_MODEL = Path(__file__).with_name('autonomous_qwen05b_divmod_endpark.py')
D, NL, NH, NKV, HD, FF, VOCAB = 896, 24, 14, 2, 64, 4864, 151936
GROUP = NH // NKV
EPS, THETA = 1e-6, 1000000.0


def _coo(z, m):
    idx = z[f"i{m['slot']}"]
    val = z[f"v{m['slot']}"]
    ncol = m['shape'][1]
    return idx // ncol, idx % ncol, val


class Lin:
    """y = W x for W given by (rows, cols, vals); rows/cols already compacted."""

    def __init__(self, r, c, v, nrow, ncol, mode, device, dtype):
        self.mode = mode
        self.nrow = nrow
        if mode == 'csr':
            order = np.lexsort((c, r))
            r, c, v = r[order], c[order], v[order]
            crow = np.zeros(nrow + 1, dtype=np.int64)
            np.add.at(crow, r + 1, 1)
            crow = np.cumsum(crow)
            self.w = torch.sparse_csr_tensor(torch.from_numpy(crow), torch.from_numpy(c.astype(np.int64)),
                                             torch.from_numpy(v).to(dtype), size=(nrow, ncol),
                                             device=device)
        else:
            w = torch.zeros(nrow, ncol, dtype=torch.float32)
            w[torch.from_numpy(r.astype(np.int64)), torch.from_numpy(c.astype(np.int64))] = torch.from_numpy(v)
            self.w = w.to(device=device, dtype=dtype)

    def __call__(self, x):                     # x [N, ncol] -> [N, nrow]
        if self.nrow == 0:
            return x.new_zeros(x.shape[0], 0)
        if self.mode == 'csr':
            return torch.sparse.mm(self.w, x.t()).t()
        return F.linear(x, self.w)


def _remap(idx, keep, n):
    table = np.full(n, -1, dtype=np.int64)
    table[keep] = np.arange(len(keep))
    return table[idx]


class LeanVM:
    def __init__(self, npz=NPZ, device='cpu', dtype=torch.float32, linear='csr',
                 head='dedup', attn='compact'):
        z = np.load(npz)
        info = json.loads(bytes(z['meta']).decode())
        T = info['tensors']
        self.info = dict(state_dict_sha256=info['state_dict_sha256'], nonzero=info['nonzero'],
                         total=info['total'])
        self.device, self.dtype, self.linear, self.head_mode, self.attn = device, dtype, linear, head, attn
        mk = lambda r, c, v, nr, nc: Lin(r, c, v, nr, nc, linear, device, dtype)
        self.layers = []
        census = dict(heads=0, units=0)
        for L in range(NL):
            p = f'model.layers.{L}.'
            for b in ('q_proj', 'k_proj', 'v_proj'):
                assert T[p + f'self_attn.{b}.bias']['nnz'] == 0
            dense1 = lambda key: self._dense1(z, T[key])
            qr, qc, qv = _coo(z, T[p + 'self_attn.q_proj.weight'])
            kr, kc, kv = _coo(z, T[p + 'self_attn.k_proj.weight'])
            vr, vc, vv = _coo(z, T[p + 'self_attn.v_proj.weight'])
            orr, oc, ov = _coo(z, T[p + 'self_attn.o_proj.weight'])
            heads = np.unique(oc // HD)                       # heads that can reach the residual
            qkeep = (heads[:, None] * HD + np.arange(HD)[None]).reshape(-1)
            sel = np.isin(qr // HD, heads)
            osel = np.ones(len(oc), dtype=bool)
            gr, gc, gv = _coo(z, T[p + 'mlp.gate_proj.weight'])
            ur, uc, uv = _coo(z, T[p + 'mlp.up_proj.weight'])
            dr, dc, dv = _coo(z, T[p + 'mlp.down_proj.weight'])
            units = np.intersect1d(np.intersect1d(np.unique(gr), np.unique(ur)), np.unique(dc))
            gs, us, ds = np.isin(gr, units), np.isin(ur, units), np.isin(dc, units)
            nq, nu = len(qkeep), len(units)
            cat = np.concatenate
            # dims of each kv head that can be non-zero (RoPE mixes d with d +- HD/2)
            kd, vd = [], []
            for g in range(NKV):
                d = np.unique(kr[kr // HD == g] % HD)
                kd.append(np.unique(cat([d, (d + HD // 2) % HD])).astype(np.int64))
                vd.append(np.unique(vr[vr // HD == g] % HD).astype(np.int64))
            tl = lambda a: torch.from_numpy(np.asarray(a, dtype=np.int64)).to(device)
            self.layers.append(dict(
                ln1=dense1(p + 'input_layernorm.weight'), ln2=dense1(p + 'post_attention_layernorm.weight'),
                heads=heads, nq=nq, nu=nu, kvof=tl(heads // GROUP),
                groups=[(g, tl(np.nonzero(heads // GROUP == g)[0]), tl(kd[g]), tl(vd[g])) for g in range(NKV)
                        if np.any(heads // GROUP == g)],
                kd=[tl(x) for x in kd], vd=[tl(x) for x in vd],
                # q (active heads), k, v stacked row-wise: one application, same per-row arithmetic
                qkv=mk(cat([_remap(qr[sel], qkeep, D), nq + kr, nq + NKV * HD + vr]), cat([qc[sel], kc, vc]),
                       cat([qv[sel], kv, vv]), nq + 2 * NKV * HD, D),
                o=mk(orr[osel], _remap(oc[osel], qkeep, D), ov[osel], D, nq),
                gu=mk(cat([_remap(gr[gs], units, FF), nu + _remap(ur[us], units, FF)]), cat([gc[gs], uc[us]]),
                      cat([gv[gs], uv[us]]), 2 * nu, D),
                down=mk(dr[ds], _remap(dc[ds], units, FF), dv[ds], D, nu)))
            census['kdims'] = census.get('kdims', 0) + sum(len(x) for x in kd)
            census['vdims'] = census.get('vdims', 0) + sum(len(x) for x in vd)
            census['heads'] += len(heads)
            census['units'] += len(units)
        self.norm = self._dense1(z, T['model.norm.weight'])
        # embedding / tied head
        er, ec, ev = _coo(z, T['model.embed_tokens.weight'])
        order = np.lexsort((ec, er))
        er, ec, ev = er[order], ec[order], ev[order]
        crow = np.zeros(VOCAB + 1, dtype=np.int64)
        np.add.at(crow, er + 1, 1)
        self.e_crow, self.e_col, self.e_val = np.cumsum(crow), ec, ev
        nnz_row = np.diff(self.e_crow)
        # rows bit-identical to the most common 'anchor only' row
        generic = np.zeros(VOCAB, dtype=bool)
        cand = np.nonzero(nnz_row == np.bincount(nnz_row).argmax())[0]
        k = int(nnz_row[cand[0]])
        cols = ec[self.e_crow[cand][:, None] + np.arange(k)[None]]
        vals = ev[self.e_crow[cand][:, None] + np.arange(k)[None]]
        same = np.all(cols == cols[0], axis=1) & np.all(vals.view(np.uint32) == vals[0].view(np.uint32), axis=1)
        generic[cand[same]] = True
        g0 = int(np.nonzero(generic)[0][0])
        distinct = np.nonzero(~generic)[0]
        self.cand_ids = np.sort(np.concatenate([distinct, [g0]]))
        census.update(vocab_rows_distinct=len(self.cand_ids), vocab_rows_generic=int(generic.sum()))
        if head == 'dedup':
            sel = np.isin(er, self.cand_ids)
            self.head = mk(_remap(er[sel], self.cand_ids, VOCAB), ec[sel], ev[sel], len(self.cand_ids), D)
            self.cand_t = torch.from_numpy(self.cand_ids).to(device)
        else:
            self.head = mk(er, ec, ev, VOCAB, D)
        self.census = census
        self.inv_freq = (1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.int64).to(torch.float) / HD))).to(device)
        self.sf = math.sqrt(HD ** -0.5)
        self.forwards = 0

    def _dense1(self, z, m):
        w = torch.zeros(m['shape'][0], dtype=torch.float32)
        w[torch.from_numpy(z[f"i{m['slot']}"])] = torch.from_numpy(z[f"v{m['slot']}"])
        return w.to(self.device)

    # ---------------------------------------------------------------- pieces
    def embed(self, ids):                                    # ids [B,S] long (cpu list ok)
        flat = np.asarray(ids, dtype=np.int64).reshape(-1)
        uniq, inv = np.unique(flat, return_inverse=True)
        rows = np.zeros((len(uniq), D), dtype=np.float32)
        for i, t in enumerate(uniq):
            a, b = self.e_crow[t], self.e_crow[t + 1]
            rows[i, self.e_col[a:b]] = self.e_val[a:b]
        return torch.from_numpy(rows[inv]).to(device=self.device, dtype=self.dtype)

    def rms(self, x, w):
        h = x.to(torch.float32)
        var = h.pow(2).mean(-1, keepdim=True)
        h = h * torch.rsqrt(var + EPS)
        return w.to(self.dtype) * h.to(self.dtype)

    def reset(self, batch, cap=1024):
        self.B, self.T, self.cap = batch, 0, cap
        self.K, self.V = [], []
        for ly in self.layers:
            if self.attn == 'compact':                       # per kv head: [B, cap, active dims]
                self.K.append([self._z(batch, cap, len(d)) for d in ly['kd']])
                self.V.append([self._z(batch, cap, len(d)) for d in ly['vd']])
            else:
                self.K.append([self._z(batch, NKV, cap, HD)])
                self.V.append([self._z(batch, NKV, cap, HD)])

    def _z(self, *shape):
        return torch.zeros(*shape, dtype=self.dtype, device=self.device)

    def _grow(self, need):
        if need <= self.cap:
            return
        cap = max(need, self.cap * 2)
        td = 1 if self.attn == 'compact' else 2
        for buf in (self.K, self.V):
            for L in range(NL):
                for i, old in enumerate(buf[L]):
                    shape = list(old.shape)
                    shape[td] = cap
                    nb = self._z(*shape)
                    nb.narrow(td, 0, self.T).copy_(old.narrow(td, 0, self.T))
                    buf[L][i] = nb
        self.cap = cap

    @torch.no_grad()
    def forward(self, ids, all_positions=False):
        """ids: [B][S] token ids appended at positions T..T+S-1.  Returns argmax ids [B] for the
        last position (the next token); with ``all_positions`` the argmax at EVERY appended
        position, [B][S] (used by the chunked draft-verify of c4_min/spec_qwen05b.py)."""
        B, S = len(ids), len(ids[0])
        assert B == self.B
        self._grow(self.T + S)
        self.forwards += 1
        x = self.embed(ids)                                               # [B*S, D]
        pos = torch.arange(self.T, self.T + S, device=self.device, dtype=torch.float32)
        freqs = pos[:, None] * self.inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos().to(self.dtype), emb.sin().to(self.dtype)      # [S, HD]
        T1 = self.T + S

        def rope(t):                                                      # [B,H,S,HD]
            half = torch.cat((-t[..., HD // 2:], t[..., :HD // 2]), dim=-1)
            return (t * cos) + (half * sin)

        causal = None
        if S > 1:
            causal = ~torch.ones(S, T1, dtype=torch.bool, device=self.device).tril(T1 - S)   # [S,T1] True=hidden
        for L, ly in enumerate(self.layers):
            h = self.rms(x, ly['ln1'])
            nh, nq = len(ly['heads']), ly['nq']
            qkv = ly['qkv'](h)
            k = rope(qkv[:, nq:nq + NKV * HD].reshape(B, S, NKV, HD).transpose(1, 2))    # [B,2,S,HD]
            v = qkv[:, nq + NKV * HD:].reshape(B, S, NKV, HD).transpose(1, 2)
            if self.attn == 'compact':
                for g in range(NKV):
                    self.K[L][g][:, self.T:T1] = k[:, g].index_select(-1, ly['kd'][g]) * self.sf
                    self.V[L][g][:, self.T:T1] = v[:, g].index_select(-1, ly['vd'][g])
            else:
                self.K[L][0][:, :, self.T:T1] = k * self.sf if self.attn == 'grouped' else k
                self.V[L][0][:, :, self.T:T1] = v
            if nh:
                q = rope(qkv[:, :nq].reshape(B, S, nh, HD).transpose(1, 2))             # [B,nh,S,HD]
                if self.attn == 'compact':
                    a = self._z(B, S, nh, HD)
                    for g, members, kd, vd in ly['groups']:
                        m = len(members)
                        if len(vd) == 0:
                            continue
                        Kg, Vg = self.K[L][g][:, :T1], self.V[L][g][:, :T1]
                        qg = (q.index_select(1, members).index_select(-1, kd) * self.sf)    # [B,m,S,nk]
                        if getattr(self, 'softmax_lastdim', False):
                            # OPT-IN (c4_min/paged_longrun.py): the same scores laid out
                            # [B, m*S, T1] so the softmax reduces over the contiguous last
                            # dim; the dim-1 softmax kernel is ~96% of a long-context forward.
                            sc = torch.bmm(qg.reshape(B, m * S, -1), Kg.transpose(1, 2))    # [B,m*S,T1]
                            if causal is not None:
                                sc = sc.masked_fill(causal.repeat(m, 1)[None], float('-inf'))
                            w = torch.softmax(sc, dim=-1)
                            og = torch.bmm(w, Vg).view(B, m, S, -1)
                        else:
                            sc = torch.bmm(Kg, qg.reshape(B, m * S, -1).transpose(1, 2))    # [B,T1,m*S]
                            if causal is not None:
                                sc = sc.masked_fill(causal.t().repeat(1, m)[None], float('-inf'))
                            w = torch.softmax(sc, dim=1)
                            og = torch.bmm(w.transpose(1, 2), Vg).view(B, m, S, -1)         # [B,m,S,nv]
                        a[:, :, members[:, None], vd[None, :]] = og.transpose(1, 2)
                    a = a.reshape(B * S, nh * HD)
                elif self.attn == 'grouped':
                    Kc, Vc = self.K[L][0][:, :, :T1], self.V[L][0][:, :, :T1]
                    outs = [None] * nh
                    for g, members, _kd, _vd in ly['groups']:
                        qg = q.index_select(1, members) * self.sf                 # [B,m,S,HD]
                        sc = torch.matmul(qg, Kc[:, g:g + 1].transpose(-1, -2))   # [B,m,S,T1]
                        if causal is not None:
                            sc = sc.masked_fill(causal, float('-inf'))
                        w = torch.softmax(sc, dim=-1)
                        og = torch.matmul(w, Vc[:, g:g + 1])                      # [B,m,S,HD]
                        for j, mi in enumerate(members.tolist()):
                            outs[mi] = og[:, j]
                    a = torch.stack(outs, dim=1).transpose(1, 2).reshape(B * S, nh * HD)
                else:                                                     # the stock call, per active head
                    Kc, Vc = self.K[L][0][:, :, :T1], self.V[L][0][:, :, :T1]
                    Ke, Ve = Kc.index_select(1, ly['kvof']), Vc.index_select(1, ly['kvof'])
                    if S > 1:
                        assert self.T == 0
                        a = F.scaled_dot_product_attention(q, Ke, Ve, is_causal=True, scale=HD ** -0.5)
                    else:
                        a = F.scaled_dot_product_attention(q, Ke, Ve, scale=HD ** -0.5)
                    a = a.transpose(1, 2).reshape(B * S, nh * HD)
                x = x + ly['o'](a)
            h = self.rms(x, ly['ln2'])
            gu = ly['gu'](h)
            x = x + ly['down'](F.silu(gu[:, :ly['nu']]) * gu[:, ly['nu']:])
        self.T = T1
        if all_positions:
            am = self.head(self.rms(x, self.norm)).argmax(dim=-1)          # [B*S]
            if self.head_mode == 'dedup':
                am = self.cand_t[am]
            return am.view(B, S).tolist()
        last = x.view(B, S, D)[:, -1]
        logits = self.head(self.rms(last, self.norm))                     # [B, rows]
        am = logits.argmax(dim=-1)
        if self.head_mode == 'dedup':
            am = self.cand_t[am]
        return am.tolist()

    # ------------------------------------------------------------------ loops
    def run_ar(self, prompt, max_new, halt):
        """Greedy loop for one program: prefill once, then one forward per emitted token."""
        return self.run_batch([prompt], [max_new], halt)[0]

    def run_batch(self, prompts, limits, halt):
        """Several programs with EQUAL prompt length in lock-step (no padding, no masks).
        A lane that halted keeps being fed its own outputs until every lane is done; its
        stream is cut at its HALT."""
        assert len({len(p) for p in prompts}) == 1
        B = len(prompts)
        self.reset(B, cap=max(1024, len(prompts[0]) + 256))
        nxt = self.forward(prompts)
        streams = [[t] for t in nxt]
        done = [t == halt or limits[i] <= 1 for i, t in enumerate(nxt)]
        while not all(done):
            nxt = self.forward([[t] for t in nxt])
            for i, t in enumerate(nxt):
                if not done[i]:
                    streams[i].append(t)
                    done[i] = (t == halt) or len(streams[i]) >= limits[i]
        return streams


class LaneStepper:
    """Lock-step lanes with PER-LANE positions (programs of different prompt lengths in one
    batch), fixed-capacity KV buffers and a causal mask by position, so that one emitted token
    for every lane is a static-shape, sync-free tensor program.  It can be captured as a CUDA
    graph and replayed; the host reads the emitted-token log back once per `sync` tokens.
    Each lane's prompt is prefilled alone (one forward), exactly as in the plain path.
    The next token of a lane is its own argmax; nothing comes from the reference VM."""

    def __init__(self, vm, prompts, cap, graph=False, compile=False):
        assert vm.attn == 'compact' and vm.head_mode == 'dedup'
        self.vm, self.B, self.cap = vm, len(prompts), cap
        B, dev = self.B, vm.device
        self.K = [[vm._z(B, cap, len(d)) for d in ly['kd']] for ly in vm.layers]
        self.V = [[vm._z(B, cap, len(d)) for d in ly['vd']] for ly in vm.layers]
        self.Ecand = vm.embed(vm.cand_ids)
        self.log = torch.zeros(B, cap, dtype=torch.long, device=dev)
        self.ar = torch.arange(cap, device=dev)
        first, lens = [], []
        for i, p in enumerate(prompts):
            vm.reset(1, cap=len(p))
            first.append(vm.forward([p])[0])
            for L in range(NL):
                for g in range(NKV):
                    self.K[L][g][i, :len(p)] = vm.K[L][g][0, :len(p)]
                    self.V[L][g][i, :len(p)] = vm.V[L][g][0, :len(p)]
            lens.append(len(p))
        self.idx = torch.from_numpy(np.searchsorted(vm.cand_ids, np.asarray(first))).to(dev)
        self.t = torch.tensor(lens, dtype=torch.long, device=dev)
        self.n = torch.ones(1, dtype=torch.long, device=dev)
        self.log[:, 0] = self.idx
        self.start_len = max(lens)
        self.emitted = 1
        self.graph = None
        self.use_graph = graph
        self.use_graph_now = False
        self.captures = 0
        self.stepfn = torch.compile(self.step) if compile else self.step
        if graph:
            for _ in range(3):                                   # eager warm-up = real steps
                self.step()
                self.emitted += 1
            self._capture()

    def _capture(self):
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        self.use_graph_now = True
        if self.stepfn is not self.step:                 # --compile: compile for these shapes on a real step
            self.stepfn()
            self.emitted += 1
            torch.cuda.synchronize()
        with torch.cuda.graph(self.graph):
            self.stepfn()
        self.captures += 1

    def _grow(self):
        """Double the KV capacity (attention cost follows the current length, not the final one);
        a captured graph is re-captured for the new shapes."""
        vm, cap = self.vm, self.cap * 2
        used = int(self.t.max().item())
        for buf in (self.K, self.V):
            for L in range(NL):
                for g in range(NKV):
                    nb = vm._z(self.B, cap, buf[L][g].shape[2])
                    nb[:, :used] = buf[L][g][:, :used]
                    buf[L][g] = nb
        nl = torch.zeros(self.B, cap, dtype=torch.long, device=vm.device)
        nl[:, :self.emitted] = self.log[:, :self.emitted]
        self.log, self.cap = nl, cap
        self.ar = torch.arange(cap, device=vm.device)
        if self.use_graph:
            self.graph = None
            self._capture()

    @torch.no_grad()
    def step(self):
        vm, B = self.vm, self.B
        x = self.Ecand.index_select(0, self.idx)
        freqs = self.t.to(torch.float32)[:, None] * vm.inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos().to(vm.dtype)[:, None, :], emb.sin().to(vm.dtype)[:, None, :]

        def rope(t):                                             # [B,H,HD]
            half = torch.cat((-t[..., HD // 2:], t[..., :HD // 2]), dim=-1)
            return (t * cos) + (half * sin)

        tix = self.t.view(B, 1, 1)
        # eager: attend over the filled prefix only; graph: static full capacity
        Tm = self.cap if self.use_graph_now else int(self.t.max().item()) + 1
        hidden = (self.ar[None, :Tm] > self.t[:, None])[:, :, None]         # [B,Tm,1]
        for L, ly in enumerate(vm.layers):
            h = vm.rms(x, ly['ln1'])
            nh, nq = len(ly['heads']), ly['nq']
            qkv = ly['qkv'](h)
            k = rope(qkv[:, nq:nq + NKV * HD].reshape(B, NKV, HD))
            v = qkv[:, nq + NKV * HD:].reshape(B, NKV, HD)
            for g in range(NKV):
                kd, vd = ly['kd'][g], ly['vd'][g]
                if len(kd):
                    self.K[L][g].scatter_(1, tix.expand(B, 1, len(kd)),
                                          (k[:, g].index_select(-1, kd) * vm.sf).unsqueeze(1))
                if len(vd):
                    self.V[L][g].scatter_(1, tix.expand(B, 1, len(vd)), v[:, g].index_select(-1, vd).unsqueeze(1))
            if nh:
                q = rope(qkv[:, :nq].reshape(B, nh, HD))
                a = vm._z(B, nh, HD)
                for g, members, kd, vd in ly['groups']:
                    if len(vd) == 0:
                        continue
                    qg = q.index_select(1, members).index_select(-1, kd) * vm.sf     # [B,m,nk]
                    sc = torch.bmm(self.K[L][g][:, :Tm], qg.transpose(1, 2))         # [B,Tm,m]
                    w = torch.softmax(sc.masked_fill(hidden, float('-inf')), dim=1)
                    a[:, members[:, None], vd[None, :]] = torch.bmm(w.transpose(1, 2), self.V[L][g][:, :Tm])
                x = x + ly['o'](a.reshape(B, nh * HD))
            h = vm.rms(x, ly['ln2'])
            gu = ly['gu'](h)
            x = x + ly['down'](F.silu(gu[:, :ly['nu']]) * gu[:, ly['nu']:])
        am = vm.head(vm.rms(x, vm.norm)).argmax(dim=-1)
        self.idx.copy_(am)
        self.log.scatter_(1, self.n.view(1, 1).expand(B, 1), am[:, None])
        self.t.add_(1)
        self.n.add_(1)

    def run(self, limits, halt, sync=35):
        """Emit until every lane halted or hit its token budget.  Returns token streams."""
        vm = self.vm
        halt_c = int(np.searchsorted(vm.cand_ids, halt))
        streams = [None] * self.B
        while True:
            log = self.log[:, :self.emitted].cpu().numpy()        # the only readback
            for i in range(self.B):
                if streams[i] is None:
                    hit = np.nonzero(log[i] == halt_c)[0]
                    end = int(hit[0]) + 1 if len(hit) else (limits[i] if self.emitted >= limits[i] else None)
                    if end is not None:
                        streams[i] = vm.cand_ids[log[i, :end]].tolist()
            if all(s is not None for s in streams):
                return streams
            if self.cap - self.start_len - self.emitted - 1 < sync:
                self._grow()
            burst = sync
            for _ in range(burst):
                if self.graph is not None:
                    self.graph.replay()
                else:
                    self.stepfn()
            self.emitted += burst
            vm.forwards += burst


# ====================================================================== harness
def host_state():
    out = dict(loadavg=list(os.getloadavg()), torch_threads=torch.get_num_threads(), cpus=os.cpu_count())
    try:
        g = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                            '--format=csv,noheader,nounits'], capture_output=True, text=True,
                           timeout=10).stdout.strip().splitlines()
        out['gpus'] = [dict(zip(('gpu', 'mem_mib', 'util_pct'), map(int, l.split(',')))) for l in g]
    except Exception as exc:                                  # pragma: no cover
        out['gpus'] = str(exc)
    return out


def rss_mib():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def load_A(path=DEFAULT_MODEL):
    from c4_min import validate_autonomous_corpus88 as V
    A, _src = V.load_model_source(Path(path))
    return A, V


def entries_for(V, which, A):
    out = []
    if which == 'battery':
        for name, code in A._programs().items():
            out.append(dict(id=name, desc=name, code=code))
    elif which == 'corpus88':
        for s in json.loads(V.SAMPLE.read_text()):
            code, _p, _m, _row = V.compile_case(s)
            out.append(dict(id=s['id'], desc=s['desc'], code=code, expected_exit=s['expected'] & V.MASK))
    elif which == 'corpus1096':
        from c4_min import run_corpus1096 as R
        from test_suite_1000 import generate_test_programs
        for idx, (src, expected, desc) in enumerate(generate_test_programs()):
            code, mp, dl = R.compile_case(src)
            if R.classify(code, mp, dl):
                continue
            out.append(dict(id=idx, desc=desc, code=code, expected_exit=expected & V.MASK))
    return out


def draft(A, V, code, max_steps):
    ref = V.reference(code, max_steps, A.SP_INIT)
    expected = [t for state in ref['trace'] for t in V.frame_tokens(A, state)]
    if ref['status'] == 'halted':
        expected.append(A.T_HALT)
    return A.build_prompt(code), expected, ref


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def stage_gate(a, vm, A, V):
    ents = entries_for(V, a.set, A)
    work = []
    for e in ents:
        prompt, expected, ref = draft(A, V, e['code'], a.max_steps)
        if ref['status'] != 'halted' or len(prompt) + len(expected) > 32768:
            continue
        work.append((e, prompt, expected, ref))
    work.sort(key=lambda w: len(w[1]) + len(w[2]))
    if a.max_tokens:
        work = [w for w in work if len(w[2]) <= a.max_tokens]
    if a.ids:
        work = [w for w in work if str(w[0]['id']) in set(a.ids)]
    work = work[a.shard[0]::a.shard[1]]
    if a.limit:
        work = work[:a.limit]
    rows, t_all = [], time.perf_counter()
    # group equal prompt lengths into lock-step batches
    groups = {}
    for w in work:
        groups.setdefault(len(w[1]), []).append(w)
    batches = [g[i:i + a.batch] for g in groups.values() for i in range(0, len(g), a.batch)]
    gen_s = 0.0
    for bt in batches:
        t0 = time.perf_counter()
        streams = vm.run_batch([w[1] for w in bt], [len(w[2]) + 70 for w in bt], A.T_HALT)
        dt = time.perf_counter() - t0
        gen_s += dt
        for (e, prompt, expected, ref), s in zip(bt, streams):
            bad = first_diff(s, expected)
            rows.append(dict(id=e['id'], desc=e['desc'], prompt_tokens=len(prompt), steps=len(ref['trace']),
                             tokens=len(expected), emitted=len(s), exact=bad is None,
                             first_bad_token=bad, first_bad_step=None if bad is None else bad // 35,
                             exact_steps=len(ref['trace']) if bad is None else bad // 35,
                             batch=len(bt), batch_seconds=dt))
        if a.verbose:
            print(json.dumps(rows[-1]), flush=True)
    total = time.perf_counter() - t_all
    toks = sum(r['emitted'] for r in rows)
    steps = sum(r['steps'] for r in rows)
    rep = dict(programs=len(rows), exact=sum(r['exact'] for r in rows), steps=steps,
               exact_steps=sum(r['exact_steps'] for r in rows), tokens=toks,
               generate_seconds=gen_s, total_seconds=total,
               tokens_per_s=toks / gen_s if gen_s else None, steps_per_s=steps / gen_s if gen_s else None,
               forwards=vm.forwards, not_exact=[r for r in rows if not r['exact']], rows=rows)
    if a.compare_plain:
        sys.path.insert(0, str(PKG))
        from llmvm_qwen05b import api
        model = api.load_sparse(NPZ, device=a.plain_device)
        cmp_rows = []
        for e, prompt, expected, ref in work[:a.compare_plain]:
            t0 = time.perf_counter()
            with torch.no_grad():
                em, n = A.run_ar(model, prompt, len(expected) + 70)
            dt = time.perf_counter() - t0
            mine = next(r for r in rows if r['id'] == e['id'])
            t1 = time.perf_counter()
            s = vm.run_ar(prompt, len(expected) + 70, A.T_HALT)
            cmp_rows.append(dict(id=e['id'], tokens=len(em), plain_seconds=dt, plain_tokens_per_s=len(em) / dt,
                                 fast_seconds=time.perf_counter() - t1,
                                 plain_equals_fast=(em == s), plain_equals_reference=(em == expected),
                                 fast_exact=mine['exact']))
        rep['plain_compare'] = dict(device=a.plain_device, rows=cmp_rows,
                                    identical=sum(r['plain_equals_fast'] for r in cmp_rows), of=len(cmp_rows),
                                    plain_tokens=sum(r['tokens'] for r in cmp_rows),
                                    plain_seconds=sum(r['plain_seconds'] for r in cmp_rows),
                                    fast_seconds=sum(r['fast_seconds'] for r in cmp_rows))
        del model
    return rep


def stage_bench(a, vm, A, V):
    """Steady-state autoregressive rate at given context lengths: the prefix is teacher-forced
    from the reference trace ONLY to reach the context length (not timed, not a fast path);
    the timed tokens are generated greedily and must equal the reference."""
    ents = {str(e['id']): e for e in entries_for(V, a.set, A)}
    e = ents[a.ids[0]]
    prompt, expected, ref = draft(A, V, e['code'], a.max_steps)
    out = []
    for ctx in a.contexts:
        pre = max(0, min(ctx - len(prompt), len(expected) - a.tokens - 1))
        vm.reset(a.batch, cap=len(prompt) + pre + a.tokens + 8)
        seq = prompt + expected[:pre]
        nxt = None
        for i in range(0, len(seq), 256):
            nxt = vm.forward([seq[i:i + 256]] * a.batch)
        ok = all(t == expected[pre] for t in nxt)
        t0 = time.perf_counter()
        n = 0
        while n < a.tokens and pre + n + 1 < len(expected):
            nxt = vm.forward([[t] for t in nxt])
            n += 1
            ok = ok and all(t == expected[pre + n] for t in nxt)
        dt = time.perf_counter() - t0
        out.append(dict(program=e['id'], context_start=len(seq), tokens=n, lanes=a.batch, exact=ok,
                        seconds=dt, ms_per_forward=1000 * dt / n, lane_tokens_per_s=a.batch * n / dt,
                        lane_steps_per_s=a.batch * n / dt / 35))
        print(json.dumps(out[-1]), flush=True)
    return dict(bench=out, not_exact=[])


def wait_gpu(device, need_mib, minutes=30):
    if not str(device).startswith('cuda'):
        return
    t0 = time.time()
    while True:
        free, _tot = torch.cuda.mem_get_info(device)
        if free / 2 ** 20 >= need_mib:
            return
        if time.time() - t0 > 60 * minutes:
            raise RuntimeError(f'no {need_mib} MiB free on {device} within {minutes} min')
        time.sleep(20)


def stage_lanes(a, vm, A, V):
    work = []
    for e in entries_for(V, a.set, A):
        prompt, expected, ref = draft(A, V, e['code'], a.max_steps)
        if ref['status'] != 'halted' or len(prompt) + len(expected) > 32768:
            continue
        work.append((e, prompt, expected, ref))
    work.sort(key=lambda w: len(w[1]) + len(w[2]))
    if a.ids:
        work = [w for w in work if str(w[0]['id']) in set(a.ids)]
    if a.max_tokens:
        work = [w for w in work if len(w[2]) <= a.max_tokens]
    if a.min_tokens:
        work = [w for w in work if len(w[2]) > a.min_tokens]
    work = work[a.shard[0]::a.shard[1]]
    if a.limit:
        work = work[:a.limit]
    rows, batches = [], []
    for i in range(0, len(work), a.batch):
        bt = work[i:i + a.batch]
        limits = [len(w[2]) + 70 for w in bt]
        full = max(len(w[1]) + lim for w, lim in zip(bt, limits)) + 8
        cap = full if a.fixed_cap else min(full, max(len(w[1]) for w in bt) + 512)
        per_lane = sum(len(d) for ly in vm.layers for d in ly['kd'] + ly['vd']) * full * 2 * 4 / 2 ** 20
        wait_gpu(a.device, per_lane * len(bt) + 1500)
        g0 = host_state()
        t0 = time.perf_counter()
        st = LaneStepper(vm, [w[1] for w in bt], cap, graph=a.graph, compile=a.compile)
        if str(a.device).startswith('cuda'):
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        streams = st.run(limits, A.T_HALT, sync=a.sync)
        t2 = time.perf_counter()
        useful = 0
        for (e, prompt, expected, ref), s in zip(bt, streams):
            bad = first_diff(s, expected)
            useful += len(s)
            rows.append(dict(id=e['id'], desc=e['desc'], prompt_tokens=len(prompt), steps=len(ref['trace']),
                             tokens=len(expected), emitted=len(s), exact=bad is None, first_bad_token=bad,
                             exact_steps=len(ref['trace']) if bad is None else bad // 35))
        batches.append(dict(lanes=len(bt), exact=sum(r['exact'] for r in rows[-len(bt):]), cap_start=cap, cap=st.cap, graph_captures=st.captures, setup_seconds=t1 - t0, run_seconds=t2 - t1,
                            token_forwards=st.emitted, useful_tokens=useful,
                            lane_slots_computed=st.emitted * len(bt),
                            useful_tokens_per_s=useful / (t2 - t0), ms_per_token_forward=1000 * (t2 - t1) / st.emitted,
                            host=g0))
        if a.verbose:
            print(json.dumps({k: v for k, v in batches[-1].items() if k != 'host'}), flush=True)
        del st
    wall = sum(b['setup_seconds'] + b['run_seconds'] for b in batches)
    toks = sum(r['emitted'] for r in rows)
    steps = sum(r['steps'] for r in rows)
    return dict(programs=len(rows), exact=sum(r['exact'] for r in rows), steps=steps,
                exact_steps=sum(r['exact_steps'] for r in rows), tokens=toks, total_seconds=wall,
                tokens_per_s=toks / wall, steps_per_s=steps / wall,
                run_only_tokens_per_s=toks / sum(b['run_seconds'] for b in batches),
                graph=a.graph, compiled=a.compile, sync=a.sync, batches=batches, not_exact=[r for r in rows if not r['exact']], rows=rows)


class _LeanAsHF:
    """Presents a LeanVM as the `model(input_ids=, past_key_values=, use_cache=True)` object that
    `c4_min.autonomous_longrun.run_longrun` drives, so the long-run loop (frame selection rules,
    prefill after each compaction, guard on the forward arguments) is reused unchanged and only
    the forward engine differs.  A new cache object means a fresh prefill (the loop creates one
    per (re)prefill); the returned `logits` carry only the argmax (a one-hot), which is all the
    loop reads."""

    def __init__(self, vm, cap, chunk=512):
        self.vm, self.cap, self.chunk = vm, cap, chunk
        self._cache_id = None
        self._p = torch.zeros(1, device=vm.device)

    def parameters(self):
        yield self._p

    def __call__(self, **kw):
        return self.forward(**kw)

    def forward(self, input_ids, past_key_values, use_cache):
        ids = input_ids[0].tolist()
        if id(past_key_values) != self._cache_id:
            self._cache_id = id(past_key_values)
            self.vm.reset(1, cap=max(self.cap, len(ids) + 64))
        nxt = None
        for i in range(0, len(ids), self.chunk):
            nxt = self.vm.forward([ids[i:i + self.chunk]])[0]
        logits = torch.zeros(1, 1, nxt + 1)
        logits[0, -1, nxt] = 1.0

        class _R:
            pass
        r = _R()
        r.logits = logits
        return r


def stage_longrun(a, vm, A, V):
    """Lean runner + context compaction (frame selection, docs/AUTONOMOUS_VM_LONGRUN.md).
    Programs: the `--set` entries whose prompt + trace exceed `--min-total` tokens (default
    32,768, the stock window), or `--ids`.  `--compact-every N` forces compaction (gate use)."""
    from c4_min import autonomous_longrun as LR
    work, ents = [], entries_for(V, a.set, A)
    if a.source:                                     # one long program, as validate_autonomous_longrun --mode source
        from c4_min import validate_autonomous_longrun as VL
        name, n = a.source[0], int(a.source[1])
        code = V.compile_case(dict(id=-1, desc=f'{name} n={n}', src=VL.LONG_SOURCES[name].format(n=n),
                                   expected=0))[0]
        ents, a.ids = [dict(id=f'{name}_{n}', desc=f'{name} n={n}', code=code)], [f'{name}_{n}']
    for e in ents:
        if a.ids and str(e['id']) not in set(a.ids):
            continue
        prompt, expected, ref = draft(A, V, e['code'], a.max_steps)
        if not a.ids and len(prompt) + len(expected) <= a.min_total:
            continue
        work.append((e, prompt, expected, ref))
    work = work[a.shard[0]::a.shard[1]]
    model = _LeanAsHF(vm, cap=a.compact_tokens + 4 * 35)
    rows, t_all = [], time.perf_counter()
    for e, prompt, expected, ref in work:
        assert ref['status'] == 'halted', e['id']
        run = LR.run_longrun(A, model, e['code'], max_frames=len(ref['trace']) + 8,
                             compact_tokens=a.compact_tokens, compact_every=a.compact_every or None)
        bad = first_diff(run.emitted, expected)
        rows.append(dict(id=e['id'], desc=e['desc'], prompt_tokens=len(prompt), steps=len(ref['trace']),
                         tokens=len(expected), emitted=len(run.emitted), exact=bad is None,
                         first_bad_token=bad, termination=run.termination, compactions=run.compactions,
                         max_context=run.max_context, max_kept_frames=run.max_kept_frames,
                         prefill_tokens=run.prefill_tokens, forwards=run.forwards,
                         seconds=run.wall_seconds, tokens_per_s=len(run.emitted) / run.wall_seconds))
        if a.verbose:
            print(json.dumps(rows[-1]), flush=True)
    total = time.perf_counter() - t_all
    toks = sum(r['emitted'] for r in rows)
    gen = sum(r['seconds'] for r in rows)
    return dict(programs=len(rows), exact=sum(r['exact'] for r in rows),
                steps=sum(r['steps'] for r in rows), tokens=toks, generate_seconds=gen,
                total_seconds=total, tokens_per_s=toks / gen if gen else None,
                compactions=sum(r['compactions'] for r in rows),
                not_exact=[r for r in rows if not r['exact']], rows=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='gate', choices=['gate', 'bench', 'lanes', 'longrun'])
    ap.add_argument('--compact-tokens', type=int, default=9000)
    ap.add_argument('--compact-every', type=int, default=0)
    ap.add_argument('--min-total', type=int, default=32768)
    ap.add_argument('--source', nargs=2, metavar=('NAME', 'N'),
                    help='longrun: one program from validate_autonomous_longrun.LONG_SOURCES')
    ap.add_argument('--graph', action='store_true')
    ap.add_argument('--compile', action='store_true', help='torch.compile the lane step')
    ap.add_argument('--sync', type=int, default=35)
    ap.add_argument('--fixed-cap', action='store_true', help='allocate the final KV capacity up front')
    ap.add_argument('--contexts', type=int, nargs='*', default=[600, 4000, 16000])
    ap.add_argument('--tokens', type=int, default=350)
    ap.add_argument('--set', default='battery', choices=['battery', 'corpus88', 'corpus1096'])
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--dtype', default='float32', choices=['float32', 'float64', 'bfloat16', 'float16'])
    ap.add_argument('--linear', default='csr', choices=['csr', 'dense'])
    ap.add_argument('--head', default='dedup', choices=['dedup', 'full'])
    ap.add_argument('--attn', default='compact', choices=['compact', 'grouped', 'stock'])
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--batch', type=int, default=1)
    ap.add_argument('--max-steps', type=int, default=10000)
    ap.add_argument('--max-tokens', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--min-tokens', type=int, default=0)
    ap.add_argument('--ids', nargs='*', default=[])
    ap.add_argument('--shard', type=int, nargs=2, default=[0, 1])
    ap.add_argument('--compare-plain', type=int, default=0)
    ap.add_argument('--plain-device', default='cpu')
    ap.add_argument('--verbose', action='store_true')
    ap.add_argument('--output', type=Path)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    A, V = load_A()
    t0 = time.perf_counter()
    vm = LeanVM(device=a.device, dtype=getattr(torch, a.dtype), linear=a.linear, head=a.head, attn=a.attn)
    rep = dict(stage=a.stage, set=a.set, config=dict(device=a.device, dtype=a.dtype, linear=a.linear,
               head=a.head, attn=a.attn, threads=a.threads, batch=a.batch, shard=a.shard),
               weights=vm.info, census=vm.census, load_seconds=time.perf_counter() - t0,
               host_start=host_state())
    rep.update(dict(gate=stage_gate, bench=stage_bench, lanes=stage_lanes,
                    longrun=stage_longrun)[a.stage](a, vm, A, V))
    rep['host_end'] = host_state()
    rep['peak_rss_mib'] = rss_mib()
    brief = {k: v for k, v in rep.items() if k not in ('rows', 'not_exact', 'plain_compare', 'batches')}
    brief['not_exact'] = [(r['id'], r['first_bad_token']) for r in rep.get('not_exact', [])]
    if 'plain_compare' in rep:
        brief['plain_compare'] = {k: v for k, v in rep['plain_compare'].items() if k != 'rows'}
    print(json.dumps(brief, indent=1))
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
