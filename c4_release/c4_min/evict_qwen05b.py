"""OPT-IN KV eviction for the llmvm-qwen2.5-0.5b lean runner (docs/KV_EVICTION_05B.md).

Decoding is the stock forward of c4_min.fast_qwen05b.LeanVM (same weights, same per-row
arithmetic, one forward per emitted token, input_ids only).  The difference: every
`every` tokens the host drops entries from the per-(layer, kv-group) caches.  Cached keys
are already RoPE-rotated, so the kept entries keep their positions; the next token's
position is the true position (the host never re-indexes).

What may be dropped is decided only from the model's own cached keys (their pre-RoPE class,
the position they were written at, and for the memory CAM the cached content lanes) and the
proven rule tables in the policy file (analysis/kv_evict_05b/analyze.py, proof in
analysis/kv_evict_05b/prove_*.py).  The host computes no value that enters the model.

Modes
  off   no eviction (reference path; equals LeanVM decode bit for bit)
  mask  dropped entries stay in memory but get score -inf: bit-identical to `off` whenever the
        rule is right (the dropped entry's fp32 softmax weight was already exactly 0)
  drop  dropped entries are removed (cache stays small, attention cost follows it)

Runtime monitors (modes mask/drop): every generated row's pre-RoPE key and every query of
every head whose group evicts must lie in the policy's class tables (the hypothesis of the
proof).  A violation raises EvictionMonitorError (fail-stop: nothing is emitted from a
context the proof does not cover).
"""
from __future__ import annotations
import json, math, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from c4_min import fast_qwen05b as FQ

HD, NKV, NL, GROUP, HALF = FQ.HD, FQ.NKV, FQ.NL, FQ.GROUP, FQ.HD // 2
FRAME = 35
# Default: classes matched with a per-lane tolerance (1e-6 rel + 1e-4 abs, charged in the proof slack).
# Needed on every path: past position ~28,380 the L1 prompt-only heads' dead queries carry 1e-7 / 1e-24
# residues that no short capture contains, and other kernels/devices differ in the last bits.
DEFAULT_POLICY_TOL = Path(__file__).resolve().parents[1] / 'analysis/kv_evict_05b/results/policy_tol.json'
DEFAULT_POLICY = DEFAULT_POLICY_TOL
# bit-exact class matching (lean CPU runner only; fail-stops on the >28k residues)
EXACT_POLICY = Path(__file__).resolve().parents[1] / 'analysis/kv_evict_05b/results/policy.json'


class EvictionMonitorError(RuntimeError):
    pass


def _content_mask():
    m = np.zeros(HD, dtype=bool)
    for l in range(HD):
        m[l] = 24 <= l % HALF < 32
    return m


CMASK = _content_mask()


def _pair_norms(v):
    return np.hypot(v[..., :HALF], v[..., HALF:])


class GroupPolicy:
    def __init__(self, key, d, T_REQ, A_MIN, HMAX, pair=None, eps_rel=0.0, eps_abs=0.0):
        tb = d['table']
        self.eps_rel, self.eps_abs = eps_rel, eps_abs
        self.kmat = np.asarray(tb['kclasses'], np.float32)
        self.qmat = {int(h): np.asarray(vs, np.float32) for h, vs in tb['qclasses'].items()}
        self.L, self.g = map(int, key.split(','))
        self.heads = tb['heads']
        self.kclasses = [np.asarray(v, np.float32) for v in tb['kclasses']]
        self.kidx = {v.tobytes(): i for i, v in enumerate(self.kclasses)}
        self.kcn = [np.asarray(v) for v in tb['kcontent_norm']]
        self.koff = {int(o): set(s) for o, s in tb['koff'].items()}
        self.qidx = {int(h): {np.asarray(v, np.float32).tobytes(): i for i, v in enumerate(vs)}
                     for h, vs in tb['qclasses'].items()}
        self.qcn = {int(h): [np.asarray(v) for v in vs] for h, vs in tb['qcontent_norm'].items()}
        self.qoff = {int(h): {int(o): set(s) for o, s in dd.items()} for h, dd in tb['qoff'].items()}
        self.A_MIN, self.HMAX, self.T_REQ = A_MIN, HMAX, T_REQ
        self.prompt_heads = set(d.get('prompt_heads', []))
        self.prompt_lb = d.get('prompt_lb')
        nk = len(self.kclasses)
        bad = np.zeros((nk, HMAX + 1), dtype=bool)
        for ci, b in enumerate(d['bad']):
            bad[ci, b] = True
        pk = np.arange(HMAX + 1)
        hi = HMAX - pk
        self.minage = np.empty((nk, HMAX + 1), dtype=np.int64)
        for ci in range(nk):
            lastbad = np.maximum.accumulate(np.where(bad[ci], np.arange(HMAX + 1), -1))
            self.minage[ci] = np.minimum(np.maximum(A_MIN, lastbad[hi] + 1), hi + 1)
        self.pair = None
        if pair:
            # margin[a][b][G-1] (nats) for an older class-a entry under a newer class-b entry at gap G
            self.pair = {}
            for ab, rec in pair.items():
                a, b = map(int, ab.split(','))
                if rec['covered']:                     # gaps > gmax: the tail rule covers the older entry
                    self.pair[(a, b)] = np.asarray(rec['margin'])
            hq = self.heads
            # charge per unit of cached-content difference: max query content norm per pair
            self.rq = np.zeros(HALF)
            for h in hq:
                for v in self.qcn[h]:
                    self.rq = np.maximum(self.rq, v)

    def _match(self, mat, idx, v):
        nc = v.astype(np.float32) + np.float32(0.0)
        nc[CMASK] = 0
        if self.eps_rel == 0.0 and self.eps_abs == 0.0:
            return idx.get(nc.tobytes(), -1)                 # bit-exact classes
        ok = np.all(np.abs(nc[None] - mat) <= self.eps_rel * np.abs(mat) + self.eps_abs, axis=1)
        return [int(i) for i in np.nonzero(ok)[0]]

    @staticmethod
    def _pick(hits, allowed):
        """-> (class id for dropping, the matching classes allowed here).  Exact mode has at most one
        match.  Tolerant mode can match several classes that differ only by signed zeros; then the
        monitor needs >= 1 allowed match and the entry is kept (id -3) unless exactly one."""
        if isinstance(hits, int):
            hits = [] if hits < 0 else [hits]
        ok = [h for h in hits if h in allowed]
        return (ok[0] if len(ok) == 1 else (-1 if not ok else -3)), ok

    def kclass(self, kpre, allowed=()):
        return self._pick(self._match(self.kmat, self.kidx, kpre), allowed)

    def qclass(self, h, qpre, allowed=()):
        return self._pick(self._match(self.qmat[h], self.qidx[h], qpre), allowed)

    def key_ok(self, kpre, off):
        """monitor H_K for a generated row at frame offset off -> class id for dropping (or raises)."""
        c, ok = self.kclass(kpre, self.koff.get(off, ()))
        if not ok:
            raise EvictionMonitorError(f'key L{self.L}g{self.g} off {off}: no allowed class')
        cn = _pair_norms(np.where(CMASK, kpre, 0).astype(np.float64))
        if any(np.any(cn > self.kcn[i]) for i in ok):
            raise EvictionMonitorError(f'key L{self.L}g{self.g} off {off}: content norm out of table')
        return c

    def query_ok(self, h, qpre, off):
        """monitor H_Q for head h at frame offset off (raises on violation)."""
        if h not in self.qmat:
            raise EvictionMonitorError(f'query L{self.L}h{h}: head not in table')
        c, ok = self.qclass(h, qpre, self.qoff[h].get(off, ()))
        if not ok:
            raise EvictionMonitorError(f'query L{self.L}h{h} off {off}: no allowed class')
        cn = _pair_norms(np.where(CMASK, qpre, 0).astype(np.float64))
        if any(np.any(cn > self.qcn[h][i]) for i in ok):
            raise EvictionMonitorError(f'query L{self.L}h{h} off {off}: content norm out of table')


def group_drops(gp, pos, cls, alive, t, content_fn):
    """The drop decision for one kv group at time t (every later query has position >= t).
    pos/cls/alive: per cached entry.  content_fn() -> (cached post-RoPE content lanes, unscaled,
    [n, c], their lane ids) for the pair rule.  Returns a bool mask (True = drop)."""
    n = len(pos)
    age = t - pos
    cand = alive & (cls >= 0) & (age >= gp.A_MIN)
    drop = np.zeros(n, dtype=bool)
    ci = np.where(cand, cls, 0)
    drop[cand] = age[cand] >= gp.minage[ci[cand], pos[cand]]
    rest = cand & ~drop
    if gp.pair and rest.any():
        Kc, lanes = content_fn()
        drop |= pair_drops(gp, pos, cls, alive, rest, Kc, lanes)
    return drop


def pair_drops(gp, pos, cls, alive, cand, Kc, lanes):
    """Memory-CAM pair rule: an older entry is dropped if the newest alive entry of the same class
    and the same content bucket (address nibbles decoded from its own cached content lanes) is G
    tokens newer with  margin[G] - charge >= T_REQ, where margin is the proven table and charge
    bounds the query's content term on the two keys' measured content difference."""
    n = len(pos)
    drop = np.zeros(n, dtype=bool)
    if not cand.any():
        return drop
    pairs = {}
    for j, l in enumerate(lanes):
        pairs.setdefault(int(l) % HALF, [None, None])[0 if l < HALF else 1] = j
    pl = sorted(pairs)
    re = np.stack([Kc[:, pairs[p][0]] for p in pl], 1).astype(np.float64)
    im = np.stack([Kc[:, pairs[p][1]] for p in pl], 1).astype(np.float64)
    mag = np.hypot(re, im)
    nib = np.where(mag > 1.0, np.round(np.arctan2(im, re) * 16 / (2 * np.pi)) % 16, -1).astype(np.int64)
    newest = {}
    for i in np.argsort(pos)[::-1]:                        # newest first
        if not alive[i] or cls[i] < 0:
            continue
        b = (int(cls[i]),) + tuple(nib[i])
        if b not in newest:
            newest[b] = i
            continue
        if not cand[i]:
            continue
        j = newest[b]
        m = gp.pair.get((int(cls[i]), int(cls[j])))
        if m is None:
            continue
        G = int(pos[j] - pos[i])
        if G > len(m):
            continue                                       # beyond gmax: the tail rule's business
        charge = (1.0 / 8.0) * float(np.sum(gp.rq[pl] * np.hypot(re[i] - re[j], im[i] - im[j])))
        if m[G - 1] - charge >= gp.T_REQ:
            drop[i] = True
    return drop


class EvictVM:
    def __init__(self, vm: FQ.LeanVM, policy=DEFAULT_POLICY, mode='drop', every=120, monitor=True,
                 groups=None, log_sizes=False):
        assert vm.attn == 'compact'
        self.vm, self.mode, self.every, self.monitor = vm, mode, every, monitor
        self.log_sizes = log_sizes
        P = json.loads(Path(policy).read_text()) if mode != 'off' else None
        self.pol = {}
        if P is not None:
            assert P['weights']['state_dict_sha256'] == vm.info['state_dict_sha256'], 'policy built for other weights'
            for key, d in P['groups'].items():
                if groups is not None and key not in groups:
                    continue
                pair = P.get('pair_L22g1') if key == '22,1' else None
                self.pol[tuple(map(int, key.split(',')))] = GroupPolicy(
                    key, d, P['T_REQ'], P['A_MIN'], P['HMAX'], pair, P.get('EPS_REL', 0.0), P.get('EPS_ABS', 0.0))
        self.stats = dict(evictions=0, dropped=0, monitor_checks=0, sizes=[])

    # --------------------------------------------------------------- cache
    def reset(self, plen):
        vm = self.vm
        self.plen = plen
        self.t = 0
        self.K, self.V, self.pos, self.cls, self.alive, self.n = {}, {}, {}, {}, {}, {}
        self.cap = max(1024, plen + 256)
        for L, ly in enumerate(vm.layers):
            for g in range(NKV):
                nk, nv = len(ly['kd'][g]), len(ly['vd'][g])
                if nk == 0 and nv == 0:
                    continue
                self.K[(L, g)] = vm._z(1, self.cap, nk)
                self.V[(L, g)] = vm._z(1, self.cap, nv)
                self.pos[(L, g)] = np.zeros(self.cap, dtype=np.int64)
                self.cls[(L, g)] = np.full(self.cap, -2, dtype=np.int64)
                self.alive[(L, g)] = torch.ones(1, self.cap, 1, dtype=torch.bool, device=vm.device)
                self.n[(L, g)] = 0
        self.dropped_any = {k: False for k in self.K}
        self.since = 0

    def _ensure(self, key, extra):
        n = self.n[key]
        if n + extra <= self.K[key].shape[1]:
            return
        cap = max(n + extra, 2 * self.K[key].shape[1])
        for buf in (self.K, self.V):
            old = buf[key]
            nb = self.vm._z(1, cap, old.shape[2])
            nb[:, :n] = old[:, :n]
            buf[key] = nb
        for arr, fill in ((self.pos, 0), (self.cls, -2)):
            na = np.full(cap, fill, dtype=np.int64)
            na[:n] = arr[key][:n]
            arr[key] = na
        al = torch.ones(1, cap, 1, dtype=torch.bool, device=self.vm.device)
        al[:, :n] = self.alive[key][:, :n]
        self.alive[key] = al

    # --------------------------------------------------------------- forward
    @torch.no_grad()
    def forward(self, ids):
        """ids: list of token ids appended at positions t..t+S-1 (S > 1 only for the prompt)."""
        vm = self.vm
        S = len(ids)
        t0 = self.t
        x = vm.embed([ids])
        pos = torch.arange(t0, t0 + S, device=vm.device, dtype=torch.float32)
        freqs = pos[:, None] * vm.inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos().to(vm.dtype), emb.sin().to(vm.dtype)

        def rope(tt):
            half = torch.cat((-tt[..., HD // 2:], tt[..., :HD // 2]), dim=-1)
            return (tt * cos) + (half * sin)

        decode = S == 1
        gen = decode and t0 >= self.plen
        off = (t0 - self.plen) % FRAME if gen else None
        for L, ly in enumerate(vm.layers):
            h = vm.rms(x, ly['ln1'])
            nh, nq = len(ly['heads']), ly['nq']
            qkv = ly['qkv'](h)
            kpre = qkv[:, nq:nq + NKV * HD].reshape(1, S, NKV, HD).transpose(1, 2)
            k = rope(kpre)
            v = qkv[:, nq + NKV * HD:].reshape(1, S, NKV, HD).transpose(1, 2)
            for g in range(NKV):
                key = (L, g)
                if key not in self.K:
                    continue
                self._ensure(key, S)
                n = self.n[key]
                self.K[key][:, n:n + S] = k[:, g].index_select(-1, ly['kd'][g]) * vm.sf
                self.V[key][:, n:n + S] = v[:, g].index_select(-1, ly['vd'][g])
                self.pos[key][n:n + S] = np.arange(t0, t0 + S)
                gp = self.pol.get(key)
                if gp is not None:
                    kp = kpre[0, g].float().cpu().numpy()
                    for i in range(S):
                        p = t0 + i
                        if p >= self.plen:
                            o = (p - self.plen) % FRAME
                            if self.monitor:
                                c = gp.key_ok(kp[i], o)
                            else:
                                c = gp.kclass(kp[i], gp.koff.get(o, ()))[0]
                            self.cls[key][n + i] = c
                        else:
                            self.cls[key][n + i] = -2            # prompt rows: never dropped
                self.n[key] = n + S
            if nh:
                q = rope(qkv[:, :nq].reshape(1, S, nh, HD).transpose(1, 2))
                if gen and self.monitor and self.pol:
                    qp = qkv[:, :nq].reshape(S, nh, HD)[0].float().cpu().numpy()
                    for hi, hh in enumerate(ly['heads'].tolist()):
                        gp = self.pol.get((L, hh // GROUP))
                        if gp is None:
                            continue
                        gp.query_ok(hh, qp[hi], off)
                        self.stats['monitor_checks'] += 1
                a = vm._z(1, S, nh, HD)
                for g, members, kd, vd in ly['groups']:
                    m = len(members)
                    if len(vd) == 0:
                        continue
                    key = (L, g)
                    T1 = self.n[key]
                    Kg, Vg = self.K[key][:, :T1], self.V[key][:, :T1]
                    qg = (q.index_select(1, members).index_select(-1, kd) * vm.sf)
                    sc = torch.bmm(Kg, qg.reshape(1, m * S, -1).transpose(1, 2))       # [1,T1,m*S]
                    if S > 1:
                        # chunked prefill on a fresh cache: slots == positions (nothing dropped yet)
                        assert not self.dropped_any[key] and T1 == t0 + S
                        causal = ~torch.ones(S, T1, dtype=torch.bool, device=vm.device).tril(T1 - S)
                        sc = sc.masked_fill(causal.t().repeat(1, m)[None], float('-inf'))
                    if self.mode == 'mask' and self.dropped_any[key]:
                        sc = sc.masked_fill(~self.alive[key][:, :T1], float('-inf'))
                    gp = self.pol.get(key)
                    if gen and self.monitor and gp is not None and gp.prompt_heads:
                        # hypothesis H_P: a fetch head's best prompt row scores >= prompt_lb (fp32, as computed)
                        for j, hh in enumerate(members.tolist()):
                            hh = int(ly['heads'][hh])
                            if hh in gp.prompt_heads and float(sc[0, :self.plen, j].max()) < gp.prompt_lb:
                                raise EvictionMonitorError(f'fetch L{L}h{hh} pos {t0}: best prompt score '
                                                           f'{float(sc[0, :self.plen, j].max()):.1f} < {gp.prompt_lb}')
                    w = torch.softmax(sc, dim=1)
                    og = torch.bmm(w.transpose(1, 2), Vg).view(1, m, S, -1)
                    a[:, :, members[:, None], vd[None, :]] = og.transpose(1, 2)
                x = x + ly['o'](a.reshape(S, nh * HD))
            h = vm.rms(x, ly['ln2'])
            gu = ly['gu'](h)
            x = x + ly['down'](F.silu(gu[:, :ly['nu']]) * gu[:, ly['nu']:])
        self.t = t0 + S
        self.last_x = x[-1]
        logits = vm.head(vm.rms(x[-1:], vm.norm))
        am = int(logits.argmax(dim=-1)[0])
        if vm.head_mode == 'dedup':
            am = int(vm.cand_t[am])
        if decode and self.mode != 'off' and self.pol:
            self.since += 1
            if self.since >= self.every:
                self.evict()
                self.since = 0
        return am

    # --------------------------------------------------------------- eviction
    def evict(self):
        t = self.t                      # every later query has position >= t
        self.stats['evictions'] += 1
        for key, gp in self.pol.items():
            if key not in self.K:
                continue
            n = self.n[key]
            pos, cls = self.pos[key][:n], self.cls[key][:n]
            alive = self.alive[key][0, :n, 0].cpu().numpy() if self.mode == 'mask' else np.ones(n, bool)
            drop = group_drops(gp, pos, cls, alive, t, lambda: self._content(key))
            nd = int(drop.sum())
            if nd == 0:
                continue
            self.stats['dropped'] += nd
            self.dropped_any[key] = True
            if self.mode == 'mask':
                idx = torch.from_numpy(np.nonzero(drop)[0]).to(self.vm.device)
                self.alive[key][0, idx, 0] = False
            else:
                keep = torch.from_numpy(np.nonzero(~drop)[0]).to(self.vm.device)
                nn_ = len(keep)
                self.K[key][:, :nn_] = self.K[key][:, keep]
                self.V[key][:, :nn_] = self.V[key][:, keep]
                kn = keep.cpu().numpy()
                self.pos[key][:nn_] = pos[kn]
                self.cls[key][:nn_] = cls[kn]
                self.n[key] = nn_
        if self.log_sizes:
            self.stats['sizes'].append((t, {f'{k[0]},{k[1]}': self.live(k) for k in self.K}))

    def live(self, key):
        n = self.n[key]
        if self.mode == 'mask':
            return int(self.alive[key][0, :n, 0].sum())
        return n

    def _content(self, key):
        n = self.n[key]
        L, g = key
        kd = self.vm.layers[L]['kd'][g].cpu().numpy()
        cl = np.nonzero(CMASK[kd])[0]                         # cached columns that are content lanes
        K = self.K[key][0, :n].float().cpu().numpy()[:, cl] / self.vm.sf   # unscaled post-RoPE content
        return K, kd[cl]

    # --------------------------------------------------------------- loop
    def prefill(self, ids, chunk=512):
        nxt = None
        for i in range(0, len(ids), chunk):
            nxt = self.forward(ids[i:i + chunk])
        return nxt

    def run(self, prompt, max_new, halt):
        """Greedy loop: prefill the prompt, then one forward per emitted token."""
        self.reset(len(prompt))
        nxt = self.prefill(prompt)
        out = [nxt]
        while len(out) < max_new and nxt != halt:
            nxt = self.forward([nxt])
            out.append(nxt)
        return out


class EvictAsHF:
    """Presents an EvictVM as the `model(input_ids=, past_key_values=, use_cache=True)` object that
    c4_min.autonomous_longrun.run_longrun drives (frame-selection compaction + re-prefill), so eviction
    and compaction compose: a new cache object means a fresh prefill of prompt + kept frames (rows past
    the program prompt are generated-frame rows at their frame offsets); eviction runs between."""

    def __init__(self, ev, plen):
        self.ev, self.plen = ev, plen
        self._cache_id = None
        self._p = torch.zeros(1, device=ev.vm.device)
        self.max_live = 0

    def parameters(self):
        yield self._p

    def __call__(self, **kw):
        return self.forward(**kw)

    def forward(self, input_ids, past_key_values, use_cache):
        ids = input_ids[0].tolist()
        if id(past_key_values) != self._cache_id:
            self._cache_id = id(past_key_values)
            self.ev.reset(self.plen)
            nxt = self.ev.prefill(ids)
        else:
            nxt = self.ev.forward(ids)
        self.max_live = max(self.max_live, sum(self.ev.live(k) * (self.ev.K[k].shape[2] + self.ev.V[k].shape[2])
                                               for k in self.ev.K))
        logits = torch.zeros(1, 1, nxt + 1)
        logits[0, -1, nxt] = 1.0

        class _R:
            pass
        r = _R()
        r.logits = logits
        return r
