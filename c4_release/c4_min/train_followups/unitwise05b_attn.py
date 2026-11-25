#!/usr/bin/env python3
r"""unitwise05b_attn.py — the 0.5B v4 attention heads trained from random, per layer group.

*[draft — AI-written, pending review]*

Unit = one kv group of one layer: its query heads' q rows, the group's k rows (shared by
the heads, GQA), the group's v rows and the heads' o columns, each restricted to the
construction's sparsity; values from w = sinh(u), u ~ N(0,1).

Local data: the attention input rms(x, ln1) of the CANONICAL v4 forward on the domain
programs of unitwise05b.py (teacher-forced), sequences <= MAXLEN tokens.  Stage QK: the
scores q_i . k_j (RoPE, the stock 1/sqrt(64) scale, causal) are trained against the
canonical softmax with cross-entropy + a margin hinge on the selected key, then snapped
to the layer's q / k value codebooks (gauge search on the shared k scale), and checked:
the head output softmax(q k) @ v_canonical must be bit-equal to the canonical head
output at every position of the held-out sequences.  Stage VO: v rows and o columns are
trained against the canonical o_proj contribution with the canonical attention weights,
snapped to their codebooks and checked bit-equal the same way.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import unitwise05b as U  # noqa: E402

HD, NKV, GROUP = 64, 2, 7
THETA = 1000000.0
MAXLEN = 700
ATTN_LAYERS = [0, 1, 2, 3, 4, 5, 6, 22, 23]
log = U.log


def collect(n_seq=40, threads=3):
    from c4_min import fast_qwen05b as FQ
    torch.set_num_threads(threads)
    vm = FQ.LeanVM(npz=U.V4_NPZ, device="cpu", linear="csr")
    seqs, A, V = U.domain_programs()
    seqs = [s for s in seqs if len(s[1]) <= MAXLEN]
    rng = np.random.default_rng(5)
    pick = rng.permutation(len(seqs))[:n_seq]
    seqs = [seqs[i] for i in sorted(pick)]
    ln1 = {id(ly["ln1"]): L for L, ly in enumerate(vm.layers)}
    store = {L: [] for L in ATTN_LAYERS}
    orig = vm.rms

    def rms(x, w):
        h = orig(x, w)
        L = ln1.get(id(w))
        if L in store:
            store[L][-1] = h.numpy().copy()
        return h
    vm.rms = rms
    for name, s in seqs:
        for L in store:
            store[L].append(None)
        vm.reset(1, cap=len(s) + 8)
        vm.forward([s[:-1]])
    U.OUT.mkdir(parents=True, exist_ok=True)
    for L in ATTN_LAYERS:
        np.savez_compressed(U.OUT / f"attn_L{L}.npz", **{f"s{k}": h for k, h in enumerate(store[L])})
    log(f"attn collect: {len(seqs)} sequences, tokens {sum(len(s) for _, s in seqs)}")


def rope_tables(S, dtype):
    inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.int64).to(torch.float) / HD))
    pos = torch.arange(S, dtype=torch.float32)
    fr = pos[:, None] * inv[None]
    emb = torch.cat((fr, fr), -1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rope(t, cos, sin):                 # t [..., S, HD]
    half = torch.cat((-t[..., HD // 2:], t[..., :HD // 2]), -1)
    return t * cos + half * sin


class AttnGroup:
    def __init__(self, L, g):
        z, info = U.load_npz()
        p = f"model.layers.{L}.self_attn."
        self.L, self.g = L, g
        self.q = U.coo(z, info, p + "q_proj.weight")
        self.k = U.coo(z, info, p + "k_proj.weight")
        self.v = U.coo(z, info, p + "v_proj.weight")
        self.o = U.coo(z, info, p + "o_proj.weight")
        heads = np.unique(self.o[1] // HD)
        self.heads = [int(h) for h in heads if h // GROUP == g]
        dz = np.load(U.OUT / f"attn_L{L}.npz")
        self.seqs = [dz[f"s{k}"] for k in range(len(dz.files))]
        n = len(self.seqs)
        self.train_ids = list(range(0, n, 2))
        self.check_ids = list(range(1, n, 2))
        # masks (dense per-group matrices, small: heads*64 x 896)
        def dense(coo, rows_sel, nrow_off, nrows):
            r, c, v = coo
            sel = (r >= nrow_off) & (r < nrow_off + nrows) if rows_sel is None else np.isin(r, rows_sel)
            return r[sel], c[sel], v[sel]
        qrows = np.concatenate([np.arange(h * HD, (h + 1) * HD) for h in self.heads]) if self.heads else np.zeros(0, int)
        self.qr, self.qc, self.qv = dense(self.q, qrows, 0, 0)
        self.kr, self.kc, self.kv = dense(self.k, None, g * HD, HD)
        self.vr, self.vc, self.vv = dense(self.v, None, g * HD, HD)
        r, c, v = self.o
        sel = np.isin(c, qrows)
        self.or_, self.oc, self.ov = r[sel], c[sel], v[sel]
        self.qrows = qrows
        self.cb = {k: np.unique(getattr(self, k + "v")) for k in "qk"}
        self.cb["v"] = np.unique(self.vv) if len(self.vv) else np.zeros(0)
        self.cb["o"] = np.unique(self.ov) if len(self.ov) else np.zeros(0)

    def mats(self, qv, kv, vv, ov, dtype):
        nh = len(self.heads)
        Wq = torch.zeros(nh * HD, U.D, dtype=dtype)
        rowmap = {int(r): k for k, r in enumerate(self.qrows)}
        Wq[torch.tensor([rowmap[int(r)] for r in self.qr], dtype=torch.long), torch.from_numpy(self.qc)] = qv
        Wk = torch.zeros(HD, U.D, dtype=dtype)
        Wk[torch.from_numpy(self.kr - self.g * HD), torch.from_numpy(self.kc)] = kv
        Wv = torch.zeros(HD, U.D, dtype=dtype)
        if len(self.vr):
            Wv[torch.from_numpy(self.vr - self.g * HD), torch.from_numpy(self.vc)] = vv
        Wo = torch.zeros(U.D, nh * HD, dtype=dtype)
        if len(self.or_):
            Wo[torch.from_numpy(self.or_), torch.tensor([rowmap[int(c)] for c in self.oc], dtype=torch.long)] = ov
        return Wq, Wk, Wv, Wo

    def forward(self, h, Wq, Wk, Wv, Wo, qpos=None, probs=None):
        """h [S, D] -> scores [nh, Q, S], probs, head out [nh, Q, 64], o contribution [Q, D]"""
        dtype = Wq.dtype
        S = h.shape[0]
        cos, sin = rope_tables(S, dtype)
        hx = h.to(dtype)
        nh = len(self.heads)
        k = rope((hx @ Wk.T)[None], cos, sin)[0]                       # [S, 64]
        v = hx @ Wv.T                                                   # [S, 64]
        qp = torch.arange(S) if qpos is None else qpos
        q = (hx[qp] @ Wq.T).view(len(qp), nh, HD).transpose(0, 1)      # [nh, Q, 64]
        q = q * cos[qp] + torch.cat((-q[..., HD // 2:], q[..., :HD // 2]), -1) * sin[qp]
        sf = math.sqrt(HD ** -0.5)
        sc = torch.einsum("hqd,sd->hqs", q * sf, k * sf)
        mask = torch.arange(S)[None, :] > qp[:, None]
        sc = sc.masked_fill(mask[None], float("-inf"))
        p = torch.softmax(sc, -1) if probs is None else probs
        out = torch.einsum("hqs,sd->hqd", p, v)
        oc = out.transpose(0, 1).reshape(len(qp), nh * HD) @ Wo.T
        return sc, p, out, oc


def sinh_param(n, g):
    return torch.randn(n, generator=g, dtype=torch.float64).requires_grad_(True)


def nearest(cb, x):
    return np.array([U_near(cb, a) for a in x], np.float32)


def U_near(cb, a):
    same = cb[np.sign(cb) == np.sign(a)]
    if len(same) == 0:
        same = cb
    return float(same[np.argmin(np.abs(np.log2(np.abs(same)) - math.log2(abs(a) + 1e-300)))])


def check(G, qv, kv, vv, ov, part):
    """bit-equality vs canonical on the held-out sequences: part='qk' -> head outputs with
    canonical v; part='vo' -> o contributions with canonical attention weights."""
    Wc = G.mats(torch.from_numpy(G.qv), torch.from_numpy(G.kv), torch.from_numpy(G.vv),
                torch.from_numpy(G.ov), torch.float32)
    if part == "qk":
        W = G.mats(torch.from_numpy(qv), torch.from_numpy(kv), torch.from_numpy(G.vv),
                   torch.from_numpy(G.ov), torch.float32)
    else:
        W = G.mats(torch.from_numpy(G.qv), torch.from_numpy(G.kv), torch.from_numpy(vv),
                   torch.from_numpy(ov), torch.float32)
    bad = tot = 0
    argmax_agree = argmax_tot = 0
    for sid in G.check_ids:
        h = torch.from_numpy(G.seqs[sid])
        _, pc, oc_, occ = G.forward(h, *Wc)
        _, pt, ot, oct_ = G.forward(h, *W)
        a, b = (oc_, ot) if part == "qk" else (occ, oct_)
        bad += int((a.numpy().view(np.uint32) != b.numpy().view(np.uint32)).any(-1).sum())
        tot += a.shape[-2] * (a.shape[0] if part == "qk" else 1)
        argmax_agree += int((pc.argmax(-1) == pt.argmax(-1)).sum()); argmax_tot += pc[..., 0].numel()
    return bad, tot, argmax_agree / max(argmax_tot, 1)


def train_qk(G, seed=0, steps=(600, 400), nq=64, margin=20.0, n_train=8):
    g = torch.Generator().manual_seed(seed)
    uq = sinh_param(len(G.qv), g); uk = sinh_param(len(G.kv), g)
    Wc = G.mats(torch.from_numpy(G.qv).double(), torch.from_numpy(G.kv).double(),
                torch.from_numpy(G.vv).double(), torch.from_numpy(G.ov).double(), torch.float64)
    data = []
    rng = np.random.default_rng(seed)
    for sid in G.train_ids[:n_train]:
        h = torch.from_numpy(G.seqs[sid]).double()
        S = h.shape[0]
        qp = torch.from_numpy(np.sort(rng.choice(S, min(nq, S), replace=False)))
        with torch.no_grad():
            sc, p, _, _ = G.forward(h, *Wc, qpos=qp)
        data.append((h, qp, p))
    hist = []
    for S_, lr in zip(steps, (0.05, 0.005)):
        opt = torch.optim.Adam([uq, uk], lr=lr)
        for it in range(S_):
            opt.zero_grad()
            qv = torch.sinh(uq.clamp(-80, 80)); kv = torch.sinh(uk.clamp(-80, 80))
            W = G.mats(qv, kv, torch.from_numpy(G.vv).double(), torch.from_numpy(G.ov).double(), torch.float64)
            loss = 0.0
            for h, qp, pt in data:
                sc, _, _, _ = G.forward(h, *W, qpos=qp)
                ls = torch.log_softmax(sc, -1)
                ce = -(pt * torch.nan_to_num(ls, neginf=0.0)).sum(-1)
                # margin on the selected key where the canonical head selects (p > 0.99)
                top = pt.argmax(-1, keepdim=True)
                sel = (pt.gather(-1, top) > 0.99).squeeze(-1)
                st = sc.gather(-1, top)
                gap = torch.nan_to_num(sc - st, neginf=-1e9)
                gap = gap.scatter(-1, top, -1e9)
                hinge = F.relu(margin + gap.max(-1).values) * sel
                loss = loss + ce.mean() + hinge.mean() / margin
            loss = loss / len(data)
            if not torch.isfinite(loss):
                break
            loss.backward()
            for p_ in (uq, uk):
                p_.grad = torch.nan_to_num(p_.grad, nan=0.0)
            opt.step()
            if it % 500 == 0:
                hist.append(dict(it=it, lr=lr, loss=float(loss)))
    qv = torch.sinh(uq.detach()).numpy().astype(np.float32)
    kv = torch.sinh(uk.detach()).numpy().astype(np.float32)
    return qv, kv, hist


def train_vo(G, seed=0, steps=(600, 400), n_train=8):
    g = torch.Generator().manual_seed(seed + 1)
    uv = sinh_param(len(G.vv), g); uo = sinh_param(len(G.ov), g)
    Wc = G.mats(torch.from_numpy(G.qv).double(), torch.from_numpy(G.kv).double(),
                torch.from_numpy(G.vv).double(), torch.from_numpy(G.ov).double(), torch.float64)
    data = []
    for sid in G.train_ids[:n_train]:
        h = torch.from_numpy(G.seqs[sid]).double()
        with torch.no_grad():
            _, p, _, oc = G.forward(h, *Wc)
        data.append((h, p, oc, oc.abs().max(0).values + 1e-30))
    for S_, lr in zip(steps, (0.05, 0.005)):
        opt = torch.optim.Adam([uv, uo], lr=lr)
        for it in range(S_):
            opt.zero_grad()
            W = G.mats(torch.from_numpy(G.qv).double(), torch.from_numpy(G.kv).double(),
                       torch.sinh(uv.clamp(-80, 80)), torch.sinh(uo.clamp(-80, 80)), torch.float64)
            loss = 0.0
            for h, p, oc, sc in data:
                _, _, _, o = G.forward(h, *W, probs=p)
                loss = loss + (((o - oc) / sc) ** 2).mean()
            loss.backward()
            opt.step()
    return (torch.sinh(uv.detach()).numpy().astype(np.float32),
            torch.sinh(uo.detach()).numpy().astype(np.float32))


def snap_qk(G, qv, kv):
    """gauge search: scale k so its largest entry lands on each of the k codebook values,
    q inversely; then nearest-codebook snap of every entry.  Returns the best candidate."""
    j = int(np.argmax(np.abs(kv)))
    cands = []
    for tgt in G.cb["k"]:
        if np.sign(tgt) != np.sign(kv[j]):
            continue
        a = tgt / kv[j]
        cands.append((nearest(G.cb["q"], qv / a), nearest(G.cb["k"], kv * a)))
    cands.append((nearest(G.cb["q"], qv), nearest(G.cb["k"], kv)))
    return cands


def run(L, seed=0):
    t0 = time.time()
    out = {}
    for g in range(NKV):
        G = AttnGroup(L, g)
        if not G.heads:
            continue
        rec = dict(layer=L, group=g, heads=G.heads, nnz=dict(q=len(G.qv), k=len(G.kv), v=len(G.vv), o=len(G.ov)),
                   codebook={k: int(len(v)) for k, v in G.cb.items()})
        qv, kv, hist = train_qk(G, seed)
        b, tot, agree = check(G, qv, kv, None, None, "qk")
        rec["qk_continuous"] = dict(bad_rows=b, rows=tot, argmax_agree=agree, hist=hist)
        best = None
        for cq, ck in snap_qk(G, qv, kv):
            b2, tot2, ag2 = check(G, cq, ck, None, None, "qk")
            if best is None or b2 < best[0]:
                best = (b2, tot2, ag2, cq, ck)
            if b2 == 0:
                break
        rec["qk_snapped"] = dict(bad_rows=best[0], rows=best[1], argmax_agree=best[2],
                                 identical=bool(np.array_equal(best[3], G.qv) and np.array_equal(best[4], G.kv)))
        rec["qk_exact"] = best[0] == 0
        vv, ov = train_vo(G, seed)
        cv = nearest(G.cb["v"], vv) if len(vv) else vv
        co = nearest(G.cb["o"], ov) if len(ov) else ov
        b3, tot3, _ = check(G, None, None, cv, co, "vo")
        b4, _, _ = check(G, None, None, vv, ov, "vo")
        rec["vo_continuous_bad"] = b4
        rec["vo_snapped"] = dict(bad_rows=b3, rows=tot3,
                                 identical=bool(np.array_equal(cv, G.vv) and np.array_equal(co, G.ov)))
        rec["vo_exact"] = b3 == 0
        rec["seconds"] = round(time.time() - t0, 1)
        log(f"L{L} g{g} heads {G.heads}: qk cont bad {b}/{tot} agree {agree:.4f}; qk snapped bad "
            f"{best[0]} identical {rec['qk_snapped']['identical']}; vo snapped bad {b3}/{tot3}")
        out[g] = rec
        np.savez_compressed(U.OUT / f"attn_trained_L{L}_g{g}.npz", q=best[3], k=best[4], v=cv, o=co)
    U.RES.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(U.RES / f"attn_L{L}.json", "w"), indent=1, default=str)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["collect", "train"], required=True)
    ap.add_argument("--layers", type=int, nargs="*", default=ATTN_LAYERS)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.stage == "collect":
        collect(threads=a.threads)
    else:
        for L in a.layers:
            run(L)
