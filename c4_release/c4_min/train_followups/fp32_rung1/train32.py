#!/usr/bin/env python3
r"""train32.py — train the fp32 limb twin (twin32.py) FROM RANDOM WEIGHTS to byte-exact,
with the fp64 rung-1 recipe (train_from_random/train_rung1.py, whose Params / adam_fit /
greedy_snap / snap_refit / snap_bits are imported unchanged).

*[draft — AI-written, pending review]*

Init: every position w = sinh(u), u ~ N(0,1) (seeded), uniformly.
Stage 1 per unit on its local domain; stage 2 routing + framing on single-step teacher
transitions of the SHIPPED fp32 machine.  Losses are evaluated in float64 (the latents
are float64); EVERY exact check runs the unit in float32 with theta cast to float32.

  python train32.py --stage 1 --seed 0 --units dec,cam,half,add
  python train32.py --stage 2 --arm masked --seed 0
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TFR = os.path.abspath(os.path.join(HERE, "..", "..", "train_from_random"))
sys.path.insert(0, TFR)
import twin32 as T  # noqa: E402
import teacher32 as TE  # noqa: E402
import train_rung1 as R  # noqa: E402  (fp64 package import inside is harmless)
from c4vm_minflop_fp32 import isa  # noqa: E402

R.T = T                       # Params() draws its latents from twin32.SPEC
DT = torch.float64
FP = torch.float32
F = torch.nn.functional
adam_fit, greedy_snap, snap_refit, snap_bits = R.adam_fit, R.greedy_snap, R.snap_refit, R.snap_bits
log = R.log
DEPS = {}                     # already-trained units' fixed weights (exact checks use them)
M32 = 0xFFFFFFFF


def t32(th):
    return T.theta_as({**DEPS, **th}, FP)


def ints_to_h(x, dtype=FP):
    x = np.asarray(x, dtype=np.int64) & M32
    return torch.tensor((x >> 16) & 0xFFFF, dtype=dtype), torch.tensor(x & 0xFFFF, dtype=dtype)


def h_to_int(h, l):
    return (h.round().to(torch.int64) << 16) | l.round().to(torch.int64)


# --------------------------------------------------------------------------- #
# units
# --------------------------------------------------------------------------- #
def u_dec():
    names = ["dec.c"]
    op = torch.arange(40, dtype=DT)

    def loss(th):
        lg = T.dec_logits(th, op) / 40.0
        y = lg.gather(1, torch.arange(40).unsqueeze(1))
        return F.relu(1.0 / 40.0 + lg - y).sum(-1).mean() - 1.0 / 40.0

    def exact(th):
        t = t32(th)
        return bool((T.dec_logits(t, torch.arange(40, dtype=FP)).argmax(-1) == torch.arange(40)).all())

    def phase_a(P):
        y = torch.arange(40)
        for tau in (40, 20, 10, 5, 2, 1, 0.5):
            adam_fit(P, names, lambda th: F.cross_entropy(T.dec_logits(th, op) / tau, y),
                     1000, 0.05, tag="dec")
        return adam_fit(P, names, loss, 1000, 0.005, tag="dec")
    return names, loss, exact, phase_a


def u_add():
    names = ["add.wa", "add.wb", "add.wc", "add.wd", "add.mb", "add.rad"]
    a, b, c = torch.meshgrid(torch.arange(256.), torch.arange(256.), torch.arange(2.),
                             indexing="ij")
    a, b, c = a.reshape(-1).to(DT), b.reshape(-1).to(DT), c.reshape(-1).to(DT)
    t = a + b + c
    k = (t >= 256).to(DT)
    r = t - 256 * k
    rng = np.random.default_rng(11)
    W = rng.integers(0, 1 << 32, (4096, 2))
    W[0] = [M32, 1]; W[1] = [0, M32]
    cls = (t * 2 + c).to(torch.int64)
    cnt = torch.bincount(cls).to(DT)
    wbal = (1.0 / cnt[cls]); wbal = wbal / wbal.sum()
    a32, b32, c32 = a.to(FP), b.to(FP), c.to(FP)

    def loss(th):
        raw = th["add.wd"] * T.silu(th["add.wa"] * a + th["add.wb"] * b + th["add.wc"] * c)
        l1 = ((((raw - t) / (1 + t)) ** 2) * wbal).sum() + (((raw - t) / (1 + t)) ** 2).max()
        l2 = (((t - th["add.mb"] * k - r) / 256) ** 2).mean()
        hv = torch.tensor(W[:, 0] & 0xFFFF, dtype=DT)
        rec = (hv.to(torch.int64) & 0xFF).to(DT) + th["add.rad"] * (hv.to(torch.int64) >> 8).to(DT)
        l3 = (((rec - hv) / 2 ** 16) ** 2).mean()
        return l1 + l2 + l3

    def exact(th):
        t_ = t32(th)
        _, cout, res = T.add_column(t_, a32, b32, c32)
        if not bool(((res == r.to(FP)) & (cout == k.to(FP))).all()):
            return False
        vh, vl = ints_to_h(W[:, 0]); xh, xl = ints_to_h(W[:, 1])
        sh, sl = T.add32h(t_, vh, vl, xh, xl)
        dh, dl = T.add32h(t_, vh, vl, xh, xl, sub=True)
        return bool((h_to_int(sh, sl).numpy() == ((W[:, 0] + W[:, 1]) & M32)).all() and
                    (h_to_int(dh, dl).numpy() == ((W[:, 0] - W[:, 1]) & M32)).all())

    def phase_a(P):
        full = (a, b, c, t, k, r, wbal)
        for M in (2, 4, 16, 64, 256):
            m = (full[0] < M) & (full[1] < M)
            sub = [x[m] for x in full]
            sub[6] = sub[6] / sub[6].sum()
            set_data(*sub)
            adam_fit(P, names, loss, 800, 0.05, tag="add")
        set_data(*full)
        return adam_fit(P, names, loss, 2000, 0.005, tag="add")

    def set_data(*xs):
        nonlocal a, b, c, t, k, r, wbal
        a, b, c, t, k, r, wbal = xs
    return names, loss, exact, phase_a


def _half_check_values():
    x = torch.arange(-(1 << 20), 1 << 20, dtype=torch.int64)
    p = torch.tensor([2 ** k for k in range(32)] + [2 ** k - 1 for k in range(1, 25)], dtype=torch.int64)
    return torch.cat([x, p])


def u_half():
    names = ["half.H"]
    rng = np.random.default_rng(19)
    xi = torch.tensor(list(rng.integers(-(1 << 19), 1 << 19, 20000)) +
                      [2 ** k for k in range(32)], dtype=torch.int64)
    x = xi.to(DT)
    q = torch.div(xi, 65536, rounding_mode="floor").to(DT)
    rr = (xi - 65536 * torch.div(xi, 65536, rounding_mode="floor")).to(DT)

    def loss(th):
        # teacher-forced quotient (the base is a linear regression, as add.mb / frame.b256)
        return ((((x - th["half.H"] * q) - rr) / 65536) ** 2).mean()

    def exact(th):
        t_ = t32(th)
        xi_ = _half_check_values()
        xs = xi_.to(FP)
        f = T.fold16(t_, xs)
        hh, ll = T.hnorm(t_, torch.zeros_like(xs), xs)
        want_r = xi_ - 65536 * torch.div(xi_, 65536, rounding_mode="floor")
        want_c = torch.div(xi_, 65536, rounding_mode="floor") & 0xFFFF
        return bool((f.to(torch.int64) == want_r).all() and (ll.to(torch.int64) == want_r).all()
                    and (hh.to(torch.int64) == want_c).all())
    return names, loss, exact, None


def u_mul():
    names = ["mul.wu", "mul.wn", "mul.wg", "mul.wd", "mul.r"]
    a, b = torch.meshgrid(torch.arange(256.), torch.arange(256.), indexing="ij")
    a, b = a.reshape(-1).to(DT), b.reshape(-1).to(DT)
    a32, b32 = a.to(FP), b.to(FP)              # the exact check runs on all 65,536 pairs
    rng = np.random.default_rng(12)
    # the loss runs on a subsample (as the fp64 mul unit: 4,000 random pairs + the small
    # operands; measured: the full 65,536-pair loss makes each snap-refit L-BFGS too slow
    # for the DFS budget, 0/3 rounds snapped on 2 converged restarts)
    sel = torch.cat([torch.tensor(rng.integers(0, 65536, 4000)), torch.arange(0, 4 * 256),
                     torch.tensor([65535, 65280, 255])])
    a, b = a[sel], b[sel]
    ab = a * b
    vi = torch.tensor(rng.integers(0, 1 << 19, 8000), dtype=torch.int64)
    v = vi.to(DT); vq = (vi >> 8).to(DT); vr = (vi & 0xFF).to(DT)
    W = rng.integers(0, 1 << 32, (4096, 2)); W[0] = [M32, M32]
    wa_ = torch.ones_like(a)
    wa_[a < 4] = 64.0                      # small-limb rows weigh more (unsaturated gates)
    wa_ = wa_ / wa_.sum()

    def loss(th):
        p = T.mul_gate(th, a, b)
        e = (p - ab) / (ab + 1)
        l1 = ((e ** 2) * wa_).sum() + (e ** 2).max()
        l2 = ((((v - th["mul.r"] * vq) - vr) / 256) ** 2).mean()
        return l1 + l2

    def exact(th):
        t_ = t32(th)
        if not bool((T.mul_gate(t_, a32, b32) == (a32 * b32)).all()):
            return False
        ah, al = ints_to_h(W[:, 0]); bh, bl = ints_to_h(W[:, 1])
        h, l = T.mul32h(t_, ah, al, bh, bl)
        return bool((h_to_int(h, l).numpy() == ((W[:, 0] * W[:, 1]) & M32)).all())
    return names, loss, exact, None


def u_bit():
    names = ["bit.wu", "bit.wn", "bit.wd", "bit.comb", "bit.w2"]
    a = torch.tensor([0., 0., 1., 1.], dtype=DT)
    b = torch.tensor([0., 1., 0., 1.], dtype=DT)
    tg = [a + b - a * b, a * b, a + b - 2 * a * b]
    rng = np.random.default_rng(13)
    W = rng.integers(0, 1 << 16, (4096, 2)); W[0] = [0xFFFF, 0]; W[1] = [0xFFFF, 0xFFFF]
    ref = [W[:, 0] | W[:, 1], W[:, 0] & W[:, 1], W[:, 0] ^ W[:, 1]]
    Wl = torch.tensor(W[:256, 0], dtype=torch.int64)

    def loss(th):
        rs = T.bit_lane(th, a, b)
        l1 = sum(((r - t) ** 2).mean() for r, t in zip(rs, tg))
        sh = torch.arange(16)
        bits = ((Wl.unsqueeze(-1) >> sh) & 1).to(DT)
        rec = (bits * th["bit.w2"] ** sh.to(DT)).sum(-1)
        return l1 + (((rec - Wl.to(DT)) / 2 ** 16) ** 2).mean()

    def exact(th):
        t_ = t32(th)
        rs = T.bit_lane(t_, a.to(FP), b.to(FP))
        if not all(bool((r == t.to(FP)).all()) for r, t in zip(rs, tg)):
            return False
        out = T.bitwise16(t_, torch.tensor(W[:, 0], dtype=FP), torch.tensor(W[:, 1], dtype=FP))
        return all(bool((o.to(torch.int64).numpy() == r).all()) for o, r in zip(out, ref))
    return names, loss, exact, None


def _hdeltas(rng):
    d = [0] * 64 + list(range(-300, 301))
    mag = np.exp(rng.uniform(0, math.log(65535), 4000)).astype(np.int64)
    d += list(mag) + list(-mag) + [65535, -65535, 32768, -32768]
    return torch.tensor(d, dtype=DT)


def _signed(x):
    x = np.asarray(x, dtype=np.int64) & M32
    return np.where(x >= 2 ** 31, x - 2 ** 32, x)


def u_cmp():
    names = ["cmp.s", "cmp.b", "cmp.d", "cmp.teq", "cmp.lt", "cmp.gt", "cmp.combo", "fold.sign"]
    rng = np.random.default_rng(14)
    data = {"d": _hdeltas(rng)}
    Hv = torch.arange(65536, dtype=DT)
    feats_t = torch.tensor([[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1]], dtype=DT)
    combo_t = torch.tensor([[1, 0, 0], [0, 1, 1], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1]],
                           dtype=DT)
    m = 0.25
    W = TE._rand_u32(rng, 8000).reshape(4000, 2)
    W[:1000, 1] = W[:1000, 0]
    W[1000:1200, 1] = W[1000:1200, 0] ^ (1 << rng.integers(0, 32, 200))

    def loss(th):
        d = data["d"]
        z = T.zd(th, d)
        y0 = d == 0
        l_eq = torch.where(y0, F.relu(th["cmp.teq"] + m - z), F.relu(z - th["cmp.teq"] + m))
        L, G = th["cmp.lt"], th["cmp.gt"]
        lt_y = torch.where(d < 0, 1.0, -1.0)
        gt_y = torch.where(d > 0, 1.0, -1.0)
        l_lt = F.relu(m - lt_y * (L[0] * d + L[1]) / (1 + d.abs()))
        l_gt = F.relu(m - gt_y * (G[0] * d + G[1]) / (1 + d.abs()))
        y = Hv >= 32768
        g = Hv - th["fold.sign"]
        l_f = torch.where(y, F.relu(-g), F.relu(g + 0.5))
        C = th["cmp.combo"]
        l_c = (((feats_t @ C.T) - combo_t.T) ** 2).mean()
        return l_eq.mean() + l_lt.mean() + l_gt.mean() + l_f.mean() + l_c

    def exact(th):
        t_ = t32(th)
        d = torch.arange(-65535, 65536, dtype=FP)
        eq, lt, gt = T.cmp_feats(t_, d)
        bad = (eq != (d == 0).to(FP)) | (lt != (d < 0).to(FP)) | (gt != (d > 0).to(FP))
        if bad.any():
            data["d"] = torch.cat([data["d"], d[bad][:256].to(DT)])
            return False
        hv = torch.arange(65536, dtype=FP)
        if not bool(((hv >= t_["fold.sign"]) == (hv >= 32768)).all()):
            return False
        if not bool(((feats_t.to(FP) @ t_["cmp.combo"].T) == combo_t.T.to(FP)).all()):
            return False
        vh, vl = ints_to_h(W[:, 0]); xh, xl = ints_to_h(W[:, 1])
        out = T.cmp6(t_, vh, vl, xh, xl)
        sa, sb = _signed(W[:, 0]), _signed(W[:, 1])
        want = [sa == sb, sa != sb, sa < sb, sa > sb, sa <= sb, sa >= sb]
        return all(bool((o.numpy() == w.astype(np.float32)).all()) for o, w in zip(out, want))
    return names, loss, exact, None


def u_byte():
    names = ["frame.b256", "frame.b128"]
    x = torch.arange(65536, dtype=DT)
    q = torch.floor(x / 256)
    r = x - 256 * q
    y = torch.where(r >= 128, 1.0, -1.0)

    def loss(th):
        l1 = (((x - th["frame.b256"] * q) - r) / 256) ** 2
        l2 = F.relu(0.25 - y * (r - th["frame.b128"] + 0.5))
        return l1.mean() + l2.mean()

    def exact(th):
        t_ = t32(th)
        xs = torch.arange(65536, dtype=FP)
        b = xs - t_["frame.b256"] * torch.floor(xs / t_["frame.b256"])
        neg = b >= t_["frame.b128"]
        wb = xs.to(torch.int64) & 0xFF
        return bool((b.to(torch.int64) == wb).all() and (neg == (wb >= 128)).all())
    return names, loss, exact, None


def u_shift():
    names = ["shift.w2"]
    n = torch.arange(32, dtype=DT)

    def loss(th):
        p = th["shift.w2"] ** n
        return (((p - 2.0 ** n) / 2.0 ** n) ** 2).mean()

    def exact(th):
        t_ = t32(th)
        nn = torch.arange(64, dtype=FP)
        h, l = T.pow2h(t_, nn)
        want = np.array([(1 << k) & M32 if k < 32 else 0 for k in range(64)], dtype=np.int64)
        return bool((h_to_int(h, l).numpy() == want).all())
    return names, loss, exact, None


def u_divs():
    names = ["div.dbl", "div.qinc"]
    lo = torch.arange(65536, dtype=DT)
    bit = (torch.arange(65536) % 2).to(DT)
    rng = np.random.default_rng(16)
    A = TE._rand_u32(rng, 4096); Bv = TE._rand_u32(rng, 4096)
    Bv[:256] = np.arange(256); Bv[256:288] = [1 << k for k in range(32)]
    Bv[288:320] = M32 - np.arange(32); A[:64] = M32

    def loss(th):
        e1 = ((lo * th["div.dbl"] + bit) - (2 * lo + bit)) / (2 * lo + 1)
        e2 = (2 * lo + th["div.qinc"]) - (2 * lo + 1)
        return (e1 ** 2).mean() + (e2 ** 2).mean()

    def exact(th):
        t_ = t32(th)
        l32 = torch.arange(65536, dtype=FP)
        for bv in (0.0, 1.0):
            hh, ll = T.shl1(t_, l32, l32, torch.full_like(l32, bv))
            wl = (2 * torch.arange(65536) + int(bv)) & 0xFFFF
            wh = ((2 * torch.arange(65536) + (2 * torch.arange(65536) + int(bv) >> 16)) & 0xFFFF)
            if not bool((ll.to(torch.int64) == wl).all() and (hh.to(torch.int64) == wh).all()):
                return False
        ah, al = ints_to_h(A); bh, bl = ints_to_h(Bv)
        qh, ql, rh, rl = T.divmod32h(t_, ah, al, bh, bl)
        bz = Bv == 0
        wq = np.where(bz, 0, A // np.where(bz, 1, Bv))
        wr = np.where(bz, 0, A % np.where(bz, 1, Bv))
        return bool((h_to_int(qh, ql).numpy() == wq).all() and (h_to_int(rh, rl).numpy() == wr).all())
    return names, loss, exact, None


def u_cam():
    names = ["cam.wm", "cam.tc", "cam.wv"]
    pats = torch.tensor([[(p >> j) & 1 for j in range(8)] for p in range(256)], dtype=DT)
    y = torch.where(pats.sum(-1) == 8, 1.0, -1.0)
    vals = torch.arange(65536, dtype=DT)

    def loss(th):
        s = (pats * th["cam.wm"]).sum(-1) - th["cam.tc"]
        return F.relu(0.5 - y * s).mean() + (((th["cam.wv"] * vals - vals) / 2 ** 16) ** 2).mean()

    def exact(th):
        t_ = t32(th)
        v32 = vals.to(FP)
        return bool((T.cam_match(t_, pats.to(FP)) == (y > 0)).all() and (t_["cam.wv"] * v32 == v32).all())
    return names, loss, exact, None


UNITS = {"dec": u_dec, "cam": u_cam, "half": u_half, "add": u_add, "mul": u_mul, "bit": u_bit,
         "cmp": u_cmp, "byte": u_byte, "shift": u_shift, "divs": u_divs}
DEPENDS = {"mul": ["half"], "shift": ["half"], "divs": ["half", "add", "cmp"]}
SKIP_SNAP = {"add": 1e-3, "mul": 1e-3, "bit": 1e-3}
# snap-refit feasibility tolerance.  train_rung1 uses 1e-24 (an fp64 scale).  For the
# fp32 two-node mul gate it is unreachable: with wu snapped to 32 the free near-zero
# negative node wn = -2.5e-4 leaves an L-BFGS refit loss of 6.9e-15 (measured), so every
# root was pruned (0 snaps in 4 restarts x 3 rounds).  1e-12 (~ (2^-20)^2, i.e. a few
# fp32 ulps of relative error) only prunes; acceptance is still the fp32 exact check.
SNAP_TOL = {"mul": 1e-12}
RESTARTS = {"add": 12, "mul": 12, "bit": 4, "cmp": 4, "half": 4, "byte": 4, "shift": 4, "divs": 4}


def train_unit(P, uname, max_rounds=3):
    """train_rung1.train_unit's pipeline (restarts around A -> log polish -> STE ->
    greedy snap -> snap-and-refit -> exact/CEGIS), without the fp64 divide special case."""
    names, loss, exact, phase_a = UNITS[uname]()
    hist = []
    t0 = time.time()
    ok = False
    cont_exact = None
    fixed0 = dict(P.fixed)
    tries_total = 0
    for rs in range(RESTARTS.get(uname, 1)):
        P.fixed = dict(fixed0)
        if rs > 0:
            g = torch.Generator().manual_seed(P.seed * 1000 + 17 * rs + len(uname))
            for k in names:
                P.u[k].data.copy_(torch.randn(P.u[k].shape, generator=g, dtype=DT))
        try:
            if phase_a is not None:
                L1 = phase_a(P)
            else:
                adam_fit(P, names, loss, 3000, 0.05, tag=uname)
                L1 = adam_fit(P, names, loss, 3000, 0.005, tag=uname)
            L1_pre = L1
            if uname not in ("dec", "cam"):
                saved_u = {k: P.u[k].detach().clone() for k in names}
                try:
                    adam_fit(P, names, lambda th: torch.log(loss(th) + 1e-300), 2000, 0.01, tag=uname)
                    L1 = float(loss(P.theta(names)).detach())
                except FloatingPointError:
                    L1 = float("inf")
                # deviation from train_rung1 (measured here: the log polish raised bit's
                # loss 9e-31 -> 0.89 and mul's 1.3e-6 -> 507): the polished weights are
                # kept only if they lower the loss, otherwise the pre-polish ones are
                if not math.isfinite(L1) or L1 > L1_pre:
                    log(f"{uname}: log polish raised the loss; reverted", before=L1_pre, after=L1)
                    for k in names:
                        P.u[k].data.copy_(saved_u[k])
                    L1 = L1_pre
        except FloatingPointError:
            L1 = L1_pre = float("inf")
        cont_exact = exact(P.values(names)) if math.isfinite(L1) else False
        hist.append(dict(phase=f"A-restart{rs}", loss=L1, loss_before_polish=L1_pre,
                         exact_without_snap=cont_exact))
        log(f"{uname}: restart {rs} continuous done", loss=L1, exact_without_snap=cont_exact)
        if not math.isfinite(L1) or L1 > SKIP_SNAP.get(uname, float("inf")):
            continue
        for rnd in range(max_rounds):
            saved_fixed = dict(P.fixed)
            try:
                Ls = adam_fit(P, names, loss, 2000, 0.002, ste_bits=8, tag=uname)
            except FloatingPointError:
                Ls = float("inf")
            snapped = greedy_snap(P, names, exact, uname) and exact(P.values(names))
            if not snapped:
                P.fixed = dict(saved_fixed)
                snapped, tries = snap_refit(P, names, loss, exact, uname, budget_s=1200,
                                            tol=SNAP_TOL.get(uname, 1e-24))
                tries_total += tries
                hist.append(dict(phase=f"r{rs}-snap_refit{rnd}", ok=snapped, tries=tries))
            ok = snapped and exact(P.values(names))
            hist.append(dict(phase=f"r{rs}-cegis{rnd}", ste_loss=Ls, snapped=snapped, exact=ok))
            log(f"{uname}: restart {rs} CEGIS round {rnd}", ste_loss=Ls, exact=ok)
            if ok:
                break
            P.fixed = dict(saved_fixed)
        if ok:
            break
    return dict(unit=uname, exact=ok, restarts_used=rs + 1, rounds=len(hist),
                snap_refit_tries=tries_total, wall_s=round(time.time() - t0, 1),
                cont_exact=cont_exact, hist=hist,
                learned={k: P.values([k])[k].numpy().tolist() for k in names})


# --------------------------------------------------------------------------- #
# stage 2: routing + framing on teacher transitions of the SHIPPED fp32 machine
# --------------------------------------------------------------------------- #
FRAME = ["frame.pc_inc", "frame.stride", "frame.lev", "frame.jsr_inc"]
ROUTE = [f"route.{c}" for c in T.CHANNELS]
coarse_near = R.coarse_near


def _targets(ref):
    n = len(ref["wact"])
    t = {c: torch.tensor(ref[c]) for c in ("pc", "sp", "bp", "ax", "wa", "wv")}
    t["wact"] = torch.tensor(np.stack([np.zeros(n), ref["wact"].astype(float)], -1))
    return t


def stage2(P, mask, n_train=6000, seed=0, max_rounds=8):
    rng = np.random.default_rng(1000 + seed)
    S = TE.random_states(n_train, rng)
    ref = TE.teacher(S)
    names = FRAME + ROUTE
    t0 = time.time()
    frozen = P.values([k for k in P.fixed])
    data = dict(S=S, ref=ref, oh=F.one_hot(torch.tensor(S["op"]), T.NUM_OPS).to(DT),
                tgt=_targets(ref), cache64={}, cache32={})
    Sc = TE.random_states(4000, np.random.default_rng(2000 + seed))
    refc = TE.teacher(Sc)
    cache_c = {}
    mode = {"abs": False}

    def loss(th):
        # lanes in float32, the machine's dtype (theta cast with gradient).  Measured on
        # seed 1: float64 lanes of the fp32-snapped units are NOT the machine's lanes
        # (bit unit wu = 16: silu(16) saturates in fp32 but not fp64, the fold16 floor then
        # wraps; XOR lane max error 65,536 in fp64, 0 in fp32) and stage 2 stalled on XOR.
        L = TE.lanes_for({**frozen, **th}, data["S"], FP, cache=data["cache64"])
        out = T.route(th, data["oh"], L, mask)
        tot = 0.0
        for c in T.CHANNELS:
            t = data["tgt"][c]
            if mode["abs"]:
                tot = tot + torch.log1p((out[c] - t).abs()).mean()
            else:
                sc = 1 + t.abs() + torch.minimum(out[c].detach().abs(), 4 * t.abs() + 256)
                tot = tot + (((out[c] - t) / sc) ** 2).mean()
        if mask is None:
            tot = tot + 1e-4 * sum(th[k].abs().sum() for k in ROUTE) / T.NUM_OPS
        return tot

    def exact_on(th, S_, ref_, cache):
        full = {**frozen, **th}
        t_ = T.theta_as(full, FP)
        L = TE.lanes_for(t_, S_, FP, cache=cache)
        oh = F.one_hot(torch.tensor(S_["op"]), T.NUM_OPS).to(FP)
        out = T.route(t_, oh, L, None if mask is None else {k: v.to(FP) for k, v in mask.items()})
        o = {c: out[c].detach().numpy().astype(np.float64) for c in T.CHANNELS}
        act = o["wact"][:, 1] > 0.5
        res = dict(pc=o["pc"], sp=o["sp"], bp=o["bp"], ax=o["ax"], wact=act,
                   wa=np.where(act[:, None], o["wa"], 0), wv=np.where(act[:, None], o["wv"], 0))
        okv = (o["wact"] == np.round(o["wact"])).all(-1) & (o["wact"][:, 0] == 0)
        return TE.compare(res, ref_) & okv

    def exact(th):
        return bool(exact_on(th, data["S"], data["ref"], data["cache32"]).all())

    hist = []
    adam_fit(P, names, loss, 1500, 0.05, tag="stage2")
    adam_fit(P, names, loss, 1000, 0.005, tag="stage2")

    def snap_routes():
        for k in ROUTE:
            w = P.w(k).detach().reshape(-1).clone()
            mk = torch.zeros(w.numel(), dtype=torch.bool)
            for i in range(w.numel()):
                c = coarse_near(float(w[i]))
                if c is not None:
                    w[i] = c
                    mk[i] = True
            if mask is not None:
                w = w * mask[k].reshape(-1)
                mk = mk | (mask[k].reshape(-1) == 0)
            P.efix[k] = (mk.reshape(P.u[k].shape), w.reshape(P.u[k].shape))
    snap_routes()
    mode["abs"] = True
    adam_fit(P, names, loss, 1500, 0.03, tag="stage2")
    L2 = adam_fit(P, names, loss, 800, 0.003, tag="stage2")
    log("stage2: continuous Adam done", loss=L2,
        exact_without_snap=float(exact_on(P.values(names), Sc, refc, cache_c).mean()),
        frame={k: float(P.values([k])[k]) for k in FRAME})
    ok = False
    for rnd in range(max_rounds):
        saved = dict(P.fixed)
        Ls = adam_fit(P, names, loss, 1000, 0.002, ste_bits=8, tag="stage2")
        snapped = greedy_snap(P, names, exact, "stage2", coarse_init=True)
        ok_c = exact_on(P.values(names), Sc, refc, cache_c) if snapped else np.zeros(1, bool)
        ok = snapped and bool(ok_c.all())
        vv = P.values(names)
        diag = {k: float(vv[k]) for k in FRAME}
        if not snapped:
            th8 = {k: torch.tensor([coarse_near(float(x)) if coarse_near(float(x)) is not None
                                    else float(x) for x in vv[k].reshape(-1)],
                                   dtype=DT).reshape(vv[k].shape) for k in names}
            okv = exact_on(th8, data["S"], data["ref"], data["cache32"])
            diag["coarse_train_exact"] = float(okv.mean())
            diag["failing_ops"] = sorted({isa.NAMES.get(int(o), int(o))
                                          for o in data["S"]["op"][~okv]})[:12]
            diag["coarse_frame"] = {k: float(th8[k]) for k in FRAME}
        hist.append(dict(round=rnd, ste_loss=Ls, snapped=snapped,
                         heldout_exact=float(ok_c.mean()), **{k: v for k, v in diag.items()}))
        log(f"stage2: CEGIS round {rnd}", ste_loss=Ls, snapped=snapped,
            heldout=float(ok_c.mean()), **diag)
        if ok:
            break
        P.fixed = saved
        if not snapped:
            for k in FRAME:
                c = coarse_near(float(P.values([k])[k]))
                if c is not None:
                    P.fixed[k] = torch.tensor(c, dtype=DT)
            for k in ROUTE:
                P.efix.pop(k, None)
            mode["abs"] = False
            adam_fit(P, names, loss, 1000, 0.01, tag="stage2")
            snap_routes()
            mode["abs"] = True
            continue
        bad = np.where(~ok_c)[0]
        for k in data["S"]:
            if k == "mem":
                data["S"][k] = data["S"][k] + [Sc[k][i] for i in bad]
            else:
                data["S"][k] = np.concatenate([data["S"][k], Sc[k][bad]])
        data["ref"] = TE.teacher(data["S"])
        data["oh"] = F.one_hot(torch.tensor(data["S"]["op"]), T.NUM_OPS).to(DT)
        data["tgt"] = _targets(data["ref"])
        data["cache64"].clear(); data["cache32"].clear()
    heldout = exact_on(P.values(names), Sc, refc, cache_c)
    return dict(exact=ok, rounds=len(hist), wall_s=round(time.time() - t0, 1), hist=hist,
                heldout=f"{int(heldout.sum())}/{len(heldout)}")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["masked", "unmasked"], default="masked")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--units", default=",".join(UNITS))
    ap.add_argument("--stage", choices=["1", "2"], default="1")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    R.T0 = time.time()
    P = R.Params(args.seed, list(T.SPEC))
    udir = os.path.join(HERE, "results", "units")
    os.makedirs(udir, exist_ok=True)
    rep = dict(arm=args.arm, seed=args.seed, init="w = sinh(u), u ~ N(0,1)", units={})

    def load_units():
        for fn in sorted(os.listdir(udir)):
            if fn.startswith(f"seed{args.seed}_"):
                d = json.load(open(os.path.join(udir, fn)))
                for k, v in d["fixed"].items():
                    P.fixed[k] = torch.tensor(v, dtype=DT)
                rep["units"].update(d["units"])
    if args.stage == "1":
        us = args.units.split(",")
        need = sorted({d for u in us for d in DEPENDS.get(u, []) if d not in us})
        if need:
            load_units()
            missing = [d for d in need if not all(k in P.fixed for k in UNITS[d]()[0])]
            assert not missing, f"train {missing} first"
            rep["units"] = {}
        for u in us:
            DEPS.clear()
            DEPS.update({k: v for k, v in P.fixed.items()})
            r = train_unit(P, u)
            rep["units"][u] = r
            log(f"UNIT {u}: exact={r['exact']} restarts={r['restarts_used']}")
        keys = sorted({n for u in us for n in UNITS[u]()[0]})
        keys = [k for k in keys if k in P.fixed]
        json.dump(dict(units=rep["units"], fixed={k: P.fixed[k].numpy().tolist() for k in keys},
                       init={k: P.init[k].numpy().tolist() for k in P.init
                             if any(k in UNITS[u]()[0] for u in us)}, log=R.LOG),
                  open(os.path.join(udir, f"seed{args.seed}_{'-'.join(us)}.json"), "w"),
                  indent=1, default=str)
        log("STAGE1 DONE", units={u: rep["units"][u]["exact"] for u in us})
        return
    load_units()
    mask = None
    if args.arm == "masked":
        mask = {k: torch.tensor(v, dtype=DT) for k, v in
                json.load(open(os.path.join(HERE, "results", "route_mask32.json"))).items()}
    rep["stage2"] = stage2(P, mask, seed=args.seed)
    theta = {k: P.values([k])[k].numpy().tolist() for k in T.SPEC}
    rep["theta"] = theta
    rep["init_theta"] = {k: v.numpy().tolist() for k, v in P.init.items()}
    rep["not_fp32_representable"] = T.theta32_exact(theta)
    nz = 0
    for k, v in theta.items():
        a = np.asarray(v)
        if mask is not None and k in mask:
            a = a * mask[k].numpy()
        nz += int(np.count_nonzero(a))
    rep["positions_nonzero"] = nz
    rep["log"] = R.LOG
    out = args.out or os.path.join(HERE, "results", f"rung1fp32_{args.arm}_seed{args.seed}.json")
    json.dump(rep, open(out, "w"), indent=1, default=str)
    log("DONE", out=out, stage2_exact=rep["stage2"]["exact"], heldout=rep["stage2"]["heldout"])


if __name__ == "__main__":
    main()
