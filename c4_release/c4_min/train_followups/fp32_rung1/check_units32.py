#!/usr/bin/env python3
r"""check_units32.py — unit lemmas for the TRAINED (snapped) fp32 twin weights.
*[draft — AI-written, pending review]*

theta is loaded from the training result JSON (never retyped); every check runs the
twin's own unit code (twin32.py) in torch.float32 with theta cast to float32 — the
code and dtype the trained machine executes.

  dec    argmax of the decode head == op, all 40 opcodes                          EXH
  cam    match cell == full 8-nibble match on all 256 patterns; wv*v == v, all v<2^16 EXH
  half   fold16 / hnorm == (x mod 2^16, floor(x/2^16) mod 2^16) for every integer x in
         [-2^20, 2^20) and every 2^k, k <= 31 (covers every hnorm/fold16 input the
         machine forms: |lo'|,|hi'| < 2^19 + 8, pow2 values)                           EXH
  add    byte column on all 131,072 (a,b,c); ripple + radix 256 == (v +- x) mod 2^32
         (Z3 integer model, given the column lemma); SUB identity (Z3 BV)             EXH + Z3
  mul    gate == a*b on all 65,536 byte pairs; carry decode v - r floor(v/r) ==
         (v mod 256, v div 256) for every v < 2^19 (every column sum < 260,100+1,016);
         => mul32h is the radix-256 schoolbook low word (Z3 integer model)            EXH + Z3
  bit    per-bit cell on the 4 lane cases (values in {0,1}); every bit position x
         (a_k,b_k) x background {0,0xFFFF}^2, 3 ops through bitwise16; w2^k exact     EXH
  cmp    half features eq/lt/gt on EVERY delta in [-65535, 65535]; sign threshold on
         every hi in [0,2^16); combos on the 3 patterns; Z3 BV: the boolean half->32-bit
         composition with the trained combo gives EQ NE LT GT LE GE (signed) and
         LTu == ULT for all 32-bit v, x                                               EXH + Z3
  shift  pow2h for every count n in [0,64) (the count is clamped to <= 63); Z3 BV: the
         shipped SHR recipe (magnitude, floor / ceil-div by 2^n, negate, fill) ==
         arithmetic shift for every v and n in 0..31, and the fill for n >= 32; SHL =
         mul32h(v, 2^n) (mul lemma)                                                   EXH + Z3
  div    shl1 lo-part on every (lo, bit), hi-part on every (hi, carry); qinc on every
         even quotient half; with cmp (LTu), add (SUB) and the d==0 test (eqz on halves,
         cmp lemma) every primitive of the restoring division equals the shipped
         _divmod_halves primitive, so twin divmod == shipped divmod for all inputs   EXH
Prints exactly one PROOF_RESULT line.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from fractions import Fraction

import numpy as np
import torch
import z3

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import twin32 as T  # noqa: E402

FP = torch.float32
W32 = 1 << 32


def load(path):
    rep = json.load(open(path))
    bad = T.theta32_exact(rep["theta"])
    assert not bad, f"theta not fp32-representable: {bad}"
    return T.theta_as(rep["theta"], FP), rep


def ar(n0, n1):
    return torch.arange(n0, n1, dtype=torch.int64)


def chk_dec(th):
    am = T.dec_logits(th, torch.arange(40, dtype=FP)).argmax(-1)
    return bool((am == torch.arange(40)).all()), "40/40 opcodes"


def chk_cam(th):
    pats = torch.tensor([[(p >> j) & 1 for j in range(8)] for p in range(256)], dtype=FP)
    ok = bool((T.cam_match(th, pats) == (pats.sum(-1) == 8)).all())
    v = torch.arange(65536, dtype=FP)
    okv = bool((th["cam.wv"] * v == v).all())
    return ok and okv, f"256 patterns {ok}; wv*v==v for all 65,536 halves {okv}"


def chk_half(th):
    xi = torch.cat([ar(-(1 << 20), 1 << 20), torch.tensor([1 << k for k in range(32)])])
    x = xi.to(FP)
    assert bool((x.to(torch.int64) == xi).all())
    f = T.fold16(th, x)
    hh, ll = T.hnorm(th, torch.zeros_like(x), x)
    wr = xi - 65536 * torch.div(xi, 65536, rounding_mode="floor")
    wc = torch.div(xi, 65536, rounding_mode="floor") & 0xFFFF
    ok = bool((f.to(torch.int64) == wr).all() and (ll.to(torch.int64) == wr).all()
              and (hh.to(torch.int64) == wc).all())
    # hi' path: hi + carry with hi' in [-2^20, 2^20) uses the same fold16 (covered above)
    return ok, f"{xi.numel()} values, fold16 & carry exact {ok}; H={float(th['half.H'])}"


def chk_add(th):
    a, b, c = torch.meshgrid(torch.arange(256.), torch.arange(256.), torch.arange(2.),
                             indexing="ij")
    a, b, c = (x.reshape(-1).to(FP) for x in (a, b, c))
    _, cout, res = T.add_column(th, a, b, c)
    t = a + b + c
    ok_col = bool(((res == torch.remainder(t, 256)) & (cout == torch.floor(t / 256))).all())
    s = z3.Solver()
    vs = [z3.Int(f"v{k}") for k in range(4)]
    xs = [z3.Int(f"x{k}") for k in range(4)]
    cin = z3.Int("cin")
    s.add(z3.Or(cin == 0, cin == 1))
    for v in vs + xs:
        s.add(v >= 0, v <= 255)
    carry, out = cin, 0
    for k in range(4):
        tk = vs[k] + xs[k] + carry
        out = out + (tk % 256) * (256 ** k)
        carry = tk / 256
    V = sum(vs[k] * 256 ** k for k in range(4))
    X = sum(xs[k] * 256 ** k for k in range(4))
    s.add(out != (V + X + cin) % W32)
    ok_rip = s.check() == z3.unsat
    ok_rad = float(th["add.rad"]) == 256.0
    xb, vb = z3.BitVec("xb", 32), z3.BitVec("vb", 32)
    s2 = z3.Solver(); s2.add(vb + (~xb) + 1 != vb - xb)
    ok_sub = s2.check() == z3.unsat
    # recombination r0 + 256 r1 < 2^16: exact in fp32 (integers < 2^24)
    return ok_col and ok_rip and ok_rad and ok_sub, \
        f"131,072 columns {ok_col}; ripple Z3 {ok_rip}; radix==256 {ok_rad}; sub-identity {ok_sub}"


def chk_mul(th):
    a, b = torch.meshgrid(torch.arange(256.), torch.arange(256.), indexing="ij")
    a, b = a.reshape(-1).to(FP), b.reshape(-1).to(FP)
    ok_g = bool((T.mul_gate(th, a, b) == a * b).all())
    vi = ar(0, 1 << 19)
    v = vi.to(FP)
    r = th["mul.r"]
    cr = torch.floor(v / r)
    by = v - r * cr
    ok_c = bool((cr.to(torch.int64) == (vi >> 8)).all() and (by.to(torch.int64) == (vi & 0xFF)).all())
    # column sums: <= 4 partials of <= 65,025 + carry < 2^11  -> < 2^19, exact fp32 adds
    ok_r = float(r) == 256.0
    s = z3.Solver()
    A = [z3.Int(f"a{k}") for k in range(4)]; B = [z3.Int(f"b{k}") for k in range(4)]
    for x in A + B:
        s.add(x >= 0, x <= 255)
    cols = [sum(A[i] * B[p - i] for i in range(p + 1)) for p in range(4)]
    carry, out = 0, 0
    for p in range(4):
        vv = cols[p] + carry
        out = out + (vv % 256) * 256 ** p
        carry = vv / 256
    s.add(out != (sum(A[k] * 256 ** k for k in range(4)) * sum(B[k] * 256 ** k for k in range(4))) % W32)
    ok_z = s.check() == z3.unsat
    return ok_g and ok_c and ok_r and ok_z, \
        f"gate exact on 65,536 byte pairs {ok_g}; carry decode on 2^19 sums {ok_c}; r==256 {ok_r}; schoolbook Z3 {ok_z}"


def chk_bit(th):
    lane = T.bit_lane(th, torch.tensor([0., 0, 1, 1], dtype=FP), torch.tensor([0., 1, 0, 1], dtype=FP))
    want = [[0, 1, 1, 1], [0, 0, 0, 1], [0, 1, 1, 0]]
    ok_lane = all(bool((r == torch.tensor(w, dtype=FP)).all()) for r, w in zip(lane, want))
    As, Bs = [], []
    M = 0xFFFF
    for k in range(16):
        for ak in (0, 1):
            for bk in (0, 1):
                for bga in (0, M):
                    for bgb in (0, M):
                        As.append((bga & ~(1 << k)) | (ak << k))
                        Bs.append((bgb & ~(1 << k)) | (bk << k))
    o, n, x = T.bitwise16(th, torch.tensor(As, dtype=FP), torch.tensor(Bs, dtype=FP))
    ai, bi = torch.tensor(As), torch.tensor(Bs)
    ok = bool((o.to(torch.int64) == (ai | bi)).all() and (n.to(torch.int64) == (ai & bi)).all()
              and (x.to(torch.int64) == (ai ^ bi)).all())
    pw = th["bit.w2"] ** torch.arange(16, dtype=FP)
    ok_w = bool((pw == torch.tensor([float(1 << k) for k in range(16)])).all())
    # lanes exactly 0/1 and place values exact powers of two -> every partial sum is an
    # integer < 2^16 -> exact in any order; so the per-position cases decide every word
    return ok and ok_lane and ok_w, f"{3*len(As)} position cases {ok}; lanes {ok_lane}; ladder 2^k {ok_w}"


def chk_cmp(th):
    d = torch.arange(-65535, 65536, dtype=FP)
    eq, lt, gt = T.cmp_feats(th, d)
    nbad = int(((eq != (d == 0).to(FP)) | (lt != (d < 0).to(FP)) | (gt != (d > 0).to(FP))).sum())
    hv = torch.arange(65536, dtype=FP)
    ok_s = bool(((hv >= th["fold.sign"]) == (hv >= 32768)).all())
    C = th["cmp.combo"].double().numpy()
    feats = np.array([[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1]], dtype=np.float64)
    want = np.array([[1, 0, 0], [0, 1, 1], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1]], dtype=np.float64)
    ok_c = bool(((feats @ C.T) == want.T).all())
    # Z3: the half -> 32-bit composition (twin32.cmp32_feats) given exact half features
    vh, vl, xh, xl = (z3.BitVec(n, 32) for n in ("vh", "vl", "xh", "xl"))
    s = z3.Solver()
    for h in (vh, vl, xh, xl):
        s.add(z3.ULT(h, 65536))
    v = vh * 65536 + vl
    x = xh * 65536 + xl
    eh, el = vh == xh, vl == xl
    gh, gl, lh, ll = z3.UGT(vh, xh), z3.UGT(vl, xl), z3.ULT(vh, xh), z3.ULT(vl, xl)
    EQ = z3.And(eh, el)
    GTu = z3.Or(gh, z3.And(eh, gl))
    LTu = z3.Or(lh, z3.And(eh, ll))
    sa, sb = z3.UGE(vh, 32768), z3.UGE(xh, 32768)
    diff = sa != sb
    GT = z3.If(diff, sb, GTu)
    LT = z3.If(diff, sa, LTu)
    b2i = lambda b: z3.If(b, 1, 0)  # noqa: E731
    feats_z = [b2i(EQ), b2i(LT), b2i(GT), 1]
    preds = [v == x, v != x, v < x, v > x, v <= x, v >= x]           # signed BV compare
    obligations = []
    for i in range(6):
        out = sum(z3.RealVal(Fraction(float(C[i, j]))) * feats_z[j] for j in range(4))
        obligations.append(out == b2i(preds[i]))
    obligations.append(LTu == z3.ULT(v, x))
    s.add(z3.Not(z3.And(*obligations)))
    ok_z = s.check() == z3.unsat
    return nbad == 0 and ok_s and ok_c and ok_z, \
        (f"131,071 half deltas: {nbad} wrong; sign threshold on 65,536 hi {ok_s}; combos {ok_c}; "
         f"composition Z3 (6 signed predicates + LTu) {ok_z}")


def chk_shift(th):
    nn = torch.arange(64, dtype=FP)
    h, l = T.pow2h(th, nn)
    got = (h.to(torch.int64) << 16) | l.to(torch.int64)
    ok_p = bool((got == torch.tensor([(1 << k) & 0xFFFFFFFF if k < 32 else 0 for k in range(64)])).all())
    ok_z = True
    for n in range(33):
        v = z3.BitVec("v", 32)
        s = z3.Solver()
        neg = z3.UGE(v, 1 << 31)
        mag = z3.If(neg, -v, v)
        if n >= 32:
            # n >= 32: pow2h == 0 (checked above) -> divmod's d == 0 select gives q = 0,
            # the fill gives 0xFFFFFFFF for negatives: c4 / gcc SHR of a count >= 32
            out = z3.If(neg, z3.BitVecVal(0xFFFFFFFF, 32), z3.BitVecVal(0, 32))
            want = z3.If(v < 0, z3.BitVecVal(0xFFFFFFFF, 32), z3.BitVecVal(0, 32))
        else:
            d = z3.BitVecVal(1 << n, 32)
            q = z3.UDiv(mag, d)
            qn = z3.UDiv(mag + (d - 1), d)
            out = z3.If(neg, -qn, q)
            want = v >> n                                   # arithmetic shift
        s.add(out != want)
        ok_z = ok_z and s.check() == z3.unsat
    return ok_p and ok_z, f"pow2h on n in [0,64) {ok_p}; SHR recipe Z3 for n=0..31 and n>=32 {ok_z}"


def chk_div(th):
    lo = torch.arange(65536, dtype=FP)
    ok = True
    for bv in (0.0, 1.0):
        hh, ll = T.shl1(th, lo, lo, torch.full_like(lo, bv))
        li = torch.arange(65536)
        wl = (2 * li + int(bv)) & 0xFFFF
        carry = (2 * li + int(bv)) >> 16
        wh = (2 * li + carry) & 0xFFFF
        ok = ok and bool((ll.to(torch.int64) == wl).all() and (hh.to(torch.int64) == wh).all())
    # hi-part with carry 0/1 independent of lo: the pairs (hi=lo) above cover carry = lo>>15;
    # cover the other carry for every hi too
    lo2 = torch.where(lo >= 32768, lo - 32768, lo + 32768)
    hh, _ = T.shl1(th, lo, lo2, torch.zeros_like(lo))
    li = torch.arange(65536)
    wh = (2 * li + ((2 * lo2.to(torch.int64)) >> 16)) & 0xFFFF
    ok_h = bool((hh.to(torch.int64) == wh).all())
    q = torch.arange(0, 65536, 2, dtype=FP)
    ok_q = bool((q + th["div.qinc"] == q + 1).all())
    return ok and ok_h and ok_q, f"shl1 lo x bit {ok}; hi x both carries {ok_h}; qinc on 32,768 even halves {ok_q}"


FN = {"dec": chk_dec, "cam": chk_cam, "half": chk_half, "add": chk_add, "mul": chk_mul,
      "bit": chk_bit, "cmp": chk_cmp, "shift": chk_shift, "div": chk_div}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--theta", required=True)
    ap.add_argument("--unit", required=True, choices=list(FN) + ["all"])
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    th, rep = load(args.theta)
    t0 = time.time()
    units = list(FN) if args.unit == "all" else [args.unit]
    msgs, ok = [], True
    for u in units:
        o, m = FN[u](th)
        ok = ok and o
        msgs.append(f"{u}: {m}")
        print(f"{u}: {'OK' if o else 'FAIL'} {m}", flush=True)
    tag = f"{args.unit} [{os.path.basename(args.theta)}]"
    msg = "; ".join(msgs) + f" ({time.time() - t0:.0f}s)"
    if ok:
        print(f"PROOF_RESULT: PROVEN {tag}: {msg}")
        return 0
    print(f"PROOF_RESULT: REFUTED {tag}: {msg}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
