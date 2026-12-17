#!/usr/bin/env python3
"""Unit lemmas MIXMUL / MIXDIV / MIXSHR for the opt-in llmvm-mixed machine
(c4_min/mixed_precision/machine.py, docs/DOOM_REALTIME_2.md §C).  *[draft -- AI-written, pending review]*

Each lemma runs the REAL MixedFullISAVM method (_mul_halves / _divmod_halves / _shr_halves) on
symtorch values (exact rationals over Z3 Ints) for ALL inputs (halves in [0, 2^16); shift counts
0..63), with the inner fp64 package cell replaced by its already-proven unit lemma
(MUL64 / DIV64 / SHIFT64: ca-mpstep-units, proof_units.py).  Every floating-point operation of
the join (hi*2^16 + lo) and split (floor(x/2^16), x - 2^16*hi) discharges a float64 exactness
obligation (53 bits); the returned halves are checked to be integers in [0, 2^16), so the final
cast to float32 is exact.  FOLD (the fp32 _fold16 on a half) is checked at 24 bits.
Conclusion: the three mixed producers meet exactly the MUL32 / DIV32 / SHR32 specifications the
step proof (proof_step.py --machine mixed) uses.  Any summation order: every intermediate is an
integer below 2^53 (fp64) / 2^24 (fp32), so each operation is exact whatever the order.
"""
import json, os, sys
import torch
import z3
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import symtorch as st  # noqa: E402
from symtorch import SymT  # noqa: E402
import proof_step as PS  # noqa: E402
from proof_units import Sess, record, OUT  # noqa: E402

W32, M32, H16 = PS.W32, PS.M32, PS.H16
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)


def load():
    p64, p32 = PS.load_packages()
    import importlib
    pkg = os.environ.get("MIXED_PKG")
    if pkg:
        # the local llmvm-mixed package (hf_release/c4-vm-minflop-mixed): its own copy of the fp32
        # limb module (for _fold16) and its mixed.py
        sys.path.insert(0, pkg)
        m = importlib.import_module("c4vm_minflop_mixed.mixed")
        p32 = dict(p32)
        p32["fp32_limb"] = importlib.import_module("c4vm_minflop_mixed.fp32_limb")
        return p64, p32, m
    m = importlib.import_module("c4_min.mixed_precision.machine")
    return p64, p32, m


def mk(m):
    vm = m.MixedFullISAVM.__new__(m.MixedFullISAVM)
    vm.device, vm.B, vm.mask, vm.dtype = "cpu", 1, M32, torch.float32
    return vm


def halves_ok(ctx, h, l):
    return ctx.valid(z3.And(h.int_expr() >= 0, h.int_expr() < H16, l.int_expr() >= 0, l.int_expr() < H16))


def fold(p32):
    FL = p32["fp32_limb"]
    with Sess(24, "FOLD") as ctx:
        x = z3.Int("x")
        ctx.assume(x >= 0, x < H16)
        with st.patched(FL):
            r = FL._fold16(SymT(x))
        ok = ctx.valid(r.int_expr() == x) and not ctx.failures and ctx.satisfiable()
    return record("FOLD", ok, obligations=ctx.n_oblig, statement="fp32 _fold16(x) == x for integer x in [0,2^16), exact at 24 bits")


def mixmul(p32, m):
    vm = mk(m)
    FL = p32["fp32_limb"]
    with Sess(53, "MIXMUL") as ctx:
        ahi, alo, bhi, blo = [z3.Int(n) for n in ("ahi", "alo", "bhi", "blo")]
        for v in (ahi, alo, bhi, blo):
            ctx.assume(v >= 0, v < H16)
        used = []

        def mul64(a, b):                                   # lemma MUL64 (U-MUL64)
            x, y = a.int_expr(), b.int_expr()
            assert ctx.valid(z3.And(x >= 0, x < W32, y >= 0, y < W32)), "MUL64 precondition"
            used.append(1)
            return SymT(st.F_MUL(x, y) % W32)
        vm._mul64 = mul64
        with st.patched(m, FL):
            rh, rl = m.MixedFullISAVM._mul_halves(vm, SymT(ahi), SymT(alo), SymT(bhi), SymT(blo), M32)
        want = st.F_MUL(ahi * H16 + alo, bhi * H16 + blo) % W32
        ok = (ctx.valid(rh.int_expr() * H16 + rl.int_expr() == want) and halves_ok(ctx, rh, rl)
              and used and not ctx.failures and ctx.satisfiable())
    return record("MIXMUL", ok, obligations=ctx.n_oblig, failures=ctx.failures[:3],
                  statement="MixedFullISAVM._mul_halves(a,b) == halves((a*b) mod 2^32) for all halves; fp64 join/split exact; "
                            "halves in [0,2^16) (fp32 cast exact); given MUL64")


def mixdiv(p32, m):
    vm = mk(m)
    FL = p32["fp32_limb"]
    with Sess(53, "MIXDIV") as ctx:
        vh, vl, dh, dl = [z3.Int(n) for n in ("vh", "vl", "dh", "dl")]
        for v in (vh, vl, dh, dl):
            ctx.assume(v >= 0, v < H16)
        used = []

        def div64(v, d):                                   # lemma DIV64
            x, y = v.int_expr(), d.int_expr()
            assert ctx.valid(z3.And(x >= 0, x < W32, y >= 0, y < W32)), "DIV64 precondition"
            used.append(1)
            return (SymT(z3.If(y == 0, 0, st.F_DIV(x, y) % W32)), SymT(z3.If(y == 0, 0, st.F_MOD(x, y) % W32)))
        vm._divmod64 = div64
        with st.patched(m, FL):
            qh, ql, rh, rl = m.MixedFullISAVM._divmod_halves(vm, SymT(vh), SymT(vl), SymT(dh), SymT(dl), M32)
        v, d = vh * H16 + vl, dh * H16 + dl
        wq = z3.If(d == 0, 0, st.F_DIV(v, d) % W32)
        wr = z3.If(d == 0, 0, st.F_MOD(v, d) % W32)
        ok = (ctx.valid(qh.int_expr() * H16 + ql.int_expr() == wq) and ctx.valid(rh.int_expr() * H16 + rl.int_expr() == wr)
              and halves_ok(ctx, qh, ql) and halves_ok(ctx, rh, rl) and used and not ctx.failures and ctx.satisfiable())
    return record("MIXDIV", ok, obligations=ctx.n_oblig, failures=ctx.failures[:3],
                  statement="MixedFullISAVM._divmod_halves == halves(v//d), halves(v%d) (zeros for d==0) for all halves; given DIV64")


def mixshr(p32, m):
    vm = mk(m)
    FL = p32["fp32_limb"]
    with Sess(53, "MIXSHR") as ctx:
        vh, vl, n = z3.Int("vh"), z3.Int("vl"), z3.Int("n")
        ctx.assume(vh >= 0, vh < H16, vl >= 0, vl < H16, n >= 0, n <= 63)
        used = []

        def shr64(v, nn):                                  # lemma SHIFT64 (SHR part)
            x, k = v.int_expr(), nn.int_expr()
            assert ctx.valid(z3.And(x >= 0, x < W32, k >= 0, k < W32)), "SHIFT64 precondition"
            used.append(1)
            xs = z3.If(x >= (1 << 31), x - W32, x)
            return SymT(z3.If(k < 32, st.F_SAR(xs, k) % W32, z3.If(xs < 0, M32, 0)))
        vm._shr64 = shr64
        with st.patched(m, FL):
            oh, ol = m.MixedFullISAVM._shr_halves(vm, SymT(vh), SymT(vl), SymT(n), M32)
        v = vh * H16 + vl
        vs = z3.If(v >= (1 << 31), v - W32, v)
        want = z3.If(n < 32, st.F_SAR(vs, n) % W32, z3.If(vs < 0, M32, 0))
        ok = (ctx.valid(oh.int_expr() * H16 + ol.int_expr() == want) and halves_ok(ctx, oh, ol)
              and used and not ctx.failures and ctx.satisfiable())
    return record("MIXSHR", ok, obligations=ctx.n_oblig, failures=ctx.failures[:3],
                  statement="MixedFullISAVM._shr_halves(v,n) == halves(SAR(signed v, n) mod 2^32) for n<32, sign fill for "
                            "n in [32,63], all v; given SHIFT64")


def mutant(p32, m):
    """negative control: a split that drops the high half must be REFUTED"""
    vm = mk(m)
    FL = p32["fp32_limb"]
    orig = m.split32
    m.split32 = lambda x: (x * 0.0, x - 65536.0 * st.FAKE.floor(x / 65536.0))
    try:
        with Sess(53, "MIXMUL-mutant") as ctx:
            ahi, alo, bhi, blo = [z3.Int(n) for n in ("ahi", "alo", "bhi", "blo")]
            for v in (ahi, alo, bhi, blo):
                ctx.assume(v >= 0, v < H16)
            vm._mul64 = lambda a, b: SymT(st.F_MUL(a.int_expr(), b.int_expr()) % W32)
            with st.patched(m, FL):
                rh, rl = m.MixedFullISAVM._mul_halves(vm, SymT(ahi), SymT(alo), SymT(bhi), SymT(blo), M32)
            want = st.F_MUL(ahi * H16 + alo, bhi * H16 + blo) % W32
            held = ctx.valid(rh.int_expr() * H16 + rl.int_expr() == want)
    finally:
        m.split32 = orig
    return record("MUTANT-split-drops-hi-REFUTED", not held, statement="the seeded defect is rejected")


def main():
    p64, p32, m = load()
    oks = [fold(p32), mixmul(p32, m), mixdiv(p32, m), mixshr(p32, m), mutant(p32, m)]
    out = os.path.join(HERE, "results", "mixed_units.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(OUT, open(out, "w"), indent=1, default=str)
    if all(oks):
        print("PROOF_RESULT: PROVEN MIXMUL, MIXDIV, MIXSHR (llmvm-mixed fp64-island producers == the MUL32/DIV32/SHR32 "
              "specifications for all inputs, every fp64 join/split op exact, halves fp32-exact) + FOLD; given MUL64, DIV64, "
              "SHIFT64; negative control refuted")
        return 0
    print("PROOF_RESULT: REFUTED " + json.dumps({k: v["ok"] for k, v in OUT.items()}))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
