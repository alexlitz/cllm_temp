#!/usr/bin/env python3
r"""proof_units.py — the unit lemmas the composed-step proof (proof_step.py) cites,
re-proven against the SHIPPED package code wherever this method reaches.

  U-POW2     torch.pow(2.0,k) exact, k=0..32 (fp64) ; _pow2_halves all n in [0,64) (fp32)   [EXH real torch]
  U-GATE     the SiLU saturation table + the §593 byte gate, all 65,536 byte pairs (fp32)   [EXH real torch]
  U-ALG      polynomial identities: half-product / limb-product expansion, restoring step   [Z3 NIA]
  U-BRIDGE   bitwise ops split over halves; x*2^n == x<<n (mod 2^32)                        [Z3 BV]
  U-MASK     fp_mask(x, 2^32-1) == x mod 2^32 and exact, |x| <= 2^53                         [Z3 via code]
  U-SHIFT64  FullISACleverVM._shift_candidates, every count                                 [Z3 via code]
  U-MUL64    mul_direct_halves                                                              [Z3 via code + U-ALG]
  U-BIT64    Fp64WholeFullISAVM._bitwise_candidates                                         [EXH per-lane + argument]
  U-MUL32    Fp32LimbFullISAVM._mul_halves (ingest, columns, carries, re-split)             [Z3 via code + U-GATE + U-ALG]
  U-DIV32    Fp32LimbFullISAVM._divmod_halves: 32 inductive steps + epilogue                [Z3 via code + U-ALG]
  U-SHR32    Fp32LimbFullISAVM._shr_halves, every count in [0,64)                           [Z3 via code, given U-DIV32/U-POW2]
  U-BIT32    BitSerialBitwise.forward on 16-bit halves                                      [Z3 via code + U-GATE]
  U-FETCH    CodeCAM.fetch / Fp32LimbFullISAVM._fetch                                       [EXH real code, small n]
  U-CAM      SortedWholeCAMMemory / HalfLimbCAMMemory latest-write-wins                     [EXH real code, bounded logs + invariant]

"Z3 via code" = the shipped function is executed on symtorch values (see
symtorch.py): the result is compared with the integer specification for ALL
operands and every floating-point operation discharges an exactness obligation.
"""
from __future__ import annotations

import argparse
import ast
import inspect
import itertools
import json
import os
import sys
import textwrap
import time

import torch
import z3

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import symtorch as st                                    # noqa: E402
from symtorch import SymT, SymB                          # noqa: E402
import proof_step as PS                                  # noqa: E402

W32, M32, H16 = PS.W32, PS.M32, PS.H16
OUT = {}


def record(name, ok, **kw):
    OUT[name] = dict(ok=bool(ok), **kw)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: " +
          ", ".join(f"{k}={v}" for k, v in kw.items() if k not in ("detail",))[:400], flush=True)
    return ok


def z3valid(phi, timeout_ms=600000):
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    s.add(z3.Not(phi))
    r = s.check()
    return r == z3.unsat, str(r)


class Sess:
    """One symbolic session (fresh Ctx)."""

    def __init__(self, pbits, name):
        self.ctx = st.Ctx(pbits, name)

    def __enter__(self):
        st.set_ctx(self.ctx)
        return self.ctx

    def __exit__(self, *e):
        st.set_ctx(None)
        return False


# --------------------------------------------------------------------------- #
def u_pow2(p64, p32):
    two = torch.tensor(2.0, dtype=torch.float64)
    bad = [k for k in range(0, 33)
           if torch.pow(two, torch.tensor(float(k), dtype=torch.float64)).item() != float(2 ** k)]
    FL = p32["fp32_limb"]
    bad32 = []
    for n in range(64):
        hi, lo = FL.Fp32LimbFullISAVM._pow2_halves(torch.tensor([float(n)], dtype=torch.float32))
        want = (1 << n) if n <= 31 else 0
        if (int(hi.item()), int(lo.item())) != ((want >> 16) & 0xFFFF, want & 0xFFFF):
            bad32.append(n)
        if hi.dtype != torch.float32 or lo.dtype != torch.float32:
            bad32.append(("dtype", n))
    return record("U-POW2", not bad and not bad32, fp64_k="0..32", fp32_n="0..63",
                  bad=bad + bad32, method="EXH real torch (CPU)")


def u_gate(p64, p32):
    L = p32["limbs"]
    a = torch.arange(256, dtype=torch.float32)
    A, B = torch.meshgrid(a, a, indexing="ij")
    got = L.swiglu_mul593(A, B)
    ok_gate = bool((got == A * B).all()) and bool((A * B == (A.double() * B.double()).float()).all())
    S = L.SCALE_593
    silu = torch.nn.functional.silu
    ok_sat = bool((silu(S * a) == S * a).all()) and bool((silu(-S * a) == 0).all())
    # the bit-serial cell's table (S = 4096, bits) in fp32, and the fp64 bit gate (S = 1e6)
    b = torch.tensor([0.0, 1.0], dtype=torch.float32)
    ok_bits32 = bool((silu(4096.0 * b) == 4096.0 * b).all()) and bool((silu(-4096.0 * b) == 0).all())
    b64 = torch.tensor([0.0, 1.0], dtype=torch.float64)
    g = silu(1.0e6 * b64).unsqueeze(1) * b64.unsqueeze(0) / 1.0e6
    ok_bits64 = bool((g == b64.unsqueeze(1) * b64.unsqueeze(0)).all())
    return record("U-GATE", ok_gate and ok_sat and ok_bits32 and ok_bits64,
                  byte_pairs=65536, silu_saturation_points=512, method="EXH real torch (CPU)")


def u_alg():
    al, ah, bl, bh = z3.Ints("al ah bl bh")
    ok1, r1 = z3valid((al + 65536 * ah) * (bl + 65536 * bh) ==
                      al * bl + 65536 * (al * bh + ah * bl) + W32 * (ah * bh))
    a = z3.Ints("a0 a1 a2 a3")
    b = z3.Ints("b0 b1 b2 b3")
    A = sum(a[i] * 256 ** i for i in range(4))
    Bv = sum(b[i] * 256 ** i for i in range(4))
    ok2, r2 = z3valid(A * Bv == sum(a[i] * b[j] * 256 ** (i + j) for i in range(4) for j in range(4)))
    # the restoring-division step preserves q*d + rem == P and 0 <= rem < d
    q, d, rem, P, bit = z3.Ints("q d rem P bit")
    hyp = z3.And(q * d + rem == P, rem >= 0, rem < d, z3.Or(bit == 0, bit == 1))
    r2_ = 2 * rem + bit
    ok3, r3 = z3valid(z3.Implies(hyp, z3.And(
        z3.Implies(r2_ >= d, z3.And((2 * q + 1) * d + (r2_ - d) == 2 * P + bit,
                                    r2_ - d >= 0, r2_ - d < d)),
        z3.Implies(r2_ < d, z3.And((2 * q) * d + r2_ == 2 * P + bit, r2_ >= 0)))))
    # Euclidean uniqueness: q*d + rem == v, 0 <= rem < d  ==>  q == v div d, rem == v mod d
    v = z3.Int("v")
    ok4, r4 = z3valid(z3.Implies(z3.And(q * d + rem == v, rem >= 0, rem < d, d > 0),
                                 z3.And(q == v / d, rem == v % d)), timeout_ms=120000)
    return record("U-ALG", ok1 and ok2 and ok3 and ok4,
                  half_product=r1, limb_product=r2, restoring_step=r3, euclid_unique=r4,
                  method="Z3 NIA (validity by unsat)")


def u_bridge():
    x, y = z3.BitVecs("x y", 32)
    oks = []
    for f in (lambda a, b: a & b, lambda a, b: a | b, lambda a, b: a ^ b):
        lhs = f(x, y)
        rhs = z3.Concat(f(z3.Extract(31, 16, x), z3.Extract(31, 16, y)),
                        f(z3.Extract(15, 0, x), z3.Extract(15, 0, y)))
        oks.append(z3valid(lhs == rhs)[0])
    for n in range(32):
        oks.append(z3valid(x * z3.BitVecVal(1 << n, 32) == (x << n))[0])
    return record("U-BRIDGE", all(oks), lemmas=len(oks), method="Z3 bit-vectors")


# --------------------------------------------------------------------------- #
def u_mask(p64):
    VR = p64["vm_runtime"]
    with Sess(53, "U-MASK") as ctx:
        x = z3.Int("x")
        ctx.assume(x >= -(1 << 53), x <= (1 << 53))
        with st.patched(VR):
            r = VR.fp_mask(SymT(x), M32)
        ok = ctx.valid(r.int_expr() == x % W32) and not ctx.failures
        # the SHL path: x = v * 2^k, v < 2^32, k <= 32 (values up to 2^64)
        ok2 = True
        for k in range(0, 33):
            v = z3.Int(f"v{k}")
            ctx.assume(v >= 0, v < W32)
            with st.patched(VR):
                r = VR.fp_mask(SymT(v) * SymT(1, k, checked=True), M32)
            ok2 = ok2 and ctx.valid(r.int_expr() == (v * (1 << k)) % W32)
        return record("U-MASK", ok and ok2 and not ctx.failures, obligations=ctx.n_oblig,
                      failures=ctx.failures, domain="|x|<=2^53 ; v*2^k, v<2^32, k<=32",
                      method="Z3 via shipped fp_mask")


def u_shift64(p64):
    VF, VR, isa = p64["vm_fullisa"], p64["vm_runtime"], p64["isa"]
    ok, nob = True, 0
    fails = []
    for n in list(range(0, 33)) + ["big"]:
        with Sess(53, f"U-SHIFT64/{n}") as ctx:
            v = z3.Int("v")
            ctx.assume(v >= 0, v < W32)
            if n == "big":
                ne = z3.Int("n")
                ctx.assume(ne >= 33, ne < W32)
                nT = SymT(ne)
            else:
                nT = SymT(n)
            vm = VF.FullISACleverVM.__new__(VF.FullISACleverVM)
            vm.mask, vm.dtype, vm.device = M32, torch.float64, "cpu"
            with st.patched(VF, VR):
                sh = VF.FullISACleverVM._shift_candidates(vm, SymT(v), nT)
            vs = z3.If(v >= (1 << 31), v - W32, v)
            if n == "big" or n == 32:
                want_shl, want_shr = z3.IntVal(0), z3.If(vs < 0, M32, 0)
            else:
                want_shl, want_shr = (v * (1 << n)) % W32, (vs / (1 << n)) % W32
            c = (ctx.valid(sh[isa.SHL].int_expr() == want_shl) and
                 ctx.valid(sh[isa.SHR].int_expr() == want_shr) and not ctx.failures
                 and ctx.satisfiable())
            ok = ok and c
            nob += ctx.n_oblig
            if not c:
                fails.append((n, ctx.failures[:2]))
    return record("U-SHIFT64", ok, counts="0..32 each + all n>=33 (symbolic)", obligations=nob,
                  failures=fails, method="Z3 via shipped _shift_candidates")


class _SymI64(st.SymI):
    """int64 tensor ops used by mul_direct_halves."""

    def __and__(self, c):
        assert isinstance(c, int) and (c & (c + 1)) == 0
        return _SymI64(self.e % (c + 1))

    def __rshift__(self, k):
        return _SymI64(self.e / (1 << k))

    def to(self, dtype):
        return SymT(self.e, 0, what="int64->float")


def u_mul64(p64):
    FW, VR = p64["fp64_whole"], p64["vm_runtime"]
    with Sess(53, "U-MUL64") as ctx:
        a, b = z3.Ints("a b")
        ctx.assume(a >= 0, a < W32, b >= 0, b < W32)
        prods = []
        orig_mul = SymT.__mul__

        def mul(self, o):
            o2 = st._t(o)
            if self.is_concrete() or o2.is_concrete():
                return orig_mul(self, o2)
            x, y = self.int_expr(), o2.int_expr()
            assert ctx.valid(z3.And(x >= 0, x < H16, y >= 0, y < H16)), "half-product operand range"
            p = ctx.fresh("prod")
            # the exact product of two 16-bit halves: an integer in [0, (2^16-1)^2]
            ctx.assume(p == st.F_MUL(x, y), p >= 0, p <= (H16 - 1) * (H16 - 1))
            prods.append((x, y, p))
            return SymT(p, 0, what="half-product")     # obligation: < 2^53 -> the fp64 product is exact
        orig_to = SymT.to
        SymT.__mul__ = mul
        SymT.to = lambda self, dt: _SymI64(self.int_expr()) if dt is torch.int64 else orig_to(self, dt)
        try:
            with st.patched(FW, VR):
                r = FW.mul_direct_halves(SymT(a), SymT(b), M32)
        finally:
            SymT.__mul__ = orig_mul
            SymT.to = orig_to
        al, ah, bl, bh = a % H16, a / H16, b % H16, b / H16
        F = st.F_MUL
        want = (F(al, bl) + H16 * (F(al, bh) + F(ah, bl))) % W32
        ok = ctx.valid(r.int_expr() == want) and not ctx.failures and ctx.satisfiable()
        return record("U-MUL64", ok, obligations=ctx.n_oblig, half_products=len(prods),
                      failures=ctx.failures,
                      statement="mul_direct_halves(a,b) == (al*bl + 2^16*(al*bh+ah*bl)) mod 2^32, every fp op exact; "
                                "== a*b mod 2^32 by U-ALG half_product",
                      method="Z3 via shipped mul_direct_halves + U-ALG")


def u_bit64(p64):
    FW, isa = p64["fp64_whole"], p64["isa"]
    vm = FW.Fp64WholeFullISAVM.__new__(FW.Fp64WholeFullISAVM)
    vm.mask = M32
    bad = 0
    n = 0
    # per-lane exhaustion: every bit position x every (a_k, b_k), against every
    # background pattern of the OTHER bits in {all-0, all-1} (lanes are
    # independent elementwise ops; the recombination sum is exact in any order
    # because every partial sum of distinct powers of two below 2^32 is an integer < 2^32)
    As, Bs = [], []
    for k in range(32):
        for ak, bk in itertools.product((0, 1), repeat=2):
            for bga, bgb in itertools.product((0, M32), repeat=2):
                As.append((bga & ~(1 << k)) | (ak << k))
                Bs.append((bgb & ~(1 << k)) | (bk << k))
    for flag in ("1", "0"):
        os.environ["C4_OPT_MUL_LEAN"] = flag
        a = torch.tensor(As, dtype=torch.float64)
        b = torch.tensor(Bs, dtype=torch.float64)
        vm.B = len(As)
        r = vm._bitwise_candidates(a, b)
        ai = torch.tensor(As, dtype=torch.int64)
        bi = torch.tensor(Bs, dtype=torch.int64)
        bad += int((r[isa.OR].to(torch.int64) != (ai | bi)).sum())
        bad += int((r[isa.AND].to(torch.int64) != (ai & bi)).sum())
        bad += int((r[isa.XOR].to(torch.int64) != (ai ^ bi)).sum())
        n += 3 * len(As)
    os.environ.pop("C4_OPT_MUL_LEAN", None)
    return record("U-BIT64", bad == 0, lane_cases=n, mismatches=bad,
                  method="EXH per-lane domain through the shipped code (both C4_OPT_MUL_LEAN states) "
                         "+ lane-independence/sum-exactness argument (doc)")


# --------------------------------------------------------------------------- #
def _limb_vm(p32):
    FL = p32["fp32_limb"]
    vm = FL.Fp32LimbFullISAVM.__new__(FL.Fp32LimbFullISAVM)
    vm.device, vm.B, vm.mask, vm.dtype = "cpu", 1, M32, torch.float32
    return vm, FL


def _halfvars(ctx, *names):
    out = []
    for n in names:
        v = z3.Int(n)
        ctx.assume(v >= 0, v < H16)
        out.append(v)
    return out


def u_mul32(p32):
    vm, FL = _limb_vm(p32)
    L = p32["limbs"]
    with Sess(24, "U-MUL32") as ctx:
        ahi, alo, bhi, blo = _halfvars(ctx, "ahi", "alo", "bhi", "blo")
        prods = {}

        def gate(a, b):
            """Lemma U-GATE: swiglu_mul593(a,b) == a*b exactly for bytes a,b."""
            x, y = a.int_expr(), b.int_expr()
            assert ctx.valid(z3.And(x >= 0, x < 256, y >= 0, y < 256)), "byte-gate operand range"
            p = ctx.fresh("bp")
            ctx.assume(p == st.F_MUL(x, y), p >= 0, p <= 255 * 255)
            prods[len(prods)] = (x, y, p)
            return SymT(p, 0, what="byte-product")
        with st.patched(FL, L, extra={(L, "swiglu_mul593"): gate}):
            rh, rl = FL.Fp32LimbFullISAVM._mul_halves(vm, SymT(ahi), SymT(alo), SymT(bhi), SymT(blo), M32)
        a = [alo % 256, alo / 256, ahi % 256, ahi / 256]
        b = [blo % 256, blo / 256, bhi % 256, bhi / 256]
        want = sum(st.F_MUL(a[i], b[j]) * 256 ** (i + j) for i in range(4) for j in range(4)) % W32
        got = rh.int_expr() * H16 + rl.int_expr()
        ok = (ctx.valid(got == want)
              and ctx.valid(z3.And(rh.int_expr() >= 0, rh.int_expr() < H16,
                                   rl.int_expr() >= 0, rl.int_expr() < H16))
              and len(prods) == 16 and not ctx.failures and ctx.satisfiable())
        return record("U-MUL32", ok, obligations=ctx.n_oblig, byte_products=len(prods),
                      failures=ctx.failures[:3],
                      statement="_mul_halves == halves(sum_ij a_i*b_j*256^(i+j) mod 2^32), all fp32 ops exact; "
                                "== a*b mod 2^32 by U-ALG limb_product; byte products by U-GATE",
                      method="Z3 via shipped _mul_halves/_byte_limbs_of_halves/limb_mul_from_limbs")


def _extract_loop(fn):
    src = textwrap.dedent(inspect.getsource(fn))
    f = ast.parse(src).body[0]
    loop = [n for n in f.body if isinstance(n, ast.For)][0]
    idx = f.body.index(loop)
    post = [n for n in f.body[idx + 1:] if not isinstance(n, ast.Return)]
    ret = [n for n in f.body[idx + 1:] if isinstance(n, ast.Return)][0]
    body = ast.Module(body=loop.body, type_ignores=[])
    epi = ast.Module(body=post + [ast.Assign(targets=[ast.Name(id="_ret", ctx=ast.Store())],
                                             value=ret.value)], type_ignores=[])
    for m in (body, epi):
        ast.fix_missing_locations(m)
    return (compile(body, "<_divmod_halves loop body>", "exec"),
            compile(epi, "<_divmod_halves epilogue>", "exec"), ast.unparse(loop.iter))


def u_div32(p32):
    vm, FL = _limb_vm(p32)
    L = p32["limbs"]
    body, epi, iter_src = _extract_loop(FL.Fp32LimbFullISAVM._divmod_halves)
    assert iter_src == "range(31, -1, -1)", iter_src
    ok, nob, fails = True, 0, []
    for i in range(31, -1, -1):
        with Sess(24, f"U-DIV32/{i}") as ctx:
            vhi, vlo, dhi, dlo, rhi, rlo, qhi, qlo = _halfvars(
                ctx, "vhi", "vlo", "dhi", "dlo", "rhi", "rlo", "qhi", "qlo")
            v, d = vhi * H16 + vlo, dhi * H16 + dlo
            rem, q = rhi * H16 + rlo, qhi * H16 + qlo
            P = v / (1 << (i + 1))                       # the prefix processed so far
            bit = (v / (1 << i)) % 2
            # loop-entry hypotheses (implied by the invariant: rem <= P, q < 2^(31-i))
            ctx.assume(rem <= P, q < (1 << (31 - i)), z3.Or(d == 0, rem < d))
            ns = dict(FL.__dict__)
            ns.update(_shl1_or_bit_halves=L._shl1_or_bit_halves, _ge_halves=L._ge_halves,
                      _sub_halves=L._sub_halves, i=i, self=vm, B=1,
                      vhi=SymT(vhi), vlo=SymT(vlo), dhi=SymT(dhi), dlo=SymT(dlo),
                      rem_hi=SymT(rhi), rem_lo=SymT(rlo), q_hi=SymT(qhi), q_lo=SymT(qlo),
                      zero=SymT(0))
            with st.patched(FL, L):
                ns["torch"] = st.FAKE
                exec(body, ns)
            nrem = ns["rem_hi"].int_expr() * H16 + ns["rem_lo"].int_expr()
            nq = ns["q_hi"].int_expr() * H16 + ns["q_lo"].int_expr()
            r2 = 2 * rem + bit
            halves_ok = z3.And(*[z3.And(ns[k].int_expr() >= 0, ns[k].int_expr() < H16)
                                 for k in ("rem_hi", "rem_lo", "q_hi", "q_lo")])
            step = z3.And(
                z3.Implies(r2 >= d, z3.And(nq == 2 * q + 1, nrem == r2 - d)),
                z3.Implies(r2 < d, z3.And(nq == 2 * q, nrem == r2)),
                halves_ok,
                nrem <= v / (1 << i),                    # rem' <= P'
                nq < (1 << (32 - i)),                    # q' < 2^(31-(i-1))
                z3.Or(d == 0, nrem < d))
            c = ctx.valid(step) and not ctx.failures and ctx.satisfiable()
            ok = ok and c
            nob += ctx.n_oblig
            if not c:
                fails.append((i, ctx.failures[:2]))
    # epilogue: d == 0 -> zeros, else (q, rem) masked (identity)
    with Sess(24, "U-DIV32/epilogue") as ctx:
        dhi, dlo, rhi, rlo, qhi, qlo = _halfvars(ctx, "dhi", "dlo", "rhi", "rlo", "qhi", "qlo")
        ns = dict(FL.__dict__)
        ns.update(self=vm, B=1, m=M32, dhi=SymT(dhi), dlo=SymT(dlo), rem_hi=SymT(rhi),
                  rem_lo=SymT(rlo), q_hi=SymT(qhi), q_lo=SymT(qlo))
        with st.patched(FL, L):
            ns["torch"] = st.FAKE
            exec(epi, ns)
        qmh, qml, rmh, rml = [t.int_expr() for t in ns["_ret"]]
        dz = z3.And(dhi == 0, dlo == 0)
        e_ok = ctx.valid(z3.And(
            z3.Implies(dz, z3.And(qmh == 0, qml == 0, rmh == 0, rml == 0)),
            z3.Implies(z3.Not(dz), z3.And(qmh == qhi, qml == qlo, rmh == rhi, rml == rlo)))) \
            and not ctx.failures
        nob += ctx.n_oblig
    return record("U-DIV32", ok and e_ok, iterations=32, obligations=nob, failures=fails,
                  statement="each loop iteration is the restoring step (q,rem) -> (2q+g, 2rem+bit-g*d), "
                            "g=[2rem+bit>=d], all fp32 ops exact, range hypotheses re-established; "
                            "entry (0,0) satisfies them; with U-ALG restoring_step + euclid_unique: "
                            "(q,rem) == (v div d, v mod d) for d>0; epilogue zeros for d==0",
                  method="Z3 via the shipped loop body (AST-extracted) and primitives, i = 31..0")


def u_shr32(p32):
    vm, FL = _limb_vm(p32)
    L = p32["limbs"]
    ok, nob, fails = True, 0, []
    for n in range(64):
        with Sess(24, f"U-SHR32/{n}") as ctx:
            vhi, vlo = _halfvars(ctx, "vhi", "vlo")
            v = vhi * H16 + vlo
            p = (1 << n) if n <= 31 else 0

            def pow2(nT):                                  # lemma U-POW2 (all 64 n, real torch)
                assert nT.is_concrete() and int(nT.as_fraction()) == n
                return SymT((p >> 16) & 0xFFFF), SymT(p & 0xFFFF)

            def divmod_(xh, xl, dh, dl, m):                # lemma U-DIV32
                x = xh.int_expr() * H16 + xl.int_expr()
                dd = dh.int_expr() * H16 + dl.int_expr()
                assert z3.is_int_value(z3.simplify(dd)) and z3.simplify(dd).as_long() == p
                assert ctx.valid(z3.And(xh.int_expr() >= 0, xh.int_expr() < H16,
                                        xl.int_expr() >= 0, xl.int_expr() < H16))
                qq = (x / p) if p else z3.IntVal(0)
                rr = (x % p) if p else z3.IntVal(0)
                return (*PS._split(ctx, qq), *PS._split(ctx, rr))
            vm._pow2_halves, vm._divmod_halves = pow2, divmod_
            with st.patched(FL, L):
                oh, ol = FL.Fp32LimbFullISAVM._shr_halves(vm, SymT(vhi), SymT(vlo), SymT(n), M32)
            vs = z3.If(v >= (1 << 31), v - W32, v)
            want = (vs / (1 << n)) % W32 if n <= 31 else z3.If(vs < 0, M32, 0)
            got = oh.int_expr() * H16 + ol.int_expr()
            c = (ctx.valid(got == want) and not ctx.failures and ctx.satisfiable()
                 and ctx.valid(z3.And(oh.int_expr() >= 0, oh.int_expr() < H16,
                                      ol.int_expr() >= 0, ol.int_expr() < H16)))
            ok = ok and c
            nob += ctx.n_oblig
            if not c:
                fails.append((n, str(ctx.counterexample(got == want))[:300], ctx.failures[:2]))
    return record("U-SHR32", ok, counts="0..63", obligations=nob, failures=fails,
                  method="Z3 via shipped _shr_halves, every count, all v (given U-DIV32, U-POW2)")


def u_bit32(p32):
    """BitSerialBitwise.forward on 16-bit halves, decomposed per bit-serial round.

    (P) U-PEEL, EXH real torch fp32: the shipped ``_peel_bit(x, k)`` == (x >> k) & 1 for
        EVERY x in [0, 2^16) and every k in 0..width-1 (2^16 x 32 evaluations, fp32
        tensors exactly as the machine passes them: ``_fold16`` halves).
    (Z) Z3 via code: the shipped ``forward`` runs on symtorch values with a, b given by
        16 free bit variables each (a = sum a_k 2^k); ``_peel_bit`` is replaced by lemma
        (P) (returns the bit variable, 0 for k >= 16), SiLU by U-GATE.  Every fp32 op of
        the per-bit cell and of the place-value recombination discharges an exactness
        obligation; result == sum_k op(a_k, b_k) 2^k for all 2^32 (a, b) per op.
    (The earlier undecomposed form asked Z3 to reason about floor(a / 2^k) over 32
    rounds and returned unknown, which proof_units reported as REFUTED.)"""
    VF = p32["vm_fullisa"]
    real_cell = VF.BitSerialBitwise(32, torch.float32)
    width = real_cell.width
    # ---- (P) the peel lemma, exhaustive on the real code ----
    x = torch.arange(1 << 16, dtype=torch.float32)
    xi = torch.arange(1 << 16, dtype=torch.int64)
    peel_bad = 0
    for k in range(width):
        got = VF.BitSerialBitwise._peel_bit(x, k)
        peel_bad += int(got.dtype != torch.float32)
        peel_bad += int((got.to(torch.int64) != ((xi >> k) & 1)).sum())
        peel_bad += int((got != got.round()).sum())
    peel_ok = peel_bad == 0
    cell = VF.BitSerialBitwise.__new__(VF.BitSerialBitwise)
    for k, val in (("width", width), ("use_swiglu_product", real_cell.use_swiglu_product)):
        object.__setattr__(cell, k, val)
    assert real_cell.use_swiglu_product is True
    ok, nob, fails = peel_ok, 0, []
    orig_peel = VF.BitSerialBitwise.__dict__["_peel_bit"]
    for name, tt in (("OR", lambda x, y: z3.If(z3.Or(x == 1, y == 1), 1, 0)),
                     ("AND", lambda x, y: z3.If(z3.And(x == 1, y == 1), 1, 0)),
                     ("XOR", lambda x, y: z3.If(x != y, 1, 0))):
        with Sess(24, f"U-BIT32/{name}") as ctx:
            abits = [z3.Int(f"a_{k}") for k in range(16)]
            bbits = [z3.Int(f"b_{k}") for k in range(16)]
            for v in abits + bbits:
                ctx.assume(z3.Or(v == 0, v == 1))
            A = SymT(z3.Sum([abits[k] * (1 << k) for k in range(16)]), what="a")
            Bv = SymT(z3.Sum([bbits[k] * (1 << k) for k in range(16)]), what="b")
            peel_calls = []

            def peel(xx, k):
                """Lemma U-PEEL (exhausted above): bit k of the 16-bit operand."""
                ctx.use("U-PEEL")
                bits = abits if xx is A else bbits if xx is Bv else None
                assert bits is not None, "peel called on a value that is not an operand"
                peel_calls.append(k)
                return SymT(bits[k] if k < 16 else z3.IntVal(0), 0, what="bit")

            def silu(xx):
                """Lemma U-GATE: silu(+-4096*bit) == max(x, 0) exactly."""
                e = xx.int_expr()
                assert ctx.valid(z3.Or(e == 0, e == 4096, e == -4096)), "silu outside the exhausted table"
                return SymT(z3.If(e > 0, e, 0), 0, what="silu")
            # per-round cut: the shipped _bit_op output r_k is proven == op(a_k, b_k) in {0,1}
            # (a 2-variable query), then handed on as a fresh 0/1 variable t_k, so the
            # recombination (out + r_k * 2^k, shipped code) is checked as the linear identity
            # out == sum_k t_k 2^k (Z3 cannot see the 16-term ite sum directly: unknown).
            orig_bit_op = VF.BitSerialBitwise.__dict__["_bit_op"]
            tvars, round_ok = [], []

            def bit_op(self_, op_, ak, bk):
                rk = orig_bit_op(self_, op_, ak, bk)
                kk = len(tvars)
                abit, bbit = ak.int_expr(), bk.int_expr()
                round_ok.append(ctx.valid(rk.int_expr() == tt(abit, bbit)) and
                                ctx.valid(z3.Or(rk.int_expr() == 0, rk.int_expr() == 1)))
                ttv = z3.simplify(tt(abit, bbit))
                if z3.is_int_value(ttv):            # rounds k >= 16: both bits are the constant 0
                    tvars.append((ttv, abit, bbit))
                    return SymT(ttv, 0, what="bit-op")
                t = z3.Int(f"t_{kk}")
                ctx.assume(z3.Or(t == 0, t == 1))
                tvars.append((t, abit, bbit))
                return SymT(t, 0, what="bit-op")
            st.FAKE.nn.functional.silu = staticmethod(silu)
            setattr(VF.BitSerialBitwise, "_peel_bit", staticmethod(peel))
            setattr(VF.BitSerialBitwise, "_bit_op", bit_op)
            try:
                with st.patched(VF):
                    r = VF.BitSerialBitwise.forward(cell, A, Bv, name)
            finally:
                st.FAKE.nn.functional.silu = staticmethod(st._Functional.silu)
                setattr(VF.BitSerialBitwise, "_peel_bit", orig_peel)
                setattr(VF.BitSerialBitwise, "_bit_op", orig_bit_op)
            rounds_ok = (sorted(peel_calls) == sorted(list(range(width)) * 2) and len(tvars) == width
                         and all(round_ok))
            # round k (in call order) used bits (a_k, b_k) (0 for k >= 16)
            rounds_ok = rounds_ok and all(
                z3.eq(z3.simplify(ab), z3.simplify(abits[k] if k < 16 else z3.IntVal(0))) and
                z3.eq(z3.simplify(bb), z3.simplify(bbits[k] if k < 16 else z3.IntVal(0)))
                for k, (_, ab, bb) in enumerate(tvars))
            recomb = z3.Sum([t * (1 << k) for k, (t, _, _) in enumerate(tvars)])
            c = rounds_ok and ctx.valid(r.int_expr() == recomb) and not ctx.failures and ctx.satisfiable()
            ok = ok and c
            nob += ctx.n_oblig
            if not c:
                fails.append((name, rounds_ok, ctx.failures[:2]))
    return record("U-BIT32", ok, ops="OR AND XOR", obligations=nob, failures=fails,
                  peel_cases=(1 << 16) * width, peel_mismatches=peel_bad,
                  statement="BitSerialBitwise.forward(a,b,op) == sum_k op(a_k,b_k) 2^k for ALL a,b in [0,65536) "
                            "(round k: shipped _bit_op output == op(a_k,b_k) in {0,1}; recombination == "
                            "sum_k r_k 2^k exactly)",
                  method="EXH real torch fp32 for the per-round bit peel (U-PEEL, all 2^16 x 32) + Z3 via "
                         "shipped BitSerialBitwise.forward over 16+16 free bits (32 bit-rounds, every fp32 op "
                         "exactness-checked) + U-GATE")


# --------------------------------------------------------------------------- #
def u_fetch(p64, p32):
    VR, isa = p64["vm_runtime"], p64["isa"]
    FL = p32["fp32_limb"]
    imms = [0, 1, 255, 65535, 65536, M32, -1, -4, (1 << 31), 0x12345678]
    bad = n = 0
    for ncode in range(1, 6):
        for imm_set in itertools.islice(itertools.product(imms, repeat=ncode), 0, 400):
            code = [isa.Instr(op, imm) for op, imm in zip(range(7, 7 + ncode), imm_set)]
            cam = VR.CodeCAM(code, "cpu", dtype=torch.float64)
            vm = FL.Fp32LimbFullISAVM.__new__(FL.Fp32LimbFullISAVM)
            vm.device, vm.B, vm.n_code = torch.device("cpu"), 1, ncode
            vm.code_op = torch.tensor([float(c.op) for c in code], dtype=torch.float32)
            ii = [int(c.imm) & M32 for c in code]
            vm.code_imm_hi = torch.tensor([float(v >> 16) for v in ii], dtype=torch.float32)
            vm.code_imm_lo = torch.tensor([float(v & 0xFFFF) for v in ii], dtype=torch.float32)
            for pc in list(range(-3, ncode + 3)) + [M32, W32, (1 << 40)]:
                inr = 0 <= pc < ncode
                op, imm, r = cam.fetch(torch.tensor([float(pc)], dtype=torch.float64))
                n += 1
                if int(r.item()) != int(inr):
                    bad += 1
                if inr and (int(op.item()) != code[pc].op or int(imm.item()) != code[pc].imm & M32):
                    bad += 1
                if 0 <= pc < W32:
                    vm.PChi = torch.tensor([float(pc >> 16)], dtype=torch.float32)
                    vm.PClo = torch.tensor([float(pc & 0xFFFF)], dtype=torch.float32)
                    op, ih, il, r = vm._fetch()
                    n += 1
                    if int(r.item()) != int(inr):
                        bad += 1
                    if inr and (int(op.item()) != code[pc].op or
                                int(ih.item()) * 65536 + int(il.item()) != code[pc].imm & M32):
                        bad += 1
    return record("U-FETCH", bad == 0, checks=n, mismatches=bad,
                  method="EXH real code, code length 1..5 x boundary immediates x in/out-of-range PCs "
                         "(parametric in n by inspection: one clamp + one table index)")


def u_cam(p64, p32, maxlen=6):
    FW, FL = p64["fp64_whole"], p32["fp32_limb"]
    addrs64 = [0.0, 4.0, -4.0, float(M32 - 3), float(W32 + 4)]      # -4 ≡ 2^32-4 ; 2^32+4 ≡ 4
    vals = [1, M32]
    ops = [("w", a, v, act) for a in range(len(addrs64)) for v in vals for act in (1.0, 0.0)] + \
          [("r", a) for a in range(len(addrs64))]
    bad = n = 0
    import random
    rng = random.Random(0)

    def run(seq):
        nonlocal bad, n
        c64 = FW.SortedWholeCAMMemory(1, "cpu")
        c32 = FL.HalfLimbCAMMemory(1, "cpu")
        model = {}
        T = lambda x, dt: torch.tensor([float(x)], dtype=dt)      # noqa: E731
        for o in seq:
            a = addrs64[o[1]]
            key = int(a) & M32
            if o[0] == "w":
                c64.write(T(a, torch.float64), T(o[2], torch.float64), T(o[3], torch.float64))
                c32.write(T(key >> 16, torch.float32), T(key & 0xFFFF, torch.float32),
                          T(o[2] >> 16, torch.float32), T(o[2] & 0xFFFF, torch.float32),
                          T(o[3], torch.float32))
                if o[3] > 0.5:
                    model[key] = o[2]
            else:
                want = model.get(key, 0)
                g64 = int(c64.read(T(a, torch.float64)).item())
                h, l = c32.read(T(key >> 16, torch.float32), T(key & 0xFFFF, torch.float32))
                g32 = int(h.item()) * 65536 + int(l.item())
                n += 2
                bad += (g64 != want) + (g32 != want)
    # every sequence up to length 4 over the full op alphabet, then longer random ones
    for Ln in range(1, 4):
        for seq in itertools.product(ops, repeat=Ln):
            if seq[-1][0] == "r":
                run(seq)
    for _ in range(20000):
        run([rng.choice(ops) for _ in range(rng.randint(4, 24))])
    return record("U-CAM", bad == 0, reads_checked=n, mismatches=bad,
                  method="EXH real classes: every op sequence of length <= 3 over 25 ops (5 addresses incl. "
                         "negative / >= 2^32 aliases, inactive writes) + 20,000 random logs (BATTERY part) "
                         "+ the inductive invariant argument in the doc")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--json", default=os.path.join(HERE, "results", "proof_units.json"))
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    p64, p32 = PS.load_packages()
    T0 = time.time()
    table = [("U-POW2", lambda: u_pow2(p64, p32)), ("U-GATE", lambda: u_gate(p64, p32)),
             ("U-ALG", u_alg), ("U-BRIDGE", u_bridge), ("U-MASK", lambda: u_mask(p64)),
             ("U-SHIFT64", lambda: u_shift64(p64)), ("U-MUL64", lambda: u_mul64(p64)),
             ("U-BIT64", lambda: u_bit64(p64)), ("U-MUL32", lambda: u_mul32(p32)),
             ("U-DIV32", lambda: u_div32(p32)), ("U-SHR32", lambda: u_shr32(p32)),
             ("U-BIT32", lambda: u_bit32(p32)), ("U-FETCH", lambda: u_fetch(p64, p32)),
             ("U-CAM", lambda: u_cam(p64, p32))]
    only = set(args.only.split(",")) if args.only else None
    allok = True
    for name, fn in table:
        if only and name not in only:
            continue
        t = time.time()
        try:
            ok = fn()
        except Exception as e:
            import traceback
            ok = record(name, False, error=f"{type(e).__name__}: {e}",
                        trace=traceback.format_exc()[-1200:])
            print(OUT[name]["trace"])
            st.set_ctx(None)
        OUT[name]["wall_s"] = round(time.time() - t, 1)
        allok = allok and ok
    OUT["meta"] = {"all_ok": allok, "wall_s": round(time.time() - T0, 1),
                   "torch": torch.__version__, "z3": z3.get_version_string(),
                   "packages": {"fp64": PS.FP64_PKG, "fp32": PS.FP32_PKG}}
    if True:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(OUT, f, indent=1, default=str)
    print(f"\nALL {'PASS' if allok else 'FAIL'}  wall {OUT['meta']['wall_s']}s")
    names = [n for n, _ in table if not only or n in only]
    failed = [n for n in names if not OUT.get(n, {}).get("ok")]
    bounded = [n for n in names if n in ("U-CAM", "U-FETCH")]
    if failed:
        print(f"PROOF_RESULT: REFUTED unit lemmas failed: {failed}")
    elif bounded:
        print(f"PROOF_RESULT: INCONCLUSIVE all of {names} pass, but {bounded} are bounded-exhaustive/"
              f"battery checks (not full-domain); the full-domain lemmas among them are proven")
    else:
        print(f"PROOF_RESULT: PROVEN unit lemmas {names} against the shipped package code")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
