#!/usr/bin/env python3
r"""proof_step_trained.py — the composed-step theorem of
analysis/proof_minparam_step/proof_step.py, run on the TRAINED twin machine.
*[draft — AI-written, pending review]*

Same theorem, same reference (the shipped ``ref_trace_compiler_abi`` loop body,
AST-extracted), same symbolic execution (symtorch: every fp op exact), same
coverage check — but the machine is ``twin.make_trained_vm_class(theta, mask)``:
its decode, framing scalars, lanes and commit mux all come from the trained
theta.  The trained unit producers enter as lemmas (proven separately by
check_units_trained.py on the same theta):

    DEC   _decode            -> one-hot of the fetched opcode
    ADD   add32(v, x[, sub]) -> (v +- x) mod 2^32
    CMP   cmp6 / eqz_gate    -> the 6 signed predicates / (AX == 0)
    BIT   bitwise32          -> OR / AND / XOR
    SHIFT shift2             -> (proven in Z3 directly on twin.shift2; here stubbed)
    MUL   mul32              -> a*b mod 2^32
    DIV   divmod32           -> (v // d, v % d), (0,0) at d == 0
    CAM   memory read        -> the abstract memory M (Mem64Stub, as the shipped proof)
The commit mux is executed symbolically with the trained routing coefficients.
I/O opcodes (30..33) run the shipped intercept and are not re-proven here (the
shipped proof covers them); opcodes 34..37 are reference intrinsics the shipped
theorem also excludes (witness X1); the claim is for the 32 opcodes 0..29, 38, 39.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import z3

HERE = os.path.dirname(os.path.abspath(__file__))
PROOF = os.path.abspath(os.path.join(HERE, "..", "..", "analysis", "proof_minparam_step"))
sys.path.insert(0, HERE)
sys.path.insert(0, PROOF)
import proof_step as PS  # noqa: E402
import symtorch as st  # noqa: E402
from symtorch import SymT, SymB, F_MUL, F_DIV, F_MOD, F_SHL, F_SAR, F_AND, F_OR, F_XOR  # noqa: E402
import twin as T  # noqa: E402

W32, M32 = 1 << 32, (1 << 32) - 1


def make_maker(VM, theta_f, rmask):
    def make(pk, ctx, state, op, imm, in_range, halted):
        isa = pk["isa"]
        vm = VM.__new__(VM)
        vm.device, vm.B, vm.mask, vm.dtype = "cpu", 1, M32, st.FAKE.float64
        vm.PC, vm.SP = SymT(state["PC"], what="PC"), SymT(state["SP"], what="SP")
        vm.BP, vm.AX = SymT(state["BP"], what="BP"), SymT(state["AX"], what="AX")
        vm.halted = SymB(halted)
        vm.mem = PS.Mem64Stub(state["M"], ctx)
        vm.syscalls_hit = set()

        class Code:
            def fetch(self, pc):
                ctx.use("FETCH64")
                pc.int_expr()
                return SymT(op), SymT(imm, what="imm"), SymT(1 if in_range else 0)
        vm.code = Code()

        def u32(*xs):
            out = []
            for x in xs:
                e = x.int_expr()
                if not ctx.valid(z3.And(e >= 0, e < W32)):
                    ctx.failures.append({"kind": "lemma-precondition", "expr": str(e)[:200]})
                out.append(e)
            return out

        # --- lemma stubs for the trained units (module-level names in twin) ---
        def add32(th, v, x, sub=False):
            ctx.use("T-ADD")
            v, x = u32(v, x)
            return SymT((v - x) % W32 if sub else (v + x) % W32)

        def cmp6(th, v, ax):
            ctx.use("T-CMP")
            v, a = u32(v, ax)
            vs = z3.If(v >= (1 << 31), v - W32, v)
            as_ = z3.If(a >= (1 << 31), a - W32, a)
            b = lambda c: SymT(z3.If(c, 1, 0))  # noqa: E731
            return [b(vs == as_), b(vs != as_), b(vs < as_), b(vs > as_), b(vs <= as_), b(vs >= as_)]

        def eqz_gate(th, x):
            ctx.use("T-CMP")
            (a,) = u32(x)
            return SymB(a == 0)

        def bitwise32(th, a, b):
            ctx.use("T-BIT")
            a, b = u32(a, b)
            return [SymT(F_OR(a, b) % W32), SymT(F_AND(a, b) % W32), SymT(F_XOR(a, b) % W32)]

        def shift2(th, v, n):
            ctx.use("T-SHIFT")
            v, n = u32(v, n)
            vs = z3.If(v >= (1 << 31), v - W32, v)
            return (SymT(z3.If(n < 32, F_SHL(v, n) % W32, 0)),
                    SymT(z3.If(n < 32, F_SAR(vs, n) % W32, z3.If(vs < 0, M32, 0))))

        def mul32(th, a, b):
            ctx.use("T-MUL")
            a, b = u32(a, b)
            return SymT(F_MUL(a, b) % W32)

        def divmod32(th, v, d):
            ctx.use("T-DIV")
            v, d = u32(v, d)
            return (SymT(z3.If(d == 0, 0, F_DIV(v, d) % W32)),
                    SymT(z3.If(d == 0, 0, F_MOD(v, d) % W32)))

        stubs = dict(add32=add32, cmp6=cmp6, eqz_gate=eqz_gate, bitwise32=bitwise32,
                     shift2=shift2, mul32=mul32, divmod32=divmod32)

        def _decode(op_f):
            ctx.use("T-DEC")
            return int(op)

        def _is_halt(k):
            return SymB(z3.BoolVal(k == isa.HALT))

        def _commit(k, lanes):
            out = {}
            for c in T.CHANNELS:
                R = np.asarray(theta_f[f"route.{c}"]) * (rmask[f"route.{c}"] if rmask else 1.0)
                acc = None
                for l, coef in enumerate(R[k]):
                    if coef == 0.0:
                        continue
                    term = lanes[c][l] if coef == 1.0 else lanes[c][l] * float(coef)
                    acc = term if acc is None else acc + term
                out[c] = acc if acc is not None else SymT(0)
            return out
        vm._decode, vm._is_halt, vm._commit = _decode, _is_halt, _commit
        vm._rd = lambda addr: vm.mem.read(addr) * float(theta_f["cam.wv"])

        orig_step = vm.step

        def step():
            saved = {k: getattr(T, k) for k in stubs}
            for k, f in stubs.items():
                setattr(T, k, f)
            try:
                with st.patched(T):
                    return orig_step()
            finally:
                for k, f in saved.items():
                    setattr(T, k, f)
        vm.step = step
        return vm
    return make


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--theta", required=True)
    ap.add_argument("--ops", default="")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    rep = json.load(open(args.theta))
    theta = {k: np.asarray(v) for k, v in rep["theta"].items()}
    mask = None
    if rep.get("arm", "masked") == "masked":
        mask = {k: np.asarray(v) for k, v in
                json.load(open(os.path.join(HERE, "results", "route_mask.json"))).items()}
    p64, _p32 = PS.load_packages()
    VM = T.make_trained_vm_class(theta, mask)
    if not VM.CAM_CELL_OK:
        print("PROOF_RESULT: REFUTED CAM match cell not equal to full-match on its domain")
        return 1
    PS.make_fp64_vm = make_maker(VM, theta, mask)
    body, _cond = PS.build_ref_body(p64["abi"])
    ops = [int(x) for x in args.ops.split(",")] if args.ops else \
        [k for k in range(40) if k not in T.IO_OPS and k not in PS.LIB_INTRINSIC_OPS]
    t0 = time.time()
    results = []
    for op in ops:
        for in_range in (True, False):
            for halted in (False, True):
                try:
                    r = PS.prove_case("fp64", p64, body, op, in_range, halted)
                except Exception as e:          # a non-integer / non-exact value = a failed case
                    st.set_ctx(None)
                    r = dict(ok=False, name=str(op), checks={}, failures=[repr(e)[:300]],
                             exactness_obligations=0)
                results.append(r)
                if not r["ok"]:
                    bad = {k: v for k, v in r["checks"].items() if v is False}
                    print("FAIL", r["name"], in_range, halted, list(bad)[:6], r["failures"][:2],
                          flush=True)
        print(f"op {op} done ({time.time() - t0:.0f}s)", flush=True)
    ok = all(r["ok"] for r in results)
    summ = dict(cases=len(results), ok=sum(r["ok"] for r in results),
                obligations=sum(r["exactness_obligations"] for r in results),
                wall_s=round(time.time() - t0, 1), theta=os.path.basename(args.theta))
    if args.json:
        json.dump(dict(summary=summ, results=results), open(args.json, "w"), indent=1, default=str)
    print(json.dumps(summ))
    tag = f"trained twin {os.path.basename(args.theta)} ops {ops[0]}..{ops[-1]} ({len(ops)} ops)"
    if ok:
        print(f"PROOF_RESULT: PROVEN {tag}: {summ['cases']}/{summ['cases']} cases, "
              f"{summ['obligations']} exactness obligations, modulo unit lemmas T-*")
        return 0
    print(f"PROOF_RESULT: REFUTED {tag}: {summ['ok']}/{summ['cases']} cases")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
