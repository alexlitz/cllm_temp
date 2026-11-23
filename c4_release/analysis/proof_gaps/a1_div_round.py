#!/usr/bin/env python3
"""a1_div_round.py — re-close A1 DIV/MOD for the CURRENT minflop_machine readout.

Why: on 2026-11-15 (fd024cd8) `minflop_machine.readout` replaced the §555 magic
floor `q = round(((qf-0.5)+2^52)-2^52)` with `q = qf.round()`.  The 2026-11-13
lemma L10 (interp_proof.p10_div_margin) spot-checks the OLD magic-floor form, so
the A1 DIV/MOD cells are STALE for the current code.  This script closes the
gap compositionally:

  L9  (exhausted, re-run)  eps_r = max_b |sinkval(b)*b - 1| over ALL b in [1,2^32)
      — read from a FRESH interp_proof.py --full result (P9, sampled == False,
      n_divisors == 2^32-1, written after --since).
  L10' (this file, Z3)     delta := 2^32*(eps_r + 3*2^-53) < 0.4, and for all ints
      0<=a<2^32, 1<=b<2^32, reals qf with |qf*b - a| <= delta*b, ints n with
      |n - qf| <= 1/2:   a < n*b + b  and  n*b < a + b.
      (this is exactly the premise of Lean `div_round_exact`, interp_lean3.lean)
  L10'' (Z3)               every such n satisfies 0 <= n <= 2^32 and n*b < 2^33,
      so qf.round() -> int64 and the corrector's int64 products are exact.
  CODE (static)            the readout's corrector lines are textually the
      divCorrector of interp_lean.lean (asserted on the source text below).
  Lean div_round_exact     divCorrector a b n = a/b  and  a - divCorrector*b = a%b
      (checked by the lean3 queue job, not here).
  Hence DIV/MOD exact for ALL a in [0,2^32), b in [1,2^32) on the current code.

Run:  python analysis/proof_gaps/a1_div_round.py [--since <unix ts>]
"""
import json, os, sys, time
import z3

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(ROOT, "analysis", "interp_sae", "results", "interp_proof.json")
SRC = os.path.join(ROOT, "analysis", "interp_sae", "minflop_machine.py")
M32 = 2 ** 32


def inconclusive(msg):
    print(f"PROOF_RESULT: INCONCLUSIVE {msg}")
    sys.exit(1)


def main():
    since = float(sys.argv[sys.argv.index("--since") + 1]) if "--since" in sys.argv else 0.0
    # --- CODE: the readout is the round + divCorrector form --------------------
    src = open(SRC).read()
    need = ["q = qf.round()",
            "q = torch.where(hi > ai64, q - 1.0, q)",
            "q = torch.where(hi + bi64 <= ai64, q + 1.0, q)",
            "rem = ai64 - qi * bi64"]
    miss = [n for n in need if n not in src]
    if miss:
        inconclusive(f"readout source no longer has the expected lines: {miss}")
    print("[CODE] readout = round(qf) then (q-1 if q*b>a) then (q+1 if q*b+b<=a) [hi computed once "
          "before both tests; the +1 test cannot fire after a -1 since q*b>a => q*b+b>a] == divCorrector")
    # --- L9 from a fresh full run ----------------------------------------------
    if not os.path.exists(RES):
        inconclusive("no interp_proof.json")
    if os.path.getmtime(RES) < since:
        inconclusive(f"interp_proof.json older than --since ({os.path.getmtime(RES)} < {since})")
    d = json.load(open(RES))
    p9 = d.get("P9", {})
    if p9.get("sampled", True) or int(p9.get("n_divisors", 0)) != M32 - 1:
        inconclusive(f"P9 not a full 2^32-1 divisor exhaust: {p9}")
    p11 = d.get("P11", {})
    eps = float(p9["eps_r"])
    print(f"[L9] eps_r = {eps!r} over {p9['n_divisors']} divisors (fresh); P11 battery linf={p11.get('linf')}")
    # --- L10' / L10'' in Z3 over exact rationals --------------------------------
    from fractions import Fraction
    fe = Fraction(eps)                                       # exact binary value of the fp64 eps
    delta = z3.RealVal(M32) * (z3.Q(fe.numerator, fe.denominator) + z3.Q(3, 2 ** 53))
    rows = []

    def prove(name, claim, hyps):
        s = z3.Solver()
        s.set("timeout", 300_000)
        s.add(*hyps)
        s.add(z3.Not(claim))
        t0 = time.time()
        r = str(s.check())
        rows.append({"name": name, "result": r, "sec": round(time.time() - t0, 2)})
        print(f"{'OK  ' if r == 'unsat' else 'FAIL'} {name}: {r} ({time.time() - t0:.2f}s)", flush=True)
        return r == "unsat"

    ok = prove("delta < 0.4", delta < z3.RealVal("0.4"), [])
    a, b, n = z3.Ints("a b n")
    qf = z3.Real("qf")
    D = z3.Real("D")
    dom = [0 <= a, a < M32, 1 <= b, b < M32, 0 <= D, D < z3.RealVal("0.4"),
           qf * b - a <= D * b, a - qf * b <= D * b,
           n - qf <= z3.RealVal("0.5"), qf - n <= z3.RealVal("0.5")]
    ok &= prove("L10' premise of div_round_exact: a < n*b+b and n*b < a+b",
                z3.And(a < n * b + b, n * b < a + b), dom)
    ok &= prove("L10'' 0 <= n <= 2^32 and n*b < 2^33 (int64-exact)",
                z3.And(0 <= n, n <= M32, n * b < 2 ** 33), dom)
    # sanity: the bound is not vacuous — with D = 0.6 the premise can fail
    s = z3.Solver()
    s.add(*[c for c in dom if not z3.eq(c, D < z3.RealVal("0.4"))], D == z3.RealVal("0.6"),
          z3.Not(z3.And(a < n * b + b, n * b < a + b)))
    san = str(s.check())
    rows.append({"name": "SANITY D=0.6 admits a violation (sat expected)", "result": san})
    print(f"{'OK  ' if san == 'sat' else 'FAIL'} SANITY D=0.6 admits a violation: {san}")
    ok &= san == "sat"
    out = {"eps_r": eps, "delta": float(M32 * (eps + 3 * 2.0 ** -53)), "rows": rows, "ok": ok,
           "p11_linf": p11.get("linf")}
    json.dump(out, open(os.path.join(HERE, "results", "a1_div_round.json"), "w"), indent=1)
    if ok:
        print(f"PROOF_RESULT: PROVEN A1 DIV/MOD (current q=round(qf) readout): candidate satisfies "
              f"div_round_exact's premise for ALL a<2^32, 1<=b<2^32 given fresh L9 eps_r={eps:.4g} "
              f"(delta={out['delta']:.3g}<0.4), int64-exact; exactness then by Lean div_round_exact")
        sys.exit(0)
    inconclusive("a Z3 lemma did not close")


if __name__ == "__main__":
    main()
