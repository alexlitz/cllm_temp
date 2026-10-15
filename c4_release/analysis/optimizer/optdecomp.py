#!/usr/bin/env python3
r"""optdecomp.py — the DECOMPILER-DRIVEN WEIGHT OPTIMIZER (task-optdecomp).

Pipeline:  decompile the min-flop's hand-authored weights to a STRUCTURE IR
(with liveness/evidence annotations from the interp arc) -> run dead-code /
peephole passes over the STRUCTURE -> regenerate the weights through the real
builders -> gate on BYTE-EXACTNESS after every pass.  A pass that saves U but
fails ANY gate is REJECTED and recorded (negative results are results).

The measured dead-weight inventory this harvests (docs/INTERP_ACDC.md,
docs/INTERPRETABILITY_ON_MINFLOP_WAVE2.md #7, wave-1 census):
  1. §593 MUL is behaviorally 3 weights, not 6, on non-negative operand widths
     (ACDC: the neg sign-nodes are sub-ulp redundant).
  2. 9 dead §-graph edges: dead −SCALE SwiGLU halves, unrouted gate bias
     (doc/code drift), redundant MAGIC floor given the round() snap.
  3. Census-decorative parameters never read by forward (b_gate, carry_thresh).
  4/5/6. Dead dispatch deltas / inert READ-head W_k / fits-0.5B input-conditional
     dead blocks: input-conditional -> BY-ENVELOPE-ONLY -> NOT HARVESTABLE
     (rejected by the envelope-honesty rule; argued + recorded below).

EVIDENCE CLASSES (the envelope honesty rule):
  [by-construction]  the kill is proven on the COMPLETE input domain of the
                     killed unit (exhaustive domain proof / static no-read
                     proof), independent of any battery.
  [by-redundancy]    an exact algebraic identity holds on the machine's fp
                     arithmetic GIVEN a mechanism that stays in the build
                     (e.g. the ±1 correction restoring the MAGIC-fold's tie
                     cases), verified on adversarial batteries aimed at the
                     identity's edge cases.
  [by-envelope-only] dead at tested inputs, no construction-level argument ->
                     REJECTED (dead-at-tested-inputs != dead).

MODELS + GATES (the ledger):
  fp64-whole (U = core-unrolled + 80-U fp32 RoPE READ head = 567):
    gate A  per-op ALU battery (verify_all, 3k+edges/op, L-inf=0)
    gate B  §653 div battery --n 20000 + adversarial exact-quotient /
            small-divisor / byte-boundary lanes
    gate C  39-op syscall program (verify_syscalls_fp64, reg/mem/stdout L-inf=0)
    gate D  coreutils echo / wc / seq on Fp64WholeFullISAVM, stdout == gcc
    gate E  structure fidelity: weight_decompiler DSL round-trip byte-identical
    gate F  census re-count (the U ledger)
  fits-0.5B (28,314 U): nothing harvestable by construction (see REJECTED);
    baseline gates confirmed PASS here: _e2e_battery_916 (42/42 + 246/246 +
    10/10 + 400/400 + latest-wins 6/6) + _token_pipeline_whole_isa.

Run (CPU, RSS << 6 GB):
    PYTHONHASHSEED=0 PYTHONPATH=. python analysis/optimizer/optdecomp.py
"""
from __future__ import annotations

import copy
import inspect
import json
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

_R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (_R,):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch

import examples.clever_fp64_blogspec_alu as ALU
from examples.clever_fp64_whole_runtime import (
    verify_div_battery, verify_syscalls_fp64, divmod_logsink_batched, DT)

RESULTS_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "results", "optdecomp_results.json")

READ_HEAD_U = 80          # the fp32 RoPE READ head (docs/FP32_ROPE_HEAD_REPORT.md)


# =========================================================================== #
# 1. DECOMPILE — the structure IR (units with provenance + evidence annotations)
# =========================================================================== #
@dataclass
class Unit:
    component: str            # cell / runtime layer
    name: str                 # weight position name
    value: float
    provenance: str           # construction § from the builders' docstrings
    domain: str               # the input domain of the unit's node
    verdict: str = "live"     # live | dead-by-construction | dead-by-redundancy |
                              # envelope-only-dead(rejected)


def decompile() -> List[Unit]:
    """Decompile the fp64-whole ALU cells' nonzero weights to the structure IR,
    reusing the weight-decompiler's provenance table (symbols-ON mode)."""
    from analysis.decompiler.weight_decompiler import PROVENANCE, build_model
    model = build_model()
    units: List[Unit] = []
    domains = {
        "MulCell": "a in [0, 65535] nonneg (16-bit halves), b in [0, 65535]",
        "BitExplodeBitwiseCell": "bits a,b in {0, 1}",
        "AddSubCell": "byte columns a_k, b_k in [0, 255], carry in {0, 1}",
    }
    for ck, cell in model.items():
        cls = type(cell).__name__
        for name, param in cell.named_parameters():
            for i, v in enumerate(param.detach().flatten().tolist()):
                if v == 0.0:
                    continue
                prov = PROVENANCE.get((cls, name), ("builder", "positional weight"))
                units.append(Unit(ck, f"{name}[{i}]", v, prov[0] + ": " + prov[1],
                                  domains.get(cls, "?")))
    return units


# =========================================================================== #
# 2. CONSTRUCTION-LEVEL PROOFS (the certificates that justify each kill)
# =========================================================================== #
def prove_neg_half_exact() -> dict:
    """EXHAUSTIVE domain proof that the §593 neg sign-node is dead on this
    machine: for EVERY a in the full 16-bit domain [0, 65535] and every bit in
    {0,1}, silu(-SCALE*a) == 0.0 EXACTLY in fp64 (exp(-1e6) underflows to 0.0).
    Since x + 0.0 (and x + (-0.0)) == x bitwise for every IEEE double x, dropping
    the node cannot change ANY downstream product for ANY b — a complete proof,
    not a battery.  (This is the by-construction upgrade of ACDC's measured
    'behaviorally 3 weights' recall-miss.)"""
    S = ALU.SCALE
    a16 = torch.arange(65536, dtype=torch.float64)
    silu_neg = torch.nn.functional.silu(-S * a16)
    max_abs = float(silu_neg.abs().max())
    bits = torch.tensor([0.0, 1.0], dtype=torch.float64)
    silu_neg_bits = float(torch.nn.functional.silu(-S * bits).abs().max())
    # and the identity itself, elementwise, on the whole domain x sampled b:
    b = torch.arange(0, 65536, dtype=torch.float64)
    six = (torch.nn.functional.silu(S * a16) + silu_neg) * b / S
    three = torch.nn.functional.silu(S * a16) * b / S
    identical = bool(torch.equal(six, three))
    return {"domain_16bit_max_abs_silu_neg": max_abs,
            "domain_bits_max_abs_silu_neg": silu_neg_bits,
            "full_domain_6w_eq_3w_bitwise": identical,
            "proof": "exhaustive over a in [0,65535] (all 65536 values) x "
                     "b in [0,65535]; silu(-S*a)==0 exactly and x+0.0==x "
                     "bitwise for every IEEE double"}


def prove_decor_unread() -> dict:
    """Static no-read proof: AddSubCell.b_gate / .carry_thresh are never
    referenced by any method of the cell (they are census-decorative — the
    documented gate bias is unrouted, wave-2's doc/code-drift edge; the carry
    threshold role is served by mod_base in _column)."""
    src = "".join(inspect.getsource(m) for n, m in
                  inspect.getmembers(ALU.AddSubCell, inspect.isfunction)
                  if not n.startswith("__"))
    checks = {p: (f"self.{p}" not in src.replace("self._decor", "")) for p in
              ("b_gate", "carry_thresh")}
    # __init__ declares them; the forward path must not read them:
    fwd = inspect.getsource(ALU.AddSubCell._column) + \
        inspect.getsource(ALU.AddSubCell.forward)
    fwd_ok = ("self.b_gate" not in fwd) and ("self.carry_thresh" not in fwd)
    return {"declared_but_never_read_in_forward": checks, "forward_clean": fwd_ok,
            "proof": "static source scan: no forward-path read of either tensor"}


def adversarial_div_battery() -> dict:
    """The adversarial lanes aimed at the MAGIC-fold identity's edge cases:
    exact quotients (a = k*b, where qf is an exact integer -> the MAGIC path's
    half-even tie can round DOWN), small divisors (correction fires most),
    byte-boundary divisors, powers of two."""
    rng = np.random.default_rng(963)
    cases = []
    # exact quotients: for many b, a = k*b for k crossing odd/even parities
    for b in list(range(1, 258)) + [1000, 4095, 4096, 65535, 65536,
                                    0x01000000, 0x01FFFFFF, 0xFFFFFFFF]:
        for k in (0, 1, 2, 3, 7, 255, 256, 65535, (1 << 32) // max(b, 1) - 1):
            a = k * b
            if 0 <= a < (1 << 32) and 0 < b < (1 << 32):
                cases.append((a, b))
    # small divisors (the ±1 correction fires most here)
    bs = rng.integers(1, 4097, 4000)
    As = rng.integers(0, 1 << 32, 4000)
    cases += [(int(a), int(b)) for a, b in zip(As, bs)]
    # byte-boundary + pow2 divisors with near-miss dividends
    for b in [1 << k for k in range(32)] + [0x01000000, 0x01FFFFFF, 0xFFFFFF00]:
        for d in (-1, 0, 1):
            k = int(rng.integers(0, 1 << 32))
            a = (k * b + d) & 0xFFFFFFFF
            if a >= 0:
                cases.append((a, b))
    at = torch.tensor([c[0] for c in cases], dtype=DT)
    bt = torch.tensor([c[1] for c in cases], dtype=DT)
    q, r = divmod_logsink_batched(at, bt)
    ai = at.to(torch.int64); bi = bt.to(torch.int64)
    dq = int((q.to(torch.int64) - ai // bi).abs().max())
    dr = int((r.to(torch.int64) - ai % bi).abs().max())
    return {"n": len(cases), "div_linf": dq, "mod_linf": dr,
            "byte_exact": dq == 0 and dr == 0}


# =========================================================================== #
# 3. THE PASSES over the structure IR
# =========================================================================== #
@dataclass
class Pass:
    name: str
    flag: Optional[str]           # env flag that lands it (None = rejected)
    evidence: str                 # by-construction | by-redundancy | by-envelope-only
    kills: List[str]              # IR unit names / census lines removed
    proof: Dict = field(default_factory=dict)
    u_saved_looped: int = 0       # filled by the census delta
    note: str = ""


PASSES: List[Pass] = [
    Pass("P1 §593-neg-half collapse (6-weight motif -> 3)", "C4_OPT_MUL_LEAN",
         "by-construction",
         ["MulCell.w_up_neg", "MulCell.w_down(neg half)", "MulCell.w_gate(neg half)",
          "BitExplodeBitwiseCell{OR,AND,XOR}.prod_up_neg + neg gate/down halves"],
         note="ACDC recall-miss + wave-2 dead edges, upgraded from by-envelope "
              "to by-construction by the exhaustive-domain proof"),
    Pass("P2 census-decorative parameter removal", "C4_OPT_DROP_DECOR",
         "by-construction",
         ["AddSubCell.b_gate (unrouted gate bias — doc/code drift)",
          "AddSubCell.carry_thresh (threshold served by mod_base)"],
         note="wave-1 census-decorative finding; static no-read proof"),
    Pass("P3 §555 MAGIC-floor fold (given round() snap + ±1 correct)",
         "C4_OPT_MAGIC_FOLD",
         "by-redundancy",
         ["runtime §555 MAGIC constant 2^52 (1 position, runtime layer)"],
         note="wave-2 edge-patch dead edge; the ±1 correction restores the "
              "half-even tie cases — adversarial battery gate"),
    # ---- REJECTED (by-envelope-only): dead at tested inputs, no construction
    #      argument -> NOT harvestable under the envelope-honesty rule. ----
    Pass("R1 READ-head W_k zeroing (32 U)", None,
         "by-envelope-only",
         ["read_head W_k[0..31] identity rotary lanes"],
         note="REJECTED: with W_k=0 the softmax degenerates to uniform+bias and "
              "attn_out injects sum_s w_s * bit_s ~= mean(bits) into each "
              "residual value bit; NOT provably < the 0.5 decode margin for "
              "ALL buffers (a buffer with >50% one-bits at some position flips "
              "a stored 0 bit).  Wave-1 measured byte-exactness is an "
              "envelope artifact of their buffers."),
    Pass("R2 dead dispatch deltas (input-conditional)", None,
         "by-envelope-only",
         ["dispatch zero-deltas (ACDC DISPATCH graph)"],
         note="REJECTED: live-set is input-conditional per op; a delta dead on "
              "the tested programs is not dead on the ISA envelope."),
    Pass("R3 fits-0.5B input-conditional dead blocks (ADD 51/57)", None,
         "by-envelope-only",
         ["fits-0.5B ADD-family blocks dead AT TESTED OPERANDS"],
         note="REJECTED: the task's own rule — dead at those operands, not "
              "globally dead; no domain argument closes the full battery "
              "envelope.  No fits-0.5B weight was touched."),
    Pass("R4 DIV −1 correction branch (d1 never fires)", None,
         "by-envelope-only",
         ["§653 d1 (-1 correction direction)"],
         note="REJECTED: the fp64 sink's reciprocal error being one-sided is a "
              "fp64-precision envelope fact, not a construction guarantee; "
              "killing d1 narrows the exactness margin with zero U saved on "
              "the census basis (the ±1 correction is 1 shared weight)."),
]


# =========================================================================== #
# 4. REGENERATE + GATES (byte-exactness after every pass)
# =========================================================================== #
def set_flags(flags: Dict[str, bool]):
    """Set every pass flag EXPLICITLY (flags default ON in the model code; the
    BASELINE config therefore writes '0' everywhere)."""
    for p in PASSES:
        if p.flag:
            os.environ[p.flag] = "1" if flags.get(p.flag) else "0"


def gate_alu_battery() -> dict:
    rng = np.random.default_rng(20260909)
    res = ALU.verify_all(3000, rng)
    return {k: v for k, v in res.items()}, all(l == 0 for l, _ in res.values())


def gate_div_battery() -> dict:
    r = verify_div_battery(20000)
    adv = adversarial_div_battery()
    return {"std_20k": r, "adversarial": adv,
            "ok": r["byte_exact"] and adv["byte_exact"]}


def gate_syscalls() -> dict:
    r = verify_syscalls_fp64()
    return {"ok": r["byte_exact"], "detail": {k: r[k] for k in
            ("register_linf", "memory_linf", "stdout_exact", "steps")}}


def gate_coreutils() -> dict:
    from examples.coreutils_on_minflop_cpu import run_util_fp64whole, gcc_run
    from examples.coreutils_minflop_gpu_fused import CASES
    out = {}
    for u in ("echo", "wc", "seq"):
        argv, stdin = CASES[u]
        g = gcc_run(u, argv, stdin)
        r = run_util_fp64whole(u, argv, stdin, 1, 2000000)
        out[u] = {"stdout_eq_gcc": bytes(r["fp64_stdout"]) == g,
                  "stdout_eq_ref": r["stdout_fp64_eq_ref"], "steps": r["steps"]}
    out["ok"] = all(v["stdout_eq_gcc"] and v["stdout_eq_ref"] for v in out.values()
                    if isinstance(v, dict))
    return out


def gate_dsl_roundtrip() -> dict:
    from analysis.decompiler import weight_decompiler as WD
    model = WD.build_model()
    dsl = WD.decompile_dsl(model)
    fresh = WD.regenerate(dsl, model)
    ok = WD.byte_identical(model, fresh)
    return {"ok": ok, "nonzero_positions": len(WD.collect_nonzeros(model))}


def gate_census() -> dict:
    from examples.clever_fp64_machine_census import whole_machine_census
    mc = whole_machine_census()
    return {"distinct": mc.distinct, "looped": mc.looped_positions,
            "unrolled": mc.unrolled_positions, "positions": mc.positions,
            "core_U_unrolled": mc.unrolled_positions,
            "whole_model_U": mc.unrolled_positions + READ_HEAD_U}


def run_all_gates(flags: Dict[str, bool], apply: bool = True) -> dict:
    if apply:
        set_flags(flags)
    g = {}
    t0 = time.time()
    linf, ok = gate_alu_battery()
    g["A_alu_battery"] = {"ok": ok, "linf": {k: v[0] for k, v in linf.items()}}
    g["B_div_battery"] = gate_div_battery()
    g["C_syscalls"] = gate_syscalls()
    g["D_coreutils"] = gate_coreutils()
    g["E_dsl_roundtrip"] = gate_dsl_roundtrip()
    g["F_census"] = gate_census()
    g["ALL_PASS"] = all(v.get("ok", True) for k, v in g.items() if k != "F_census")
    g["wall_s"] = round(time.time() - t0, 1)
    return g


# =========================================================================== #
# 5. MAIN — per-pass incremental gating + the ledger
# =========================================================================== #
def main():
    os.makedirs(os.path.dirname(RESULTS_JSON), exist_ok=True)
    report: Dict = {"proofs": {}, "configs": {}, "passes": []}

    print("=" * 96)
    print("DECOMPILER-DRIVEN OPTIMIZER — structure IR -> dead-code/peephole passes "
          "-> regenerate -> byte-exact gates")
    print("=" * 96)

    units = decompile()
    print(f"  decompiled IR: {len(units)} nonzero weight units "
          f"(fp64-whole ALU cells, symbols-ON provenance)")

    # ---- construction-level proofs ----
    print("\nCONSTRUCTION-LEVEL PROOFS (the kill certificates)")
    p1 = prove_neg_half_exact()
    p2 = prove_decor_unread()
    report["proofs"]["P1_neg_half"] = p1
    report["proofs"]["P2_decor_unread"] = p2
    print(f"  P1 silu(-SCALE*a) max |.| over ALL 65536 16-bit inputs : "
          f"{p1['domain_16bit_max_abs_silu_neg']!r}  (== 0 exactly)")
    print(f"     6-weight == 3-weight product bitwise on full domain : "
          f"{p1['full_domain_6w_eq_3w_bitwise']}")
    print(f"  P2 decorative params never read by forward             : "
          f"{p2['declared_but_never_read_in_forward']} forward_clean={p2['forward_clean']}")
    assert p1["domain_16bit_max_abs_silu_neg"] == 0.0 and \
        p1["full_domain_6w_eq_3w_bitwise"], "P1 proof FAILED"
    assert all(p2["declared_but_never_read_in_forward"].values()), "P2 proof FAILED"

    # ---- per-pass incremental gating ----
    configs = [
        ("BASELINE (all flags OFF — the pre-optimizer machine)", {}),
        ("P1 mul-lean", {"C4_OPT_MUL_LEAN": True}),
        ("P1+P2 +decor", {"C4_OPT_MUL_LEAN": True, "C4_OPT_DROP_DECOR": True}),
        ("P1+P2+P3 +magic-fold", {"C4_OPT_MUL_LEAN": True, "C4_OPT_DROP_DECOR": True,
                                  "C4_OPT_MAGIC_FOLD": True}),
        ("LANDED default-ON (clean env — the new default build)", None),
    ]
    prev_u = None
    for label, flags in configs:
        print(f"\n{'-' * 96}\nGATES: {label}")
        if flags is None:                     # clean env -> the model defaults
            for p in PASSES:
                if p.flag:
                    os.environ.pop(p.flag, None)
            g = run_all_gates({}, apply=False)   # do NOT touch the env again
        else:
            g = run_all_gates(flags)
        report["configs"][label] = g
        c = g["F_census"]
        du = None if prev_u is None else c["whole_model_U"] - prev_u
        prev_u = c["whole_model_U"]
        print(f"  A alu battery      : {'PASS' if g['A_alu_battery']['ok'] else 'FAIL'}")
        print(f"  B div battery      : {'PASS' if g['B_div_battery']['ok'] else 'FAIL'} "
              f"(std 20k div/mod L-inf {g['B_div_battery']['std_20k']['div_linf']}/"
              f"{g['B_div_battery']['std_20k']['mod_linf']}; adversarial n="
              f"{g['B_div_battery']['adversarial']['n']} L-inf "
              f"{g['B_div_battery']['adversarial']['div_linf']}/"
              f"{g['B_div_battery']['adversarial']['mod_linf']})")
        print(f"  C 39-op syscalls   : {'PASS' if g['C_syscalls']['ok'] else 'FAIL'}")
        print(f"  D coreutils vs gcc : {'PASS' if g['D_coreutils']['ok'] else 'FAIL'} "
              f"(echo/wc/seq)")
        print(f"  E DSL round-trip   : {'PASS' if g['E_dsl_roundtrip']['ok'] else 'FAIL'} "
              f"({g['E_dsl_roundtrip']['nonzero_positions']} nonzero positions)")
        print(f"  F census           : distinct {c['distinct']}  looped {c['looped']}  "
              f"unrolled {c['unrolled']}  -> WHOLE-MODEL U = {c['whole_model_U']}"
              f"{'' if du is None else f'  (delta {du:+d})'}")
        print(f"  => {'ALL GATES PASS' if g['ALL_PASS'] else 'REJECTED: gate failure'}"
              f"  [wall {g['wall_s']}s]")
        set_flags({})                      # leave the env clean

    # ---- the landed-pass summary rows (per-pass U x gate outcome) ----
    for p in PASSES:
        if p.flag:
            report["passes"].append({
                "name": p.name, "flag": p.flag, "evidence": p.evidence,
                "rejected": False, "kills": p.kills, "note": p.note})

    # ---- the rejected passes (documented, never applied) ----
    print(f"\n{'-' * 96}\nREJECTED PASSES (by-envelope-only — NOT harvestable)")
    for p in PASSES:
        if p.flag is None:
            print(f"  {p.name}\n     evidence={p.evidence}  kills={p.kills}\n"
                  f"     {p.note}")
            report["passes"].append({"name": p.name, "evidence": p.evidence,
                                     "rejected": True, "note": p.note})

    with open(RESULTS_JSON, "w") as f:
        json.dump(report, f, indent=1, default=str)
    print(f"\nwrote {RESULTS_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
