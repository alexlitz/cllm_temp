"""Z3 + float-exactness certificate for the fp32-designated cells of a llmvm-mixed frame build that lie
OUTSIDE the step-core certificate's next-frame slice (docs/LLMVM_MIXED.md §5.2, "the other 153").
*[draft -- AI-written, pending review]*

Which cells: mixed.cell_plan(spec) == 'fp32' and not in the backward slice of the next-frame byte
lanes (NB_*, STORE, HALT_NEXT).  On the Doom variant 1b63ba67 these are 153 cells in three groups:

  S  step-row memory-QUERY address cells (the byte reads at AX+k, BP+k, BP+4+k, SP'+k, k = 1..3, and
     BP+4): norm_id / norm_q (word + k, carried into 16-bit halves), bytes_id / bytes_q (halves ->
     bytes), read by the memory heads' queries; plus the two io_flag cells (PRT, REQ) read by the
     emit head.  Proven per opcode on the step core's own symbolic inputs (check_alu.setup: every
     register / immediate / memory-read byte, every opcode) by adding these lanes to
     check_alu.check_op_exactness's targets (check_alu.EXTRA_EXACT, opt-in).
  K  memory-KEY cells (half, joff, and/and3 -> KF, norm (frame address + j), keyword, keyflag,
     key bytes), read by the memory heads' keys on every row.  Inputs: P, PIN integers in
     [0, 2^22) (positions mod 2^22, unbounded builds), INROW / KB_IB / KB_IS / KB_F / STORE_PREV /
     BYTEF_E in {0,1}, the ROLE_MEM_d lanes in {0,1} with at most one set (role decode, E2 of
     check_embed_unembed), the gathered address bytes GA_b0..3 in [0,255].  No relation between
     INROW and the other flags is assumed (frame rows and input rows at once).
  G  emission gates (and / andn / andn2 -> G_MST G_MNP G_HALT G_PCM G_THEND G_THSTART G_END G_TOOL),
     read by the unembedding.  Inputs HALT_IN STOREF PRTF_F REQ_F in {0,1}, ROLE_* in {0,1}, at most
     one set.

For each group the claim is: every cell in the slice evaluates EXACTLY under the dtype plan -- fp32
cells (inputs cast from the fp64 residual, products, dot products and the fp32 output sum) at a
24-bit mantissa / round range 2^22, fp64 cells at 53 / 2^51 -- in ANY summation order; every round
cell's argument is never a tie; every SwiGLU gate is 0 or 1.  Exactness means the plan's float
evaluation equals exact rational evaluation of the same weights, hence equals the all-fp64
evaluation that the existing proofs (check_alu byte lemmas, check_key_cells, check_embed_unembed
E4/E5) and gates are about.  The script asserts that the three slices contain every outside cell.

--negative: the same groups S (one opcode) and K with the fp32 cells at an 11-bit mantissa must be
refuted (the checker bites); G's 0/1 cells are exact at any mantissa and are not used as a control.

    python check_mixed_outside.py --doom [--negative]            -> PROOF_RESULT
    python check_mixed_outside.py --io neural --in-wrap [--groups S,K,G] [--ops LI,ADD]
"""
from __future__ import annotations

import argparse
import sys
import time
from fractions import Fraction as Fr
from pathlib import Path

import z3

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from c4_min.minparam_frames import frame as F  # noqa: E402
from c4_min.minparam_frames import mixed as Mx  # noqa: E402
from c4_min.minparam_frames.core import Head  # noqa: E402
from c4_min.minparam_frames.proofs import check_alu as CA  # noqa: E402
from c4_min.minparam_frames.proofs import symbolic as S  # noqa: E402

G_LANES = ["G_MST", "G_MNP", "G_HALT", "G_PCM", "G_THEND", "G_THSTART", "G_END", "G_TOOL"]


def outside_cells(spec):
    cp = Mx.cell_plan(spec)
    nb = [l for l in spec.lanes if l.startswith("NB_")] + [l for l in ("HALT_NEXT", "STORE") if l in spec.lanes]
    sl = {u.name for u in S.slice_units(spec, nb)[0]}
    return {n for n, d in cp.items() if d == "fp32" and n not in sl}


def query_lanes(spec):
    out = []
    for tag in ("AX", "BP", "BP4", "SP"):
        for k in range(1, 4):
            out += [f"Q{tag}{k}_b{j}" for j in range(4)]
    out += [f"BP4_b{j}" for j in range(4)] + ["PRT", "REQ"]
    return [l for l in out if l in spec.lanes]


def prove_all(model, dom, timeout, label):
    for desc, ob in list(model.obligations) + list(model.exact_obl):
        v, m = CA.prove(ob, dom, timeout)
        if v != "proven":
            return dict(verdict=v, why=f"{label}: {desc}", model=str(m)[:300])
    return dict(verdict="proven", obligations=len(model.obligations) + len(model.exact_obl))


def products_dom(model, dom):
    for v, G, up in model.products:
        if model.prod_roles.get(str(v)) in CA.BOOL_GATES or model.prod_roles.get(str(v)) == "keyword":
            dom.append(v == z3.If(G == 0, 0, up))
            model.obligations.append((f"{v}: gate in {{0,1}}", z3.Or(G == 0, G == 1)))
        else:
            dom.append(v == G * up)


def group_K(spec, mant_of, timeout):
    targets = [l for l in [f"MK_b{j}" for j in range(4)] + ["MKFLAG"] if l in spec.lanes]
    if not targets:
        return dict(verdict="proven", note="no key cells"), set()
    stop = {"P", "PIN", "INROW", "KB_IB", "KB_IS", "KB_F", "STORE_PREV", "BYTEF_E"} | \
        {f"GA_b{j}" for j in range(4)} | {F.role("MEM", d) for d in range(9)}
    units, free = S.slice_units(spec, targets, stop=stop)
    assert set(free) <= stop, set(free) - stop
    ints, dom, inp = {}, [], {}
    for l in sorted(free):
        x = z3.Int("k_" + l)
        ints[l] = x
        inp[l] = z3.ToReal(x)
        if l in ("P", "PIN"):
            dom.append(z3.And(x >= 0, x < F.POS_MOD))
        elif l.startswith("GA_b"):
            dom.append(z3.And(x >= 0, x <= 255))
        else:
            dom.append(z3.Or(x == 0, x == 1))
    roles = [ints[l] for l in ints if l.startswith("ROLE_")]
    if roles:
        dom.append(sum(roles) <= 1)
    model = S.Z3Model(spec, units, inp, abstract_prod=True, gran={l: Fr(1) for l in inp}, mant=53,
                      round_lim=Fr(2) ** 51, exactness=True, mant_of=mant_of)
    products_dom(model, dom)
    r = prove_all(model, dom, timeout, "K")
    r["cells"] = len(units)
    return r, {u.name for u in units}


def group_G(spec, mant_of, timeout):
    targets = [l for l in G_LANES if l in spec.lanes]
    if not targets:
        return dict(verdict="proven", note="no emission gate cells"), set()
    # stop at the role lanes: the fp64 role-decode cells are proven exact one-hots by E2
    units, free = S.slice_units(spec, targets, stop={F.role(t, d) for (t, d) in F.ROLE_SET})
    ints, dom, inp = {}, [], {}
    for l in sorted(free):
        x = z3.Int("g_" + l)
        ints[l] = x
        inp[l] = z3.ToReal(x)
        dom.append(z3.Or(x == 0, x == 1))
    roles = [ints[l] for l in ints if l.startswith("ROLE_")]
    if roles:
        dom.append(sum(roles) <= 1)
    assert all(l.startswith("ROLE_") or l in ("HALT_IN", "STOREF", "PRTF_F", "REQ_F") for l in free), free
    model = S.Z3Model(spec, units, inp, abstract_prod=True, gran={l: Fr(1) for l in inp}, mant=53,
                      round_lim=Fr(2) ** 51, exactness=True, mant_of=mant_of)
    products_dom(model, dom)
    r = prove_all(model, dom, timeout, "G")
    r["cells"] = len(units)
    return r, {u.name for u in units}


def group_S(spec, ops, timeout):
    """per opcode: check_alu.check_op_exactness with the query / io-flag lanes added to its targets."""
    extra = query_lanes(spec)
    CA.EXTRA_EXACT[0] = extra
    units, _ = S.slice_units(spec, extra, stop={"Q0"})
    res = {}
    for op in ops:
        t0 = time.time()
        cases = list(range(32)) if op in ("SHL", "SHR") else [None]
        r = None
        for case in cases:
            r = CA.check_op_exactness(spec, True, op, 53, Fr(2) ** 51, timeout, case)
            if r["verdict"] != "proven":
                r["case"] = case
                break
        res[op] = r["verdict"]
        print(f"  S {op}: {r} {time.time() - t0:.0f}s", flush=True)
        if r["verdict"] != "proven":
            return dict(verdict=r["verdict"], why=f"S {op}: {r.get('why')}", model=r.get("model"), per_op=res), \
                {u.name for u in units}
    return dict(verdict="proven", opcodes=len(ops), lanes=len(extra)), {u.name for u in units}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--doom", action="store_true")
    ap.add_argument("--io", default=None, choices=[None, "neural", "tool"])
    ap.add_argument("--in-wrap", action="store_true")
    ap.add_argument("--groups", default="S,K,G")
    ap.add_argument("--ops", default=None, help="group S: these opcodes only (a subset never prints PROVEN)")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--negative", action="store_true")
    ap.add_argument("--mant32", type=int, default=24, help="(negative control) fp32 cells' mantissa")
    args = ap.parse_args()
    if args.doom:
        spec = Mx.build(io="tool", signed_divmod=True, unbounded=True, fetch24=True, ext_io=True)
        io, signed = "tool", True
    else:
        assert args.io, "--doom or --io"
        spec = Mx.build(io=args.io, unbounded=True, in_wrap=True if args.in_wrap else None)
        io, signed = args.io, False
    fp = spec.fingerprint()[:8]
    print(f"build mixed {'Doom variant' if args.doom else f'io={io} unbounded in_wrap={args.in_wrap}'} "
          f"fingerprint {spec.fingerprint()}", flush=True)
    # check_alu globals, as its main() sets them for this build
    CA.IO_MODE[0], CA.EXT[0], CA.SIGNED[0], CA.MIXED[0] = io, args.doom, signed, True
    CA.OPLIST[0] = list(getattr(spec, "oplist", range(40)))
    CA.CHECK_EXACT[0] = True

    def plan_of(mant32):
        UP = Mx.unit_precision(spec)
        UP = {n: ((mant32, Fr(2) ** (mant32 - 2)) if v[0] == 24 else v) for n, v in UP.items()}
        return lambda u: UP.get(u.name)

    out = outside_cells(spec)
    print(f"fp32 cells outside the next-frame slice: {len(out)}", flush=True)
    all_ops = CA.ALL_OPS + CA.IO_OPS + (CA.EXT_OPS if args.doom else [])
    ops = args.ops.split(",") if args.ops else all_ops
    groups = args.groups.split(",")
    CA.MANT_OF[0] = plan_of(args.mant32)
    results, covered = {}, set()
    for g in groups:
        t0 = time.time()
        if g == "S":
            r, cells = group_S(spec, ops, args.timeout)
        elif g == "K":
            r, cells = group_K(spec, CA.MANT_OF[0], args.timeout)
        else:
            r, cells = group_G(spec, CA.MANT_OF[0], args.timeout)
        covered |= cells
        n_out = len(cells & out)
        r["outside_cells"] = n_out
        results[g] = r
        print(f"group {g}: {r} ({n_out} outside cells) {time.time() - t0:.0f}s", flush=True)
    neg = {}
    if args.negative:
        CA.MANT_OF[0] = plan_of(11)
        r, _ = group_S(spec, ["LI"], args.timeout)
        neg["S-LI-mant11"] = r["verdict"]
        r, _ = group_K(spec, CA.MANT_OF[0], args.timeout)
        neg["K-mant11"] = r["verdict"]
        CA.MANT_OF[0] = plan_of(args.mant32)
        print("negative controls (must be cex):", neg, flush=True)
    missing = sorted(out - covered)
    fails = [g for g, r in results.items() if r["verdict"] != "proven"]
    if fails:
        word = "REFUTED" if any(results[g]["verdict"] == "cex" for g in fails) else "INCONCLUSIVE"
        print(f"PROOF_RESULT: {word} mixed {fp}: " + "; ".join(f"{g}: {results[g]}" for g in fails))
        return 1
    if neg and not all(v == "cex" for v in neg.values()):
        print(f"PROOF_RESULT: INCONCLUSIVE mixed {fp}: negative controls not refuted {neg}")
        return 1
    if args.mant32 != 24:
        print(f"PROOF_RESULT: INCONCLUSIVE mixed {fp}: mantissa {args.mant32} run (not the plan)")
        return 1
    if missing or set(groups) != {"S", "K", "G"} or (args.ops and set(ops) != set(all_ops)):
        print(f"PROOF_RESULT: INCONCLUSIVE mixed {fp}: partial run (groups {groups}, ops {len(ops)}); "
              f"outside cells not covered: {len(missing)} {missing[:10]}")
        return 1
    print(f"PROOF_RESULT: PROVEN mixed {fp}: all {len(out)} fp32 cells outside the next-frame slice are "
          f"float-exact under the dtype plan (fp32 cells at mant 24 / round range 2^22, any summation "
          f"order; fp64 cells at 53): S query-address + io-flag cells for all {len(ops)} opcodes and every "
          f"32-bit register/immediate/memory-read input ({results['S']['outside_cells']} cells); K memory-key "
          f"cells for every P, PIN < 2^22, 0/1 flags, one-hot roles, address bytes "
          f"({results['K']['outside_cells']}); G emission gates for every 0/1 flag / one-hot role input "
          f"({results['G']['outside_cells']}); no round ties, gates integral"
          + (f"; negative controls (fp32 cells at 11 bits) refuted: {','.join(neg)}" if neg else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
