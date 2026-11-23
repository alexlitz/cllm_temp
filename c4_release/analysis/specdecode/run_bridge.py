#!/usr/bin/env python3
"""Gate + tier measurement for the compiler-ABI -> c4vm32 bridge / compact cell.

    gate    whole programs from boot, cell(bridge(program)) vs the iso-draft, per step
            (the 1,096 corpus + the long battery prefix): the >= 60K-step equivalence gate
    bench   the compact cell as the checkpoint spec-decode VERIFIER: accepted-steps/s
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tier2_core as T  # noqa: E402
import bridge_c4vm32 as BR  # noqa: E402
from run_tier2 import LONG, compile_prog, pkg  # noqa: E402

REPO = os.path.dirname(os.path.dirname(HERE))


def gate(args):
    api = pkg("fp64")
    sys.path.insert(0, os.path.join(REPO, "tests"))
    from test_suite_1000 import generate_test_programs
    progs = [(s, e, d) for s, e, d in generate_test_programs()]
    lo, hi = args.slice if args.slice else (0, len(progs))
    recs = []
    tot = acc_tot = tagged = 0
    t0 = time.perf_counter()
    for pi in range(lo, min(hi, len(progs))):
        src, expected, desc = progs[pi]
        instrs, code, mem = compile_prog("fp64", src)
        dr = BR.iso_draft(code, mem, K=1 << 30, sp0=api.STACK_TOP,
                          max_steps=args.max_steps)
        lanes = BR.CellLanes(BR.to_c4vm32(code), 1, device="cpu",
                             neural_commit=not args.oracle_commit)
        acc, div, first = BR.verify_cell(dr, lanes, dr.nsteps)
        cell_halted = bool(lanes.vm.halted[0])
        tot += dr.nsteps
        acc_tot += acc
        tagged += dr.n_tagged_ax
        rec = dict(idx=pi, desc=desc, steps=dr.nsteps, accepted_steps=acc,
                   first_divergence_step=first, stack_addr_ax_steps=int(dr.n_tagged_ax),
                   ptr_arith=int(dr.ptr_arith), cell_halted=cell_halted,
                   draft_exit_ok=(dr.ax == (int(expected) & T.MASK)),
                   equivalent=(div == 0 and dr.halted and cell_halted))
        if first is not None:
            op = code[int(dr.states[first - 1][0]) // 8][0] if first > 0 else code[0][0]
            rec["first_divergence_op"] = int(op)
        recs.append(rec)
        if (pi - lo) % 100 == 99:
            print(f"  {pi + 1 - lo} programs, {tot} steps, {acc_tot} exact, "
                  f"{sum(r['equivalent'] for r in recs)} equivalent, "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
    wall = time.perf_counter() - t0
    bad = [r for r in recs if not r["equivalent"]]
    by_op = {}
    for r in bad:
        by_op[r.get("first_divergence_op")] = by_op.get(r.get("first_divergence_op"), 0) + 1
    summary = dict(programs=len(recs), programs_equivalent=len(recs) - len(bad),
                   total_steps=tot, exact_steps=acc_tot,
                   steps_ax_plain_identical=tot - tagged,
                   steps_ax_stack_addr_isomorphic=tagged,
                   diverged_first_op_histogram=by_op, wall_s=wall,
                   neural_commit=not args.oracle_commit,
                   criterion="cell(bridge(program)) from boot vs iso-draft: (pc, AX, SP, "
                             "BP) equal THROUGH the slot isomorphism at every step; AX "
                             "identical whenever it is not a stack address")
    print(json.dumps(summary, indent=1))
    path = os.path.join(HERE, f"results_bridge_gate_{args.tag or 'corpus'}.json")
    json.dump(dict(summary=summary, programs=recs), open(path, "w"), indent=1)
    print("wrote", path)


def bench(args):
    api = pkg("fp64")
    out = []
    for name, src in LONG:
        if args.only and name not in args.only:
            continue
        instrs, code, mem = compile_prog("fp64", src)
        for K in args.K:
            t0 = time.perf_counter()
            dr = BR.iso_draft(code, mem, K=K, sp0=api.STACK_TOP)
            t_draft = time.perf_counter() - t0
            for B in args.B:
                lanes = BR.CellLanes(BR.to_c4vm32(code), B, device=args.device,
                                     neural_commit=not args.oracle_commit)
                tm = {}
                cont = T.gpu_contention() if args.device != "cpu" else {}
                acc, div, first = BR.verify_cell(dr, lanes, K, max_rounds=args.max_rounds,
                                                 timing=tm)
                wall_v = tm["seed"] + tm["run"] + tm["compare"]
                frac = (acc + div) / max(1, dr.nsteps)
                rec = dict(verifier="compact cell (CleverDoomVM @6b6be7ca)", program=name,
                           B=B, K=K, device=args.device, neural_commit=not args.oracle_commit,
                           accepted=acc, divergences=div, first_divergence_step=first,
                           t_draft_s=t_draft, t_seed_s=tm["seed"], t_run_s=tm["run"],
                           t_compare_s=tm["compare"],
                           accepted_per_s_verify=acc / wall_v if wall_v else 0,
                           accepted_per_s_e2e=acc / (wall_v + t_draft * frac),
                           us_per_lane_step=1e6 * tm["run"] / max(1, tm["rounds"] * K * B),
                           contention=cont)
                out.append(rec)
                print(f"cell {name:9s} B={B:5d} K={K:4d} {args.device}: {acc:8d} acc "
                      f"{div} div | e2e {rec['accepted_per_s_e2e']:9.0f}/s verify "
                      f"{rec['accepted_per_s_verify']:9.0f}/s | "
                      f"{rec['us_per_lane_step']:.2f} us/lane-step | seed {tm['seed']:.1f}s "
                      f"run {tm['run']:.1f}s", flush=True)
    path = os.path.join(HERE, f"results_bridge_bench_{args.tag or args.device.replace(':', '_')}.json")
    json.dump(out, open(path, "w"), indent=1)
    print("wrote", path)


def corpus(args):
    """The full 1,096 corpus in ONE c4vm32 code image through the compact cell as the
    checkpoint verifier (segments seeded from the iso-draft), per-program verdicts."""
    api = pkg("fp64")
    sys.path.insert(0, os.path.join(REPO, "tests"))
    from test_suite_1000 import generate_test_programs
    progs = generate_test_programs()
    K = args.K[0]
    BRN = {2, 3, 4, 5}
    mega, drafts, recs = [], [], []
    t0 = time.perf_counter()
    for pi, (src, expected, desc) in enumerate(progs):
        instrs, code, mem = compile_prog("fp64", src)
        base = len(mega)
        rel = [(op, (imm + base) if op in BRN else imm) for op, imm in code]
        dr = BR.iso_draft(rel, mem, K=K, sp0=api.STACK_TOP, base=base,
                          max_steps=args.max_steps)
        mega.extend(rel)
        drafts.append(dr)
        recs.append(dict(idx=pi, desc=desc, steps=dr.nsteps, halted=dr.halted,
                         draft_exit_ok=(dr.ax == (int(expected) & T.MASK))))
    t_draft = time.perf_counter() - t0
    segs = []                                 # (prog, seg index)
    for pi, dr in enumerate(drafts):
        for si in range(len(dr.cps)):
            if si * K < dr.nsteps:
                segs.append((pi, si))
    B = args.B[0]
    lanes = BR.CellLanes(BR.to_c4vm32(mega), B, device=args.device,
                         neural_commit=not args.oracle_commit)
    acc = div = 0
    bad = {}
    t_seed = t_run = 0.0
    for lo in range(0, len(segs), B):
        chunk = segs[lo:lo + B]
        t1 = time.perf_counter()
        lanes.seed([drafts[pi].cps[si] for pi, si in chunk])
        t2 = time.perf_counter()
        got = lanes.run(K)
        t3 = time.perf_counter()
        t_seed += t2 - t1
        t_run += t3 - t2
        for l, (pi, si) in enumerate(chunk):
            want = drafts[pi].states[si * K:(si + 1) * K]
            eq = (got[:want.shape[0], :, l] == want).all(axis=1)
            a = int(eq.sum())
            acc += a
            div += want.shape[0] - a
            if a != want.shape[0]:
                f = si * K + int(np.argmin(eq))
                bad[pi] = min(bad.get(pi, f), f)
    for r in recs:
        r["accepted"] = r["idx"] not in bad
        r["first_divergence_step"] = bad.get(r["idx"])
    wall_v = t_seed + t_run
    summary = dict(verifier="compact cell (CleverDoomVM @6b6be7ca)", device=args.device,
                   B=B, K=K, programs=len(recs),
                   programs_accepted=sum(r["accepted"] for r in recs),
                   total_steps=sum(r["steps"] for r in recs), accepted_steps=acc,
                   divergent_steps=div, segments=len(segs), t_draft_s=t_draft,
                   t_seed_s=t_seed, t_run_s=t_run,
                   accepted_per_s_verify=acc / wall_v, accepted_per_s_e2e=acc / (wall_v + t_draft),
                   neural_commit=not args.oracle_commit)
    print(json.dumps(summary, indent=1))
    path = os.path.join(HERE, f"results_bridge_corpus_{args.tag or args.device.replace(':', '_')}.json")
    json.dump(dict(summary=summary, programs=recs), open(path, "w"), indent=1)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gate", "bench", "corpus"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--B", type=int, nargs="+", default=[256])
    ap.add_argument("--K", type=int, nargs="+", default=[250])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--slice", type=int, nargs=2, default=None)
    ap.add_argument("--max-rounds", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=2_000_000)
    ap.add_argument("--oracle-commit", action="store_true")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    torch.set_num_threads(1)
    {"gate": gate, "bench": bench, "corpus": corpus}[args.cmd](args)


if __name__ == "__main__":
    main()
