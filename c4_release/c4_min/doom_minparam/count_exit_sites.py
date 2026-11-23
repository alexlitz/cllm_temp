#!/usr/bin/env python3
"""count_exit_sites.py — how often is each ``exit()`` site (source opcode 34)
executed over the whole Doom title run?

Why: the first 39 segments of the segment-parallel chain ran with a translator
that left opcode 34 untranslated (the machine's ISA does not halt on it); the
fixed translator maps it to HALT.  The two translated streams differ ONLY at
the opcode-34 sites.  If no site executes before the final step, the executed
instruction streams are identical and the early segments stand.

Counted on two independent traces, every step of the full run:
  1. the NATIVE c4vm32 oracle (doom ABI), single-stepped: visits to each
     source index holding opcode 34;
  2. the machine's lockstep reference (bytecam.FlatM3, translated stream):
     fetches of each corresponding translated index.

Run from a directory containing doom1.wad:
    PYTHONHASHSEED=0 python count_exit_sites.py --json out.json
"""
import argparse
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m2_probe  # noqa: E402
import bytecam  # noqa: E402
from translate import translate_doom  # noqa: E402

O = m2_probe.O


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", default="/home/alexlitz/Documents/misc/c4_release/"
                    "c4_release/c4_min/doom_nameeq_work/_doom_bytecode.pkl")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    d = pickle.load(open(args.pkl, "rb"))
    code, data, argc_at = d["code"], d["data"], d["argc_at"]
    sites = [i for i, (op, _) in enumerate(code) if op == 34]
    tcode, src = translate_doom(code, argc_at)
    tsites = {t: s for t, s in enumerate(src) if s in set(sites)}
    assert len(tsites) == len(sites)
    assert all(tcode[t][0] == 38 for t in tsites), "fixed translator maps 34 -> 38"
    # the old translator differs from the fixed one ONLY at these indices
    old_tcode = [(34, imm) if t in tsites else (op, imm)
                 for t, (op, imm) in enumerate(tcode)]
    differing = [t for t in range(len(tcode)) if tcode[t] != old_tcode[t]]
    assert differing == sorted(tsites)

    out = dict(exit_sites_doom_index=sites,
               exit_sites_translated_index=sorted(tsites),
               old_vs_fixed_translation_differing_indices=differing)

    # 1. native oracle
    t0 = time.time()
    m = O.C4VM32(list(code), bytes(data))
    visits = {s: [] for s in sites}
    siteset = set(sites)
    n = 0
    while not m.halted:
        idx = m.pc >> 3
        if idx in siteset:
            visits[idx].append(n)
        m.run(max_cycles=m.cycle + 1, syscall_argc=argc_at)
        n += 1
    out["native_oracle"] = dict(
        total_steps=n, halted=bool(m.halted), exit_code=m.exit_code,
        executions_per_site={str(s): len(v) for s, v in visits.items()},
        execution_step_indices={str(s): v[:5] for s, v in visits.items()},
        executions_before_final_step=sum(1 for v in visits.values()
                                         for k in v if k < n - 1),
        wall_s=round(time.time() - t0, 1))
    print(json.dumps(out["native_oracle"]), flush=True)

    # 2. the translated plain-bytes reference
    t0 = time.time()
    _S2, _F2, FlatM3 = bytecam.make_replicas()
    r = FlatM3(tcode, bytes(data), stack_top=O.STACK_TOP)
    tv = {t: [] for t in tsites}
    k = 0
    while not r.halted:
        if r.pc in tsites:
            tv[r.pc].append(k)
        r.step(None)
        k += 1
    out["translated_reference"] = dict(
        total_steps=k, halted=bool(r.halted), exit_code=r.exit_code,
        fetches_per_site={str(t): len(v) for t, v in tv.items()},
        fetch_step_indices={str(t): v[:5] for t, v in tv.items()},
        fetches_before_final_step=sum(1 for v in tv.values()
                                      for j in v if j < k - 1),
        wall_s=round(time.time() - t0, 1))
    print(json.dumps(out["translated_reference"]), flush=True)
    out["verdict_no_exit_site_before_final_step"] = (
        out["native_oracle"]["executions_before_final_step"] == 0
        and out["translated_reference"]["fetches_before_final_step"] == 0)
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1)
    print("VERDICT no exit site executes before the final step:",
          out["verdict_no_exit_site_before_final_step"])


if __name__ == "__main__":
    main()
