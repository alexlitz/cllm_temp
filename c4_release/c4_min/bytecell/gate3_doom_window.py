#!/usr/bin/env python3
"""gate3_doom_window.py — the Doom window around the first real byte->word load
(doom step 22,052,517) on the BYTE-CELL machine, with NO driver shim.

Same procedure as the shim's hazard-window run (``run_machine_bc.py
--seed-doom-step 22040000``): the plain-bytes reference alone executes the first
N doom steps, the machine is seeded with that reference state (registers, every
memory byte, stdout, fd table) and the two run in lockstep — PC/AX/SP/BP/halt
compared at EVERY translated step, full memory + stdout periodically and at the
end, plus a digest of the complete end state from both sides.

This is a CHECKPOINT START: the machine did not execute the prefix.  The cell
audit is off here (a seeded start has no row log); the cell/shortcut equality is
gated by gate1 --audit and gate2 --audit.

Run from a directory containing doom1.wad:
    PYTHONHASHSEED=0 python gate3_doom_window.py --json results/gate3_doom_window.json
"""
import argparse
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import harness as H  # noqa: E402

import torch  # noqa: E402
from translate import translate_doom  # noqa: E402

BC = H.BC


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-doom-step", type=int, default=22040000)
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--mem-check-every", type=int, default=50000)
    ap.add_argument("--json", default=None)
    ap.add_argument("--pkl", default="/home/alexlitz/Documents/misc/c4_release/"
                    "c4_release/c4_min/doom_nameeq_work/_doom_bytecode.pkl")
    args = ap.parse_args()
    torch.set_num_threads(1)
    d = pickle.load(open(args.pkl, "rb"))
    code, data, argc_at = d["code"], d["data"], d["argc_at"]
    tcode, src = translate_doom(code, argc_at)
    vm, ref = H.build_cell(tcode, data, audit=False)

    doom0 = t0steps = 0
    ts = time.time()
    while doom0 < args.seed_doom_step or src[ref.pc] is None:
        if src[ref.pc] is not None:
            doom0 += 1
        ref.step(None)
        t0steps += 1
    BC.seed_from_reference(vm, ref, "shim")
    print(f"CHECKPOINT START: reference alone ran {doom0} doom steps ({t0steps} "
          f"translated) in {time.time() - ts:.0f}s; machine seeded from it", flush=True)
    seed_sha = BC.ref_state_digest(ref)
    assert BC.machine_state_digest(vm) == seed_sha, "seed state mismatch"
    meta = dict(
        machine="bytecell.ByteAddrFp64VM (shipped fp64 machine + byte-row memory "
                "cell, runtime shortcut); NO driver shim",
        reference="bytecam.FlatM3 (plain bytes)",
        compared_each_step="PC, AX, SP, BP, halt", checkpoint_start=True,
        seed_doom_step=doom0, seed_translated_step=t0steps,
        seed_state_sha256_reference=seed_sha, hazard_doom_step=22052517,
        start_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    res = BC.lockstep(vm, ref, tcode, src, mem="shim", max_steps=args.steps,
                      max_wall=0, mem_check_every=args.mem_check_every,
                      log_every=20000, json_path=args.json, meta=meta,
                      doom_steps0=doom0, tsteps0=t0steps)
    lane = vm.mem.core[0]
    res.update(byte_rows_appended=lane.n_rows, word_reads=lane.n_word_reads,
               byte_head_reads=4 * lane.n_word_reads,
               word_stores=lane.n_word_stores, byte_stores=lane.n_byte_stores,
               passed_hazard_step=bool(res["divergence"] is None
                                       and res["doom_step_abs"] > 22052517))
    for k in ("cells", "cell_invariant", "shim_word_stores", "shim_byte_stores",
              "shim_cell_refreshes"):
        res.pop(k, None)
    if args.json:
        json.dump(res, open(args.json, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "reads"}, indent=1))
    print(("OK" if res["ok"] and res["passed_hazard_step"] else "FAIL")
          + f": {res['translated_steps_verified']} translated steps verified")
    sys.exit(0 if res["ok"] and res["passed_hazard_step"] else 1)


if __name__ == "__main__":
    main()
