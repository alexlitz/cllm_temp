#!/usr/bin/env python3
"""gate1_smallc.py — the small-C byte/word program on the BYTE-CELL machine.

Same program, compiler, native oracle and plain-bytes lockstep reference as
``doom_minparam/gate_bytecam.py`` (the shim's gate 1); the machine is
``bytecell.ByteAddrFp64VM`` with NO driver shim.  Two machine runs:

  audit   every word read and every store decomposition is ALSO evaluated by the
          designed cell (``ByteMemoryCAMCell``) over the append-only byte-row
          log and must equal the runtime shortcut;
  plain   the shortcut alone (what the corpus/Doom gates run), for the rate.

PASS = no lockstep divergence (PC/AX/SP/BP/halt every step), stdout == native
oracle, exit == native oracle, every heap+data byte == native oracle, zero
cell/shortcut differences, and the unshimmed package machine still fails.

    PYTHONHASHSEED=0 python gate1_smallc.py --json results/gate1_smallc.json
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import harness as H  # noqa: E402
import gate_bytecam as G  # noqa: E402  (PROGRAM, PROBE, compile_program, oracle)

BC = H.BC


def run_cell(tcode, src, data, o_mem, audit):
    vm, ref = H.build_cell(tcode, data, audit=audit)
    t0 = time.time()
    res = BC.lockstep(vm, ref, tcode, src, mem="shim", max_steps=2_000_000,
                      max_wall=0, mem_check_every=500, log_every=0,
                      json_path=None, meta={})
    dt = time.time() - t0
    lane = vm.mem.core[0]
    mism = 0
    lim = 0x0F000000 >> 16
    for k in range(lim):
        base = k << 16
        ob = bytes(o_mem[base:base + 65536])
        mb = bytes(lane.pages[k]) if k in lane.pages else bytes(65536)
        if ob != mb:
            mism += sum(1 for x, y in zip(ob, mb) if x != y)
    return vm, res, dict(
        lockstep_translated_steps=res["translated_steps_verified"],
        lockstep_divergence=res["divergence"],
        mem_checks_equal=f"{res['mem_checks_equal']}/{res['mem_checks']}",
        final_memory_equal_reference=res["final_memory_equal"],
        reads=len(res["reads"]), halted=res["halted"],
        heap_data_byte_mismatches_vs_oracle=mism,
        word_stores=lane.n_word_stores, byte_stores=lane.n_byte_stores,
        byte_rows=lane.n_rows, word_reads=lane.n_word_reads,
        byte_head_reads=4 * lane.n_word_reads,
        cell_audited_word_reads=lane.n_audited_reads,
        cell_audited_stores=lane.n_audited_stores,
        wall_s=round(dt, 1),
        steps_per_s=round(res["translated_steps_verified"] / max(dt, 1e-9), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    work = tempfile.mkdtemp(prefix="bytecell_gate1_")
    os.chdir(work)
    open("probe.bin", "wb").write(G.PROBE)

    code, data, argc_at = G.compile_program()
    m = G.O.C4VM32(list(code), data)
    m.run(max_cycles=2_000_000, syscall_argc=argc_at)
    assert m.halted
    o_out, o_exit = bytes(m.stdout), m.exit_code & 0xFFFFFFFF
    print("NATIVE ORACLE stdout:\n" + o_out.decode("latin-1"))
    tcode, src = G.translate_doom(code, argc_at)

    out = dict(program_instructions=len(code), translated_instructions=len(tcode),
               oracle_steps=m.cycle, oracle_exit=o_exit,
               oracle_stdout_sha256=hashlib.sha256(o_out).hexdigest()[:16],
               machine="bytecell.ByteAddrFp64VM (shipped fp64 machine + byte-row "
                       "memory cell); NO driver shim")
    ok = True
    for label, audit in (("audit", True), ("plain", False)):
        vm, res, row = run_cell(tcode, src, data, m.mem, audit)
        s_out = bytes(vm.io.stdout)
        s_exit = int(vm.AX[0].round().item()) & 0xFFFFFFFF
        row.update(stdout_equal_oracle=s_out == o_out,
                   exit_equal_oracle=s_exit == o_exit, exit=s_exit)
        row["PASS"] = bool(res["ok"] and res["halted"] == [True, True]
                           and s_out == o_out and s_exit == o_exit
                           and row["heap_data_byte_mismatches_vs_oracle"] == 0
                           and (not audit or row["cell_audited_word_reads"]
                                == row["word_reads"]))
        ok = ok and row["PASS"]
        out[label] = row
        print(f"{label}: {json.dumps(row)}", flush=True)

    # negative control: the unshimmed package machine must still fail
    vm0, _ref0 = BC.build(tcode, data, mem="slot")
    n0 = 0
    while not bool(vm0.halted[0]) and n0 < 2_000_000:
        vm0.io._cur_sp = int(vm0.SP[0].round().item())
        vm0.step()
        n0 += 1
    n_out = bytes(vm0.io.stdout)
    ol, nl = o_out.split(b"\n"), n_out.split(b"\n")
    out["negative_control_unshimmed"] = dict(
        steps=n0, stdout_equal_oracle=n_out == o_out,
        stdout_lines_differing=sum(1 for a, b in zip(ol, nl) if a != b)
        + abs(len(ol) - len(nl)))
    out["GATE_PASS"] = bool(ok and n_out != o_out)
    print(json.dumps(out, indent=1))
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        json.dump(out, open(args.json, "w"), indent=1)
    print("GATE " + ("PASS" if out["GATE_PASS"] else "FAIL"))
    sys.exit(0 if out["GATE_PASS"] else 1)


if __name__ == "__main__":
    main()
