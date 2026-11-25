#!/usr/bin/env python3
"""EXPECTED REFUTED.  Claim under test: the Doom / E1M1 lane verifier
(doom_verify.LaneVerifier.verify_round, inherited unchanged by
e1m1_verify.E1LaneVerifier) accepts only drafts equal to the serial machine, for an
ARBITRARY draft -- including a draft that chooses the length of each round.

The hole: inside a round every lane keeps stepping until t = lens[0] (= K when the
round has >= 2 segments, and = n when it has one), so the LAST lane of a round whose
length n is not a multiple of K runs past its own segment end L.  Its stores from
steps L..K-1 land in LayeredByteMem.own[i] (write() has no per-lane length mask), and
C3 compares that whole store set with the draft delta D_i.  A draft that sets D_i to
those stores passes C3, and the next round's base memory M (+) D_0 (+) ... then holds
stores the serial machine has NOT yet made.  The main loops (doom_verify.main,
e1m1_verify.main) accept a short round (prefix == n) and start the next round at
states[-1].

Everything below runs the REAL classes: E1LaneVerifier.verify_round (lanes = the
shipped fp64 Fp64WholeFullISAVM + CleverVM.step), the e1m1 main loop's round-seam
rule (start = states[-1], base += deltas, ext0 = end_ext), and, as the serial truth,
the shipped machine + byte-coherent shim built by run_machine_bc.build (the serial
runner's own constructor), stepped with FullISACleverVM.step.

Program (translated-stream instruction indices; A = 0x20000):
  0-7 IMM 0 ; 8 IMM A ; 9 PSH ; 10 IMM A ; 11 LI ; 12 IMM 7 ; 13 SI ; 14 HALT
Serial: the LI at step 12 reads mem[A] = 0.  Attack (K=8): round 0 = steps 0..10 only
(n=11: segment 0 = 8 steps, segment 1 = 3 steps); lane 1 runs on through LI, IMM 7, SI
(mem[A] = 7) and HALT; D_i := lane i's own stores.  Round 1 starts at state 11 with
mem[A] = 7 already in its base, so its lane
LI returns 7; the draft proposes exactly what the lane computes.  Both rounds accepted
(prefix == n, no failed check), and the accepted AX after step 4 is 7, serial 0.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CR = os.path.abspath(os.path.join(HERE, "..", "..", ".."))           # c4_release
REPO = os.path.dirname(CR)
DOOM = os.path.join(CR, "analysis", "speculation_all", "doom")
sys.path.insert(0, os.path.join(REPO, "hf_release", "c4-vm-minflop"))
sys.path.insert(0, DOOM)
sys.path.insert(0, os.path.join(DOOM, "vendor"))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
import e1m1_verify as E  # noqa: E402
import doom_verify as DV  # noqa: E402
import run_machine_bc as RB  # noqa: E402
from c4vm_minflop import isa  # noqa: E402

MASK = 0xFFFFFFFF
A = 0x20000
TCODE = [(isa.IMM, 0)] * 8 + [(isa.IMM, A), (isa.PSH, 0), (isa.IMM, A), (isa.LI, 0), (isa.IMM, 7),
         (isa.SI, 0), (isa.HALT, 0)]
STACK = RB.ORACLE_STACK
K, B = 8, 2


def serial_trace(nsteps):
    """The serial runner's own machine (shipped fp64 + byte-coherent shim)."""
    RB.use_machine("fp64")
    vm, ref = RB.build(TCODE, b"\0", mem="shim")
    out = []
    for _ in range(nsteps):
        vm.io._cur_sp = RB.ADAPTER.regs(vm)[2]
        vm.step()
        out.append(tuple(int(x) & MASK for x in RB.ADAPTER.regs(vm)))
        ref.step(None)
        assert (ref.pc, ref.ax & MASK, ref.sp, ref.bp) == out[-1], "serial machine != reference"
    pages0 = {}
    return out, vm


def lane_regs_after(lv, pages, start, ext0, states_guess, segs, end_ext):
    """Run the real verify_round once to learn what the lanes compute (an attacker can
    compute the same thing offline: the lanes are deterministic)."""
    res = lv.verify_round(pages, start, ext0, states_guess, segs, end_ext)
    return res


def main():
    ser, _vm = serial_trace(13)
    # boot state of the serial runner: PC 0, AX 0, SP = BP = stack top, data at DATA_BASE
    RB.use_machine("fp64")
    vm0, _ref0 = RB.build(TCODE, b"\0", mem="shim")
    pages0 = {k: bytes(v) for k, v in vm0.mem.core[0].snapshot_nonzero().items()}
    regs0 = tuple(int(x) for x in RB.ADAPTER.regs(vm0))
    lv = E.E1LaneVerifier(TCODE, B, K)
    host0 = E.LiteHost().state(b"")
    ext0 = ((), 3, host0)
    pages = {k: bytearray(v) for k, v in pages0.items()}

    # ---- round 0: honest first 3 steps, short round (n = 3 < K) -------------------
    st0 = np.array(ser[:11], dtype=np.int64)
    segs0 = [dict(delta={}, ext=ext0, out=b""), dict(delta={}, ext=ext0, out=b"")]
    r = lv.verify_round(pages, regs0, ext0, st0, segs0, ext0)
    owns = [dict(lv.mem.own[0]), dict(lv.mem.own[1])]   # lane stores, steps 0..K-1 each
    own0 = owns[1]
    # (the honest draft stores only the PSH slot; the attacker uses the lanes' sets)
    segs0 = [dict(delta=dict(owns[0]), ext=ext0, out=b""), dict(delta=dict(owns[1]), ext=ext0, out=b"")]
    r0 = lv.verify_round(pages, regs0, ext0, st0, segs0, ext0)
    DV.apply_deltas(pages, [g["delta"] for g in segs0])          # main loop's round seam
    start1 = tuple(int(x) for x in st0[-1])
    # ---- round 1: draft = what the lane computes from the poisoned base -------------
    # learn the lane's registers by stepping a private copy of the same lane machinery
    lv2 = E.E1LaneVerifier(TCODE, B, K)
    guess = np.array(ser[11:13], dtype=np.int64)
    segs1 = [dict(delta={}, ext=ext0, out=b"")]
    pages_copy = {k: bytearray(v) for k, v in pages.items()}
    # find the lane's step-3 AX by trying the 2^32 values? no: read it from the lane run
    # directly -- run the lane loop of verify_round on a probe with an instrumented copy
    vm = lv2.vm
    lv2.mem.set_round(pages_copy, [g["delta"] for g in segs1], 1)
    dt = vm.dtype
    seed = np.array([start1, start1], dtype=np.int64)
    vm.PC = torch.tensor(seed[:, 0], dtype=dt); vm.AX = torch.tensor(seed[:, 1], dtype=dt)
    vm.SP = torch.tensor(seed[:, 2], dtype=dt); vm.BP = torch.tensor(seed[:, 3], dtype=dt)
    vm.halted = torch.zeros(B, dtype=torch.bool)
    lane = []
    for _ in range(2):
        op_f, _i, _r = vm.code.fetch(vm.PC)
        oh = lv2.oh(op_f, lv2.NUM_OPS)
        lv2.mem.byte_lane = (oh[:, lv2.CIS.SC] > 0.5).tolist()
        lv2.step_fn(vm)
        lane.append(tuple(int(round(float(x[0]))) & MASK for x in (vm.PC, vm.AX, vm.SP, vm.BP)))
    st1 = np.array(lane, dtype=np.int64)
    delta1 = {}
    segs1 = [dict(delta=delta1, ext=ext0, out=b"")]
    r1 = lv.verify_round(pages, start1, ext0, st1, segs1, ext0)
    accepted = [tuple(map(int, s)) for s in st0] + [tuple(map(int, s)) for s in st1]
    both_ok = (r0["why"] is None and r0["prefix"] == r0["n"] and r1["why"] is None
               and r1["prefix"] == r1["n"])
    diverge = [i for i, (a, s) in enumerate(zip(accepted, ser)) if a != s]
    rep = dict(program=TCODE, K=K, B=B, serial_states=ser, accepted_states=accepted,
               round0=dict(prefix=r0["prefix"], n=r0["n"], why=r0["why"],
                           first_try_with_honest_delta_why=r["why"],
                           attacker_delta={hex(k): v for k, v in sorted(own0.items())}),
               round1=dict(prefix=r1["prefix"], n=r1["n"], why=r1["why"]),
               both_rounds_accepted=both_ok, first_divergent_step=(diverge[0] + 1) if diverge else None)
    print(json.dumps(rep, indent=1))
    json.dump(rep, open(os.path.join(HERE, "results_short_round_cex.json"), "w"), indent=1)
    if both_ok and diverge:
        i = diverge[0]
        print(f"PROOF_RESULT: REFUTED short-round seam hole: verify_round accepted 2 rounds "
              f"(n=11 then n=2, K={K}) whose step {i + 1} state {accepted[i]} != serial {ser[i]} "
              f"(LI reads mem[A]=7 stored by the round-0 lane past its segment end; serial reads 0)")
        return 1
    if not both_ok:
        print(f"PROOF_RESULT: INCONCLUSIVE attack rejected: round0 {r0['why']} round1 {r1['why']}")
        return 1
    print("PROOF_RESULT: INCONCLUSIVE attack accepted but no divergence")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
