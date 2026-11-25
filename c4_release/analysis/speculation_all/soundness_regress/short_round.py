#!/usr/bin/env python3
"""Regression: the short-round seam hole of doom_verify.LaneVerifier.verify_round
(proof job ca-verify-e1m1-shortround-cex, branch proof/complete-all-verify,
analysis/proof_ca_verify/e1m1/short_round_cex.py -- the attack below is that script's).

Hole: inside a round every lane steps until t = lens[0]; the LAST lane of a round whose
length n is not a multiple of K ran past its own segment end L and its stores landed in
LayeredByteMem.own[i], which C3 compares with the draft delta D_i.  A draft whose D_i
held those stores passed C3, and the next round's base M (+) D_0 (+) ... held stores the
serial machine had not made yet.  Fix (doom_verify.py): LayeredByteMem.live masks every
store of a lane at t >= lens[b].

Program (translated-stream indices; A = 0x20000):
  0-7 IMM 0 ; 8 IMM A ; 9 PSH ; 10 IMM A ; 11 LI ; 12 IMM 7 ; 13 SI ; 14 HALT
K=8, B=2.  Round 0 = steps 0..10 (n=11), round 1 = steps 11..12 (n=2).

Checks (real E1LaneVerifier / doom_verify classes; serial truth = run_machine_bc.build,
the serial runner's own machine + shim, stepped with its step()):
  R1 attack (D_i := every store the lane makes in steps 0..K-1) is REJECTED in round 0.
  R2 the honest draft with the same short rounds is accepted in full and every accepted
     state equals the serial state (short rounds stay usable).
  R3 control: with the mask disabled (live forced None) the attack is accepted and
     diverges from serial at step 12 -- the test discriminates.
PROOF_RESULT: PROVEN iff R1, R2 and R3 hold (TEST: one fixed attack, not a proof).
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
K, B = 8, 2


def serial_trace(nsteps):
    RB.use_machine("fp64")
    vm, ref = RB.build(TCODE, b"\0", mem="shim")
    out = []
    for _ in range(nsteps):
        vm.io._cur_sp = RB.ADAPTER.regs(vm)[2]
        vm.step()
        out.append(tuple(int(x) & MASK for x in RB.ADAPTER.regs(vm)))
        ref.step(None)
        assert (ref.pc, ref.ax & MASK, ref.sp, ref.bp) == out[-1], "serial machine != reference"
    return out


def boot():
    RB.use_machine("fp64")
    vm0, _ref0 = RB.build(TCODE, b"\0", mem="shim")
    pages0 = {k: bytes(v) for k, v in vm0.mem.core[0].snapshot_nonzero().items()}
    return pages0, tuple(int(x) for x in RB.ADAPTER.regs(vm0))


def lane_states(pages, start, nsteps, ext0):
    """What an attacker computes offline: the lane's own registers from `start` on the
    (possibly poisoned) base `pages` -- run verify_round with a dummy draft and read the
    lane's output back through a 1-lane verifier."""
    lv = E.E1LaneVerifier(TCODE, 1, K)
    vm = lv.vm
    lv.mem.set_round({k: bytearray(v) for k, v in pages.items()}, [{}], 1)
    dt = vm.dtype
    vm.PC = torch.tensor([start[0]], dtype=dt); vm.AX = torch.tensor([start[1]], dtype=dt)
    vm.SP = torch.tensor([start[2]], dtype=dt); vm.BP = torch.tensor([start[3]], dtype=dt)
    vm.halted = torch.zeros(1, dtype=torch.bool)
    out = []
    for _ in range(nsteps):
        op_f, _i, _r = vm.code.fetch(vm.PC)
        lv.mem.byte_lane = (lv.oh(op_f, lv.NUM_OPS)[:, lv.CIS.SC] > 0.5).tolist()
        lv.step_fn(vm)
        out.append(tuple(int(round(float(x[0]))) & MASK for x in (vm.PC, vm.AX, vm.SP, vm.BP)))
    return np.array(out, dtype=np.int64)


def run(ser, attack, mask_on):
    """Two rounds (n=11, n=2).  attack: D_i := the lane's whole own store set (steps
    0..K-1 incl. those past the segment end); else the honest delta = stores of steps
    < L only (= what the serial machine stored in the segment)."""
    pages0, regs0 = boot()
    ext0 = ((), 3, E.LiteHost().state(b""))
    lv = E.E1LaneVerifier(TCODE, B, K)
    if not mask_on:                                    # control: the pre-fix verifier
        orig = lv.mem.write

        def write_nomask(addr, val, active, _o=orig, _m=lv.mem):
            _m.live = None
            return _o(addr, val, active)
        lv.mem.write = write_nomask
    pages = {k: bytearray(v) for k, v in pages0.items()}
    st0 = np.array(ser[:11], dtype=np.int64)
    if attack:
        probe = [dict(delta={}, ext=ext0, out=b""), dict(delta={}, ext=ext0, out=b"")]
        lv.verify_round(pages, regs0, ext0, st0, probe, ext0)
        deltas = [dict(lv.mem.own[0]), dict(lv.mem.own[1])]
        if mask_on:      # the attacker's delta is the UNMASKED own set: recompute it
            lv_u = E.E1LaneVerifier(TCODE, B, K)
            o_w = lv_u.mem.write

            def w2(addr, val, active, _o=o_w, _m=lv_u.mem):
                _m.live = None
                return _o(addr, val, active)
            lv_u.mem.write = w2
            lv_u.verify_round(pages, regs0, ext0, st0, probe, ext0)
            deltas = [dict(lv_u.mem.own[0]), dict(lv_u.mem.own[1])]
    else:
        # honest: the serial machine's byte stores per segment (steps 0..7, 8..10)
        deltas = []
        for lo, hi in ((0, 8), (8, 11)):
            RB.use_machine("fp64")
            vm, _ = RB.build(TCODE, b"\0", mem="shim")
            for t in range(hi):
                if t == lo:
                    before = {k: bytes(v) for k, v in vm.mem.core[0].snapshot_nonzero().items()}
                vm.io._cur_sp = RB.ADAPTER.regs(vm)[2]
                vm.step()
            after = {k: bytes(v) for k, v in vm.mem.core[0].snapshot_nonzero().items()}
            d = {}
            for k in set(before) | set(after):
                b0 = before.get(k, bytes(1 << 16)); b1 = after.get(k, bytes(1 << 16))
                for o in range(1 << 16):
                    if b0[o] != b1[o]:
                        d[(k << 16) + o] = b1[o]
            # a word store writes 4 bytes even when one is unchanged: add the lane's
            # stored bytes that equal the old value (C3 accepts either form)
            deltas.append(d)
    segs0 = [dict(delta=deltas[0], ext=ext0, out=b""), dict(delta=deltas[1], ext=ext0, out=b"")]
    r0 = lv.verify_round(pages, regs0, ext0, st0, segs0, ext0)
    res = dict(round0=dict(prefix=r0["prefix"], n=r0["n"], why=r0["why"]))
    if r0["why"] is not None or r0["prefix"] < r0["n"]:
        res["accepted"] = [tuple(map(int, s)) for s in st0[:r0["prefix"]]]
        return res
    DV.apply_deltas(pages, [g["delta"] for g in segs0])
    start1 = tuple(int(x) for x in st0[-1])
    st1 = lane_states(pages, start1, 2, ext0)          # draft = what the lane computes
    r1 = lv.verify_round(pages, start1, ext0, st1, [dict(delta={}, ext=ext0, out=b"")], ext0)
    res["round1"] = dict(prefix=r1["prefix"], n=r1["n"], why=r1["why"])
    acc = [tuple(map(int, s)) for s in st0] + [tuple(map(int, s)) for s in st1[:r1["prefix"]]]
    res["accepted"] = acc
    return res


def main():
    ser = serial_trace(13)
    out = {}
    for name, attack, mask in (("R1_attack_fixed", True, True), ("R2_honest_fixed", False, True),
                               ("R3_attack_unmasked_control", True, False)):
        r = run(ser, attack, mask)
        acc = r["accepted"]
        div = [i for i, (a, s) in enumerate(zip(acc, ser)) if a != s]
        r.update(n_accepted=len(acc), first_divergent_step=(div[0] + 1) if div else None)
        r.pop("accepted")
        out[name] = r
        print(name, json.dumps(r, default=str), flush=True)
    R1 = out["R1_attack_fixed"]["first_divergent_step"] is None and \
        out["R1_attack_fixed"]["round0"]["why"] is not None
    R2 = (out["R2_honest_fixed"]["n_accepted"] == 13
          and out["R2_honest_fixed"]["first_divergent_step"] is None)
    R3 = out["R3_attack_unmasked_control"]["first_divergent_step"] is not None
    out["verdict"] = dict(R1=R1, R2=R2, R3=R3)
    json.dump(out, open(os.path.join(HERE, "results_short_round.json"), "w"), indent=1,
              default=str)
    if R1 and R2 and R3:
        print(f"PROOF_RESULT: PROVEN short-round hole closed: the attack is rejected in round 0 "
              f"({out['R1_attack_fixed']['round0']['why']}); honest short rounds (n=11, n=2) "
              f"accepted 13/13 == serial; control without the store mask accepts the attack "
              f"and diverges at step {out['R3_attack_unmasked_control']['first_divergent_step']}")
        return 0
    print(f"PROOF_RESULT: REFUTED {out['verdict']}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
