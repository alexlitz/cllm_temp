#!/usr/bin/env python3
"""slot_hazard.py — where does the shipped machines' value-per-slot memory first
disagree with byte memory on the LOOPING Doom image?

Pure-python models only (no machine): the machine-ABI replica with one value
cell per address (``m3_translate_check.MachineABIReplica``, the model the
unshimmed packages implement) against the plain-bytes reference, same
translated stream, same unsigned DIV/MOD, same input rule; stops at the first
step where (pc, AX, SP, BP) differ.
"""
import argparse
import json
import os
import sys

import common as C

sys.path.insert(0, C.DM)
from translate_signed import translate_doom_signed  # noqa: E402
import m3_translate_check as M3M  # noqa: E402

M = C.MASK


class SlotRef(M3M.MachineABIReplica):
    def __init__(self, tcode, data, stack_top):
        super().__init__(tcode, data, stack_top=stack_top)
        self.host = C.Host(self.stdout)

    def step(self, argc_at):
        op = self.code[self.pc][0]
        if op == 28 or op == 29:
            self.pc += 1
            x, y = self.rw(self.sp), self.ax
            self.ax = 0 if y == 0 else ((x // y if op == 28 else x % y) & M)
            self.sp += 4
            return self.pc - 1, self.ax
        return super().step(argc_at)

    def syscall(self, op, argv):
        if op == C.READ and argv[0] == 0:
            chunk = self.host.read_stdin(argv[2])
            for i, b in enumerate(chunk):
                self.wb(argv[1] + i, b)
            return len(chunk)
        r = M3M.MachineABIReplica.syscall(self, op, argv)
        if op in (C.PUTCHAR, C.PRTF):
            self.host.after_output()
        return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-steps", type=int, default=400_000_000)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    os.chdir(C.WAD_DIR)
    code, data, argc_at, hdr = C.load_c4img()
    tcode, src = translate_doom_signed(code, argc_at)
    flat = C.make_reference_class()(tcode, bytes(data), hdr["stack_top"])
    slot = SlotRef(tcode, bytes(data), hdr["stack_top"])
    n = doom = 0
    res = dict(first_difference=None)
    while n < a.max_steps:
        pc0 = flat.pc
        if src[pc0] is not None:
            doom += 1
        flat.step(None)
        slot.step(None)
        n += 1
        if (flat.pc, flat.ax & M, flat.sp, flat.bp) != (slot.pc, slot.ax & M, slot.sp, slot.bp):
            res["first_difference"] = dict(
                translated_step=n - 1, doom_step=doom, doom_instruction=src[pc0],
                op=list(tcode[pc0]), byte_memory_ax=hex(flat.ax & M),
                value_per_slot_ax=hex(slot.ax & M),
                frames_done=flat.host.frames)
            break
        if n % 20_000_000 == 0:
            print(f"  {n:,} steps equal", flush=True)
    res.update(steps_compared=n, doom_steps=doom)
    print(json.dumps(res, indent=1))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
