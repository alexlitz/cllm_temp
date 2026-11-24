#!/usr/bin/env python3
"""gate_signed_div.py — gate for the signed DIV/MOD bridge (translate_signed.py).

A program of operand pairs is run on the REAL machine (shipped fp64 or fp32
package, unmodified datapath) in lockstep with the unsigned-DIV reference.  For
every pair the value the bridge leaves in AX must equal C's truncating signed
division / remainder (what the Doom port's source VM, c4vm32, computes), and SP
must be back at its starting value.  A negative control runs the same operands
through the machine's bare DIV/MOD and counts how many differ from signed.

    PYTHONHASHSEED=0 python gate_signed_div.py --machine fp64 --pairs 300 \
        --json results/gate_signed_div_fp64.json
"""
import argparse
import json
import random
import sys
import time

import common as C
import translate_signed as TS

M = C.MASK


def sx(v):
    v &= M
    return v - (1 << 32) if v & 0x80000000 else v


def c_div(x, y):
    x, y = sx(x), sx(y)
    if y == 0:
        return 0
    q = abs(x) // abs(y)
    return (-q if (x < 0) != (y < 0) else q) & M


def c_mod(x, y):
    x, y = sx(x), sx(y)
    if y == 0:
        return 0
    r = abs(x) % abs(y)
    return (-r if x < 0 else r) & M


def pairs(n, seed):
    rng = random.Random(seed)
    edge = [0, 1, 2, 3, 7, 0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFFFF,
            0xFFFFFFFE, 0xFFFF0000, 0x10000, 0xFFFFC000, 65535, 0xFFFFFF00]
    out = [(a, b) for a in edge for b in edge]
    rng.shuffle(out)
    out = out[:max(0, n // 2)]
    while len(out) < n:
        k = rng.choice((8, 16, 31, 32))
        a = rng.getrandbits(32) if rng.random() < .5 else (-rng.getrandbits(k)) & M
        b = rng.getrandbits(rng.choice((4, 12, 20, 32)))
        if rng.random() < .5:
            b = (-b) & M
        out.append((a, b))
    return out


def program(ps, bridged):
    """Each pair twice (DIV then MOD).  Returns (code, checkpoints) where
    checkpoints = [(pc after the operation completes, op, x, y)]."""
    body, checks = [], []
    n_body = sum(2 * (7 if bridged else 6) for _ in ps) + 1
    sdiv_at = n_body
    sdiv = TS.helper(TS.DIV, sdiv_at)
    smod_at = sdiv_at + len(sdiv)
    smod = TS.helper(TS.MOD, smod_at)
    for x, y in ps:
        for op, at in ((TS.DIV, sdiv_at), (TS.MOD, smod_at)):
            body += [(TS.IMM, x), (TS.PSH, 0), (TS.PSH, 0), (TS.IMM, y)]
            if bridged:
                body += [(TS.PSH, 0), (TS.JSR, at), (TS.ADJ, 3)]
            else:
                body += [(op, 0), (TS.ADJ, 1)]
            checks.append((len(body), op, x, y))
    body.append((TS.EXIT, 0))
    assert len(body) == n_body
    return body + sdiv + smod, checks


def run(machine, ps, bridged):
    code, checks = program(ps, bridged)
    vm, ref, adapter = C.build(code, b"", machine, 0x10000000)
    want = {pc: (op, x, y) for pc, op, x, y in checks}
    done = wrong = regdiff = steps = 0
    examples = []
    t0 = time.time()
    while not bool(vm.halted[0]) and not ref.halted:
        vm.io._cur_sp = adapter.regs(vm)[2]
        vm.step()
        ref.step(None)
        steps += 1
        rm = adapter.regs(vm)
        if rm != (ref.pc, ref.ax & M, ref.sp, ref.bp):
            regdiff += 1
        if rm[0] in want and (steps == 1 or True):
            op, x, y = want[rm[0]]
            # the checkpoint pc is reached once, right after the trailing ADJ
            exp = c_div(x, y) if op == TS.DIV else c_mod(x, y)
            done += 1
            if rm[1] != exp or rm[2] != 0x10000000:
                wrong += 1
                if len(examples) < 5:
                    examples.append(dict(op="DIV" if op == TS.DIV else "MOD",
                                         x=hex(x), y=hex(y), machine=hex(rm[1]),
                                         signed=hex(exp), sp=hex(rm[2])))
    return dict(operations=done, expected_operations=len(checks),
                differ_from_signed=wrong, machine_vs_reference_register_diffs=regdiff,
                machine_steps=steps, steps_per_operation=round(steps / max(1, done), 1),
                halted=[bool(vm.halted[0]), bool(ref.halted)],
                wall_s=round(time.time() - t0, 1), examples=examples)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", choices=("fp64", "fp32", "bytecell"), default="fp64")
    ap.add_argument("--pairs", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    ps = pairs(a.pairs, a.seed)
    neg = sum(1 for x, y in ps if sx(x) < 0 or sx(y) < 0)
    br = run(a.machine, ps, True)
    bare = run(a.machine, ps, False)
    ok = (br["differ_from_signed"] == 0 and br["operations"] == 2 * len(ps)
          and br["machine_vs_reference_register_diffs"] == 0
          and br["halted"] == [True, True] and bare["differ_from_signed"] > 0)
    res = dict(machine=a.machine, pairs=len(ps), pairs_with_a_negative_operand=neg,
               bridged=br, bare_machine_divmod_negative_control=bare, ok=ok)
    print(json.dumps(res, indent=1))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    print("OK" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
