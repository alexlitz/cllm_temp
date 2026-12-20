#!/usr/bin/env python3
"""Basic-block profile of the e8d9b910 image over scripted frames (program-specialised evaluation study).
*[draft — AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.18

Runs the native reference (FastRef) from a frame checkpoint for N scripted frames and records, per executed
step, the PC of the instruction it executed (the PC word of the step's input frame).  Static basic blocks:
leaders = 0, every branch / jump / call target, the instruction after every control transfer (JMP BZ BNZ JSR
LEV EXIT) and after every request / I/O instruction.  Reports: steps, per-opcode step counts, per-block
execution counts and steps, coverage of the top-k blocks, block-length distribution (steps per block entry).

    block_profile.py --ckpt /dev/shm/.../refck_e/frame00_read.pkl --img ~/c4_runs/steps_opt/r2_e_o2.c4img --frames 10 --out x.json
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

NAMES = ("LEA IMM JMP JSR BZ BNZ ENT ADJ LEV LI LC SI SC PSH OR XOR AND EQ NE LT GT LE GE SHL SHR ADD SUB MUL "
         "DIV MOD OPEN READ CLOS PRTF MALC X35 X36 X37 EXIT NOP LSEEK FSTAT").split()
CTRL = {2, 3, 4, 5, 8, 38}                     # JMP JSR BZ BNZ LEV EXIT
REQ = {30, 31, 32, 33, 40, 41, 64, 65}          # requests + PUTCHAR (stop / I/O)


def opname(o):
    return NAMES[o] if o < len(NAMES) else {64: "GETCHAR", 65: "PUTCHAR"}.get(o, str(o))


def leaders(ops, imms):
    n = len(ops)
    L = np.zeros(n + 1, bool)
    L[0] = True
    for i in range(n):
        o = int(ops[i])
        if o in (2, 3, 4, 5):
            t = int(imms[i])
            if 0 <= t < n:
                L[t] = True
        if o in CTRL or o in REQ:
            L[i + 1] = True
    return L[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--img", required=True)
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--keys", default="script")
    ap.add_argument("--out", required=True)
    ap.add_argument("--npz", default=None, help="also save the per-PC execution counts")
    a = ap.parse_args()
    from c4_min.minparam_frames import e1m1_faithful as EF
    from c4_min.minparam_frames.frref import FastRef
    from c4_min.minparam_frames import codec as C
    prog = EF.load_program(a.img, None, True)
    tool = EF.make_tool(a.keys, "word")
    fr = FastRef(prog, tool)
    st = pickle.load(open(a.ckpt, "rb"))["ref"]
    fr.load(st)
    ops, imms = fr.ops, fr.imms
    n = len(ops)
    cnt = np.zeros(n + 1, np.int64)
    f0 = len(tool.frames)
    out = np.empty(35 * (1 << 20) + 1, np.uint16)
    cur = int(fr.pc)                       # PC the next step executes
    steps0 = int(fr.steps)
    t0 = time.time()
    while len(tool.frames) < f0 + a.frames:
        toks, evs, halted = fr.run(1 << 20, out)
        assert not halted
        k = len(toks) // 35
        fr_ = toks[:k * 35].reshape(k, 35).astype(np.int64)
        post = fr_[:, 1] | (fr_[:, 2] << 8) | (fr_[:, 3] << 16) | (fr_[:, 4] << 24)
        exe = np.concatenate([[cur], post[:-1]])
        cnt += np.bincount(exe, minlength=n + 1)[:n + 1]
        cur = int(post[-1])
    steps = int(fr.steps) - steps0
    assert int(cnt.sum()) == steps, (int(cnt.sum()), steps)
    wall = time.time() - t0
    L = leaders(ops, imms)
    bid = np.cumsum(L) - 1                 # block id per pc
    nb = int(bid[-1]) + 1
    starts = np.nonzero(L)[0]
    lens = np.diff(np.concatenate([starts, [n]]))
    bsteps = np.bincount(bid, weights=cnt[:n], minlength=nb).astype(np.int64)
    bent = cnt[starts]                     # entries = executions of the leader
    # sanity: inside a block every instruction runs as often as the leader, except where a request op stops early
    order = np.argsort(-bsteps)
    tot = bsteps.sum()
    cov = {}
    for kk in (1, 5, 10, 20, 50, 100, 200, 500, 1000):
        cov[kk] = float(bsteps[order[:kk]].sum() / tot)
    ex = np.nonzero(bsteps)[0]
    opc = np.bincount(ops[:n], weights=cnt[:n], minlength=70).astype(np.int64)
    per_op = {opname(o): int(opc[o]) for o in np.argsort(-opc) if opc[o]}
    top = []
    for b in order[:40]:
        s0, ln = int(starts[b]), int(lens[b])
        top.append(dict(block=int(b), start=s0, len=ln, entries=int(bent[b]), steps=int(bsteps[b]),
                        share=round(float(bsteps[b] / tot), 5),
                        code=" ".join(opname(int(ops[i])) + (f"({int(imms[i])})" if int(ops[i]) in (0, 1, 2, 3, 4, 5, 6, 7) else "")
                                      for i in range(s0, s0 + min(ln, 24)))))
    # dynamic steps per block entry (straight-line run length actually executed)
    ent = bent[ex]
    avg_len = float(bsteps[ex].sum() / max(1, ent.sum()))
    # fetch-constant fraction: every step's instruction is a function of its PC (all of them); the ones whose
    # NEXT PC is also code-determined (no taken-or-not branch, no LEV / JSR-to-dynamic): non-control ops + JMP + JSR
    nextpc_static = int(sum(opc[o] for o in range(70) if o not in (4, 5, 8)))
    rep = dict(image=prog["image"]["sha256"][:8], frames=a.frames, steps=steps, wall_s=round(wall, 1),
               n_code=n, n_blocks=nb, blocks_executed=int(len(ex)), pcs_executed=int((cnt[:n] > 0).sum()),
               steps_per_block_entry=round(avg_len, 3),
               coverage_top_k_blocks={str(k): round(v, 5) for k, v in cov.items()},
               blocks_for_coverage={str(p): int(np.searchsorted(np.cumsum(bsteps[order]) / tot, p) + 1)
                                    for p in (0.5, 0.8, 0.9, 0.95, 0.99)},
               per_opcode_steps=per_op,
               next_pc_code_determined_share=round(nextpc_static / steps, 5),
               top_blocks=top)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    if a.npz:
        np.savez_compressed(a.npz, cnt=cnt[:n])
    print(json.dumps({k: v for k, v in rep.items() if k != "top_blocks"}, indent=1))
    for t in top[:15]:
        print(t)


if __name__ == "__main__":
    main()
