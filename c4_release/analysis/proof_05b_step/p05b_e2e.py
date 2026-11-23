"""End-to-end single-step exhaustion on the actual sparse 0.5B weights (CSR order).

A CASE is (op, imm, previous-frame registers).  The context is

    BOS | program (NOP at index 0, then the case instructions) | SEED | seed frame
        | previous frame (35 tokens, registers of the case, MNP, END) | new frame

and the model's argmax at each of the 35 rows that emit the new frame must equal the
reference step (p05b_spec.step, empty memory unless the sweep builds history).  The
previous frame is teacher-forced with the case's registers, so the step function is
exercised on arbitrary register values without executing a program to reach them.

Run:  python p05b_e2e.py <sweep> [<sweep> ...] | all      (8 worker processes, 1 thread each)
Results: results/e2e_<sweep>.json
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p05b_spec as S  # noqa: E402
from c4_min import isa  # noqa: E402

RES = Path(__file__).resolve().parent / "results"
M32 = 0xFFFFFFFF
WORKERS = int(os.environ.get("P05B_WORKERS", "8"))
KPROG = 96          # instructions per program for imm-varying sweeps
_W = {}


def _winit():
    torch.set_num_threads(1)
    import p05b_harness as H
    _W["H"] = H
    _W["m"] = H.model()
    _W["cache"] = {}


def _wrun(task):
    key, prefix, suffix, n_check = task
    H, m = _W["H"], _W["m"]
    if key not in _W["cache"]:
        _W["cache"].clear()
        _, c = m.forward(torch.tensor([prefix]), keep=[0], want_cache=True)
        _W["cache"][key] = c
    r = H.check_stream(m, prefix, torch.from_numpy(suffix), n_check, batch=64,
                       cache=_W["cache"][key])
    return key, r["wrong"], r["min_margin"].numpy()


def mix(i, salt=0):
    """deterministic 32-bit scrambler for 'irrelevant' register values"""
    x = (i * 0x9E3779B1 + salt * 0x85EBCA6B + 0x1234567) & M32
    x ^= x >> 15
    x = (x * 0x2C1B3C6D) & M32
    x ^= x >> 12
    x = (x * 0x297A2D39) & M32
    return x ^ (x >> 15)


def build_tasks(cases, chunk=256):
    """cases: list of dict(op, imm, st[, tail]) -> tasks + per-task case index lists."""
    groups = {}
    for ci, c in enumerate(cases):
        groups.setdefault((c["op"], c["imm"] & M32), []).append(ci)
    keys = list(groups)
    tasks, index = [], []
    for g in range(0, len(keys), KPROG):
        sub = keys[g:g + KPROG]
        code = [isa.Instr(isa.NOP, 0)] + [isa.Instr(o, i) for o, i in sub]
        pre = S.prompt(code)
        rows, idx = [], []
        for pc, k in enumerate(sub, 1):
            for ci in groups[k]:
                c = cases[ci]
                st = dict(c["st"], pc=pc)
                cur = S.step(c["op"], c["imm"], st, {})
                rows.append([pre[-1]] + S.frame_tokens(st) + S.frame_tokens(cur) +
                            ([S.T_HALT] if cur["halt"] else []))
                idx.append(ci)
        ln = {len(r) for r in rows}
        assert len(ln) == 1, "mixed HALT / non-HALT in one sweep"
        arr = np.asarray(rows, dtype=np.int64)
        n_check = arr.shape[1] - 36
        for s in range(0, len(rows), chunk):
            tasks.append(((g, len(tasks) * 0 + g), pre[:-1], arr[s:s + chunk], n_check))
            index.append(idx[s:s + chunk])
    return tasks, index


def run_cases(name, cases, note=""):
    import multiprocessing as mp
    t0 = time.time()
    tasks, index = build_tasks(cases)
    n_check = tasks[0][3]
    wrong, minm = [], np.full(n_check, np.inf)
    ctx = mp.get_context("fork")
    with ctx.Pool(WORKERS, initializer=_winit) as pool:
        done = 0
        for ti, (key, w, mm) in enumerate(pool.imap(_wrun, tasks, chunksize=1)):
            for (b, col, got, want, marg) in w:
                c = cases[index[ti][b]]
                wrong.append(dict(op=c["op"], imm=c["imm"], st=c["st"], offset=col - 35,
                                  got=got, want=want, margin=marg))
            minm = np.minimum(minm, mm)
            done += len(index[ti])
            if ti % 50 == 0:
                print(f"  [{name}] {done}/{len(cases)} wrong={len(wrong)} "
                      f"{time.time() - t0:.0f}s", flush=True)
    out = dict(sweep=name, note=note, cases=len(cases), tokens_checked=len(cases) * n_check,
               wrong=len(wrong), wrong_examples=wrong[:40],
               min_margin_by_offset=[float(x) for x in minm], min_margin=float(minm.min()),
               order="csr", seconds=round(time.time() - t0, 1))
    RES.mkdir(exist_ok=True)
    (RES / f"e2e_{name}.json").write_text(json.dumps(out, indent=1))
    print(f"[{name}] cases={len(cases)} tokens={out['tokens_checked']} wrong={len(wrong)} "
          f"min_margin={out['min_margin']:.4g} {out['seconds']}s", flush=True)
    return out


def bg(i, salt, **kw):
    """background previous-frame registers (scrambled), overridden by kw"""
    st = dict(ax=mix(i, salt + 1), sp=mix(i, salt + 2), bp=mix(i, salt + 3), stk=mix(i, salt + 4))
    st.update(kw)
    return st


def word(bs):
    return sum((b & 255) << (8 * j) for j, b in enumerate(bs))


# ------------------------------------------------------------------ designs ---
def adder_triples(sub=False):
    """Greedy packing: every (A_j, B_j, cin_j) of the byte adder at every byte position
    j (cin_0 fixed: 0 for ADD, 1 for SUB) appears in at least one case.  For SUB the
    adder's B operand is ~AX; the triple is recorded in adder terms (a, ~b, c)."""
    need = [dict() for _ in range(4)]            # need[j][c] = list of (a, b) still wanted
    rng = random.Random(7)
    for j in range(4):
        for c in ((1,) if sub else (0,)) if j == 0 else (0, 1):
            pairs = [(a, b) for a in range(256) for b in range(256)]
            rng.shuffle(pairs)
            need[j][c] = pairs
    full = {j: {c: None for c in need[j]} for j in range(4)}
    out = []
    while any(need[j][c] for j in range(4) for c in need[j]):
        c = 1 if sub else 0
        A, Bv = [], []
        for j in range(4):
            if need[j][c]:
                # prefer a pair whose carry-out feeds the fuller class of the next byte
                want = None
                if j < 3:
                    n0, n1 = len(need[j + 1][0]), len(need[j + 1][1])
                    want = 1 if n1 > n0 else 0
                pick = len(need[j][c]) - 1
                if want is not None:
                    for t in range(len(need[j][c]) - 1, max(-1, len(need[j][c]) - 40), -1):
                        a, b = need[j][c][t]
                        if (a + b + c >= 256) == bool(want):
                            pick = t
                            break
                a, b = need[j][c].pop(pick)
            else:
                want = None
                if j < 3:
                    want = 1 if len(need[j + 1][1]) > len(need[j + 1][0]) else 0
                while True:
                    a, b = rng.randrange(256), rng.randrange(256)
                    if want is None or (a + b + c >= 256) == bool(want):
                        break
            A.append(a)
            Bv.append(b)
            c = 1 if a + b + c >= 256 else 0
        stk = word(A)
        ax = word([255 - b for b in Bv]) if sub else word(Bv)
        out.append((stk, ax))
    return out


def sw_add():
    return [dict(op=isa.ADD, imm=0, st=bg(i, 10, stk=s, ax=a))
            for i, (s, a) in enumerate(adder_triples(False))]


def sw_sub():
    return [dict(op=isa.SUB, imm=0, st=bg(i, 11, stk=s, ax=a))
            for i, (s, a) in enumerate(adder_triples(True))]


def _pairs4(i):
    a, b = i >> 8, i & 255
    return (word([(a + 57 * j) & 255 for j in range(4)]),
            word([(b + 101 * j) & 255 for j in range(4)]))


def sw_bitwise(op):
    def f():
        return [dict(op=op, imm=0, st=bg(i, 20 + op, stk=_pairs4(i)[0], ax=_pairs4(i)[1]))
                for i in range(65536)]
    return f


def sw_cmp_full(op):
    """all (a, b) byte pairs at each byte position with all HIGHER bytes equal (so the
    position is the deciding one) and lower bytes scrambled."""
    def f():
        out = []
        for j in range(4):
            for i in range(65536):
                a, b = i >> 8, i & 255
                hi = mix(i, 31 + j)
                lo_s, lo_a = mix(i, 41 + j), mix(i, 51 + j)
                A = [(lo_s >> (8 * k)) & 255 for k in range(4)]
                Bv = [(lo_a >> (8 * k)) & 255 for k in range(4)]
                A[j], Bv[j] = a, b
                for k in range(j + 1, 4):
                    A[k] = Bv[k] = (hi >> (8 * k)) & 255
                if i % 16 == 0:                 # also the fully-equal-below variant
                    for k in range(j):
                        Bv[k] = A[k]
                out.append(dict(op=op, imm=0, st=bg(i, 60 + j, stk=word(A), ax=word(Bv))))
        return out
    return f


def sw_cmp_mixed(op):
    def f():
        out = []
        for i in range(65536):
            a, b = i >> 8, i & 255
            j = mix(i, 77) % 4
            hi = mix(i, 31)
            A = [(mix(i, 41) >> (8 * k)) & 255 for k in range(4)]
            Bv = [(mix(i, 51) >> (8 * k)) & 255 for k in range(4)]
            A[j], Bv[j] = a, b
            for k in range(j + 1, 4):
                A[k] = Bv[k] = (hi >> (8 * k)) & 255
            if a == b and i % 3 == 0:
                Bv = list(A)
            out.append(dict(op=op, imm=0, st=bg(i, 70 + op, stk=word(A), ax=word(Bv))))
        return out
    return f


def sw_mul():
    out = []
    for i in range(65536):                       # all 8x8 products, low bytes
        out.append(dict(op=isa.MUL, imm=0, st=bg(i, 80, stk=i >> 8, ax=i & 255)))
    for l in range(32):                          # every single-bit pair + all-ones rows
        for r in range(32):
            out.append(dict(op=isa.MUL, imm=0, st=bg(l * 32 + r, 81, stk=1 << l, ax=1 << r)))
            out.append(dict(op=isa.MUL, imm=0, st=bg(l * 32 + r, 82, stk=M32 >> l, ax=M32 >> r)))
            out.append(dict(op=isa.MUL, imm=0, st=bg(l * 32 + r, 83, stk=(M32 << l) & M32, ax=M32 >> r)))
    for i in range(8192):                        # byte products at every byte-position pair
        a, b = mix(i, 84) & 255, mix(i, 85) & 255
        for bi in range(4):
            for bj in range(4):
                if (i + bi * 4 + bj) % 16 == 0:
                    out.append(dict(op=isa.MUL, imm=0, st=bg(i, 86, stk=a << (8 * bi), ax=b << (8 * bj))))
    for i in range(60000):                       # scrambled 32x32 (BATTERY part)
        out.append(dict(op=isa.MUL, imm=0, st=bg(i, 87)))
    return out


def sw_shift(op):
    def f():
        out = []
        vals = [1 << k for k in range(32)] + [M32 ^ (1 << k) for k in range(32)] + \
               [0, M32, 0x80000000, 0x7FFFFFFF, 0xAAAAAAAA, 0x55555555] + \
               [mix(k, 90) for k in range(186)]
        for cnt in range(32):
            for i, v in enumerate(vals):
                out.append(dict(op=op, imm=0, st=bg(cnt * 256 + i, 91, stk=v, ax=cnt)))
        big = [32, 33, 63, 64, 255, 256, 0x100, 0x1F00, 0x10000, 0x80000000, M32, 0xFFFFFFE0,
               0x20, 0x21, 0x3F, 0x40, 0x1000001F, 0x00010005] + [1 << k for k in range(5, 32)] + \
              [(1 << k) | (mix(k, 92) & 31) for k in range(5, 32)] + [mix(k, 93) | 32 for k in range(64)]
        for cnt in big:
            for i, v in enumerate(vals[:96]):
                out.append(dict(op=op, imm=0, st=bg(cnt + i, 94, stk=v, ax=cnt & M32)))
        return out
    return f


def _bytevals(i_salt, n_extra=0):
    """words in which each byte position takes every value 0..255 (others scrambled),
    plus carry/borrow-chain shapes"""
    out = []
    for j in range(4):
        for v in range(256):
            for variant in range(3):
                w = mix(v * 4 + j, i_salt + variant)
                bs = [(w >> (8 * k)) & 255 for k in range(4)]
                bs[j] = v
                if variant == 1:
                    for k in range(j):
                        bs[k] = 0xFF if k else 0xFC      # carry chain into byte j on +4/+8
                if variant == 2:
                    for k in range(j):
                        bs[k] = 0x00                     # borrow chain into byte j on -4
                out.append(word(bs))
    return out


def sw_regops():
    """register-copy / +-const opcodes with no immediate: every byte value at every
    byte position of the register the opcode moves, with carry and borrow chains."""
    out = []
    for op in (isa.PSH, isa.NOP, isa.LI, isa.LC, isa.SI, isa.SC, isa.LEV):
        for i, w in enumerate(_bytevals(100 + op)):
            w2 = _bytevals(140 + op)[(i * 7 + 3) % 3072]
            if op == isa.PSH:        # sp-4 borrow, MADDR=sp-4, MVAL=STK'=ax
                st = bg(i, 110, sp=w, ax=w2)
            elif op in (isa.SI, isa.SC):   # MADDR=stk, MVAL=ax, sp+4
                st = bg(i, 111, stk=w, ax=w2, sp=_bytevals(150 + op)[(i * 5 + 1) % 3072])
            elif op == isa.LEV:      # sp = bp+8, loads at bp, bp+4 (empty memory -> 0)
                st = bg(i, 112, bp=w)
            elif op in (isa.LI, isa.LC):   # load address = ax (empty memory -> 0)
                st = bg(i, 113, ax=w)
            else:
                st = bg(i, 114, ax=w, sp=w2)
            out.append(dict(op=op, imm=0, st=st))
    # SI/SC store-to-STK forwarding: store address overlaps the new top of stack
    for op in (isa.SI, isa.SC):
        for i in range(512):
            sp = mix(i, 120)
            for d in range(-4, 5):
                out.append(dict(op=op, imm=0, st=bg(i, 121, sp=sp, stk=(sp + 4 + d) & M32)))
    # pops: sp+4 carry chains for every pop opcode
    for op in (isa.ADD, isa.SUB, isa.MUL, isa.SHL, isa.SHR, isa.OR, isa.XOR, isa.AND,
               isa.EQ, isa.NE, isa.LT, isa.GT, isa.LE, isa.GE):
        for i, w in enumerate(_bytevals(160 + op)[::3] + _bytevals(160 + op)[1::3]):
            st = bg(i, 115, sp=w)
            if op in (isa.SHL, isa.SHR):
                st["ax"] &= 31
            out.append(dict(op=op, imm=0, st=st))
    return out


def sw_halt():
    return [dict(op=isa.HALT, imm=0, st=bg(i, 130)) for i in range(2048)]


def _imms(salt):
    out = []
    for j in range(4):
        for v in range(256):
            w = mix(v * 4 + j, salt)
            bs = [(w >> (8 * k)) & 255 for k in range(4)]
            bs[j] = v
            out.append(word(bs))
            out.append(v << (8 * j))
    return out + [0, 1, M32, 0x80000000, 0x7FFFFFFF, 0x3FFFFFFF, 0x40000000, 0xC0000000]


def sw_immops():
    """immediate opcodes: every byte value at every immediate byte position (and every
    byte value at every position of the register it is added to)."""
    out = []
    n = 0
    for op in (isa.IMM, isa.JMP, isa.JSR, isa.BZ, isa.BNZ, isa.LEA, isa.ADJ, isa.ENT):
        for imm in _imms(200 + op):
            for rep in range(2 if op in (isa.BZ, isa.BNZ, isa.LEA, isa.ADJ, isa.ENT) else 1):
                n += 1
                st = bg(n, 210 + op)
                if op in (isa.BZ, isa.BNZ):
                    st["ax"] = 0 if rep == 0 else (1 << (n % 32) if n % 3 else mix(n, 5) | 1)
                if op in (isa.LEA, isa.ADJ, isa.ENT) and rep == 1:
                    reg = "bp" if op == isa.LEA else "sp"
                    st[reg] = _bytevals(220 + op)[n % 3072]
                out.append(dict(op=op, imm=imm, st=st))
        # ENT with imm == 0 (the ENT_ZERO path: STK' = old BP) and small frames
        if op == isa.ENT:
            for i, w in enumerate(_bytevals(230)):
                out.append(dict(op=op, imm=(0, 0, 1, 2, 5)[i % 5], st=bg(i, 231, bp=w,
                                sp=_bytevals(232)[(i * 11) % 3072])))
        if op == isa.JSR:        # MVAL = STK' = pc+1, MADDR = sp-4
            for i, w in enumerate(_bytevals(233)):
                out.append(dict(op=op, imm=mix(i, 234) & 0xFFFF, st=bg(i, 235, sp=w)))
    return out


def sw_zax():
    """BZ/BNZ zero test of AX: zero, every single bit, every byte value at every byte."""
    out = []
    axs = [0] * 64 + [1 << k for k in range(32)] + \
          [v << (8 * j) for j in range(4) for v in range(1, 256)] + [mix(k, 240) for k in range(256)]
    for op in (isa.BZ, isa.BNZ):
        for i, ax in enumerate(axs):
            out.append(dict(op=op, imm=(mix(i, 241) & 0xFFFF, 0, 7)[i % 3], st=bg(i, 242, ax=ax)))
    return out


SWEEPS = {
    "add": sw_add, "sub": sw_sub,
    "or": sw_bitwise(isa.OR), "xor": sw_bitwise(isa.XOR), "and": sw_bitwise(isa.AND),
    "lt": sw_cmp_full(isa.LT), "eq": sw_cmp_mixed(isa.EQ), "ne": sw_cmp_mixed(isa.NE),
    "gt": sw_cmp_mixed(isa.GT), "le": sw_cmp_mixed(isa.LE), "ge": sw_cmp_mixed(isa.GE),
    "mul": sw_mul, "shl": sw_shift(isa.SHL), "shr": sw_shift(isa.SHR),
    "regops": sw_regops, "halt": sw_halt, "immops": sw_immops, "zax": sw_zax,
}

if __name__ == "__main__":
    names = sys.argv[1:]
    if names == ["all"]:
        names = list(SWEEPS)
    lim = int(os.environ.get("P05B_LIMIT", "0"))
    tot = dict(cases=0, tokens=0, wrong=0, min_margin=float("inf"))
    for nm in names:
        cases = SWEEPS[nm]()
        if lim:
            cases = cases[::max(1, len(cases) // lim)]
        o = run_cases(nm + (f"_lim{lim}" if lim else ""), cases,
                      note=(SWEEPS[nm].__doc__ or "").strip())
        tot["cases"] += o["cases"]
        tot["tokens"] += o["tokens_checked"]
        tot["wrong"] += o["wrong"]
        tot["min_margin"] = min(tot["min_margin"], o["min_margin"])
    # designed register-value sweeps cover a tiny part of the 2^160 register domain:
    # this is a BATTERY, never a proof
    print("PROOF_RESULT: INCONCLUSIVE BATTERY e2e single-step sweeps %s: %d cases, %d "
          "teacher-forced tokens, %d wrong, min margin %.4g" % (
              ",".join(names), tot["cases"], tot["tokens"], tot["wrong"], tot["min_margin"]))
    sys.exit(1)
