"""Operand battery: IMM a; PSH; IMM b; OP; HALT for every binary op, plus memory /
call / branch micro-programs; every emitted token vs the 0.5B reference stream.

    python -m c4_min.minparam_frames.battery --kind fp64 --n 40 --out x.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from c4_min import isa  # noqa: E402
from c4_min.minparam_frames import run as R  # noqa: E402

BINOPS = ["ADD", "SUB", "MUL", "DIV", "MOD", "OR", "XOR", "AND", "EQ", "NE", "LT", "GT",
          "LE", "GE", "SHL", "SHR"]
EDGE = [0, 1, 2, 3, 7, 31, 32, 33, 255, 256, 0x7FFF, 0x8000, 0xFFFF, 0x10000, 0x7FFFFFFF,
        0x80000000, 0x80000001, 0xFFFFFFFE, 0xFFFFFFFF, 0x12345678, 0xDEADBEEF]


def I(op, imm=0):
    return isa.Instr(getattr(isa, op), imm & 0xFFFFFFFF)


def binprog(op, a, b):
    return [I("IMM", a), I("PSH"), I("IMM", b), I(op), I("HALT")]


def micro():
    out = {}
    out["si_li"] = [I("IMM", 0x2000), I("PSH"), I("IMM", 0xCAFEBABE), I("SI"), I("IMM", 0x2000),
                    I("LI"), I("HALT")]
    out["si_overwrite"] = [I("IMM", 0x3000), I("PSH"), I("IMM", 5), I("SI"), I("IMM", 0x3000),
                           I("PSH"), I("IMM", 7), I("SI"), I("IMM", 0x3000), I("LI"), I("HALT")]
    out["li_miss"] = [I("IMM", 0x4444), I("LI"), I("HALT")]
    out["li_high"] = [I("IMM", 0xFFFFFFFC), I("PSH"), I("IMM", 9), I("SI"), I("IMM", 0xFFFFFFFC),
                      I("LI"), I("IMM", 0x7FFFFFFC), I("LI"), I("HALT")]
    out["call"] = [I("JSR", 3), I("HALT"), I("NOP"), I("ENT", 2), I("LEA", -1), I("PSH"),
                   I("IMM", 11), I("SI"), I("LEA", -1), I("LI"), I("ADJ", 1), I("LEV")]
    out["branches"] = [I("IMM", 0), I("BZ", 3), I("IMM", 99), I("IMM", 5), I("BNZ", 6),
                       I("IMM", 98), I("BZ", 8), I("JMP", 9), I("IMM", 97), I("HALT")]
    out["adj_neg"] = [I("ADJ", -3), I("ADJ", 5), I("PSH"), I("HALT")]
    out["lea_neg"] = [I("ENT", 0), I("LEA", -2), I("LEA", 3), I("HALT")]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp64")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    si, sn = map(int, args.shard.split("/"))
    rng = random.Random(args.seed)
    cases = []
    for op in BINOPS:
        pairs = [(a, b) for a in EDGE[::3] for b in EDGE[::4]]
        for _ in range(args.n):
            k = rng.randrange(4)
            a = rng.getrandbits(32) if k else rng.getrandbits(rng.randrange(1, 33))
            b = rng.getrandbits(32) if k != 1 else rng.getrandbits(rng.randrange(1, 33))
            if op in ("SHL", "SHR") and rng.random() < 0.7:
                b = rng.randrange(0, 40)
            pairs.append((a, b))
        for a, b in pairs:
            cases.append((f"{op}({a:#x},{b:#x})", binprog(op, a, b)))
    cases += list(micro().items())
    net = R.get_net(args.kind)
    res = dict(kind=args.kind, fingerprint=net[0].fingerprint(), n_cases=0, passed=0, fails=[])
    t0 = time.time()
    for i, (name, code) in enumerate(cases):
        if i % sn != si:
            continue
        r = R.check(code, kind=args.kind, net=net)
        res["n_cases"] += 1
        if r["exact"] and r["status"] == "halted":
            res["passed"] += 1
        else:
            res["fails"].append(dict(name=name, first_bad=r["first_bad"], status=r["status"]))
            print("FAIL", name, r["first_bad"], flush=True)
    res["wall_s"] = time.time() - t0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    print(f"{args.kind}: {res['passed']}/{res['n_cases']} exact, {res['wall_s']:.0f}s")
    return 0 if res["passed"] == res["n_cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
