"""Census of the framed machines by functional area (non-zero weights).

unrolled = every physical weight position; stored = cells with identical weight
values counted once (weight tying across replicas: bytes, bits, rounds, fields)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

AREA = [
    ("token embedding", {"embed"}),
    ("unembedding (256 parabola rows + 9 marker gains)", {"unembed"}),
    ("frame position decode (latest-marker head, dist detectors, roles)",
     {"marker", "distdeta", "distdetb", "distdetc", "role"}),
    ("previous-frame gathers (byte -> word)", {"gather_byte", "gather_flag", "word", "half"}),
    ("program-entry gathers + fetch keys", {"prog_byte", "prog_op"}),
    ("fetch head", {"fetch"}),
    ("memory heads (+ address squares)", {"memory", "square"}),
    ("emission (emit head, byte select, marker gates)", {"emit", "emit_select"}),
]


def area_of(group):
    for name, roles in AREA:
        if group in roles:
            return name
    return "step core (ALU, dispatch, next-frame bytes)"


def census(kind):
    if kind == "fp64":
        from c4_min.minparam_frames import fp64 as M
    elif kind == "mixed":
        from c4_min.minparam_frames import mixed as M
    else:
        from c4_min.minparam_frames import fp32 as M
    spec = M.build()
    c = spec.census()
    areas = {}
    for g, n in c["groups"].items():
        a = area_of(g)
        areas.setdefault(a, [0, 0])
        areas[a][0] += n
        areas[a][1] += c["stored_groups"][g]
    out = {k: v for k, v in c.items() if k not in ("groups", "stored_groups")}
    out["areas"] = {a: dict(unrolled=u, stored=s) for a, (u, s) in sorted(areas.items())}
    out["fingerprint"] = spec.fingerprint()
    return out


if __name__ == "__main__":
    res = {k: census(k) for k in ("fp64", "fp32")}
    print(json.dumps(res, indent=1))
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
