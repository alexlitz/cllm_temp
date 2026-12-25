#!/usr/bin/env python3
"""Input-region budget of an E1M1 image on the frame reference (frref), by source.
*[draft -- AI-written, pending review]*  analysis/doom_session_length/NOTES.md

    budget.py --img IMG [--keys walk_7] [--frames 120] --out X.json

Every tool answer (4-byte result + READ bytes / FSTAT word) is appended to the input region; this wraps the
tool's handler and attributes every delivered byte to (phase, op, fd, WAD lump).  Reference VM only."""
import argparse, json, struct, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from c4_min.minparam_frames import doom_frames as D, doom_e1m1 as E, e1m1_faithful as EF
from c4_min.minparam_frames.frref import FastRef

OPN = {D.OPEN: "OPEN", D.READ: "READ", D.CLOS: "CLOS", D.PRTF: "PRTF", D.LSEEK: "LSEEK", D.FSTAT: "FSTAT", D.GETCHAR: "GETCHAR"}


def wad_dir(wad):
    n, off = struct.unpack_from("<II", wad, 4)
    out = []
    for i in range(n):
        p, s = struct.unpack_from("<II", wad, off + 16 * i)
        out.append((p, s, wad[off + 16 * i + 8: off + 16 * i + 16].rstrip(b"\0").decode("latin-1")))
    return off, n, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True)
    ap.add_argument("--keys", default="walk_7")
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--full", action="store_true", help="full (not compact) translation")
    ap.add_argument("--wordhex", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prog = EF.load_program(a.img, None, not a.full)
    wad = E.read_wad()
    doff, dn, lumps = wad_dir(wad)
    starts = sorted((p, s, nm, i) for i, (p, s, nm) in enumerate(lumps) if s)
    names = [x[2] for x in lumps]
    rng = {}
    for tag, (b, e) in dict(sprites=("S_START", "S_END"), patches=("P_START", "P_END"), flats=("F_START", "F_END")).items():
        rng[tag] = (names.index(b), names.index(e))
    cat_of = {}
    for i, (p_, s_, nm) in enumerate(lumps):
        c = next((t for t, (b, e) in rng.items() if b < i < e), None)
        if c is None:
            c = ("map E1M1" if 0 < i - names.index("E1M1") <= 10 else "music/sound" if nm[:2] in ("D_", "DS", "DP") or nm == "GENMIDI"
                 else "other (" + nm + ")" if s_ >= 4000 else "other small")
        cat_of.setdefault(nm, c)
    cat_of["<directory>"] = "WAD directory"
    cat_of["<header>"] = "WAD header"
    sp = np.array([x[0] for x in starts])

    def lump_at(pos):
        if doff <= pos < doff + 16 * dn:
            return "<directory>"
        if pos < 12:
            return "<header>"
        j = int(np.searchsorted(sp, pos, side="right")) - 1
        if j >= 0 and pos < starts[j][0] + starts[j][1]:
            return starts[j][2]
        return "<other>"

    tool = EF.make_tool(a.keys, "word" if a.wordhex else False, wad)
    fr = FastRef(prog, tool)
    tool.slot = prog.get("slot", 8)
    by = defaultdict(lambda: [0, 0])            # (phase, op, what) -> [calls, bytes]
    lump_bytes = Counter()                      # load phase: lump name -> delivered bytes (incl. result words)
    lump_reads = Counter()
    reread = Counter()                          # (lump, pos, n) -> times read in the load phase
    late = []                                   # on-demand WAD reads after frame 0
    h0 = tool.handle

    def handle(op, argc, sp_, mem):
        argv = [mem.rw(sp_ + tool.slot * (argc - 1 - k)) for k in range(argc)]
        pos = None
        if op == D.READ and argv[0] in tool.fds:
            pos = tool.fds[argv[0]][0]
        add = h0(op, argc, sp_, mem)
        nf = len(tool.frames)
        phase = "load" if nf == 0 else "play"
        what = ""
        if op == D.READ:
            what = "fd0" if argv[0] == 0 else "wad"
            if pos is not None:
                nm = lump_at(pos)
                if phase == "load":
                    lump_bytes[nm] += len(add)
                    lump_reads[nm] += 1
                    reread[(nm, pos, argv[2])] += 1
                else:
                    late.append(dict(after_frame=nf - 1, lump=nm, n=argv[2], bytes=len(add)))
        e = by[(phase, OPN[op], what)]
        e[0] += 1
        e[1] += len(add)
        return add
    tool.handle = handle
    out_buf = np.empty(35 * (1 << 20) + 1, np.uint16)
    marks = []
    nf = 0
    while len(tool.frames) < a.frames:
        _, _, halted = fr.run(1 << 20, out_buf)
        assert not halted
        while nf < len(tool.frames):
            marks.append((nf, fr.n_input, fr.steps, tool.frames[nf]))
            nf += 1
    n_data = len(prog["data"])
    cats = defaultdict(lambda: [0, 0])
    for nm, b in lump_bytes.items():
        c = cats[cat_of.get(nm, "?")]
        c[0] += lump_reads[nm]
        c[1] += b
    cats = {k: dict(reads=v[0], bytes=v[1]) for k, v in sorted(cats.items(), key=lambda kv: -kv[1][1])}
    res = dict(image_sha256=prog["image"]["sha256"], keys=a.keys, frames=a.frames, compact=not a.full,
               reserved=D.GAP_ROWS_FP32, data_rows=n_data,
               rows_at_frame0=marks[0][1], free_at_frame0=D.GAP_ROWS_FP32 - marks[0][1],
               rows_at_end=marks[-1][1],
               by_source=[dict(phase=k[0], op=k[1], what=k[2], calls=v[0], bytes=v[1]) for k, v in sorted(by.items())],
               load_wad_bytes=sum(lump_bytes.values()),
               load_top_lumps=[dict(lump=k, bytes=v, reads=lump_reads[k]) for k, v in lump_bytes.most_common(40)],
               load_distinct_lumps=len(lump_bytes),
               load_by_category=cats,
               load_reread_bytes=sum((c - 1) * (k[2] + 4) for k, c in reread.items() if c > 1),
               load_reread_top=[dict(lump=k[0], n=k[2], times=c) for k, c in reread.most_common(12) if c > 1],
               late_wad_reads=late,
               per_frame_rows=[m[1] - p[1] for p, m in zip(marks, marks[1:])],
               steps_per_frame_mean=round((marks[-1][2] - marks[0][2]) / max(1, len(marks) - 1)),
               frame_sha256={m[0]: m[3] for m in marks})
    pf = res["per_frame_rows"]
    quiet = [x for x in pf if x < 1000]
    res["per_frame_mean"] = round(sum(pf) / max(1, len(pf)), 3)
    res["per_frame_mean_without_lump_reads"] = round(sum(quiet) / max(1, len(quiet)), 3)
    res["per_frame_hist"] = dict(Counter(pf).most_common(12))
    Path(a.out).write_text(json.dumps(res, indent=1))
    show = {k: v for k, v in res.items() if k not in ("frame_sha256", "per_frame_rows", "late_wad_reads", "load_top_lumps")}
    print(json.dumps(show, indent=1))
    print("late reads:", len(late), sum(x["bytes"] for x in late))
    for x in res["load_top_lumps"][:25]:
        print(x)


if __name__ == "__main__":
    main()
