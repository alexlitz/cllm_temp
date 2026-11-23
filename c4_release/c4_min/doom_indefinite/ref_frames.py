#!/usr/bin/env python3
"""ref_frames.py — the plain-bytes reference ALONE on the looping Doom image.

1. ties this reference (machine-ABI translated stream, plain bytes, the Host
   input rule) to the committed native-``c4vm32`` reference: every frame's
   sha256 must equal ``doom_interactive_level32_ref.json``;
2. records, per frame, the step of the fd-0 read and of the frame newline, and
   the size of the program's memory (so growth is a measured curve);
3. writes reference checkpoints (complete state) at requested frame boundaries,
   used to seed the machine runs.

Run from anywhere (it chdirs to the directory holding doom1.wad).
    PYTHONHASHSEED=0 python ref_frames.py --frames 26 --ckpt-frames 0,1 \
        --out results/ref_frames.json --ckpt-dir ~/c4_runs/doom_indef
"""
import argparse
import json
import os
import pickle
import sys
import time

import common as C

sys.path.insert(0, C.DM)
from translate_signed import translate_doom_signed as translate_doom  # noqa: E402


def ref_checkpoint(ref, t, doom):
    return dict(regs=(ref.pc, ref.ax & C.MASK, ref.sp, ref.bp), halted=ref.halted,
                pages={k: bytes(p) for k, p in ref.flat.pages.items()},
                stdout=bytes(ref.stdout), next_fd=ref.next_fd,
                fds={fd: (f.name, f.tell()) for fd, f in ref.files.items()},
                host=ref.host.state(), tsteps=t, doom_steps=doom)


def load_ref_checkpoint(ref, ck):
    ref.pc, ref.ax, ref.sp, ref.bp = ck["regs"]
    ref.halted = ck["halted"]
    ref.flat.pages = {k: bytearray(p) for k, p in ck["pages"].items()}
    ref.stdout[:] = ck["stdout"]
    ref.next_fd = ck["next_fd"]
    ref.files = {}
    for fd, (name, off) in ck["fds"].items():
        f = open(name, "rb")
        f.seek(off)
        ref.files[fd] = f
    ref.host.load_state(ck["host"])
    return ck["tsteps"], ck["doom_steps"]


def mem_stats(ref):
    pages = ref.flat.pages
    nzb = sum(len(p) - p.count(0) for p in pages.values())
    nzp = sum(1 for p in pages.values() if any(p))
    lo = [k for k in pages if k < 0x0F00]
    return dict(touched_pages=len(pages), nonzero_pages=nzp, nonzero_bytes=nzb,
                heap_top_page=max(lo) if lo else None,
                stack_low_page=min(k for k in pages if k >= 0x0F00)
                if any(k >= 0x0F00 for k in pages) else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=26)
    ap.add_argument("--ckpt-frames", default="")
    ap.add_argument("--ckpt-dir", default=os.path.expanduser("~/c4_runs/doom_indef"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--img", default=C.IMG)
    ap.add_argument("--no-loop-script", action="store_true")
    ap.add_argument("--from-ckpt", default=None,
                    help="start from a reference checkpoint instead of step 0")
    ap.add_argument("--prior-json", default=None,
                    help="with --from-ckpt: take the rows of earlier frames from here")
    a = ap.parse_args()
    os.makedirs(a.ckpt_dir, exist_ok=True)
    os.chdir(C.WAD_DIR)
    code, data, argc_at, hdr = C.load_c4img(a.img)
    tcode, src = translate_doom(code, argc_at)
    Ref = C.make_reference_class()
    ref = Ref(tcode, bytes(data), hdr["stack_top"], not a.no_loop_script)
    want = {f["frame"]: f["sha256"] for f in json.load(open(C.REF_JSON))["frames"]}
    ck_frames = {int(x) for x in a.ckpt_frames.split(",") if x}
    st = dict(t=0, doom=0)
    rows = []
    cur = dict(reads=[])
    t0 = time.time()

    def on_read(n):
        cur["reads"].append(dict(tstep=st["t"], doom_step=st["doom"], nbytes=n))

    def on_frame(k, sha):
        row = dict(frame=k, sha256=sha, tstep_newline=st["t"],
                   doom_step_newline=st["doom"], stdin_reads=cur["reads"],
                   committed_ref_sha256=want.get(k),
                   equals_committed_ref=(want.get(k) == sha) if k in want else None,
                   wall_s=round(time.time() - t0, 1), **mem_stats(ref))
        cur["reads"] = []
        rows.append(row)
        print(f"FRAME {k}: sha {sha[:16]} doom_step {st['doom']:,} t {st['t']:,} "
              f"ref-match {row['equals_committed_ref']} touched_pages "
              f"{row['touched_pages']} nonzero_bytes {row['nonzero_bytes']:,} "
              f"({row['wall_s']}s)", flush=True)
        if a.out:
            json.dump(dict(image=hdr, translated_instructions=len(tcode),
                           frames=rows), open(a.out + ".tmp", "w"), indent=1)
            os.replace(a.out + ".tmp", a.out)

    if a.from_ckpt:
        st["t"], st["doom"] = load_ref_checkpoint(ref, pickle.load(open(a.from_ckpt, "rb")))
        if a.prior_json:
            rows += [r for r in json.load(open(a.prior_json))["frames"]
                     if r["frame"] < ref.host.frames]
        print(f"resumed from {a.from_ckpt}: frames done {ref.host.frames}, "
              f"t {st['t']:,}", flush=True)
    ref.host.on_read = on_read
    ref.host.on_frame = on_frame
    step = ref.step
    while len(rows) < a.frames and not ref.halted:
        if src[ref.pc] is not None:
            st["doom"] += 1
        step(None)
        st["t"] += 1
        if rows and rows[-1]["frame"] in ck_frames and rows[-1]["tstep_newline"] == st["t"] - 1:
            # the step that printed the newline has completed: checkpoint here
            p = os.path.join(a.ckpt_dir, f"ref_after_frame_{rows[-1]['frame']:04d}.pkl")
            pickle.dump(ref_checkpoint(ref, st["t"], st["doom"]), open(p, "wb"),
                        protocol=4)
            print("  checkpoint", p, flush=True)
    ok = all(r["equals_committed_ref"] for r in rows if r["equals_committed_ref"] is not None)
    print("ALL FRAMES EQUAL THE COMMITTED c4vm32 REFERENCE" if ok else "MISMATCH",
          f"({len(rows)} frames, at translated step {st['t']:,})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
