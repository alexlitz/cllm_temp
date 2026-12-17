"""Run the frame-protocol reference (doom_frames.Ref + doom_e1m1.E1M1Tool) on the E1M1 program:
every frame's sha256 must equal the committed native-c4vm32 hash; records per-frame step counts
(tokens = 35 x steps), the opcode histogram, input rows, live memory, and writes reference
checkpoints (Ref.state()) that seed the network lanes (e1m1_lanes.py).
*[draft — AI-written, pending review]*

    python -m c4_min.minparam_frames.e1m1_reference --frames 26 --out analysis/frames_e1m1/reference.json \
        --ckpt-dir ~/c4_runs/frames_e1m1/refck --ckpt-frames 0,1,8,13,22 --ckpt-steps 1000000,50000000
(resumable: re-run the same command)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import time
from pathlib import Path

from . import doom_e1m1 as E
from . import doom_frames as D


def live_words(ref):
    """(nonzero 4-byte-aligned words, nonzero bytes) of the reference memory."""
    nw = nb = 0
    for k, p in ref.mem.pages.items():
        mv = memoryview(p).cast("I")
        nw += sum(1 for x in mv if x)
        nb += len(p) - p.count(0)
    return nw, nb


def save_ck(path: Path, ref, extra):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(dict(ref=ref.state(), **extra), f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=26)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--ckpt-frames", default="0,1,8,13,22")
    ap.add_argument("--ckpt-steps", default="1000000,50000000")
    ap.add_argument("--resume-every", type=float, default=900.0)
    ap.add_argument("--img", type=Path, default=None, help="a lean image (default: the committed one)")
    ap.add_argument("--compact", action="store_true", help="compact translation (no slot padding)")
    ap.add_argument("--planar", action="store_true", help="planar frame lines (lean 'out' patch)")
    a = ap.parse_args()
    a.ckpt_dir.mkdir(parents=True, exist_ok=True)
    ck_frames = {int(x) for x in a.ckpt_frames.split(",") if x}
    ck_steps = {int(x) for x in a.ckpt_steps.split(",") if x}
    want = E.committed_frames()
    prog = E.load_program(a.img, expect_sha=None, compact=a.compact) if a.img else \
        E.load_program(compact=a.compact)
    ref = E.make_ref(prog)
    tool = ref.tool
    tool.planar = a.planar
    res_path = a.ckpt_dir / "resume.pkl"
    R = dict(hist={}, reads=[], frames=[], ckpts=[], wall=0.0, req_ops={}, delivered=0,
             putchar=0)
    if res_path.exists():
        st = pickle.load(open(res_path, "rb"))
        ref.load(st["ref"])
        R = st["R"]
        print("resume at step", ref.steps, flush=True)
    t0 = time.time()
    last_res = t0
    hist = R["hist"]
    code = ref.code
    nframes_done = len(tool.frames)
    while len(tool.frames) < a.frames:
        op = code[ref.pc][0]
        hist[op] = hist.get(op, 0) + 1
        is_fd0 = False
        if op == D.READ:
            argc = code[ref.pc][1]
            is_fd0 = ref.mem.rw(ref.sp + 8 * (argc - 1)) == 0
            if is_fd0:
                k = len(tool.frames)            # frames complete before this read (after scan)
        f, ev = ref.step()
        if ev is not None and ev[0] == "req":
            R["req_ops"][op] = R["req_ops"].get(op, 0) + 1
            R["delivered"] += len(ev[1])
        elif ev is not None and ev[0] == "out":
            R["putchar"] += 1
        elif ev is not None and ev[0] == "halt":
            raise SystemExit("E1M1 halted")
        if is_fd0:
            R["reads"].append(dict(step=ref.steps, frames_before=len(tool.frames),
                                   n_input=ref.n_input))
        if len(tool.frames) > nframes_done:
            for j in range(nframes_done, len(tool.frames)):
                eq = want.get(j) == tool.frames[j]
                R["frames"].append(dict(frame=j, sha256=tool.frames[j], equals_committed=eq,
                                        detected_at_step=ref.steps))
                print(json.dumps(R["frames"][-1]), flush=True)
                if j < 3 or not eq:     # raw framebuffer bytes, for diffs between images
                    (a.ckpt_dir / f"frame{j:02d}.bin").write_bytes(tool.last_frame_bytes)
                if not eq:
                    raise SystemExit(f"frame {j} != committed")
                if j in ck_frames:
                    p = a.ckpt_dir / f"frame{j:02d}_read.pkl"
                    nw, nb = live_words(ref)
                    save_ck(p, ref, dict(label=f"frame {j} (at the fd-0 read that detected it)",
                                         frame=j))
                    R["ckpts"].append(dict(path=str(p), step=ref.steps, frame=j, live_words=nw,
                                           live_bytes=nb, n_input=ref.n_input,
                                           pages=len(ref.mem.pages)))
            nframes_done = len(tool.frames)
        if ref.steps in ck_steps:
            p = a.ckpt_dir / f"step{ref.steps}.pkl"
            nw, nb = live_words(ref)
            save_ck(p, ref, dict(label=f"step {ref.steps}", frame=None))
            R["ckpts"].append(dict(path=str(p), step=ref.steps, frame=None, live_words=nw,
                                   live_bytes=nb, n_input=ref.n_input, pages=len(ref.mem.pages)))
            print(json.dumps(R["ckpts"][-1]), flush=True)
        if ref.steps % 1000000 == 0:
            now = time.time()
            if now - last_res >= a.resume_every:
                R["wall"] += now - t0
                t0 = last_res = now
                tmp = res_path.with_suffix(".tmp")
                with open(tmp, "wb") as fh:
                    pickle.dump(dict(ref=ref.state(), R=R), fh, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(tmp, res_path)
                print(json.dumps(dict(event="progress", steps=ref.steps, frames=len(tool.frames),
                                      n_input=ref.n_input, wall=round(R["wall"]))), flush=True)
    R["wall"] += time.time() - t0
    # per-frame tic lengths: steps between consecutive fd-0 reads after frame 0
    reads = R["reads"]
    per = []
    for i in range(1, len(reads)):
        per.append(dict(read=i, frames_before=reads[i]["frames_before"],
                        steps=reads[i]["step"] - reads[i - 1]["step"],
                        tokens=35 * (reads[i]["step"] - reads[i - 1]["step"])))
    nw, nb = live_words(ref)
    out = dict(program=dict(image_sha256=prog["image"]["sha256"], n_code=prog["n_doom"],
                            compact=a.compact, planar=a.planar,
                            translated=len(prog["code"]),
                            translation_sha256=prog["translation_sha256"],
                            data_bytes=len(prog["data"]), stubs=prog["stubs"]),
               frames=R["frames"], all_equal_committed=all(f["equals_committed"] for f in R["frames"]),
               n_frames=len(R["frames"]), steps=ref.steps, tokens=35 * ref.steps,
               fd0_reads=reads, per_tic=per, opcode_hist={str(k): v for k, v in sorted(hist.items())},
               requests={str(k): v for k, v in R["req_ops"].items()}, delivered_bytes=R["delivered"],
               putchar=R["putchar"], input_rows_total=ref.n_input, end_live_words=nw,
               end_live_bytes=nb, ckpts=R["ckpts"], stdout_hash_chain=tool.hash_hex,
               wall_s=round(R["wall"], 1))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(dict(event="end", frames=len(R["frames"]), all_equal=out["all_equal_committed"],
                          steps=ref.steps)), flush=True)


if __name__ == "__main__":
    main()
