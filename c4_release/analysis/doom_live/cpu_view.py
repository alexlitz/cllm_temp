#!/usr/bin/env python3
"""cpu_view.py [FRAMES] [HZ] [IMAGE] [--fresh-input] -- a stand-in for `verify_one --push --view` with no GPU: the CPU reference VM runs the real Doom
image through the verifier's own FrameGate and FrameView, so the bridge and the window get real frames and real input.
NOTHING IS VERIFIED BY A NETWORK HERE; for tests of the front end only.  *[draft -- AI-written, pending review]*"""
import argparse, json, os, queue, sys, tempfile
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("frames", type=int, nargs="?", default=300)
p.add_argument("hz", type=float, nargs="?", default=35)
p.add_argument("image", nargs="?", default="sl3")
p.add_argument("--fresh-input", action="store_true")
a = p.parse_args()
if a.fresh_input:
    os.environ["LLMVM_FRESH_INPUT"] = "1"
frames, hz, image = a.frames, a.hz, a.image
os.environ.update(NS_FRAME_STDIN="1", NS_SAMPLE_INPUT="1", NS_PUSH_INPUT="1", NS_FRAME_HZ=str(hz))
import numpy as np
from analysis.doom_netspeed.verify_one import FrameView, image_file
from c4_min.minparam_frames import e1m1_faithful as ef
from c4_min.minparam_frames.frame_gate import FrameGate
from c4_min.minparam_frames.doom_e1m1 import BatchPending
path, sha = image_file(image)
with tempfile.TemporaryDirectory() as d:
    none = Path(d)/"none.bin"
    none.write_bytes(bytes(8))                # an empty key log
    tool = ef.make_tool(str(none), "word")
    ref, buf = ef.FastRef(ef.load_program(path, sha, True), tool), np.empty(35*(1 << 20)+1, np.uint16)
    gate, view, box = FrameGate(tool, frames, Path(d)), FrameView(1), queue.SimpleQueue()
    with patch.object(FrameGate, "release", view.wrap(FrameGate.release)):
        for k in range(frames):
            while len(tool.frames) == k:
                try:
                    if ref.run(1 << 20, buf)[2]:
                        raise SystemExit("unexpected halt")
                except BatchPending as wait:
                    gate.before_read(wait.k, box)
            gate.after_read(dict(k=k, sha256=tool.frames[k]), k+1, box)
            box.get_nowait()
    view.close()
    sys.stdout.write(json.dumps(dict(stand_in="CPU reference VM, no network", frames=frames, fresh_input=gate.fresh,
                                     view=dict(sent=view.sent, dropped=view.dropped)))+"\n")
