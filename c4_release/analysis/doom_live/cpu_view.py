#!/usr/bin/env python3
"""cpu_view.py [FRAMES] [HZ] [IMAGE] -- a stand-in for `verify_one --push --view` with no GPU: the CPU reference VM runs the real Doom
image through the verifier's own FrameGate and FrameView, so the bridge and the window get real frames and real input.
NOTHING IS VERIFIED BY A NETWORK HERE; for tests of the front end only.  *[draft -- AI-written, pending review]*"""
import json, os, queue, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
arg = dict(enumerate(sys.argv))
frames, hz, image = int(arg.get(1, 300)), arg.get(2, "35"), arg.get(3, "sl3")
os.environ.update(NS_FRAME_STDIN="1", NS_SAMPLE_INPUT="1", NS_PUSH_INPUT="1", NS_FRAME_HZ=str(hz))
import numpy as np
from analysis.doom_netspeed.verify_one import FrameView, image_file
from c4_min.minparam_frames import e1m1_faithful as ef
from c4_min.minparam_frames.frame_gate import FrameGate
path, sha = image_file(image)
with tempfile.TemporaryDirectory() as d:
    none = Path(d)/"none.bin"
    none.write_bytes(bytes(8))                # an empty key log
    tool = ef.make_tool(str(none), "word")
    ref, buf = ef.FastRef(ef.load_program(path, sha, True), tool), np.empty(35*(1 << 20)+1, np.uint16)
    gate, view, box = FrameGate(tool, frames, Path(d)), FrameView(1), queue.SimpleQueue()
    release = view.wrap(FrameGate.release)
    for k in range(frames):
        while len(tool.frames) == k:
            if ref.run(1 << 20, buf)[2]:
                raise SystemExit("unexpected halt")
        release(gate, dict(k=k), k+1, box)
    view.close()
    sys.stdout.write(json.dumps(dict(stand_in="CPU reference VM, no network", frames=frames, view=dict(sent=view.sent, dropped=view.dropped)))+"\n")
