#!/usr/bin/env python3
"""GPU teacher-forced frame-evaluator throughput on one Doom-variant frame build (fp64 | fp32 | mixed).
*[draft -- AI-written, pending review]*

Same workload for every kind: the Doom title program from boot. The prompt (program entries, data
rows, seed frame) is fed through the GPU runner itself; then CHUNKS chunks of N tokens of the
reference stream are fed teacher-forced, and every prediction is compared with the reference
(gate). Timed: feed_chunk only (synchronised).  usage: gpu_tokps.py KIND N CHUNKS [dev] OUT
"""
import json, sys, time
from pathlib import Path
import torch
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from c4_min.minparam_frames import doom_frames as D
from c4_min.minparam_frames.doom_run import build_net, RefStream
from c4_min.minparam_frames.gpu_frames2 import GpuFrameRunner2

kind, N, CH = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
dev, out = sys.argv[4], sys.argv[5]
spec, net = build_net(kind)
prog = D.load_program()
lay = D.prompt_layout(prog, D.GAP_ROWS_FP32)
ref = D.make_ref(prog, tool=D.DoomTool(files={"doom1.wad": D.read_wad()}, stdin=b""))
stream = RefStream(ref)
G = GpuFrameRunner2(net, dev=dev, check=False)
t0 = time.time()
head = lay["head"]
for i in range(0, len(head), N):
    G.feed_chunk(head[i:i + N])
G.next_pos = lay["seed_pos"]
G.feed_chunk(lay["seed"][:-1])
torch.cuda.synchronize(dev)
prefill = time.time() - t0
last = lay["seed"][-1]
a, rows, ok = 0, [], True
for c in range(CH):
    want = stream(a, N)
    inp = [last] + want[:-1]
    torch.cuda.synchronize(dev); t = time.time()
    pred = G.feed_chunk(inp)
    torch.cuda.synchronize(dev); dt = time.time() - t
    eq = bool((pred.cpu().numpy() == want).all())
    ok &= eq
    rows.append(dict(chunk=c, tokens=N, s=round(dt, 3), tok_s=round(N / dt), equal=eq))
    print(json.dumps(rows[-1]), flush=True)
    last, a = want[-1], a + N
rep = dict(kind=kind, fingerprint=spec.fingerprint()[:8], layers=len(net.layers), chunk=N,
           prefill_rows=len(head) + len(lay["seed"]) - 1, prefill_s=round(prefill, 1), chunks=rows,
           gate="PASS" if ok else "FAIL", dev=dev,
           gpu_peak_gib=round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2),
           note="GPU shared with other jobs during the run (contended); same workload for all kinds")
Path(out).write_text(json.dumps(rep, indent=1))
print("GATE", rep["gate"], kind, rep["fingerprint"], [r["tok_s"] for r in rows])
