"""round 14: the mixed network's negative controls with the corrected set (netspeed_gate12.FP32_PART_CELLS: one removed cell
per float32 part, chosen where the cell fires; every dropped-cell control records the rows it fires on) on both devices, and
-- because netspeed_gate12.py changed -- the whole gate for mixed on both devices (4 shards each) and for fp64 and fp32 on
one device (cuda:1).  *[draft — AI-written, pending review]*
usage: submit14.py FROZEN_ROOT COMMIT TAG [ONLY-substring ...]"""
import json
import os
import sys
from pathlib import Path

root, commit, tag = sys.argv[1], sys.argv[2], sys.argv[3]
only = sys.argv[4:]
cr = f"{root}/c4_release"
q = Path.home() / "c4_runs/proof_queue/pending"
out_dir = "analysis/doom_netspeed/results14/gates"
(Path(cr) / out_dir).mkdir(parents=True, exist_ok=True)
PY = "/home/alexlitz/.pyenv/versions/3.12.6/bin/python3"
LOCK = "/home/alexlitz/c4_runs/gpu_bench.lock"
FPR = {"fp32": "8b5d4fe1", "fp64": "cc937c27", "mixed-plan": "1b63ba67"}
jobs = []
T = f"w14ns{tag}"

GCLAIM = ("TEST (shard {i}/4 of corpus88 + operand battery (2 random pairs per op) + micro programs incl. byte ops, on {dev};"
          " the prompt its own chunk, then 280-row chunks; buffers NaN-filled before every chunk; evaluator v14, kernel "
          "options tok + fcarry; build {kind} {fp}; netspeed_gate12.py of commit {commit}, whose comparison is unchanged): "
          "every prediction == the reference token == v2's; on kernel rows every lane the instrumented kernels record "
          "bit-identical to v2's final residual (the sink cell's lanes included: v2's torch reduction order with at least two "
          "step rows per chunk), every proven-zero lane exactly +0 in v2; every other row bit-identical on every lane; the "
          "caches' canonical entries == v2's after every chunk; every layout class and every opcode class covered in the shard")
CCLAIM = ("TEST (negative controls, each run over shard 0's programs until caught; the list is netspeed_gate12.control_list "
          "of commit {commit} for the build): round 12's twelve (stale store slot, wrong step tag, overlay entry dropped, "
          "byte-row cell removed, memory-key cell removed from P, IMM-class cell removed, memory head pruned on LI, stale "
          "cache descriptor, wrong draft token, weight flip, carried fetch weight halved, carried fetch immediate + 1); the "
          "sink cell removed from the DIVMOD class; the sink sum left to right instead of torch's order; the float32 round "
          "constant doubled; one float32 cell removed per float32 part of the FFN sublayers (sublayers 5, 7, 9, 11, 13, 15, "
          "17, 19, 21, 23, 25, 37, 39 on the step row of a class where it fires, 41 on byte row 34 of M, 43 on the step row "
          "of T, and one memory-key cell of sublayer 5 on byte row 32 of P) -- every one caught, and every dropped-cell "
          "control with fired >= 1 (the dropped cell non-zero in v2 on at least one row the kernels evaluated it on: a "
          "catch with fired == 0 is vacuous and fails the job)")


def add(jid, target, claim, cmd, gpu=True, timeout=1150, domain="sampled", method="TEST", mem=6):
    jobs.append(dict(id=jid, target=target, claim=claim, method=method, domain=domain, cwd=cr, cmd=cmd, threads=2,
                     timeout_s=timeout, mem_gb=mem, gpu=gpu, author="wave14-netspeed-mixed-control agent"))


GATE = ("NS7_POISON=1 flock {LOCK} {PY} -m c4_min.minparam_frames.netspeed_gate12 --ev v14 --kind {kind} --what both "
        "--n-battery 2 --shard {shard} --chunk 280 --dev {dev} --out {out}")
for kind, devs in (("mixed-plan", ("cuda:0", "cuda:1")), ("fp64", (os.environ.get("DEV1", "cuda:1"),)),
                   ("fp32", (os.environ.get("DEV1", "cuda:1"),))):
    for dev in devs:
        d = dev.replace(":", "")
        for i in range(4):
            out = f"{out_dir}/gate_v14_{kind}_{d}_s{i}of4.json"
            add(f"{T}-gate-{kind}-{d}-s{i}of4",
                f"frames GPU evaluator v14 (commit {commit}) on the Doom {kind} build, {dev}, shard {i}/4",
                GCLAIM.format(i=i, dev=dev, kind=kind, fp=FPR[kind], commit=commit),
                GATE.format(LOCK=LOCK, PY=PY, kind=kind, shard=f"{i}/4", dev=dev, out=out))
for dev in ("cuda:0", "cuda:1"):
    d = dev.replace(":", "")
    out = f"{out_dir}/controls_v14_mixed_{d}.json"
    add(f"{T}-controls-mixed-{d}", f"negative controls through v14's kernels on {dev}, mixed-plan (commit {commit})",
        CCLAIM.format(commit=commit),
        f"NS7_POISON=1 flock {LOCK} {PY} -m c4_min.minparam_frames.netspeed_gate12 --ev v14 --kind mixed-plan --what both "
        f"--n-battery 2 --shard 0/4 --chunk 280 --dev {dev} --controls --controls-only --out {out}", timeout=2400)

n = 0
for j in jobs:
    if only and not any(o in j["id"] for o in only):
        continue
    tmp = q / (j["id"] + ".json.tmp")
    tmp.write_text(json.dumps(j, indent=1))
    os.replace(tmp, q / (j["id"] + ".json"))
    n += 1
    print("queued", j["id"], j["timeout_s"], "s")
print(n, "jobs")
