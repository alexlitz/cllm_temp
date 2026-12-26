"""collect.py QUEUE_DIR -- copy the small result files of the AMD queue of 2026-12-25/26 into results/ and cross-check
the receipts on this machine (CPU only, the queue folder is read, never written).

QUEUE_DIR is ~/amd-netspeed-results/wave16-queue: results/NAME/{status,out/verified.json,receipt.tar.xz}, refs/, jobs/,
logs/. Copied: summary.txt, regression-compare.json, missed-deadlines.jsonl, the job lists, the queue and live-input
logs, the pod description (without the device's identifiers), per job its status and verified.json, the push session's effect.json (gzip).
Not copied: the receipts (result.json with every frame's times, ~10 MB per long run) and the two reference frame lists
(2.9 MB each; session_reference.py makes them again) -- refs.json has their header fields and file hashes.

crosscheck.jsonl, one line per job with a verified.json, from the receipt's result.json:
  exact / boot             the run's own token-verification result and the seed record
  ref_hash / ref_step      frames whose index + hash / whose token offset (35 x step) equal the reference list in refs/
                           (jobs that replayed keys_god_70000.bin on sl2 / sl3)
  cpu_hash / cpu_n         frames equal to the CPU replay made after the run (cpu.json in the receipt), and its length
  stream, tokens           to compare a paced run with the unpaced run of the same image, log and frame count
  ckpt_s, final_ckpt_s     host time spent writing checkpoints (0.0 = none written)
*[draft -- AI-written, pending review]*
"""
import gzip
import hashlib
import io
import json
import shutil
import sys
import tarfile
from pathlib import Path

Q = Path(sys.argv[1])
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
for name in ("summary.txt", "regression-compare.json", "missed-deadlines.jsonl"):
    shutil.copyfile(Q / "results" / name, OUT / name)
for sub, pattern in (("jobs", "*.txt"), ("logs", "queue.log"), ("logs", "live-*.log")):
    (OUT / sub).mkdir(exist_ok=True)
    for f in sorted((Q / sub).glob(pattern)):
        shutil.copyfile(f, OUT / sub / f.name)
(OUT / "pod-env.txt").write_text("".join(x for x in (Q / "results/env/job.tail.log").read_text().splitlines(True)
                                     if "GUID" not in x and "Node ID" not in x))      # no device identifiers
refs, meta = {}, {}
for f in sorted((Q / "refs").glob("ref-*.json.gz")):
    j = json.load(gzip.open(f))
    refs[j["image"]] = j["frames"]
    meta[f.name] = dict({k: v for k, v in j.items() if k != "frames"}, gz_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                        frame_hashes_sha256=hashlib.sha256("".join(x["sha256"] for x in j["frames"]).encode()).hexdigest())
(OUT / "refs.json").write_text(json.dumps(meta, indent=1) + "\n")
rows = []
for d in sorted((Q / "results").iterdir()):
    if not (d / "status").exists():
        continue
    (OUT / "jobs_out" / d.name).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(d / "status", OUT / "jobs_out" / d.name / "status")
    if not (d / "out/verified.json").exists():
        if d.name == "push-effects":
            with tarfile.open(d / "receipt.tar.xz") as t:
                (OUT / "jobs_out" / d.name / "effect.json.gz").write_bytes(
                    gzip.compress(t.extractfile("push-effects/effect.json").read(), mtime=0))
        continue
    shutil.copyfile(d / "out/verified.json", OUT / "jobs_out" / d.name / "verified.json")
    v = json.loads((d / "out/verified.json").read_text())
    with tarfile.open(next(d.glob("receipt.t*"))) as t:
        r = json.load(t.extractfile(f"{d.name}/out/result.json"))
        fr = r["frames_verified"]
        row = dict(job=d.name, image=v["image"], frames=len(fr), hz=v["target_hz"], exact=r["exact"], boot=r["seed"]["boot"],
                   boot_fast=bool(r["seed"].get("boot_fast")), keys=Path(v["keys"]).name, tokens=r["tokens"],
                   stream=r["stream_sha256"], frame_hashes_sha256=hashlib.sha256("".join(f["sha256"] for f in fr).encode()).hexdigest(),
                   ckpt_s=r.get("ckpt_s"), final_ckpt_s=r.get("final_ckpt_s"))
        if v["image"] in refs and row["keys"] == "keys_god_70000.bin":
            ref = refs[v["image"]]
            row.update(ref_hash=sum(a["k"] == b["frame"] and a["sha256"] == b["sha256"] for a, b in zip(fr, ref)),
                       ref_step=sum(a["tokens"] == 35 * b["detected_at_step"] for a, b in zip(fr, ref)))
        if f"{d.name}/out/cpu.json" in t.getnames():
            cpu = json.load(t.extractfile(f"{d.name}/out/cpu.json"))["frames"]
            row.update(cpu_n=len(cpu), cpu_hash=sum(a["k"] == b["frame"] and a["sha256"] == b["sha256"] for a, b in zip(fr, cpu)),
                       cpu_step=sum(a["tokens"] == 35 * b["detected_at_step"] for a, b in zip(fr, cpu)))
    rows.append(row)
(OUT / "crosscheck.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
bad = [x["job"] for x in rows if not (x["exact"] and x["boot"] and x["ckpt_s"] == 0 and x["final_ckpt_s"] == 0
                                      and x.get("ref_hash", x["frames"]) == x["frames"] and x.get("ref_step", x["frames"]) == x["frames"]
                                      and x.get("cpu_hash", x["frames"]) == x["frames"] and x.get("cpu_step", x["frames"]) == x["frames"]
                                      and ("ref_hash" in x or "cpu_hash" in x or x["keys"] == "walk_7"))]
pairs = {}
for x in rows:
    pairs.setdefault((x["image"], x["keys"], x["frames"], x["boot_fast"]), []).append(x)
differ = [[x["job"] for x in g] for g in pairs.values() if len({(x["stream"], x["tokens"], x["frame_hashes_sha256"]) for x in g}) > 1]
groups = sum(len(g) > 1 for g in pairs.values())
print(json.dumps(dict(jobs=len(rows), failing=bad, groups_same_image_log_frames=groups, groups_with_different_stream=differ)))
