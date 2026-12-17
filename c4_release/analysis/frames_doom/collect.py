"""Collect the frames-doom queue verdicts, gate JSONs and run progress into analysis/frames_doom/.
*[draft — AI-written, pending review]*

    python3 analysis/frames_doom/collect.py
"""
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
Q = Path.home() / "c4_runs/proof_queue"
QWT = Path("/home/alexlitz/c4_wt/frames-doom-q/c4_release/analysis/frames_doom/gates")
RUNS = Path.home() / "c4_runs/frames_doom"


def main():
    out = {}
    vd = HERE / "queue_verdicts"
    vd.mkdir(exist_ok=True)
    for state in ("done", "running", "pending"):
        for f in sorted((Q / state).glob("fdoom-*.json")):
            d = json.loads(f.read_text())
            out[d["id"]] = dict(state=state, verdict=d.get("verdict"), wall_s=d.get("wall_s"),
                                detail=(d.get("detail") or "")[:400])
            if state == "done":
                shutil.copy(f, vd / f.name)
    (HERE / "queue_summary.json").write_text(json.dumps(out, indent=1))
    gd = HERE / "gates"
    gd.mkdir(exist_ok=True)
    if QWT.exists():
        for f in QWT.glob("*.json"):
            shutil.copy(f, gd / f.name)
    for kind in ("fp64", "fp32"):
        log = RUNS / kind / "log.jsonl"
        if log.exists():
            lines = log.read_text().splitlines()
            prog = [json.loads(l) for l in lines if '"progress"' in l or '"end"' in l]
            keep = prog[::max(1, len(prog) // 200)] + prog[-1:]
            (HERE / f"run_{kind}_progress.json").write_text(json.dumps(
                dict(last=prog[-1] if prog else None, samples=keep,
                     events=[json.loads(l) for l in lines if '"prefill_done"' in l or '"resume"' in l]),
                indent=1))
        res = RUNS / kind / "result.json"
        if res.exists():
            shutil.copy(res, HERE / f"run_{kind}_result.json")
    for k, v in out.items():
        print(k, v["state"], v["verdict"], v["wall_s"])


if __name__ == "__main__":
    main()
