"""Submit queue jobs (temp name + rename).  usage: python submit.py jobs.json [id ...]
jobs.json: list of job dicts without cwd (cwd = this directory)."""
import json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PEND = Path.home() / "c4_runs" / "proof_queue" / "pending"
jobs = json.loads(Path(sys.argv[1]).read_text())
want = set(sys.argv[2:])
for j in jobs:
    if want and j["id"] not in want:
        continue
    assert j["id"].startswith("ca-units05b-")
    j.setdefault("cwd", str(HERE))
    j.setdefault("author", "units05b")
    j.setdefault("threads", 2)
    j.setdefault("mem_gb", 4)
    tmp = PEND / f".{j['id']}.tmp"
    tmp.write_text(json.dumps(j, indent=1))
    os.rename(tmp, PEND / f"{j['id']}.json")
    print("submitted", j["id"])
