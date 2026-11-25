"""Submit queue jobs (atomic rename into ~/c4_runs/proof_queue/pending).
    python3 submit.py jobs.json      (a list of job dicts; cwd defaults to this worktree's c4_release)"""
import json, os, sys
Q = os.path.expanduser("~/c4_runs/proof_queue/pending")
CWD = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
for j in json.load(open(sys.argv[1])):
    j.setdefault("cwd", CWD); j.setdefault("threads", 2); j.setdefault("mem_gb", 4)
    j.setdefault("author", "claude-opus-5.5 (signed-divmod)")
    for k in ("id", "target", "claim", "method", "domain", "cmd", "timeout_s"):
        assert k in j, (k, j.get("id"))
    done = os.path.expanduser(f"~/c4_runs/proof_queue/done/{j['id']}.json")
    if os.path.exists(done) and "--force" not in sys.argv:
        print("skip (done)", j["id"]); continue
    tmp = os.path.join(Q, f".{j['id']}.tmp")
    json.dump(j, open(tmp, "w"), indent=1); os.rename(tmp, os.path.join(Q, j["id"] + ".json"))
    print("submitted", j["id"])
