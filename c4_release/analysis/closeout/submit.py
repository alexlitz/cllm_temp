"""Write a proof-queue job atomically (temp name + rename).  *[draft — AI-written, pending review]*
usage: python submit.py job.json   (or import submit(dict))"""
import json, os, sys
Q = os.path.expanduser("~/c4_runs/proof_queue")
REQ = ("id", "target", "claim", "method", "domain", "cwd", "cmd", "threads", "timeout_s", "mem_gb", "author")


def submit(job):
    miss = [k for k in REQ if k not in job]
    assert not miss, miss
    jid = job["id"]
    for d in ("pending", "running", "done"):
        assert not os.path.exists(f"{Q}/{d}/{jid}.json"), f"{jid} already in {d}"
    assert os.path.isdir(job["cwd"]), job["cwd"]
    tmp = f"{Q}/pending/.{jid}.tmp"
    with open(tmp, "w") as f:
        json.dump(job, f, indent=1)
    os.rename(tmp, f"{Q}/pending/{jid}.json")
    print("submitted", jid)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        submit(json.load(open(p)))
