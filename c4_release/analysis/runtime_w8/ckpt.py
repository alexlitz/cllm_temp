"""Checkpoint / resume for the package sound-verifier drivers (e1m1_verify.py, l5b_runtime.py).
*[draft -- AI-written, pending review]*

A checkpoint is written only at a QUIESCENT point: every drafted round has been verified and accepted
(the driver drains its workers first).  It holds the verified state at that point:
  * regs (the last verified state), the external seam state ext0, the verified step count,
  * the verified memory pages (boot memory (+) every accepted segment delta, each checked by C3),
  * the verified stdout stream so far,
  * the draft's own state (untrusted; it only has to keep proposing -- a wrong draft is rejected by
    the lanes exactly as in an uninterrupted run).
On resume the lanes are seeded from the checkpoint's pages / regs / ext0 (the checkpoint plays the
role of C0's start state; its sha256 is recorded at write and re-checked at load), so the resumed
run's accepted prefix is the uninterrupted run's accepted prefix by the same induction.
"""
import hashlib
import os
import pickle

_SKIP = {"code", "delta"}


def draft_state(dr):
    d = {}
    for k, v in dr.__dict__.items():
        if k in _SKIP:
            continue
        if k == "files":
            d[k] = [(int(fd), os.path.realpath(f.name), int(f.tell())) for fd, f in v.items()]
        else:
            d[k] = v
    return d


def restore_draft(dr, d):
    for k, v in d.items():
        if k == "files":
            fs = {}
            for fd, path, off in v:
                f = open(path, "rb")
                f.seek(off)
                fs[fd] = f
            dr.files = fs
        else:
            setattr(dr, k, v)
    dr.delta = {}
    return dr


def save(path, obj):
    blob = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(blob)
    with open(path + ".sha256.tmp", "w") as f:
        f.write(hashlib.sha256(blob).hexdigest())
    os.replace(tmp, path)
    os.replace(path + ".sha256.tmp", path + ".sha256")
    return hashlib.sha256(blob).hexdigest()


def load(path):
    if not os.path.exists(path):
        return None, None
    blob = open(path, "rb").read()
    h = hashlib.sha256(blob).hexdigest()
    want = open(path + ".sha256").read().strip()
    if h != want:
        raise SystemExit(f"checkpoint {path} sha256 {h[:16]} != recorded {want[:16]}")
    return pickle.loads(blob), h
