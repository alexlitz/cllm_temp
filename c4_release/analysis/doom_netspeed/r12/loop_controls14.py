"""(round 12) loop-level checks of evaluator v14's mechanisms on short Doom runs (fp32, e8d9b910, scripted keys, from the
frame-0 reference checkpoint), each a separate process with the production settings of r12/runs12.sh:
  base             v14, everything on: exact, stream hash H
  v13              the same frames through v13: exact, the same H (v14 changes no token)
  kopt_off         v14 with v12's kernels (NS14_KOPT=""): the same H
  sync_hash        v14 with the stream hash on the host thread (NS14_HASH_ASYNC=0): the same H
  rollback         a premise failure injected into lazy chunk 3: rolled back, evaluated again eagerly -> exact, H
  rollback_merged  a premise failure injected into the first MERGED lazy chunk: rolled back, the chunk again through
                   v12's eager merged path -> exact, H, >= 1 rollback
  in_fallback      the input-row kernel's premise forced to fail on EVERY feed: every merged chunk falls back (lazy ->
                   eager merged -> the dense path) -> exact, H
  piece_retry      an injected failure, the redo through the piecewise safe retry -> exact, H
CONTROLS (each must be caught: the run reports a failure, never an accepted wrong frame):
  in_w / in_drop   the input-row kernel with instart's weight halved / instart's output dropped -- a wrong memory key
                   for every tool answer, caught by the device comparison
and two alterations of the input-row kernel that the TOKEN stream cannot show (recorded as such, not as catches):
  in_addr_premise  the kernel's index cell in_addr#161 removed: every answer byte gets the same key, the store's commit
                   check refuses the group (more than two surviving entries), every merged chunk falls back to the
                   dense path -> exact, H, fallbacks > base's (absorbed by a run-time premise)
  in_sq_invisible  the key cell square#188 (one squared address byte) removed: the stored key's square dim is wrong but
                   every lookup of the walk selects the same entry with the same weight -> exact, H, no fallback.  This
                   alteration is caught where cache states and lanes are compared (merge_gate --expect-fail, cmp14),
                   not by the loop.
  tok_bad          one static record field shifted in the P / M / T kernels
  copy_flip        one bit of a chunk's records flipped on the copy stream after the upload
  tamper_read      the drafter answers its first READ wrongly
  piece_nocommit   the retry's first piece never committed
*[draft -- AI-written, pending review]*
    loop_controls14.py --out X.json [--dev cuda:1] [--frames 3] [--only a,b]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PY = sys.executable
ROOT = Path(__file__).resolve().parents[3]
IMG = "/home/alexlitz/c4_runs/steps_opt/r2_e_o2.c4img"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--work", default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--kind", default="fp32", choices=["fp32", "fp64", "mixed-plan"])
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "r13"))
    from names13 import in_names
    NM = in_names(a.kind)               # (fp32: instart#158, square#188, in_addr#161)
    work = Path(a.work or tempfile.mkdtemp(prefix="lc14_", dir="/dev/shm"))
    work.mkdir(parents=True, exist_ok=True)
    common = ["--img", IMG, "--expect", "", "--compact", "--wordhex"]
    rc = work / "refck"
    if not (rc / "frame00_read.pkl").exists():
        subprocess.run([PY, "-m", "c4_min.minparam_frames.e1m1_faithful", "ref", "--frames", str(a.frames + 2), "--want", "",
                        "--ckpt-dir", str(rc), "--ckpt-frames", "0", "--out", str(work / "ref.json")] + common,
                       cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    env0 = dict(os.environ, OMP_NUM_THREADS="4", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", NS_DRAFT_PROC="1",
                NS_FAST_SEED="1", NS_HASH_THREADS="8", NS_LOOP="4", NS_FD_WORKERS="4", NS_DRAFT_NATIVE="1",
                NS_HOST_NATIVE="1", NS11_REC="1", NS14_HASH_ASYNC="1")
    for k in ("NS14_KOPT", "NS14_IN_CTL", "NS14_KCTL", "NS14_IN_FORCEFAIL", "NS13_CTL"):
        env0.pop(k, None)

    def run(name, ev="v14", ctl="", extra_env=None):
        d = work / name
        env = dict(env0, NS13_CTL=ctl, **(extra_env or {}))
        t0 = time.time()
        p = subprocess.run([PY, "-m", "c4_min.minparam_frames.e1m1_faithful", "gpu", "--kind", a.kind, "--dev", a.dev,
                            "--ckpt", str(rc / "frame00_read.pkl"), "--frames", str(a.frames), "--ev", ev, "--pipe",
                            "--need-gib", "4", "--chunk", "16800000", "--prefix-cache", str(work / "prefix.pkl"),
                            "--out", str(d)] + common, cwd=ROOT, env=env, capture_output=True, text=True)
        r = dict(name=name, ev=ev, ctl=ctl, env=extra_env or {}, rc=p.returncode, s=round(time.time() - t0, 1))
        rf = d / "result.json"
        if rf.exists():
            j = json.loads(rf.read_text())
            r.update(exact=j["exact"], first_bad=j["first_bad"], frames=len(j["frames_verified"]),
                     frames_equal=j["frames_equal"], hash=j["stream_sha256"],
                     ev_stats={k: v for k, v in j["ev_stats"].items()
                               if any(x in k for x in ("v13", "v14", "safe", "merge", "dense"))},
                     mlazy=(j.get("host_stats") or {}).get("v14_mlazy_chunks"), lazy_redone=j.get("lazy_redone"))
        else:
            r.update(exact=False, error=(p.stdout + p.stderr)[-1500:])
        print(json.dumps(r), flush=True)
        return r

    plan = [
        ("base", dict()),
        ("v13", dict(ev="v13")),
        ("kopt_off", dict(extra_env=dict(NS14_KOPT=""))),
        ("sync_hash", dict(extra_env=dict(NS14_HASH_ASYNC="0"))),
        ("rollback", dict(ctl="fail=3")),
        ("rollback_merged", dict(ctl="failm=1")),
        ("in_fallback", dict(extra_env=dict(NS14_IN_FORCEFAIL="all"))),
        ("piece_retry", dict(ctl="fail=2,redo_safe=1")),
        ("in_w", dict(extra_env=dict(NS14_IN_CTL="in_w=" + NM["instart"]))),
        ("in_drop", dict(extra_env=dict(NS14_IN_CTL="in_drophead=" + NM["instart"]))),
        ("in_sq_invisible", dict(extra_env=dict(NS14_IN_CTL="dropcell=IN:" + NM["square"]))),
        ("in_addr_premise", dict(extra_env=dict(NS14_IN_CTL="dropcell=IN:" + NM["in_addr"]))),
        ("tok_bad", dict(extra_env=dict(NS14_KCTL="tok_bad=2"))),
        ("copy_flip", dict(ctl="copy_flip=5")),
        ("tamper_read", dict(ctl="tamper_read=1")),
        ("piece_nocommit", dict(ctl="fail=2,redo_safe=1,piece_nocommit=1")),
    ]
    only = set(a.only.split(",")) if a.only else None
    res = {}
    for name, kw in plan:
        if only and name not in only and name != "base":
            continue
        res[name] = run(name, **kw)
    H = res["base"].get("hash")
    good = lambda r: bool(r.get("exact")) and r.get("frames_equal") == a.frames and r.get("hash") == H   # noqa: E731
    caught = lambda r: not r.get("exact")                                                                # noqa: E731
    st = lambda n, k: (res[n].get("ev_stats") or {}).get(k, 0)                                            # noqa: E731
    want = dict(
        base=lambda: bool(res["base"].get("exact")) and res["base"].get("frames_equal") == a.frames
        and st("base", "v14_in_feeds") >= 1 and st("base", "v14_merged_lazy") >= 1 and st("base", "v8_dense_rows") < 64,
        v13=lambda: good(res["v13"]),
        kopt_off=lambda: good(res["kopt_off"]),
        sync_hash=lambda: good(res["sync_hash"]),
        rollback=lambda: good(res["rollback"]) and st("rollback", "v13_rollbacks") >= 1,
        rollback_merged=lambda: good(res["rollback_merged"]) and st("rollback_merged", "v13_rollbacks") >= 1,
        in_fallback=lambda: good(res["in_fallback"]) and st("in_fallback", "v14_in_forced_fail") >= 1
        and st("in_fallback", "v8_dense_rows") > st("base", "v8_dense_rows"),
        piece_retry=lambda: good(res["piece_retry"]) and st("piece_retry", "v13_safe_pieces") >= 2,
        in_w=lambda: caught(res["in_w"]), in_drop=lambda: caught(res["in_drop"]),
        in_sq_invisible=lambda: good(res["in_sq_invisible"])
        and st("in_sq_invisible", "v12_merge_fallbacks") == st("base", "v12_merge_fallbacks"),
        in_addr_premise=lambda: good(res["in_addr_premise"])
        and st("in_addr_premise", "v12_merge_fallbacks") > st("base", "v12_merge_fallbacks")
        and st("in_addr_premise", "v8_dense_rows") > st("base", "v8_dense_rows"),
        tok_bad=lambda: caught(res["tok_bad"]), copy_flip=lambda: caught(res["copy_flip"]),
        tamper_read=lambda: caught(res["tamper_read"]), piece_nocommit=lambda: caught(res["piece_nocommit"]))
    checks = {k: bool(f()) for k, f in want.items() if k in res}
    ok = all(checks.values()) and (only is not None or len(checks) == len(plan))
    Path(a.out).write_text(json.dumps(dict(kind=a.kind, checks=checks, runs=res, frames=a.frames, image=IMG), indent=1))
    print("PROOF_RESULT:", "PROVEN" if ok else "REFUTED", json.dumps(checks), "hash", (H or "")[:16])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
