"""(wave 16 integration) CPU test of the live session's CLOCK (no network, no GPU): the two-GPU pair with a follower whose
first frame is slow, and the frame-count rule (`--min-frames`).   *[draft -- AI-written, pending review]*

The run of a live session is simulated with the three lines of `e1m1_faithful.gpu` that set it up (deadline_sink; the
leader's wait_for_follower; `V.deadline = live.first_deadline(t_run)`; `live.start(t_run)`) and the loop condition of
`fast_verify4.run` (`deadline is not None and time.time() > deadline` ends it); a "frame" is a sleep, a READ is a
`LiveBatches` call that waits for the commit, as the drafter's and the host's tools do.

  1. slow-first-frame, the rule before the fix (`legacy=True`: the follower's deadline is its own start + seconds and the
     leader is read only in the frame callback): the follower ends with ONE frame while the leader runs its session alone
     -- the race is in the protocol, not in the load;
  2. the same timing with the code as it is: the follower has no deadline until the leader's clock starts, takes the
     leader's deadline, and verifies frames for the whole session (the leader never times out waiting for it);
  3. a follower whose SECOND frame would come after its own start + seconds (the leader's first frame is slow): same;
  4. `min_frames` on a leader with a slow first frame: the session outlasts `seconds` until the count is reached, the
     follower follows the rewritten run.json and ends with the leader;
  5. `min_frames` solo: reached -> ends at once after `seconds` has passed; not reachable -> ends at `max_seconds` with
     `min_frames_met` false; min_frames 0 -> `first_deadline` is t_run + seconds (the rule unchanged);
  6. a follower with no leader's run.json ends after FOLLOWER_ORPHAN_S (shortened here).
usage: test_live_clock.py     prints PROOF_RESULT: PROVEN|REFUTED ..."""
import json
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from c4_min.minparam_frames import live_play as LP    # noqa: E402

bad = []


def check(name, cond, detail=""):
    if not cond:
        bad.append(f"{name} {detail}")


class V:
    def __init__(self):
        self.deadline = None


def run(live, first_s, frame_s, legacy=False, out=None):
    """one simulated run (gpu() + fast_verify4.run): -> dict(frames, t_run, t_end, summary)"""
    v = V()
    live.deadline_sink = lambda t: setattr(v, "deadline", t)
    if live.role == "leader":
        live.wait_for_follower(timeout=30.0)
    t_run = time.time()
    if legacy:
        live._leader_poller = lambda: None               # the rule before the fix: no poller, an own deadline
        v.deadline = t_run + live.seconds
    else:
        v.deadline = live.first_deadline(t_run)
    live.start(t_run)
    batches = LP.LiveBatches(live.dir)
    k = live.frames_before
    n = 0
    while not (v.deadline is not None and time.time() > v.deadline):
        time.sleep(first_s if n == 0 else frame_s)       # the frame's tokens
        live.verified(k)                                 # the frame callback
        n += 1
        k += 1
        batches(k)                                       # the READ after the frame line: waits for the commit
    t_end = time.time()
    summ = live.close(["x"] * k, None, 0, None, t_run)
    r = dict(frames=n, t_run=t_run, t_end=t_end, summary=summ, deadline=v.deadline)
    if out is not None:
        out[live.role] = r
    return r


def pair(seconds, leader_first, follower_first, frame_s=0.02, legacy=False, min_frames=0, max_seconds=None):
    with tempfile.TemporaryDirectory(prefix="w16clk_", dir="/dev/shm") as td:
        d = Path(td) / "sess"
        out = {}
        lead = LP.LiveSession(d, lead=1, seconds=seconds, sources=["poisson:20:1"], info=dict(w=320, h=200), frames_before=1,
                              log=lambda m: None, role="leader", min_frames=min_frames, max_seconds=max_seconds)
        fol = LP.LiveSession(d, lead=0, seconds=seconds, sources=[], info=None, frames_before=1, log=lambda m: None, role="follower")
        tl = threading.Thread(target=run, args=(lead, leader_first, frame_s, False, out))
        tf = threading.Thread(target=run, args=(fol, follower_first, frame_s, legacy, out))
        tl.start()
        tf.start()
        tl.join(120)
        tf.join(120)
        check("pair ended", not tl.is_alive() and not tf.is_alive())
        run_json = json.loads((d / "run.json").read_text())
        return out["leader"], out["follower"], run_json


t_all = time.time()
# 1. the rule before the fix: a follower whose first frame takes longer than the session ends with one frame
L, F, _ = pair(seconds=1.0, leader_first=0.05, follower_first=1.5, legacy=True)
legacy_frames = F["frames"]
check("legacy: follower ends with one frame", legacy_frames == 1, str(legacy_frames))

# 2. the same timing, the code as it is
L, F, rj = pair(seconds=1.0, leader_first=0.05, follower_first=1.5)
check("fixed: follower runs the session", F["frames"] >= 10 and F["t_end"] >= L["t_run"] + 0.9, f"follower {F['frames']} leader {L['frames']}")
check("fixed: follower's deadline is the leader's", abs(F["deadline"] - (L["t_run"] + 1.0)) < 0.5 or F["deadline"] >= L["t_end"] - 0.5,
      f"{F['deadline'] - L['t_run']:.3f}")
check("fixed: leader never timed out on the follower", L["summary"]["follower_sync"]["timeouts"] == 0, str(L["summary"]["follower_sync"]))
check("fixed: the pair in step", abs(L["frames"] - F["frames"]) <= 4, f"{L['frames']} {F['frames']}")
check("fixed: follower summary", F["summary"]["role"] == "follower" and F["summary"]["leader_t_run"] == rj["t_run"], str(F["summary"].get("leader_t_run")))
fixed = (L["frames"], F["frames"])

# 3. the leader's first frame is slow: the follower's second frame comes after its own start + seconds
L, F, _ = pair(seconds=1.0, leader_first=1.6, follower_first=0.05, min_frames=10, max_seconds=20.0)
check("slow leader: follower runs the session", F["frames"] >= 8 and abs(L["frames"] - F["frames"]) <= 4, f"{L['frames']} {F['frames']}")

# 4. min_frames on the leader (slow first frames on both): the session outlasts `seconds`, the follower ends with the leader
L, F, rj = pair(seconds=0.3, leader_first=0.8, follower_first=0.8, min_frames=15, max_seconds=30.0)
check("min_frames pair: reached", L["frames"] >= 15 and L["summary"]["min_frames_met"] is True and F["frames"] >= 11, f"{L['frames']} {F['frames']}")
check("min_frames pair: outlasts seconds, far under the cap", 0.8 < L["t_end"] - L["t_run"] < 10.0, f"{L['t_end'] - L['t_run']:.2f}")
check("min_frames pair: run.json rewritten", abs(rj["deadline"] - (rj["t_run"] + 0.3)) < 1e-6 and rj["min_frames"] == 15, str(rj))
check("min_frames pair: follower ends with the leader", abs(F["t_end"] - L["t_end"]) < 2.0, f"{F['t_end'] - L['t_end']:.2f}")
mf = (L["frames"], F["frames"])


# 5. solo
def solo(seconds, first_s, frame_s, **kw):
    with tempfile.TemporaryDirectory(prefix="w16clk_", dir="/dev/shm") as td:
        S = LP.LiveSession(Path(td) / "sess", lead=1, seconds=seconds, sources=["poisson:20:1"], info=dict(w=320, h=200), frames_before=1,
                           log=lambda m: None, **kw)
        fd = S.first_deadline(1000.0)
        return run(S, first_s, frame_s), fd


r, fd = solo(0.3, 0.6, 0.02, min_frames=12, max_seconds=30.0)
check("solo min_frames: reached", r["frames"] in (12, 13) and r["summary"]["min_frames_met"] is True and fd == 1030.0, f"{r['frames']} {fd}")
r, fd = solo(0.2, 0.3, 0.3, min_frames=1000, max_seconds=1.5)
check("solo min_frames: cap", r["frames"] < 10 and r["summary"]["min_frames_met"] is False and 1.4 < r["t_end"] - r["t_run"] < 2.5 and fd == 1001.5,
      f"{r['frames']} {r['t_end'] - r['t_run']:.2f} {fd}")
r, fd = solo(0.5, 0.05, 0.02)
check("solo default: unchanged rule", fd == 1000.5 and r["summary"]["min_frames"] == 0 and 0.45 < r["t_end"] - r["t_run"] < 1.0 and r["frames"] > 5,
      f"{fd} {r['frames']} {r['t_end'] - r['t_run']:.2f}")

# 6. a follower with no leader's clock: ends after FOLLOWER_ORPHAN_S
keep = LP.FOLLOWER_ORPHAN_S
LP.FOLLOWER_ORPHAN_S = 0.5
try:
    with tempfile.TemporaryDirectory(prefix="w16clk_", dir="/dev/shm") as td:
        d = Path(td) / "sess"
        d.mkdir()
        (d / "info.json").write_text("{}")
        (d / "commits.bin").write_bytes(b"".join(LP._record(k, LP.END) for k in range(0, 4000)))
        logd = []
        fol = LP.LiveSession(d, lead=0, seconds=0.2, sources=[], info=None, frames_before=1, log=logd.append, role="follower")
        r = run(fol, 0.05, 0.02)
        check("orphan follower ends", 0.4 < r["t_end"] - r["t_run"] < 3.0 and any(m.get("event") == "live_follower_no_leader" for m in logd),
              f"{r['t_end'] - r['t_run']:.2f} {logd}")
finally:
    LP.FOLLOWER_ORPHAN_S = keep

print("PROOF_RESULT:", "REFUTED " + " | ".join(bad)[:1500] if bad else
      f"PROVEN 6 cases: the rule before the fix ends a follower with a slow first frame after {legacy_frames} frame; as it is the follower takes the "
      f"leader's clock (leader / follower frames {fixed}), also with a slow leader; min_frames outlasts seconds on a pair {mf} and solo, ends at "
      f"max_seconds when not reachable, 0 leaves the rule unchanged; a follower with no leader ends")
raise SystemExit(1 if bad else 0)
