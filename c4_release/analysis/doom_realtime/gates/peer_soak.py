#!/usr/bin/env python3
"""10-minute closed-loop soak with the reactive bot (doom_gpu --input-peer, rule C1', port
verifier).  *[draft -- AI-written, pending review]*
The bot's input depends on what it sees; on the current images some inputs make the GUEST exit
(the port's R_DrawColumn RANGECHECK I_Error; a verified HALT).  When that happens the soak
starts a new session (bot seed + 1) and continues until the total wall time is used, so the
pipeline is under closed-loop load for the whole period.  Every session: no rejection, no hang,
every presented frame == refvm on its committed input log, frames in order at the peer.
  python3 gates/peer_soak.py OUTDIR [TOTAL_S=600] [FIRST_SEED=5]   (env as peer_closed_loop.py)"""
import json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(sys.argv[1])
TOTAL = float(sys.argv[2]) if len(sys.argv) > 2 else 600.0
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 5
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
sessions, ok = [], True
while True:
    # the budget is closed-loop PLAY time (each session's pipeline wall), not the refvm replays
    left = TOTAL - sum(s["pipelineWallS"] or 0 for s in sessions)
    if left < 20:
        break
    sub = f"{OUT}/s{len(sessions)}"
    env = dict(os.environ, FRAMES="1000000", MAX_WALL_S=str(int(left)))
    subprocess.run([sys.executable, f"{HERE}/peer_closed_loop.py", sub, f"bot:{seed}"], env=env, capture_output=True, text=True)
    r = json.load(open(f"{sub}/peer_closed_loop.json"))["cases"][0]
    run = json.load(open(f"{sub}/bot_{seed}.json"))
    sessions.append(dict(seed=seed, **{k: r.get(k) for k in ["passed", "reachedN", "guestExitVerified", "hang", "frames", "framesEqualRefvm", "rejected", "verifiedFps", "keyEvents", "internalLatencyMs", "pipelinePeer", "wallS"]},
                         pipelineWallS=run.get("wallS"), memRssNote=None, peerLatencyMs=r["peer"].get("latencyMs"), peerOrderErrors=r["peer"].get("orderErrors"), peerFramesReceived=r["peer"].get("framesReceived")))
    ok &= bool(r.get("passed"))
    print(json.dumps(sessions[-1]), flush=True)
    seed += 1
tot = sum(s["frames"] for s in sessions)
rep = dict(what="closed-loop soak, reactive bot, GPU rule C1' (port verifier); a new session after each verified guest exit",
           totalS=round(time.time() - t0, 1), playS=round(sum(s["pipelineWallS"] or 0 for s in sessions), 1), sessions=len(sessions), guestExits=sum(1 for s in sessions if s["guestExitVerified"]),
           framesTotal=tot, framesEqualRefvmTotal=sum(s["framesEqualRefvm"] for s in sessions),
           verdict="PASS" if ok else "FAIL", detail=sessions)
json.dump(rep, open(f"{OUT}/peer_soak.json", "w"), indent=1)
print(json.dumps({k: v for k, v in rep.items() if k != "detail"}))
sys.exit(0 if ok else 1)
