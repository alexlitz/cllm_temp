#!/bin/bash
# wave 15: ONE live session on TWO GPUs with fresh worker processes (NOTES.md §6): the leader (commits the key batches by the
# lead rule at its own frontier) on $DEVL and the follower (the displayed session: it never guesses, its tools wait for the
# leader's commits at every READ) on $DEVF.  One session directory: the leader writes events.jsonl / commits.bin /
# frames_leader.tsv / summary_leader.json, the follower frames.tsv / frames/f<k>.raw / summary.json.
#
# usage: two.sh NAME SECONDS LEAD [--f] PEER...        env DEVL (default cuda:1), DEVF (default cuda:0)
# cores: leader 0-7,32-39 (hash 16-23, drafter 48-55); follower 8-15,40-47 (hash 24-31, drafter 56-63); the bench lock is
# taken once here for both (LOCKED=1 tells live.sh not to take it again).
NAME=$1; SECS=$2; LEAD=$3; shift 3
DEVL=${DEVL:-cuda:1}; DEVF=${DEVF:-cuda:0}
R15=$(cd "$(dirname "$0")" && pwd)
L=${L:-$HOME/c4_runs/wave15_live_input/logs}
PY=${PY:-/home/alexlitz/.pyenv/versions/3.12.6/bin/python3}
S=/dev/shm/llmvm_live/w15/$NAME
rm -rf "$S"
export R15 L NAME SECS LEAD DEVL DEVF S PY
FL="flock -w ${LOCKWAIT:-1800} $HOME/c4_runs/gpu_bench.lock"; [ -n "$LOCKED" ] && FL=""     # LOCKED=1: the caller holds the bench lock
$FL bash -c '
  LOCKED=1 $R15/live.sh ${NAME}_leader $DEVL $LEAD $SECS --role leader --session $NAME --record /dev/shm/w15live/${NAME}.record.bin "$@" &
  while [ ! -f $S/info.json ]; do sleep 0.2; done      # the leader has reset the session directory: the follower may start
  LOCKED=1 $R15/live.sh ${NAME}_follower $DEVF 0 $SECS --role follower --session $NAME --cores 8-15,40-47 --hash-cpus 24-31 --draft-cpus 56-63 &
  wait' _ "$@"
$PY - $NAME <<'EOF'
import json, sys
name = sys.argv[1]
try:
    s = json.load(open(f"/dev/shm/llmvm_live/w15/{name}/summary.json"))
    l = json.load(open(f"/dev/shm/llmvm_live/w15/{name}/summary_leader.json"))
    rf = json.load(open(f"/dev/shm/w15live/{name}_follower/result.json"))
    rl = json.load(open(f"/dev/shm/w15live/{name}_leader/result.json"))
    hf = [f["sha256"] for f in rf["frames_verified"]]
    hl = [f["sha256"] for f in rl["frames_verified"]]
    m = min(len(hf), len(hl))
    print(f"{name} TWO GPUS: follower frames {s['frames']} fps {s['fps_decode_span']} gap {s['frame_gap_ms']} hangs {s['hangs']} exact {s['exact']}; "
          f"leader frames {l['frames']} fps {l['fps_decode_span']} exact {l['exact']}; frames equal leader/follower {sum(1 for i in range(m) if hf[i] == hl[i])}/{m}; "
          f"streams {str(rf.get('stream_sha256'))[:12]} / {str(rl.get('stream_sha256'))[:12]}")
    print("  latency (at the FOLLOWER's verifications) p50 / p95 / max:", {k: (v["p50"], v["p95"], v["max"]) for k, v in s["latency_ms"].items()})
    print("  commit -> verified (follower) p50 / max:", {k: (v["p50"], v["max"]) for k, v in s["commit_to_verified_ms"].items()},
          "| leader: wait for commit p50", {k: v["p50"] for k, v in l["commit_wait_ms"].items()})
except Exception as e:
    print(name, "two: incomplete", repr(e)[:200])
EOF
