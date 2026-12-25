#!/bin/bash
# Gate of the token-chunk piecewise safe retry (gpu_frames13.py V13Runner._feed, wave 15): the first chunk of a run is
# token mode, and when its premise fails its safe retry is now consecutive pieces of <= 2.1M rows (before: the whole chunk
# densely, which does not fit at 16.8M rows).  Three checks on the fp32 Doom build, evaluator v14, one GPU ($DEV):
#   1. mzoom frames 1-16 at the DEFAULT chunk (16.8M rows), the run that ran out of memory before: exact, every frame ==
#      the frame reference, stream hash == the 8.4M-row-chunk run's (chunking changes no token), the piecewise path used;
#   2. brick frames 1-10 with NS5_FORCE_RETRY=1 (every chunk re-evaluated in safe mode: the first, token-mode chunk of
#      16.8M rows through the piecewise path; the records chunks, which a forced run feeds per request and which stay under
#      one piece on brick, through v12's whole-chunk safe retry -- the records pieces are loop_controls14's piece_retry): exact, frames == the reference, and the
#      same stream hash as the unforced run of the same frames;
#   3. CONTROL: the same with NS13_CTL=piece_nocommit_tok=1 (the commit between the token pieces dropped): caught = the run
#      is not exact (a mismatch reported) or fails.
#   4. WITHOUT the change (NS13_SAFE_PIECE_TOK=0): check 1's run must fail (it runs out of GPU memory: no exact result).
# usage: DEV=cuda:1 bash tools/gate_tok_piece.sh OUT.json      (holds the bench lock per run; ~5 min)
# *[draft -- AI-written, pending review]*
D=$(cd "$(dirname "$0")/.." && pwd); R=$(cd "$D/../.." && pwd); cd "$R"
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3; G=analysis/doom_generality; DEV=${DEV:-cuda:1}
OUT=${1:?out json}; S=$(mktemp -d /dev/shm/w15g_gate_XXXX); LOCK=/home/alexlitz/c4_runs/gpu_bench.lock
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NS12_SEEDPROF=0 NS_DRAFT_PROC=1 NS_FAST_SEED=1 NS_HASH_THREADS=8 NS_LOOP=4 NS_FD_WORKERS=4 NS_DRAFT_NATIVE=1 NS_HOST_NATIVE=1 NS11_REC=1 NS14_HASH_ASYNC=1 NS_NO_FINAL_CKPT=1   # (no final checkpoint: /dev/shm has a user quota)
H_MZOOM=f867fdff208c9920b126e287aa0e35531827bc7814f9f692c2ae198fb09561a8      # mzoom 1-16 (8.4M-row chunks, 2026-12-24)
res=()
$PY $G/tools/vm_ref.py --img $G/images/mzoom.c4img --keys $G/keys/none.bin --frames 17 --compact --wordhex --out $S/mzoom_ref17.json --ckpt-dir $S/refck_mzoom --ckpt-frames 0 > $S/ref_mzoom.log 2>&1
$PY $G/tools/vm_ref.py --img $G/images/brick.c4img --keys $G/keys/brick_bot_400.bin --frames 11 --compact --wordhex --out $S/brick_ref11.json --ckpt-dir $S/refck_brick --ckpt-frames 0 > $S/ref_brick.log 2>&1
run() {  # NAME ENV... -- args
  local n=$1; shift; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  env "${envs[@]}" flock $LOCK $PY -m c4_min.minparam_frames.e1m1_faithful gpu --kind fp32 --dev $DEV --ev v14 --pipe --need-gib 8 --chunk 16800000 "$@" --out $S/$n > $S/$n.out 2>&1
  echo "rc=$?" >> $S/$n.out
}
run mzoom_default -- --ckpt $S/refck_mzoom/frame00_read.pkl --img $G/images/mzoom.c4img --expect "" --compact --wordhex --keys $G/keys/none.bin --want $S/mzoom_ref17.json --frames 16 --prefix-cache $S/px_mzoom.pkl
run brick_base -- --ckpt $S/refck_brick/frame00_read.pkl --img $G/images/brick.c4img --expect "" --compact --wordhex --keys $G/keys/brick_bot_400.bin --want $S/brick_ref11.json --frames 10 --prefix-cache $S/px_brick.pkl
run brick_forced NS5_FORCE_RETRY=1 -- --ckpt $S/refck_brick/frame00_read.pkl --img $G/images/brick.c4img --expect "" --compact --wordhex --keys $G/keys/brick_bot_400.bin --want $S/brick_ref11.json --frames 10 --prefix-cache $S/px_brick.pkl
run brick_ctl NS5_FORCE_RETRY=1 NS13_CTL=piece_nocommit_tok=1 -- --ckpt $S/refck_brick/frame00_read.pkl --img $G/images/brick.c4img --expect "" --compact --wordhex --keys $G/keys/brick_bot_400.bin --want $S/brick_ref11.json --frames 10 --prefix-cache $S/px_brick.pkl
run mzoom_without NS13_SAFE_PIECE_TOK=0 -- --ckpt $S/refck_mzoom/frame00_read.pkl --img $G/images/mzoom.c4img --expect "" --compact --wordhex --keys $G/keys/none.bin --want $S/mzoom_ref17.json --frames 16 --prefix-cache $S/px_mzoom.pkl
$PY - "$S" "$OUT" "$H_MZOOM" <<'EOF'
import json, sys
from pathlib import Path
S, out, H_MZOOM = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
def load(n):
    p = S / n / "result.json"
    if not p.exists():
        tail = (S / f"{n}.out").read_text()[-600:] if (S / f"{n}.out").exists() else ""
        return None, tail
    return json.loads(p.read_text()), (S / f"{n}.out").read_text()[-300:]
r1, t1 = load("mzoom_default")
r0, t0 = load("brick_base")
r2, t2 = load("brick_forced")
r3, t3 = load("brick_ctl")
def pieces(r, k): return (r or {}).get("ev_stats", {}).get(k, 0)
ok1 = bool(r1 and r1["exact"] and r1["frames_equal"] == 16 and r1["stream_sha256"] == H_MZOOM and pieces(r1, "v13_safe_pieces_tok") >= 1)
ok2 = bool(r2 and r0 and r2["exact"] and r0["exact"] and r2["stream_sha256"] == r0["stream_sha256"] and r2["frames_equal"] == 10
           and pieces(r2, "v13_safe_pieces_tok") >= 1 and pieces(r2, "safe_retries") >= 2 and pieces(r0, "v13_safe_pieces_tok") == 0)
caught3 = not (r3 and r3["exact"])
r4, t4 = load("mzoom_without")
fails4 = not (r4 and r4["exact"])
res = dict(mzoom_default=dict(exact=r1 and r1["exact"], frames_equal=r1 and r1["frames_equal"], stream=r1 and r1["stream_sha256"], ok=ok1,
                              tok_pieces=pieces(r1, "v13_safe_pieces_tok"), tok_pieces_safe=pieces(r1, "v13_safe_pieces_tok_safe"), tail=t1),
           brick_base=dict(exact=r0 and r0["exact"], stream=r0 and r0["stream_sha256"], tok_pieces=pieces(r0, "v13_safe_pieces_tok")),
           brick_forced=dict(exact=r2 and r2["exact"], stream=r2 and r2["stream_sha256"], ok=ok2, tok_pieces=pieces(r2, "v13_safe_pieces_tok"),
                             tok_pieces_safe=pieces(r2, "v13_safe_pieces_tok_safe"), rec_pieces=pieces(r2, "v13_safe_pieces"), safe_retries=pieces(r2, "safe_retries"), tail=t2),
           brick_control_nocommit=dict(exact=r3 and r3["exact"], first_bad=(r3 or {}).get("first_bad"), caught=caught3, tail=t3),
           mzoom_without_change=dict(exact=r4 and r4["exact"], fails=fails4, out_of_memory="OutOfMemoryError" in (S / "mzoom_without.out").read_text(), tail=t4))
ok = ok1 and ok2 and caught3 and fails4
Path(out).parent.mkdir(parents=True, exist_ok=True)
Path(out).write_text(json.dumps(res, indent=1))
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "tail"} for k, v in res.items()}))
print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ") +
      "token-chunk piecewise safe retry (v14, fp32): mzoom 1-16 at the default 16.8M-row chunk exact with stream f867fdff and >= 1 token piece; "
      "brick 1-10 with every chunk forced to safe mode exact with the unforced run's stream hash, >= 1 token piece and >= 2 safe retries; control piece_nocommit_tok caught: " + str(caught3) + "; without the change the mzoom run fails: " + str(fails4))
sys.exit(0 if ok else 1)
EOF
rc=$?
rm -rf $S
exit $rc
