#!/usr/bin/env bash
# hash_matrix.sh <combined_scratch_root> <out.jsonl>
# state_dict SHA-256 of the combined-patch tree for: all flags OFF, each flag
# alone, all six ON — in both the lookup (golden-hash recipe) and efficient
# (production decode) builds.  Sequential (one model build at a time).
set -u
root="$1"; out="$2"
here="$(cd "$(dirname "$0")" && pwd)"
FLAGS="C4_REBAKE_MUL_NAN_FIX C4_REBAKE_PUTCHAR_REPIN C4_REBAKE_IMM_SIGNEXT C4_REBAKE_IMMB_OB1_CARRY C4_REBAKE_JMP_AX_PRESERVE C4_REBAKE_JSR_RA"
: > "$out"
run() {  # $1 = alu mode, rest = env assignments
  mode="$1"; shift
  env "$@" REBAKE_ROOT="$root" REBAKE_ALU_MODE="$mode" PYTHONHASHSEED=0 \
      OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= \
      python "$here/hash_build.py" 2>/dev/null | grep '^REBAKE_HASH ' \
      | sed 's/^REBAKE_HASH //' >> "$out"
}
for mode in lookup efficient; do
  run "$mode"
  for f in $FLAGS; do run "$mode" "$f=1"; done
  all=""
  for f in $FLAGS; do all="$all $f=1"; done
  # shellcheck disable=SC2086
  run "$mode" $all
done
