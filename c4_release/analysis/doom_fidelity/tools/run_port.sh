#!/usr/bin/env bash
# run_port.sh IMAGE KEYS N OUT.json [DUMPDIR LO HI] -- the reference VM (refvm copy) on a c4 image
# with the keys-mode host rule; per-frame sha256 to OUT.json, raw frames LO..HI to DUMPDIR.
# *[draft -- AI-written, pending review]*
set -euo pipefail
IMG=$(realpath "$1"); KEYS=$(realpath "$2"); N=$3; OUT=$(realpath -m "$4")
WAD=${WADDIR:-/home/alexlitz/Documents/misc/c4_doom/id_port}
BIN=${REFVM:-/tmp/fid_refvm_target/release/c4draft_dump}
rm -f "$OUT.partial"
if [ $# -ge 7 ]; then mkdir -p "$5"; export FID_DUMP_DIR=$(realpath "$5") FID_DUMP_LO=$6 FID_DUMP_HI=$7; fi
"$BIN" "$IMG" --cwd "$WAD" --keys "$KEYS" --want-frames "$N" --max-cycles ${MAXCYC:-1000000000000} --frames-out "$OUT" 2>&1 | grep -v "^loaded" | tail -3
rm -f "$OUT.partial"
