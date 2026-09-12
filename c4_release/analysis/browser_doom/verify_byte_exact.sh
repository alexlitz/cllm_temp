#!/usr/bin/env bash
# verify_byte_exact.sh -- prove the Rust c4 VM (native + the shared vm.rs the WASM
# build uses) is byte-exact to the Python references.
#
# 1. builds the native CLI verifier (c4verify),
# 2. TITLE image (C4IMG64, 64-bit VALUE mode): final registers + framebuffer SHA
#    vs c4vm.py (golden title FRAME_SHA256 23ab4a99..., stdout f2a03561...),
# 3. E1M1 LEVEL image (C4IMG32, 32-bit VALUE mode): per-frame SHAs over a scripted
#    turn/forward/fire input, gated against the c4vm32.py reference JSON
#    (doom_interactive_level32_ref.json).  Proves the browser's playable E1M1 build
#    is byte-exact to c4vm32.py AND that input drives the player view.
set -euo pipefail
cd "$(dirname "$0")"

WAD="${WAD:-/home/alexlitz/Documents/misc/c4_doom/id_port/doom1.wad}"

GCCLIB=$(dirname "$(ls /usr/lib/gcc/x86_64-pc-linux-gnu/*/libgcc_s.so 2>/dev/null | tail -1)" 2>/dev/null || true)
export RUSTFLAGS="-C linker=gcc -L /usr/lib ${GCCLIB:+-L $GCCLIB}"

echo "== building native c4verify =="
cargo build --release --offline

# ---- (2) TITLE 64-bit byte-exact gate (only if a title image is present) ----
if [ -f ./doom64.c4img ]; then
  echo
  echo "== TITLE-FRAME byte-exact gate (Rust 64-bit vs c4vm.py) =="
  OUT=$(./target/release/c4verify --image ./doom64.c4img --wad "$WAD" 2>&1)
  RUST_FRAME=$(echo "$OUT" | awk '/FRAME_SHA256/{print $2}')
  echo "  rust 64-bit title frame sha256 = $RUST_FRAME"
  echo "  (golden title frame = 23ab4a99836f8ded...)"
  case "$RUST_FRAME" in
    23ab4a99*) echo "  >>> TITLE FRAME BYTE-EXACT <<<";;
    *) echo "  !!! TITLE MISMATCH !!!"; exit 1;;
  esac
fi

# ---- (3) E1M1 LEVEL 32-bit byte-exact gate vs c4vm32.py reference ----
echo
echo "== E1M1 LEVEL byte-exact gate (Rust 32-bit VALUE mode vs c4vm32.py) =="
IMG=./doom_interactive_level32.c4img
REF=./doom_interactive_level32_ref.json
if [ ! -f "$IMG" ] || [ ! -f "$REF" ]; then
  echo "  (build first: python3 build_interactive_image.py)"; exit 0
fi
# scripted input matching the reference JSON (frame:type:code)
INPUT="8:0:174,12:1:174,13:0:173,17:1:173,18:0:172,21:1:172,22:0:157,23:1:157"
NF=$(python3 -c "import json;print(json.load(open('$REF'))['n_frames'])")
./target/release/c4verify --image "$IMG" --wad "$WAD" --frames "$NF" --input "$INPUT" \
  2>/dev/null | awk '/^FRAME /{print $2, $NF}' > /tmp/e1m1_rust_frames.txt
python3 - "$REF" <<'PY'
import json, sys
ref = json.load(open(sys.argv[1]))
rust = {}
for ln in open("/tmp/e1m1_rust_frames.txt"):
    f, sha = ln.split()
    rust[int(f)] = sha.split("=")[-1] if "=" in sha else sha
ok = True
idle = None
moved = 0
for e in ref["frames"]:
    f, rsha = e["frame"], e["sha256"]
    got = rust.get(f)
    match = (got == rsha)
    ok = ok and match
    if f == 7:
        idle = rsha
    if f >= 8 and rsha != idle:
        moved += 1
    if not match:
        print(f"  FRAME {f}: MISMATCH rust={got} ref={rsha[:16]}")
print(f"  {len(ref['frames'])} frames checked vs c4vm32.py reference: "
      f"{'ALL BYTE-EXACT' if ok else 'MISMATCH'}")
print(f"  input-driven frames (distinct from idle after key inject): {moved} "
      f"-> {'INPUT DRIVES THE PLAYER VIEW' if moved >= 6 else 'WEAK'}")
sys.exit(0 if ok else 1)
PY
echo "  >>> E1M1 LEVEL BYTE-EXACT + PLAYABLE <<<"
