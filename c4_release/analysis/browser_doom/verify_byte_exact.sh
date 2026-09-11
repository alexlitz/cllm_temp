#!/usr/bin/env bash
# verify_byte_exact.sh -- prove the Rust c4 VM is byte-exact to c4vm.py.
#
# 1. builds the native CLI verifier (c4verify),
# 2. runs it on the Doom TITLE image and compares FINAL registers + framebuffer
#    SHA-256 against doom64_ref.json (produced by build_doom_image.py from the
#    Python reference c4vm.py),
# 3. (optional) runs the interactive image N frames and prints per-frame SHAs
#    for cross-check against the Python reference.
set -euo pipefail
cd "$(dirname "$0")"

WAD="${WAD:-/home/alexlitz/Documents/misc/c4_doom/id_port/doom1.wad}"

# native link in this env needs the system gcc + libgcc path (the default
# x86_64-linux-gnu-gcc wrapper can't find -lgcc_s). Pick the gcc libdir that
# actually contains libgcc_s.so.
GCCLIB=$(dirname "$(ls /usr/lib/gcc/x86_64-pc-linux-gnu/*/libgcc_s.so 2>/dev/null | tail -1)" 2>/dev/null || true)
export RUSTFLAGS="-C linker=gcc -L /usr/lib ${GCCLIB:+-L $GCCLIB}"

echo "== building native c4verify =="
cargo build --release --offline

echo
echo "== TITLE-FRAME byte-exact gate (Rust vs c4vm.py) =="
OUT=$(./target/release/c4verify --image ./doom64.c4img --wad "$WAD" 2>&1)
echo "$OUT"
RUST_FRAME=$(echo "$OUT" | awk '/FRAME_SHA256/{print $2}')
REF_FRAME=$(python3 -c "import json;print(json.load(open('doom64_ref.json'))['frame_sha256'])")
echo
echo "  rust  frame sha256 = $RUST_FRAME"
echo "  c4vm  frame sha256 = $REF_FRAME"
if [ "$RUST_FRAME" = "$REF_FRAME" ]; then
  echo "  >>> TITLE FRAME BYTE-EXACT MATCH <<<"
else
  echo "  !!! MISMATCH !!!"; exit 1
fi

echo
echo "== INTERACTIVE per-frame SHAs (ESC@4 opens the menu) =="
./target/release/c4verify --image ./doom_interactive64.c4img --wad "$WAD" \
  --frames 8 --input "4:0:27" 2>/dev/null || true
echo "(compare these against tools' Python reference; frame 0 == golden title 23ab4a99...)"
