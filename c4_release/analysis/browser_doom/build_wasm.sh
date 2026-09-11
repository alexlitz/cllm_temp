#!/usr/bin/env bash
# build_wasm.sh -- build the browser_doom c4 VM to wasm32-unknown-unknown.
#
# The wasm32 std sysroot is NOT installed in this environment (only the target
# component + core/alloc), so we build a #![no_std] cdylib with RAW C-ABI exports
# (no wasm-bindgen, no std). The lib crate-type is overridden to cdylib here.
#
# Output: target/wasm32-unknown-unknown/release/browser_doom.wasm, copied to web/.
set -euo pipefail
cd "$(dirname "$0")"

# no_std wasm cdylib. --no-default-features drops the "std" feature. The lib is
# declared rlib in Cargo.toml (so the native CLI links); override to cdylib.
#
# NOTE: two Rust installs exist here. The PATH `rustc` (/usr/bin, Arch system)
# has NO wasm32 sysroot; the rustup `stable` toolchain DOES (core+alloc+std for
# wasm32). `/usr/bin` precedes the rustup shims in PATH, so even `rustup run`
# resolves to the system rustc -> "can't find crate for core". We therefore
# point cargo at the rustup toolchain's rustc by ABSOLUTE path via RUSTC.
TC="$HOME/.rustup/toolchains/stable-x86_64-unknown-linux-gnu/bin"

RUSTC="$TC/rustc" RUSTFLAGS="--crate-type=cdylib" \
  "$TC/cargo" build --lib --release --offline --no-default-features \
  --target wasm32-unknown-unknown

WASM=target/wasm32-unknown-unknown/release/browser_doom.wasm
if [ ! -f "$WASM" ]; then
  echo "ERROR: wasm not produced at $WASM" >&2
  exit 1
fi
cp "$WASM" web/browser_doom.wasm
echo "built $(du -h web/browser_doom.wasm | cut -f1) -> web/browser_doom.wasm"
