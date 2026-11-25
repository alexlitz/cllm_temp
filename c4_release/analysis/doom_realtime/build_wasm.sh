#!/bin/sh
# Build web/doom_rt.wasm (rustup stable toolchain with the wasm32-unknown-unknown target).
set -e
cd "$(dirname "$0")"
TC=${TC:-$HOME/.rustup/toolchains/stable-x86_64-unknown-linux-gnu/bin}
CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-/tmp/doom_rt_target_wasm} RUSTC=$TC/rustc $TC/cargo rustc --release --lib --target wasm32-unknown-unknown --crate-type cdylib
cp ${CARGO_TARGET_DIR:-/tmp/doom_rt_target_wasm}/wasm32-unknown-unknown/release/doom_rt.wasm web/doom_rt.wasm
sha256sum web/doom_rt.wasm
