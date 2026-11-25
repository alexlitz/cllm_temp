#!/bin/sh
# Build the native driver (target/release/doom_rt, port_battery).
set -e
cd "$(dirname "$0")"
GCCLIB=$(dirname "$(ls /usr/lib/gcc/*/*/libgcc_s.so 2>/dev/null | tail -1)")
CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-/tmp/doom_gpu_target} RUSTFLAGS="-C target-cpu=native -L $GCCLIB" cargo build --release
