#!/bin/sh
# Build the native driver (target/release/doom_rt, port_battery).
set -e
cd "$(dirname "$0")"
GCCLIB=$(dirname "$(gcc -print-libgcc-file-name)")
CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-/tmp/doom_rt_target} RUSTFLAGS="-C target-cpu=native -L $GCCLIB" cargo build --release
