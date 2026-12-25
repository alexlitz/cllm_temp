#!/bin/bash
# native (gcc -m32) build of a program of analysis/doom_generality/src with the host services of host.c.
# *[draft -- AI-written, pending review]*   usage: build.sh PROG      -> tools/native/PROG (32-bit: int = pointer = 32 bits,
# the frame VM's word size; 8-byte int slots are never dereferenced as arrays by these programs)
cd "$(dirname "$0")"
PROG=$1
gcc -m32 -std=gnu89 -O1 -fno-builtin -w -o $PROG ../../src/$PROG.c host.c && echo "built tools/native/$PROG"
