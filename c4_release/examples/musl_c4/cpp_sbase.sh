#!/bin/bash
# Preprocess an sbase .c through sbase headers + the real c4-target musl tree.
SBASE=/home/alexlitz/Documents/misc/c4_release/.wt-musl-c4/c4_release/third_party/sbase
MUSL=/home/alexlitz/Documents/misc/c4_release/.wt-musl-c4/c4_release/third_party/musl
gcc -E -std=c90 -nostdinc -U__GNUC__ -D_XOPEN_SOURCE=700 \
  -I"$SBASE" \
  -I"$MUSL/arch/c4" -I"$MUSL/arch/generic" -I"$MUSL/obj/src/internal" \
  -I"$MUSL/src/include" -I"$MUSL/src/internal" -I"$MUSL/obj/include" -I"$MUSL/include" \
  "$1" -o "$2" 2>&1
