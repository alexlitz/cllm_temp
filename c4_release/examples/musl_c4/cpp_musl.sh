#!/bin/bash
# Preprocess a musl .c through the real c4-target include tree (musl's own CFLAGS order).
MUSL=/home/alexlitz/Documents/misc/c4_release/.wt-musl-c4/c4_release/third_party/musl
cd "$MUSL" || exit 3
gcc -E -std=c90 -nostdinc -D_XOPEN_SOURCE=700 \
  -Iarch/c4 -Iarch/generic -Iobj/src/internal \
  -Isrc/include -Isrc/internal -Iobj/include -Iinclude \
  "$1" -o "$2" 2>&1
