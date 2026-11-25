#!/bin/bash
cd "$(dirname "$0")"
while kill -0 2712364 2>/dev/null; do sleep 30; done
./gpu_ioplain.sh cuda:0; ./gpu_iogates.sh cuda:0 v3v4b
