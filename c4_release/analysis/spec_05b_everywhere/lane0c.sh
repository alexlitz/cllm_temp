#!/bin/bash
cd "$(dirname "$0")"
while kill -0 614360 2>/dev/null; do sleep 30; done
./gpu_iogates.sh cuda:0 v2 v3v4b
