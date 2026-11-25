#!/bin/bash
cd "$(dirname "$0")"
while kill -0 2074468 2>/dev/null; do sleep 30; done
./gpu_longv3v4b.sh cuda:0
