#!/bin/bash
cd "$(dirname "$0")"
while kill -0 614361 2>/dev/null; do sleep 30; done
./gpu_io2.sh cuda:1
