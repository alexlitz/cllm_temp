#!/bin/bash
cd "$(dirname "$0")"
while kill -0 3773194 2>/dev/null; do sleep 30; done
./gpu_io2.sh cuda:1
