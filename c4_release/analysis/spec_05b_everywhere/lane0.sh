#!/bin/bash
cd "$(dirname "$0")"
while kill -0 3728239 2>/dev/null; do sleep 20; done
./gpu_chain2.sh cuda:0 A; ./gpu_chain2.sh cuda:0 L; ./gpu_io.sh cuda:0
