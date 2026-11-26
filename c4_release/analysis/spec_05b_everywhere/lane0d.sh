#!/bin/bash
cd "$(dirname "$0")"
while kill -0 3933245 2>/dev/null; do sleep 30; done
./gpu_paged2.sh cuda:0 emu; ./gpu_iogates.sh cuda:0 v2
