#!/bin/bash
cd "$(dirname "$0")"
while kill -0 3933246 2>/dev/null; do sleep 30; done
./gpu_extra.sh cuda:1; ./gpu_paged.sh cuda:1 one; ./gpu_paged.sh cuda:1 big
