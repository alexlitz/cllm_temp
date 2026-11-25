#!/bin/bash
cd "$(dirname "$0")"
./gpu_chain2.sh cuda:1 B; ./gpu_chain2.sh cuda:1 V1; ./gpu_chain2.sh cuda:1 P; ./gpu_chain2.sh cuda:1 LR
