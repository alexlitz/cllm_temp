#!/usr/bin/env bash
# serve.sh — serve the WebGPU speculative-verify doom page.
#   ./serve.sh   ->  http://127.0.0.1:8931/webgpu.html   (requires a WebGPU browser)
set -euo pipefail
cd "$(dirname "$0")/web"
python3 -m http.server 8931
