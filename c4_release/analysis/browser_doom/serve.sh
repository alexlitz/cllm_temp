#!/usr/bin/env bash
# serve.sh -- serve the browser c4-Doom frontend locally, then open it.
#
#   ./serve.sh            # serves web/ on http://localhost:8099
#
# Two pages live in web/:
#   * index.html  -- the plain byte-exact c4-Doom canvas + keyboard frontend.
#   * fly.html    -- the FLY VERSION: a fly-agent paints the byte-exact frame,
#                    the CX ring-attractor compass (real FlyWire connectome) aims
#                    the camera, and the keyboard drives the VM (visualised as the
#                    fly reading the keys).
#
# Both fetch:  browser_doom.wasm, doom_interactive_level32.c4img (playable E1M1
# level-boot, 32-bit VALUE mode, byte-exact to c4vm32.py), doom1.wad, playpal.json
# (fly.html also fetches cx_ring.json). If web/doom1.wad is absent, the page lets
# you drag-and-drop your own doom1.wad. python's http.server sets the correct
# application/wasm MIME.
#
# E1M1 is PLAYABLE: arrows move/turn the marine, Ctrl fires, Space uses. ~13 fps in
# WASM (each frame is a full 3D BSP render + play sim tic, ~13M c4 instructions).
set -euo pipefail
cd "$(dirname "$0")/web"
PORT="${1:-8099}"
echo "serving c4-Doom at:"
echo "  plain : http://localhost:${PORT}/index.html"
echo "  FLY   : http://localhost:${PORT}/fly.html   <-- the fly version"
echo "(Ctrl-C to stop)"
exec python3 -m http.server "${PORT}"
