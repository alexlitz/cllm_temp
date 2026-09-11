#!/usr/bin/env bash
# serve.sh -- serve the browser c4-Doom frontend locally, then open it.
#
#   ./serve.sh            # serves web/ on http://localhost:8099
#
# The page fetches:  browser_doom.wasm, doom_interactive64.c4img, doom1.wad,
# playpal.json  (all live in web/). If web/doom1.wad is absent, the page lets you
# drag-and-drop your own doom1.wad. python's http.server sets the correct
# application/wasm MIME.
set -euo pipefail
cd "$(dirname "$0")/web"
PORT="${1:-8099}"
echo "serving c4-Doom at  http://localhost:${PORT}/index.html"
echo "(Ctrl-C to stop)"
exec python3 -m http.server "${PORT}"
