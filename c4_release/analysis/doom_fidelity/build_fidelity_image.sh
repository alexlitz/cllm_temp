#!/usr/bin/env bash
# build_fidelity_image.sh -- the faithful E1M1 image: fidelity_patches.py applied to the
# committed port source (interactive_full/doom_interactive.c, which rebuilds the committed image
# doom_interactive_level32.c4img byte for byte), compiled by the same build path.
# *[draft -- AI-written, pending review]*
set -euo pipefail
H="$(cd "$(dirname "$0")" && pwd)"
SRC=${PORT_SRC:-/home/alexlitz/Documents/misc/c4_doom/.wt-playdoom-e1m1/id_port/interactive_full/doom_interactive.c}
PY=${PY:-$HOME/.pyenv/versions/3.12.6/bin/python3}
echo "port source sha256: $(sha256sum "$SRC" | cut -c1-16)"
python3 "$H/fidelity_patches.py" "$SRC" /tmp/doom_fidelity.c
"$PY" "$H/../browser_doom/build_interactive_image.py" --src /tmp/doom_fidelity.c --out "$H/doom_fidelity.c4img" --skip-ref
sha256sum "$H/doom_fidelity.c4img"
