#!/bin/bash
# the result lines of the quiet-window batteries (quiet/README.md): statistics of the long runs with the suffix $1
# (default _q) and the rule check over every one-GPU result.  *[draft -- AI-written, pending review]*
D=$(cd "$(dirname "$0")/.." && pwd); R=$(cd "$D/../.." && pwd); cd "$R"
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3; W=${W:-/home/alexlitz/c4_runs/wave15_generality}; X=${1-_q}
TAGX=$X bash $D/tools/long_runs.sh stats > /dev/null 2>&1
$PY - "$W" "$X" <<'PYEOF'
import json, sys
from pathlib import Path
W, X = Path(sys.argv[1]), sys.argv[2]
for n in ("brickB2_long", "chip82_long", "mzoom2_long", "e8d92_long", "brickB1_long", "chip81_long", "mzoom1_long", "e8d91_long"):
    p = W / "long" / f"{n}{X}_stats.json"
    if not p.exists():
        print(n + X, "no statistics"); continue
    s = json.loads(p.read_text())
    w = s["windows_30s"]; f = s["all_workers_frame_ms"]
    st = (W / f"{n}{X}.state").read_text().splitlines() if (W / f"{n}{X}.state").exists() else []
    load = [x for x in st if x.startswith("load")]
    print(json.dumps(dict(run=n + X, frames=s["frames_distinct"], equal_reference=s["frames_equal_reference"], complete=s["complete"],
                          native_chain_equal=s["native_chain_equal"], fps_whole=s["fps_whole"], windows=w["per_window"],
                          worst_window=w["worst"], frame_ms=f, gaps_over_100ms=s["gaps_over_ms"]["100"], load=load)))
PYEOF
args=()
for n in brickB1_long chip81_long mzoom1_long e8d91_long; do args+=("$n$X=$W/$n$X.json"); done
for k in fp32 fp64 mixed; do for n in brickB100 chip8_40 mzoom16 e8d9_walk110; do args+=("${n}_$k$X=$W/${n}_$k$X.json"); done; done
$PY $D/tools/rule_check.py --out $W/long/rule_check$X.json "${args[@]}"
