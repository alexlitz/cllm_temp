#!/bin/sh
# Interleaved repeated E1M1 12-frame runs (contended host; each JSON records loadavg).
# *[draft -- AI-written, pending review]*
cd "$(dirname "$0")/.."
B=${DOOM_RT:-/tmp/doom_rt_target/release/doom_rt}; L=${AOT:-/tmp/aot_e1m1/libaot_e1m1.so}; O=results/series
for rep in 1 2 3; do
  $B --mode e1m1 --frames 12 --workers 16 --quiet --json $O/native_interp_w16_r$rep.json > /dev/null
  $B --mode e1m1 --frames 12 --workers 16 --aot $L --quiet --json $O/native_aot_w16_r$rep.json > /dev/null
  $B --mode e1m1 --frames 12 --workers 24 --aot $L --quiet --json $O/native_aot_w24_r$rep.json > /dev/null
  (cd gates && node run_node.mjs --mode e1m1 --frames 12 --workers 8 --quiet --json ../$O/node_wasm_w8_r$rep.json > /dev/null)
  (cd ../web_canonical && node gates/run_node.mjs --mode e1m1 --frames 12 --workers 6 --quiet --json ../doom_realtime/$O/node_js_baseline_w6_r$rep.json > /dev/null)
  $B --mode title --workers 16 --quiet --json $O/native_title_w16_r$rep.json > /dev/null
done
$B --mode e1m1 --frames 26 --workers 24 --aot $L --quiet --json $O/native_aot_w24_26frames.json > /dev/null
echo series done
