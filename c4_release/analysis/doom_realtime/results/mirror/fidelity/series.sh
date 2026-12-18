#!/bin/bash
# side-by-side throughput, 26 scripted E1M1 frames, interleaved: committed image vs fidelity image;
# rule C1' (doom_gpu llmvm-fp64 kernel, 2 GPUs + 24 CPU) and rule C0-C7 (doom_rt W16+E3, the
# best default-rule configuration of §10.2).  QUIET=1: inside quiet_window.sh stop/cont.
O=${O:-/tmp/fid/series}; mkdir -p $O; R=${RUNS:-3}
FIMG=${FIMG:-/tmp/fid/doom_fidelity.c4img}; FMIR=${FMIR:-/tmp/fid/libmir_e1m1.so}; FAOT=${FAOT:-/tmp/fid/aot/libaot_e1m1.so}; FREF=${FREF:-/tmp/fid/fid_ref26.json}
OMIR=/tmp/mirror_e1m1/libmir_e1m1.so; OAOT=/tmp/mirror_e1m1/libaot_e1m1.so
G=/tmp/doom_mirror_target/release/doom_gpu; B=/tmp/doom_mirror_target/release/doom_rt; L=/tmp/doom_mirror_target/libgpu_verify.so
if [ "$QUIET" = 1 ]; then trap '~/c4_runs/quiet_window.sh cont >> $O/qw.txt 2>&1' EXIT; ~/c4_runs/quiet_window.sh stop > $O/qw.txt 2>&1; date +%s >> $O/qw.txt; fi
GC="--mode e1m1 --rule c1prime --block-aligned --K 4096 --S 32 --pin-draft 29 --gpus 0,1 --verifier-cpus 0-27 --cpu-workers 24 --cpu-queue 4 --cpu-K 262144 --cpu-S 1 --batch-steps 67108864 --frames 26 --quiet --lib $L"
BC="--mode e1m1 --frames 26 --quiet --pin-draft 63 --workers 16 --verifier-pin-each 0-15 --expanders 3 --expander-cpus 60-62 --local-states --inflight 160"
for i in $(seq 1 $R); do
  uptime > $O/load_r$i.txt
  timeout 150 $G $GC --mirror $OMIR --json $O/old_c1p_r$i.json > /dev/null 2> $O/old_c1p_r$i.err
  timeout 150 $G $GC --img $FIMG --ref $FREF --mirror $FMIR --json $O/fid_c1p_r$i.json > /dev/null 2> $O/fid_c1p_r$i.err
  if [ -z "$SKIP_C0C7" ]; then
  timeout 150 $B $BC --mirror $OMIR --aot $OAOT --json $O/old_c0c7_r$i.json > /dev/null 2> $O/old_c0c7_r$i.err
  timeout 150 $B $BC --img $FIMG --ref $FREF --mirror $FMIR --aot $FAOT --json $O/fid_c0c7_r$i.json > /dev/null 2> $O/fid_c0c7_r$i.err
  fi
done
uptime > $O/load_end.txt
if [ "$QUIET" = 1 ]; then ~/c4_runs/quiet_window.sh cont >> $O/qw.txt 2>&1; date +%s >> $O/qw.txt; trap - EXIT; fi
python3 - "$O" <<'PY'
import json,glob,sys,statistics
O=sys.argv[1]
for c in ['old_c1p','fid_c1p','old_c0c7','fid_c0c7']:
    v=[]
    for f in sorted(glob.glob(f'{O}/{c}_r*.json')):
        try: d=json.load(open(f))
        except Exception: continue
        v.append((d.get('verifiedFpsAfterFirst'), d.get('framesEqualCommitted'), d.get('rejected')))
    fp=[x[0] for x in v if x[0]]
    print(c, 'median', round(statistics.median(fp),2) if fp else None, 'runs', v)
PY
