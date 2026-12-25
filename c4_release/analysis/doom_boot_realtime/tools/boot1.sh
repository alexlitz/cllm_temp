#!/bin/bash
# (wave 16) ONE unseeded boot run in its own process, one GPU: step 0 of e8d9b910 through frame FR (walk_7 keys), evaluator v14,
# loop v4, the production settings of r14tw/runs15.sh `one`.  usage: boot1.sh NAME [FR=3] ; env DEV (cuda:0), FAST (1; 0 = the old
# CPU-prefill boot path), LOCK, S, W, O, EXTRA (more arguments), WC/HC/DC core sets as runs15.sh.  *[draft -- AI-written, pending review]*
D=$(cd "$(dirname "$0")/.." && pwd); R=$(cd "$D/../.." && pwd); cd "$R"
PY=${PY:-$([ -x $HOME/.pyenv/versions/3.12.6/bin/python3 ] && echo $HOME/.pyenv/versions/3.12.6/bin/python3 || command -v python3)}
S=${S:-/dev/shm/w16boot}; W=${W:-$HOME/c4_runs/wave16_boot_realtime/w}; O=${O:-$D/results}
LOCK=${LOCK:-$HOME/c4_runs/gpu_bench.lock}; DEV=${DEV:-cuda:0}
n=$1; FR=${2:-3}
mkdir -p $S $W $O
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NS_DRAFT_PROC=1 NS_FAST_SEED=1 NS_HASH_THREADS=${NS_HASH_THREADS:-8} NS_LOOP=4 NS_FD_WORKERS=4 NS_DRAFT_NATIVE=1 NS_HOST_NATIVE=1
export NS11_REC=1 NS14_HASH_ASYNC=1 NS12_LOOPPROF=1 NS_NO_FINAL_CKPT=1 NS16_BOOT_FAST=${FAST:-1}
export NS14_DRAFT_CPUS=${DC-48-55} NS14_HASH_CPUS=${HC-16-23}
IMG=${IMGDIR:-$R/analysis/doom_steps_opt/images}/r2_e_o2.c4img
rm -rf $S/$n
echo "$(date +%T) $n waiting for $LOCK" >> $W/boot1.log
flock $LOCK bash -c "echo \"\$(date +%T) $n start load \$(cut -d' ' -f1-3 /proc/loadavg) gpu \$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | tr '\n' ';')\" >> $W/boot1.log; \
  exec taskset -c ${WC:-0-7,32-39} $PY -m c4_min.minparam_frames.e1m1_faithful gpu --kind fp32 --dev $DEV --ckpt boot --img $IMG --expect '' --compact --wordhex \
  --keys walk_7 --want $R/analysis/doom_steps_opt/results/gate_faithful_walk7_1100.json --frames $FR --ev v14 --pipe --need-gib ${NEED:-4} \
  --chunk ${CHUNK:-16800000} --prefix-cache $S/prefix_e_fp32.pkl $EXTRA --out $S/$n" > $W/$n.out 2>&1
RC=$?
[ -f $S/$n/result.json ] && cp $S/$n/result.json $O/$n.json
[ -f $S/$n/log.jsonl ] && cp $S/$n/log.jsonl $O/${n}_log.jsonl
[ -f $S/$n/seam_out.json ] && cp $S/$n/seam_out.json $O/${n}_seam_out.json
rm -rf $S/$n
echo "$(date +%T) $n rc=$RC" >> $W/boot1.log
echo "rc=$RC"; tail -c 300 $W/$n.out; echo
exit $RC
