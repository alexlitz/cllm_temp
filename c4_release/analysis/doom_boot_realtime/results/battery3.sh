#!/bin/bash
# waits for a sustained quiet machine before every stage; each stage is short; results labelled Q3*
export W=~/c4_runs/wave17_quiet_work; cd ~/c4_runs/wave17_quiet/c4_release; R0=$PWD
END=$(( $(date +%s) + 20*3600 ))
say(){ echo "$(date '+%F %T') $* load $(cut -d' ' -f1-3 /proc/loadavg)" >> $W/battery3.log; }
busy(){ read -r _ a b c d e f g h _ < /proc/stat; sleep 10; read -r _ a2 b2 c2 d2 e2 f2 g2 h2 _ < /proc/stat
  t=$(( a2+b2+c2+d2+e2+f2+g2+h2-a-b-c-d-e-f-g-h )); i=$(( d2+e2-d-e )); echo $(( 100-100*i/t )); }
quiet(){ n=0; while [ $n -lt 12 ]; do   # 2 minutes in a row: CPU < 12 % busy (about 8 of 64), GPUs idle, 24 GB available
    [ $(date +%s) -gt $END ] && { say "gave up waiting"; exit 0; }
    u=$(busy); g=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | sort -n | tail -1); m=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    if [ -z "$(ls ~/c4_runs/proof_queue/pending ~/c4_runs/proof_queue/running 2>/dev/null | grep json)" ] && [ $u -lt 12 ] && [ $g -lt 10 ] && [ $m -ge 24 ]; then n=$((n+1)); else [ $n -gt 3 ] && say "reset at $n: cpu $u% gpu $g% mem ${m}G"; n=0; sleep 20; fi; done; }
( while :; do echo "$(date +%s) $(cut -d' ' -f1-3 /proc/loadavg) $(awk '/MemAvailable/{print $2}' /proc/meminfo) $(head -1 /proc/stat | cut -d' ' -f3-10)"; sleep 5; done ) >> $W/samples.txt & SP=$!
trap 'kill $SP' EXIT
T=analysis/doom_boot_realtime/tools; X=~/c4_runs/wave16_session_length
st(){ name=$1; shift; quiet; say "start $name"; "$@"; say "end $name"; }
net(){ cd $R0/analysis/doom_session_length; KEYS=$PWD/keys_god_70000.bin WANT=$PWD/results/ref_sl3_god.json PREFIX=$X/prefix_sl3_fp32.pkl PIN=1 CKDIR=$X/refck_sl3_god MY=$W/net DEV=cuda:0 CHUNK=$2 ./net.sh run $PWD/images/sl3.c4img $1 3000; cd $R0; }
L=analysis/doom_generality/tools/long_runs.sh
st c16765-a net sl3c16765a 16765000
st c16800-a net sl3c16800a 16800000
st c16800-b net sl3c16800b 16800000
st c16765-b net sl3c16765b 16765000
st long-e  env QUIET=1 ONLY="b2long s2long" $T/session16.sh Q3 2
st long-f  env QUIET=1 IMGF=1 ONLY="b2long s2long" $T/session16.sh Q3f 2
st programs-two env TAGX=_q17 bash $L two
st programs-one env TAGX=_q17 bash $L one
say done
