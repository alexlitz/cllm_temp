#!/bin/bash
# waits for a sustained quiet machine before every stage; each stage is short; results labelled q4*
export W=~/c4_runs/wave17_quiet_work; cd ~/c4_runs/wave17_quiet/c4_release; R0=$PWD
END=$(( $(date +%s) + 20*3600 ))
say(){ echo "$(date '+%F %T') $* load $(cut -d' ' -f1-3 /proc/loadavg)" >> $W/battery4.log; }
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
V=analysis/doom_netspeed/r15live; export L=$W/live; mkdir -p $L
one(){ n=$1; shift; bash $V/live.sh $n cuda:0 "$@"; mkdir -p $L/$n; cp /dev/shm/llmvm_live/w15/$n/{summary.json,frames.tsv,events.jsonl,commits.bin,info.json} /dev/shm/w15live/$n/{result.json,machine_start.json,machine_end.json} $L/$n/ 2>/dev/null; }
for r in 1 2 3; do
  st solo-e-$r one q4_e_L1_$r 1 60 poisson:250:$r
  st solo-f-$r one q4_f_L1_$r 1 60 --f poisson:250:$r
done
st solo-e-L0 one q4_e_L0_1 0 60 poisson:250:1
st solo-f-L0 one q4_f_L0_1 0 60 --f poisson:250:1
two(){ n=$1; shift; bash $V/two.sh $n "$@"; mkdir -p $L/$n; cp /dev/shm/llmvm_live/w15/$n/{summary.json,summary_leader.json,frames.tsv,frames_leader.tsv,events.jsonl,commits.bin,info.json} $L/$n/ 2>/dev/null; for q in leader follower; do cp /dev/shm/w15live/${n}_$q/result.json $L/$n/result_$q.json; done; }
st two-e two q4_e_two_1 60 1 poisson:250:1
st two-f two q4_f_two_1 60 1 --f poisson:250:1
say done
