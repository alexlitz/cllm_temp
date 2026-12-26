#!/bin/bash
# try_here.sh -- the network Doom speed measurement on a machine of your own: a portable front end of run.sh / runs14.sh /
# runs15.sh; nothing in it is specific to the box the published numbers were taken on.  Read docs/TRY_ON_ANOTHER_MACHINE.md first.
# *[draft -- AI-written, pending review]*
#
# What is measured: the float32 frame network (built in memory from this repository's code; nothing is downloaded) checks every
# token of Doom's frames: a native C drafter supplies the token stream, the network's own prediction is compared with each token, and
# one contradicted token fails the run.  walk_7 key trace, seeded at reference checkpoints (the game is not booted from scratch).
#
# usage (from any directory):   analysis/doom_netspeed/r14tw/tools/try_here.sh CMD [TAG]
#   check               prerequisites and the state of the machine (versions, GPUs, memory, CPU layout, who else is on the GPUs)
#   setup               the reference checkpoints for walk_7 on both images (native C reference, CPU only, seconds)
#   one [TAG]           ONE GPU, a fresh worker per run: walk_7 frames 1-110 on e8d9b910, then on ff751b71  (FR=20 : 20 frames)
#   pair [TAG]          TWO GPUs, the persistent pair, per image: start -> three runs of frames 1-110 -> stop
#   long [TAG]          as pair, plus one run of frames 1-1099 per image after the three short runs
#   start | startf | status | stop    the pair by hand (e8d9b910 / ff751b71); then WHAT of run.sh: walk2 walk2f walk walkf w20 w20f ...
#   report [TAG]        every result so far: frames equal to the reference, the recorded stream found, fps
# environment (all optional):
#   PY        python with torch and CUDA (default python3 on PATH)     HOME_NS  work root (default ~/llmvm_netspeed)
#   S         scratch on a RAM-backed file system (default /dev/shm/llmvm_netspeed)   DEVS  "cuda:0 cuda:1" (one GPU: "cuda:0")
#   WC HC DC STEP SIB   core layout (default = the layout measured: WC=0 HC=16 DC=48 STEP=8 SIB=32 -- 64 logical CPUs, 32 cores with
#                       SMT, each CPU's sibling at +32; `check` prints a layout for smaller machines; only the default was measured)
#   NOCHASE=1 SAMPLER=0 clean numbers (the default here)               PERSIST=1 NS15_LIVE_DRAFT=1 are set by pair / long / start / stop
#   CUDA extension builds (defaults in c4_min/minparam_frames/gpu_frames2.py are this box's): CUDA_HOME, TORCH_CUDA_ARCH_LIST,
#   RV_HOSTCXX, RV_HOSTCC -- `check` says which to set
set -u
TOOLS=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
WT=${WT:-$(cd "$TOOLS/../../../.." && pwd)}                     # the c4_release tree whose code runs
H=${HOME_NS:-$HOME/llmvm_netspeed}
# PY: the python the recorded numbers used when it is installed, else python3 on the PATH
PY=${PY:-$([ -x $HOME/.pyenv/versions/3.12.6/bin/python3 ] && echo $HOME/.pyenv/versions/3.12.6/bin/python3 || command -v python3)}
S=${S:-/dev/shm/llmvm_netspeed}
export MY=$H PY S W=$H/work O=$H/results KIND=${KIND:-fp32} EV=${EV:-v14}
export LOCK1=$H/locks/own.lock LOCKQ=$H/locks/bench.lock IMGDIR=${IMGDIR:-$WT/analysis/doom_steps_opt/images}
export WC=${WC-0} HC=${HC-16} DC=${DC-48} STEP=${STEP:-8} SIB=${SIB-32}
export DEV1=${DEV1:-cuda:0} DEVS=${DEVS-"cuda:0 cuda:1"}
export NOCHASE=${NOCHASE:-1} SAMPLER=${SAMPLER:-0} PSM_CLEAN=${PSM_CLEAN:-0}
IMG_E=$IMGDIR/r2_e_o2.c4img; IMG_F=$IMGDIR/r3_o3.c4img
WANT=$WT/analysis/doom_steps_opt/results/gate_faithful_walk7_1100.json
cmd=${1:-help}; t=${2:-t}
mkdir -p $H/locks $H/work $H/results $S
run() { bash $TOOLS/run.sh "$@"; }
say() { echo "$(date '+%H:%M:%S') $*"; }

check() {
  local bad=0 warn=0
  echo "== code: $(git -C $WT log --oneline -1 2>/dev/null || echo 'not a git tree') at $WT"
  [ -z "$(git -C $WT status --porcelain --untracked-files=no 2>/dev/null)" ] || { echo "   (the tree has uncommitted changes to tracked files)"; warn=$((warn + 1)); }
  echo "== images"; local ok=1
  local pair f want h
  for pair in "$IMG_E=e8d9b91031a804f05d5d4f26960c5a48d8131605a047148ec6fb737be3e66b11" "$IMG_F=ff751b717bd90db454b7d61e06184d57eba5fa257a313f65666d4b3fbf05025e"; do
    f=${pair%%=*}; want=${pair#*=}
    if [ ! -f $f ]; then echo "   MISSING $f"; ok=0; continue; fi
    h=$(sha256sum $f | cut -c1-64)
    if [ "$h" = "$want" ]; then echo "   ok $(basename $f)  sha256 $h"; else echo "   WRONG BYTES $f: sha256 $h, recorded $want"; ok=0; fi
  done
  [ -f $WANT ] || { echo "   MISSING $WANT"; ok=0; }
  [ $ok = 1 ] || bad=$((bad + 1))
  echo "== python: $PY"
  $PY - <<'EOF' || bad=$((bad + 1))
import importlib, sys
print("   python", sys.version.split()[0])
v = {}
for m in ("numpy", "torch"):
    try:
        v[m] = importlib.import_module(m).__version__; print("   ok ", m, v[m])
    except Exception as e:                                           # noqa: BLE001
        print("   MISSING", m, type(e).__name__, str(e)[:80]); sys.exit(1)
import torch
print("   cuda runtime", torch.version.cuda, "| cuda available", torch.cuda.is_available(), "| devices", torch.cuda.device_count())
print("   same torch and numpy as recorded (2.10.0+cu128, 2.2.6)" if (v["torch"], v["numpy"]) == ("2.10.0+cu128", "2.2.6")
      else "   NOTE: not the recorded torch / numpy (2.10.0+cu128, 2.2.6) -- fine to try; say so in the report")
sys.exit(0 if torch.cuda.is_available() and torch.cuda.device_count() > 0 else 1)
EOF
  echo "== GPUs (recorded: 2 x NVIDIA RTX A5000 24 GB, compute capability 8.6, driver 580.76.05)"
  nvidia-smi --query-gpu=index,name,compute_cap,memory.total,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader 2>/dev/null || { echo "   nvidia-smi failed"; bad=$((bad + 1)); }
  local caps; caps=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | sort -u | tr '\n' ' ')
  local tenants; tenants=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr '\n' ';')
  echo "   other processes on the GPUs: ${tenants:-none}"
  [ -z "$tenants" ] || { echo "   (they share the GPUs: a rate measured now is not the machine's)"; warn=$((warn + 1)); }
  local arch=${TORCH_CUDA_ARCH_LIST:-8.6}
  for c in $caps; do case " $arch " in *" $c "*|*" ${c%.*}+PTX "*) ;; *) echo "   SET: export TORCH_CUDA_ARCH_LIST=$c   (the kernels default to compute capability 8.6; this GPU is $c)"; warn=$((warn + 1));; esac; done
  echo "== CUDA extension builds (nvcc; the kernels are compiled once per machine into ~/.cache/torch_extensions)"
  local ch=${CUDA_HOME:-/opt/cuda} nv=""
  [ -x $ch/bin/nvcc ] && nv=$ch/bin/nvcc || nv=$(command -v nvcc 2>/dev/null || true)
  if [ -z "$nv" ]; then echo "   NO nvcc: install a CUDA toolkit and set CUDA_HOME (recorded: CUDA 13.2 at /opt/cuda)"; bad=$((bad + 1)); else echo "   nvcc: $($nv --version | tail -1 | cut -c1-80)"; fi
  local cxx=${RV_HOSTCXX:-g++-15} cc=${RV_HOSTCC:-gcc-15}
  command -v $cxx >/dev/null 2>&1 && echo "   host compiler for nvcc: $cxx ($(command -v $cxx))" || { echo "   NO host compiler '$cxx': export RV_HOSTCXX=<a g++/clang++ nvcc accepts> (recorded: g++-15)"; bad=$((bad + 1)); }
  command -v $cc >/dev/null 2>&1 || { echo "   NO C compiler '$cc' for nvcc: export RV_HOSTCC=<gcc> (recorded: gcc-15)"; bad=$((bad + 1)); }
  command -v gcc >/dev/null 2>&1 && echo "   gcc for the native drafter / reference: $(command -v gcc)" || { echo "   NO gcc (the native drafter and the reference are compiled on first use)"; bad=$((bad + 1)); }
  command -v ninja >/dev/null 2>&1 && echo "   ninja: $(command -v ninja)" || { $PY -c "import ninja" 2>/dev/null && echo "   ninja: python package" || { echo "   NO ninja (torch's extension builds need it: pip install ninja)"; bad=$((bad + 1)); }; }
  echo "== memory (recorded: 62 GB of RAM; a pair needs about 16 GB available and about 5 GB of /dev/shm when it starts)"
  local avail; avail=$(awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo)
  echo "   RAM available $avail GB, swap $(awk '/SwapTotal/ {printf "%d", $2 / 1048576}' /proc/meminfo) GB | /dev/shm $(df -h /dev/shm | tail -1 | awk '{print $2 ", " $4 " free, " $5 " used"}') | scratch $S on $(df --output=fstype $S | tail -1) ($(df -h $S | tail -1 | awk '{print $4}') free)"
  [ "$avail" -ge 16 ] || { echo "   LOW: below 16 GB available the run guard refuses or the rate drops"; warn=$((warn + 1)); }
  [ "$(df --output=fstype $S | tail -1)" = tmpfs ] || { echo "   scratch is not on a RAM-backed file system: use S=/dev/shm/<name>"; warn=$((warn + 1)); }
  [ "$(ls /dev/shm/psm_* 2>/dev/null | wc -l)" = 0 ] || echo "   note: $(ls /dev/shm/psm_* 2>/dev/null | wc -l) drafter block(s) exist in /dev/shm (a pair that is running, or left behind)"
  echo "== CPUs (recorded: AMD Ryzen Threadripper PRO 5975WX, 32 cores x 2 threads = 64 logical CPUs, siblings at +32)"
  local n sib0 t c
  n=$(nproc); sib0=$(cut -d, -f2 /sys/devices/system/cpu/cpu0/topology/thread_siblings_list 2>/dev/null || echo "")
  if [ -z "$sib0" ]; then t=1; else t=$(cat /sys/devices/system/cpu/cpu0/topology/thread_siblings_list | tr ',' '\n' | wc -l); fi
  c=$(( n / t ))
  echo "   $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/ //'), $c cores x $t threads = $n logical CPUs; siblings of CPU 0: $(cat /sys/devices/system/cpu/cpu0/topology/thread_siblings_list 2>/dev/null)"
  echo "   layout in use: WC=$WC HC='$HC' DC='$DC' STEP=$STEP SIB='$SIB' (worker 0 on $(rng $WC 0)$(sib $WC 0); worker 1 on $(rng $WC 1)$(sib $WC 1); hash on '$(hcores 0)' / '$(hcores 1)'; drafter on '$(dcores 0)' / '$(dcores 1)')"
  local top; top=$(echo "$(cores 0) $(cores 1) $(hcores 0) $(hcores 1) $(dcores 0) $(dcores 1)" | tr ' ,' '\n\n' | awk -F- 'NF { v = $NF + 0; if (v > m) m = v } END { print m + 1 }')
  if [ $top -le $n ]; then echo "   the layout fits"
  elif [ $t = 2 ] && [ "$sib0" = $(( n / 2 )) ] && [ $c -ge 16 ]; then echo "   THE DEFAULT DOES NOT FIT -- use: export STEP=8 SIB=$sib0 HC= DC=   (each worker 8 cores and their siblings; hash threads and drafter unpinned -- not measured)"
  elif [ $t = 2 ] && [ "$sib0" = 1 ] && [ $c -ge 16 ]; then echo "   THE DEFAULT DOES NOT FIT -- use: export STEP=16 SIB= HC= DC=   (siblings are adjacent here: 16 logical CPUs = 8 cores; hash threads and drafter unpinned -- not measured)"
  else echo "   THE DEFAULT DOES NOT FIT -- fewer cores than measured: try export STEP=$(( c / 2 > 0 ? c / 2 : 1 )) SIB= HC= DC=   (not measured; say so in the report)"; fi
  [ $top -le $n ] || bad=$((bad + 1))
  echo "== load: $(cut -d' ' -f1-3 /proc/loadavg) (1 / 5 / 15 min); the published two-GPU rates need a quiet machine whose memory is mostly free when the pair starts"
  echo "== result: $([ $bad = 0 ] && echo "ready$([ $warn -gt 0 ] && echo " ($warn notes)")" || echo "$bad blocking problem(s), $warn notes")"
  [ $bad = 0 ]
}
rng() { echo "$(($1 + STEP * $2))-$(( $1 + STEP * $2 + STEP - 1))"; }
cores() { echo "$(rng $WC $1)$(sib $WC $1)"; }
sib() { if [ -n "$SIB" ] && [ "$SIB" != 0 ]; then echo ",$(rng $(($1 + SIB)) $2)"; fi; }
hcores() { if [ "${HP:-1}" = 1 ] && [ -n "$HC" ]; then echo "$(rng $HC $(($1 % 2)))"; else echo ""; fi; }
dcores() { if [ "${DP:-1}" = 1 ] && [ -n "$DC" ]; then echo "$(rng $DC $(($1 % 2)))"; else echo ""; fi; }

setup() {
  local h
  h=$(sha256sum $IMG_E | cut -c1-8); [ "$h" = e8d9b910 ] || { echo "image $IMG_E is not e8d9b910 (sha256 $h)"; return 1; }
  h=$(sha256sum $IMG_F | cut -c1-8); [ "$h" = ff751b71 ] || { echo "image $IMG_F is not ff751b71 (sha256 $h)"; return 1; }
  [ -f $S/refck_e_walk7/frame00_read.pkl ] && [ -f $S/refck_e_walk7/frame55_read.pkl ] && echo "have the reference checkpoints of e8d9b910" ||
    ref $IMG_E refck_e_walk7 || return 1
  [ -f $S/refck_r3_walk7/frame00_read.pkl ] && [ -f $S/refck_r3_walk7/frame55_read.pkl ] && echo "have the reference checkpoints of ff751b71" ||
    ref $IMG_F refck_r3_walk7 || return 1
  echo "scratch $S: $(du -sh $S | cut -f1).  The prefix caches ($S/prefix_e_fp32.pkl, prefix_r3_fp32.pkl) and the first CUDA extension builds are made by the first run: that one is slow (minutes); the ones after are the measurement."
}
ref() {  # IMG DIR
  say "making the reference checkpoints of $2 (native C reference, frames 0, 28, 55, 83 of walk_7)"
  (cd $WT && $PY -m c4_min.minparam_frames.e1m1_faithful ref --img $1 --expect "" --compact --wordhex --frames 111 \
      --ckpt-dir $S/$2 --ckpt-frames 0,28,55,83 --keys walk_7 --want $WANT --out $H/work/ref_$2.json) > $H/work/ref_$2.out 2>&1 \
      || { echo "FAILED -- last lines of $H/work/ref_$2.out:"; tail -8 $H/work/ref_$2.out; return 1; }
  tail -c 300 $H/work/ref_$2.out; echo
}
one() {   # one GPU, a fresh worker per run
  local what=walk whatf=walkf
  [ "${FR:-110}" = 110 ] || { what=w20; whatf=w20f; }
  say "one GPU ($DEV1): e8d9b910, walk_7 frames 1-${FR:-110} (recorded on a quiet machine: 21.46 fps)"
  run ${t}_e $what || { say "run ${t}_e failed"; return 1; }
  say "one GPU ($DEV1): ff751b71, walk_7 frames 1-${FR:-110} (recorded: 23.75 fps)"
  run ${t}_f $whatf || { say "run ${t}_f failed"; return 1; }
  report
}
pair() {  # two GPUs, the persistent pair
  local i img
  for img in e f; do
    if [ $img = e ]; then say "pair on '$DEVS' for e8d9b910: start, then three runs of frames 1-110 (recorded, pair started on a quiet machine: 36.47-39.67 fps by decode, 34.19-37.08 with start-up)"
              run x start || { say "the pair did not start"; return 1; }
         else say "pair for ff751b71 (recorded: 38.98-43.52 fps by decode, 35.85-40.48 with start-up)"
              run x startf || { say "the pair did not start"; return 1; }
    fi
    local task=walk2
    if [ "$img" = f ]; then task=walk2f; fi
    for i in 1 2 3; do run ${t}${img}_$i "$task" || { say "run ${t}${img}_$i failed: the pair is stopped"; return 1; }; done
    if [ "${LONG:-0}" = 1 ]; then
      say "the long run: frames 1-1099 (recorded: 52.06 / 58.15 fps with start-up)"
      WB=0,550,1099 run ${t}${img}_L "$task" || { say "the long run failed: the pair is stopped"; return 1; }
    fi
    run x stop
  done
  report
}
report() { $PY $TOOLS/try_report.py $O ${2:-}; }
case "$cmd" in
  check) check ;;
  setup) setup ;;
  one) one ;;
  pair) export PERSIST=1 NS15_LIVE_DRAFT=${NS15_LIVE_DRAFT:-1}; pair ;;
  long) export PERSIST=1 NS15_LIVE_DRAFT=${NS15_LIVE_DRAFT:-1} LONG=1; pair ;;
  start|startf|stop|status) export PERSIST=1 NS15_LIVE_DRAFT=${NS15_LIVE_DRAFT:-1}; run x $cmd; report ;;
  walk*|w20*|e10) export PERSIST=1 NS15_LIVE_DRAFT=${NS15_LIVE_DRAFT:-1}; run ${2:-x} $cmd; report ;;
  report) report ;;
  *) sed -n '2,26p' $TOOLS/try_here.sh | cut -c3- ;;
esac
