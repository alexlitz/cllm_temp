#!/bin/zsh
# the fidelity agent's committed input logs replayed through the pipeline (--events file:,
# GPU C1', lead 1): pipeline frames == refvm, and refvm vs native classified (UB-only / other)
IMG=/tmp/fid2/doom_fidelity.c4img; MIR=/tmp/fid2/libmir_e1m1.so; O=${O:-/tmp/fid2/detf}; mkdir -p $O
G=/tmp/doom_mirror_target/release/doom_gpu; L=/tmp/doom_mirror_target/libgpu_verify.so
W=/home/alexlitz/c4_wt/doom-mirror/c4_release/analysis/browser_webgpu/web
D=/home/alexlitz/c4_wt/doom-mirror/c4_release/analysis/doom_realtime
F=/home/alexlitz/c4_wt/doom-fidelity/c4_release/analysis/doom_fidelity/results
for n in ${=TRACES:-walk_7 combat_7 turns_7 idle combat_11_soak bot_g1}; do
  $G --mode e1m1 --img $IMG --lib $L --mirror $MIR --rule c1prime --block-aligned --K 4096 --S 32 --pin-draft 29 --gpus 0,1 --verifier-cpus 0-27 --cpu-workers 24 --cpu-queue 4 --cpu-K 262144 --cpu-S 1 --batch-steps 8388608 --lead 1 --quiet --events file:$F/keys_$n.bin --frames ${N:-1100} --dump-inputs $O/keys_$n.bin --json $O/run_$n.json > /dev/null 2> $O/err_$n.txt
  rm -f $O/ref_$n.json.partial
  /tmp/refvm_target/release/c4draft $IMG --cwd $W --keys $O/keys_$n.bin --want-frames ${N:-1100} --frames-out $O/ref_$n.json --max-cycles 100000000000000 2> $O/referr_$n.txt
  python3 -c "
import json
d=json.load(open('$O/run_$n.json')); a={f['k']:f['sha256'] for f in d['frames']}
b={f['k']:f['sha256'] for f in json.load(open('$O/ref_$n.json'))['frames']}
import struct
def rd(p):
  x=open(p,'rb').read(); m={}; o=0
  while o+8<=len(x):
    k,l=struct.unpack_from('<II',x,o); m[k]=x[o+8:o+8+l]; o+=8+l
  return m
src=rd('$F/keys_$n.bin'); got=rd('$O/keys_$n.bin')
same=all(src.get(k,b'\xff\x00')==v for k,v in got.items())
print('$n', 'frames', len(a), 'rejected', d['rejected'], '== refvm', sum(1 for k in a if b.get(k)==a[k]), 'committed log == source log', same, 'fps', d['keys']['verifiedFpsAfterFirst'])"
  PATH=$HOME/.pyenv/versions/3.12.6/bin:$PATH $D/gates/native_classify.sh detf_$n $O/keys_$n.bin ${N:-1100} $IMG $O/native_$n.json
done
