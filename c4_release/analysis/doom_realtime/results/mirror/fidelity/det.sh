#!/bin/zsh
# determinism on the fidelity image: 1,100 frames per trace (GPU C1', lead 1) == refvm on the
# committed log; refvm vs native linuxdoom classified by the fidelity agent's classifier
IMG=${IMG:-/tmp/fid/doom_fidelity.c4img}; MIR=${MIR:-/tmp/fid/libmir_e1m1.so}; O=${O:-/tmp/fid/det}; mkdir -p $O
G=/tmp/doom_mirror_target/release/doom_gpu; L=/tmp/doom_mirror_target/libgpu_verify.so
W=/home/alexlitz/c4_wt/doom-mirror/c4_release/analysis/browser_webgpu/web
D=/home/alexlitz/c4_wt/doom-mirror/c4_release/analysis/doom_realtime
for t in ${=TRACES:-walk:7 combat:7 turns:7 idle}; do
  n=${t//:/_}
  $G --mode e1m1 --img $IMG --lib $L --mirror $MIR --rule c1prime --block-aligned --K 4096 --S 32 --pin-draft 29 --gpus 0,1 --verifier-cpus 0-27 --cpu-workers 24 --cpu-queue 4 --cpu-K 262144 --cpu-S 1 --batch-steps 8388608 --lead 1 --quiet --events $t --frames ${N:-1100} --dump-inputs $O/keys_$n.bin --json $O/run_$n.json > /dev/null 2> $O/err_$n.txt
  rm -f $O/ref_$n.json.partial
  /tmp/refvm_target/release/c4draft $IMG --cwd $W --keys $O/keys_$n.bin --want-frames ${N:-1100} --frames-out $O/ref_$n.json --max-cycles 100000000000000 2> $O/referr_$n.txt
  python3 -c "
import json
d=json.load(open('$O/run_$n.json')); a={f['k']:f['sha256'] for f in d['frames']}
b={f['k']:f['sha256'] for f in json.load(open('$O/ref_$n.json'))['frames']}
print('$t', 'frames', len(a), 'rejected', d['rejected'], 'haltVerified', d['haltVerified'], '== refvm', sum(1 for k in a if b.get(k)==a[k]), 'fps', d['keys']['verifiedFpsAfterFirst'], 'keys', d['keys']['keyEvents'])"
  PATH=$HOME/.pyenv/versions/3.12.6/bin:$PATH $D/gates/native_classify.sh det_$n $O/keys_$n.bin ${N:-1100} $IMG $O/native_$n.json
done
