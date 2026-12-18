"""Queue: the C4-C ONNX runtime (native gcc build) on llmvm-qwen2.5-0.5b v5i+mul+cmp 7621d7b1 over the full corpus
1,096 (8 shards), and the same rank-2 graph in onnxruntime over the full corpus (4 shards).
*[draft — AI-written, pending review]*"""
import json
import os
import sys

CWD = sys.argv[1]
PY = '/home/alexlitz/.pyenv/versions/3.12.6/bin/python3'
H = os.path.expanduser('~')
R = f'{H}/c4_runs/w8_05b_obq'
NPZ = f'{H}/c4_runs/v5_mul/v5i_mulcmp.sparse.npz'
M = f'{R}/c4form/v5imulcmp/model.onnx'
Q = f'{H}/c4_runs/proof_queue/pending'
jobs = []
for i in range(8):
    out = f'{R}/gates/c4onnx_native_c1096_{i}of8.json'
    jobs.append(dict(
        id=f'w8-c4onnx05b-native-c1096-{i}of8',
        target='C4-C ONNX runtime (c4onnx.c) running llmvm-qwen2.5-0.5b v5i+mul+cmp 7621d7b1 (export_qwen05b rank-2 graph)',
        claim=(f'TEST: c4onnx.c (C4 C, soft binary32) compiled natively (gcc -m32) reads the 0.5B step graph (.onnx, sparse '
               f'initializers), builds the v5 prompt, decodes greedily one graph run per token and applies the v5 eviction '
               f'policy itself: corpus1096 entries k with k % 8 == {i} (137 programs), every emitted token == the reference '
               f'VM trace incl. HALT'),
        method='TEST', domain=f'corpus1096 k % 8 == {i}', cwd=CWD,
        cmd=f'LLMVM_SIGNED_DIVMOD=1 {PY} -m c4_min.onnx_c4.gate05b --model {M} --npz {NPZ} --every 1 --shard {i}/8 --out {out}',
        threads=1, timeout_s=21600, mem_gb=3, author='wave8 0.5B ONNX/bundler/quine agent'))
for i in range(4):
    out = f'{R}/gates/c4form_ort_c1096_{i}of4.json'
    jobs.append(dict(
        id=f'w8-onnx05b-c4form-ort-c1096-{i}of4',
        target='llmvm-qwen2.5-0.5b v5i+mul+cmp 7621d7b1, rank-2 ONNX graph (export_qwen05b) in onnxruntime',
        claim=(f'TEST: the rank-2 0.5B step graph run in onnxruntime 1.23.2 CPU (optimisations off) with the v5 eviction '
               f'policy and speculation (reference as untrusted draft): corpus1096 entries k with k % 4 == {i} (274 programs), '
               f'every emitted token == reference incl. HALT'),
        method='TEST', domain=f'corpus1096 k % 4 == {i}', cwd=CWD,
        cmd=(f"bash -c 'LLMVM_SIGNED_DIVMOD=1 {PY} -m c4_min.run_onnx05b_gate --onnx {M} --npz {NPZ} --version 5 --set corpus1096 "
             f"--every 4 --offset {i} --threads 2 --output {out} && {PY} analysis/closeout/onnx05b_verdict.py {out} 274'"),
        threads=2, timeout_s=21600, mem_gb=3, author='wave8 0.5B ONNX/bundler/quine agent'))
for j in jobs:
    tmp = f"{Q}/.{j['id']}.tmp"
    with open(tmp, 'w') as f:
        json.dump(j, f, indent=1)
    os.rename(tmp, f"{Q}/{j['id']}.json")
    print(j['id'])
