"""Queue: 0.5B bundlers (every 10th corpus program, 2 shards) and the quine printer on the 0.5B (reduced data).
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
A = 'wave8 0.5B ONNX/bundler/quine agent'
jobs = []
for i in range(2):
    out = f'{R}/gates/bundlers_05b_every10_{i}of2.json'
    jobs.append(dict(
        id=f'w8-bundlers05b-every10-{i}of2',
        target='bundlers (bundler.py + C4-C c4bundler.c) for llmvm-qwen2.5-0.5b v5i+mul+cmp 7621d7b1',
        claim=(f'TEST: for every 10th test_suite_1000 program (index k*10, k % 2 == {i}): system_prompt.c listing == compiler32; '
               f'the C4-C bundler (gcc -m32 build) output == bundler.py output byte for byte (bundle.c = C4-C ONNX runtime + '
               f'0.5B step graph + program bytecode); the bundle (gcc -m32) emits tokens == the 0.5B reference trace and exits '
               f'with the reference exit code mod 256'),
        method='TEST', domain=f'test_suite_1000 index % 10 == 0, (index // 10) % 2 == {i}', cwd=CWD,
        cmd=(f'C4ONNX_BUILD=/tmp/c4onnx_build_w8bq{i} LLMVM_SIGNED_DIVMOD=1 {PY} -m c4_min.onnx_c4.bundle_gate '
             f'--q05b-model {M} --npz {NPZ} --every 10 --shard {i}/2 --out {out}'),
        threads=1, timeout_s=14400, mem_gb=3, author=A))
out = f'{R}/gates/quine05b_reduced_plain.json'
jobs.append(dict(
    id='w8-quine05b-printer-reduced-plain',
    target='the quine printer bytecode (qprint.c) on llmvm-qwen2.5-0.5b v5i+mul+cmp 7621d7b1, plain AR loop, reduced data',
    claim=("TEST: qprint.c's bytecode (the printer every quine.c carries) run by the 0.5B neural-I/O build in the plain "
           "autoregressive loop (BoundedVM.run, CPU lean sparse forward, v5 eviction) with data rows (nT, nP, T', P'), "
           "T' = a 32-byte two-hole text, P' = the first 24 bytes of the 0.5B quine payload: every emitted token == the I/O "
           "reference and the printed bytes == T' with its holes filled (escape(T'), escape(P')). Reduced size: the full quine "
           "does not fit the 0.5B's 1,024-row input section"),
    method='TEST', domain='one program, reduced data section', cwd=CWD,
    cmd=f'{PY} analysis/w8_05b_obq/quine05b_reduced.py --npz {NPZ} --model {M} --threads 2 --out {out}',
    threads=2, timeout_s=18000, mem_gb=3, author=A))
for j in jobs:
    tmp = f"{Q}/.{j['id']}.tmp"
    with open(tmp, 'w') as f:
        json.dump(j, f, indent=1)
    os.rename(tmp, f"{Q}/{j['id']}.json")
    print(j['id'])
