"""Queue the 0.5B ONNX I/O gates (wave 8).  *[draft — AI-written, pending review]*

Builds: v5i b5c793ba (neural I/O), v5i+mul+cmp 7621d7b1 (neural I/O), v5i-tool ea314623 (tool mode).
Graphs: c4_min/onnx_qwen05b.py export --sparse --pos-mask (~/c4_runs/w8_05b_obq/onnx/<name>/model.onnx).
Sets: neural = asm(5) + argv(1) | print(6, 3 shards) | stdin(6, 2 shards); tool = asm + tool (5, 2 shards).
"""
import json
import os
import sys

CWD = sys.argv[1]                     # frozen worktree .../c4_release
PY = '/home/alexlitz/.pyenv/versions/3.12.6/bin/python3'
H = os.path.expanduser('~')
R = f'{H}/c4_runs/w8_05b_obq'
Q = f'{H}/c4_runs/proof_queue/pending'
builds = {
    'v5i': (f'{H}/c4_runs/v5_unbounded/v5i_io_neural.sparse.npz', 'b5c793ba', 'neural'),
    'v5imulcmp': (f'{H}/c4_runs/v5_mul/v5i_mulcmp.sparse.npz', '7621d7b1', 'neural'),
    'v5itool': (f'{H}/c4_runs/v5c_input/builds/v5i_io_tool.sparse.npz', 'ea314623', 'tool'),
}
plan = {
    'neural': [('asmargv', ['asm', 'argv'], None, 6, 3600), ('print0', ['print'], (0, 3), 2, 28800),
               ('print1', ['print'], (1, 3), 2, 28800), ('print2', ['print'], (2, 3), 2, 28800),
               ('stdin0', ['stdin'], (0, 2), 3, 28800), ('stdin1', ['stdin'], (1, 2), 3, 28800)],
    'tool': [('tool0', ['asm', 'tool'], (0, 2), 3, 28800), ('tool1', ['asm', 'tool'], (1, 2), 2, 28800)],
}
for name, (npz, sha, mode) in builds.items():
    for tag, sets, shard, n, tmo in plan[mode]:
        jid = f'w8-onnx05b-io-{name}-{tag}'
        out = f'{R}/gates/{name}_{tag}.json'
        extra = ' --relative' if mode == 'tool' else ''
        sh = f' --names-from {shard[0]} {shard[1]}' if shard else ''
        cmd = (f"bash -c 'LLMVM_SIGNED_DIVMOD=1 {PY} -m c4_min.run_v5_io_gate --npz {npz} --onnx {R}/onnx/{name}/model.onnx "
               f"--mode {mode} --set {' '.join(sets)} --spec --appends{extra} --gcc --threads 2{sh} --output {out} "
               f"&& {PY} analysis/w8_05b_obq/io_verdict.py {out} {n}'")
        job = dict(id=jid, target=f'llmvm-qwen2.5-0.5b {name} {sha} ONNX (sparse initializers, position-causal mask) in onnxruntime',
                   claim=(f'TEST: the {mode}-I/O build {sha} exported to ONNX (c4_min/onnx_qwen05b.py --sparse --pos-mask) run in '
                          f'onnxruntime 1.23.2 CPU (optimisations off), bounded-KV eviction, mid-run input appended by the host '
                          f'(selection/routing only), speculation with the reference as untrusted draft: sets {sets} '
                          f'(case index k with k % {shard[1]} == {shard[0]}) ' if shard else
                          f'TEST: the {mode}-I/O build {sha} exported to ONNX (--sparse --pos-mask) in onnxruntime: sets {sets} ')
                   + f'-- {n} programs, every emitted token == the I/O reference (signed DIV/MOD), stdout == reference'
                   + (', tool-call log == reference' if mode == 'tool' else ''),
                   method='TEST', domain=f'{sets} shard {shard}', cwd=CWD, cmd=cmd, threads=2, timeout_s=tmo, mem_gb=4,
                   author='wave8 0.5B ONNX/bundler/quine agent')
        tmp = f'{Q}/.{jid}.tmp'
        with open(tmp, 'w') as f:
            json.dump(job, f, indent=1)
        os.rename(tmp, f'{Q}/{jid}.json')
        print(jid, n)
