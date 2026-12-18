"""Gate: llmvm-qwen2.5-0.5b exported to ONNX (c4_min/onnx_qwen05b.py), run in onnxruntime (CPU, graph
optimisations off), every emitted token vs the reference VM's serialised trace.
*[draft — AI-written, pending review]*  (docs/ONNX_05B.md)

v5: the BoundedVM loop (eviction policy, latest-writer map, speculation with the reference as the
untrusted draft) with every forward done by onnxruntime.  v2-v4: the same loop without eviction
(their stock prompt, positions < 32,768).

  python -m c4_min.run_onnx05b_gate --onnx M.onnx --npz V.sparse.npz --version 5 --set corpus1096 --every 40
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, '-m', 'c4_min.run_onnx05b_gate', *sys.argv[1:]],
              {**os.environ, 'PYTHONHASHSEED': '0'})
for _k, _v in [('USE_TF', '0'), ('USE_FLAX', '0'), ('HF_HUB_OFFLINE', '1')]:
    os.environ.setdefault(_k, _v)


def rss_gib():
    with open('/proc/self/status') as f:
        for ln in f:
            if ln.startswith('VmRSS'):
                return int(ln.split()[1]) / 2 ** 20
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('specs', nargs='*')
    ap.add_argument('--onnx', required=True)
    ap.add_argument('--npz', required=True, help='the sparse export the ONNX file was made from (metadata, prompt layout)')
    ap.add_argument('--version', type=int, default=5)
    ap.add_argument('--set', default=None)
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--max-tokens', type=int, default=None)
    ap.add_argument('--max-steps', type=int, default=20000)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--prefill-chunk', type=int, default=512)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    os.environ['LLMVM_05B_NPZ'] = a.npz
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from c4_min import fast_qwen05b as FQ
    from c4_min import onnx_qwen05b as OX
    from c4_min import run_v2_program_gate as G
    from c4_min import validate_autonomous_longrun as LRV
    from c4_min import autonomous_qwen05b_v5_fixes as FX5
    A, V = FQ.load_A()
    meta = json.loads(open(a.npz + '.json').read()) if os.path.exists(a.npz + '.json') else {}
    sha = json.loads(bytes(np.load(a.npz)['meta']).decode())['state_dict_sha256']
    t0 = time.perf_counter()
    sess = OX.session(a.onnx, a.threads)
    load_s = time.perf_counter() - t0
    print(json.dumps(dict(onnx=a.onnx, weights=sha[:8], load_s=round(load_s, 1), rss_gib=round(rss_gib(), 2))), flush=True)
    b = OX.make_bounded(sess, A, evict=a.version >= 5)
    fr = meta.get('fetch_readout') or {}
    b.readout_group = (int(fr.get('layer', 1)), int(fr.get('kv_group', 0))) if isinstance(fr, dict) else (1, 0)
    b.prefill_chunk = a.prefill_chunk
    jobs = [(s, G.program(s, A, V)) for s in a.specs]
    if a.set:
        ents = FQ.entries_for(V, a.set, A)
        ents = ents[a.offset::a.every]
        jobs += [(f"{a.set}:{e['id']}", e['code']) for e in ents]
    rows = []
    for spec, code in jobs:
        trace = A.ref_steps(code, max_steps=a.max_steps)
        halted = bool(trace and trace[-1]['halt'])
        expected = LRV.expected_tokens(A, trace, halted)
        if a.max_tokens and len(expected) > a.max_tokens:
            continue
        if a.version >= 5:
            prompt = FX5.build_prompt(A, code, anchor_base=FX5.anchor_base_for(meta))
        else:
            prompt = A.build_prompt(code)
        t1 = time.perf_counter()
        out = b.run_spec(prompt, code, expected, len(expected) + 70, A.T_HALT)
        dt = time.perf_counter() - t1
        bad = FQ.first_diff(out, expected)
        rows.append(dict(spec=spec, status='halted' if halted else 'not_halted', prompt_tokens=len(prompt),
                         tokens=len(expected), emitted=len(out), exact=bad is None, first_bad_token=bad,
                         ort_calls=b.ort_calls, max_cached_rows=b.max_cached, seconds=round(dt, 1),
                         tok_s=round(len(out) / max(dt, 1e-9), 1), rss_gib=round(rss_gib(), 2),
                         got=None if bad is None or bad >= len(out) else out[bad],
                         want=None if bad is None or bad >= len(expected) else expected[bad]))
        print(json.dumps(rows[-1]), flush=True)
        rep = dict(onnx=a.onnx, npz=a.npz, weights_sha256=sha, version=a.version, evict=a.version >= 5,
                   runtime='onnxruntime CPUExecutionProvider, ORT_DISABLE_ALL, prepacking off',
                   threads=a.threads, sample=dict(set=a.set, every=a.every, offset=a.offset, max_tokens=a.max_tokens),
                   load_s=round(load_s, 1), programs=len(rows), exact=sum(r['exact'] for r in rows),
                   tokens=sum(r['emitted'] for r in rows), rows=rows)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != 'rows'}), flush=True)


if __name__ == '__main__':
    main()
