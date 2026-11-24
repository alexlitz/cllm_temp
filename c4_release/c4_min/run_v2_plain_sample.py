"""1,096-corpus sample through the PACKAGE's literal generate loop (docs/REBUILD_05B_V2.md).

The model is api.load_sparse(<package weights>) (a stock Qwen2ForCausalLM) and generation is
the builder's run_ar: prefill the prompt once, then one model(input_ids=<last token>,
past_key_values=cache) per token + argmax.  Every emitted token is compared with the reference
VM trace after generation.

Sample (deterministic): the 1,096 corpus programs whose reference halts with a trace of at
most --max-trace tokens, in corpus order, every --every-th one starting at --offset.
    python -m c4_min.run_v2_plain_sample --device cuda:1 --shard 0 1 --output out.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, '-m', 'c4_min.run_v2_plain_sample', *sys.argv[1:]],
              {**os.environ, 'PYTHONHASHSEED': '0'})
for _k, _v in [('USE_TF', '0'), ('USE_FLAX', '0'), ('HF_HUB_OFFLINE', '1')]:
    os.environ.setdefault(_k, _v)

import torch  # noqa: E402

from c4_min import fast_qwen05b as FQ  # noqa: E402


def sample(A, V, max_trace, every, offset):
    work = []
    for e in FQ.entries_for(V, 'corpus1096', A):
        prompt, expected, ref = FQ.draft(A, V, e['code'], 10000)
        if ref['status'] != 'halted' or len(expected) > max_trace:
            continue
        work.append((e, prompt, expected, ref))
    return work[offset::every]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--max-trace', type=int, default=4000)
    ap.add_argument('--every', type=int, default=5)
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--shard', type=int, nargs=2, default=[0, 1])
    ap.add_argument('--list-only', action='store_true')
    ap.add_argument('--output', type=Path)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    A, V = FQ.load_A()
    work = sample(A, V, a.max_trace, a.every, a.offset)
    print(json.dumps(dict(sample=len(work), tokens=sum(len(w[2]) for w in work))), flush=True)
    if a.list_only:
        return
    work = work[a.shard[0]::a.shard[1]]
    if a.device.startswith('cuda'):
        while torch.cuda.mem_get_info(torch.device(a.device))[0] < 4 * 2**30:
            time.sleep(30)
    sys.path.insert(0, str(FQ.PKG))
    from llmvm_qwen05b import api, sparse_io
    model = api.load_sparse(FQ.NPZ, device=a.device)
    sha = sparse_io.state_dict_sha256(model)
    rows = []
    for e, prompt, expected, ref in work:
        t0 = time.perf_counter()
        out, _n = A.run_ar(model, prompt, len(expected) + 70)
        bad = FQ.first_diff(out, expected)
        rows.append(dict(id=e['id'], desc=e['desc'], steps=len(ref['trace']), tokens=len(expected),
                         emitted=len(out), exact=bad is None, first_bad_token=bad,
                         seconds=round(time.perf_counter() - t0, 1)))
        print(json.dumps(rows[-1]), flush=True)
        if a.output:
            a.output.parent.mkdir(parents=True, exist_ok=True)
            a.output.write_text(json.dumps(dict(device=a.device, weights_sha256=sha, shard=a.shard,
                                                programs=len(rows), exact=sum(r['exact'] for r in rows),
                                                tokens=sum(r['emitted'] for r in rows), rows=rows), indent=1))
    print(json.dumps(dict(device=a.device, weights_sha256=sha, programs=len(rows),
                          exact=sum(r['exact'] for r in rows))))


if __name__ == '__main__':
    main()
