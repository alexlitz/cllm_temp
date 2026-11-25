"""Gate for the package generate loop with KV eviction (c4_min.evict_hf.run_ar_evict).

Loads the package's sparse export into the stock Qwen2ForCausalLM (the package path), runs the literal
greedy loop with an EvictingCache, and compares every emitted token with the reference VM; also runs
the plain loop (`run_ar`) on the same program for the speed/equality comparison.

    python -m c4_min.run_evict_hf_gate --device cuda:0 --specs base:func src:loop_sum:3 --compare-plain
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path

if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, '-m', 'c4_min.run_evict_hf_gate', *sys.argv[1:]],
              {**os.environ, 'PYTHONHASHSEED': '0'})
for _k, _v in [('USE_TF', '0'), ('USE_FLAX', '0'), ('HF_HUB_OFFLINE', '1')]:
    os.environ.setdefault(_k, _v)

import torch  # noqa: E402

from c4_min import fast_qwen05b as FQ  # noqa: E402
from c4_min import evict_hf as EH  # noqa: E402
from c4_min import run_v2_program_gate as G  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--specs', nargs='*', default=[])
    ap.add_argument('--set', default=None)
    ap.add_argument('--ids', nargs='*', default=[])
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--every', type=int, default=120)
    ap.add_argument('--max-steps', type=int, default=10000)
    ap.add_argument('--compare-plain', action='store_true')
    ap.add_argument('--need-gib', type=float, default=4.0)
    ap.add_argument('--output', type=Path)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    A, V = FQ.load_A()
    G.wait_gpu(a.device, a.need_gib)
    sys.path.insert(0, str(FQ.PKG))
    from llmvm_qwen05b import api
    model = api.load_sparse(FQ.NPZ, device=a.device)
    ents = [dict(id=s, code=G.program(s, A, V)) for s in a.specs]
    if a.set:
        ents += [e for e in FQ.entries_for(V, a.set, A) if not a.ids or str(e['id']) in set(a.ids)]
    rep = dict(device=a.device, attn=model.config._attn_implementation, rows=[])
    for e in ents:
        prompt, expected, ref = FQ.draft(A, V, e['code'], a.max_steps)
        if ref['status'] != 'halted' or len(prompt) + len(expected) > 32768:
            continue
        t0 = time.perf_counter()
        err = None
        try:
            with api.forward_guard() as calls:
                em, cache = EH.run_ar_evict(model, prompt, len(expected) + 70, A.T_HALT, every=a.every)
            rows_final = cache.rows()
            stats = cache.stats
        except EH.E.EvictionMonitorError as exc:
            em, rows_final, stats, err = [], None, None, str(exc)
        dt = time.perf_counter() - t0
        bad = FQ.first_diff(em, expected)
        row = dict(id=e['id'], tokens=len(expected), emitted=len(em), exact=bad is None and err is None,
                   first_bad_token=bad, monitor_error=err, seconds=dt, tokens_per_s=len(em) / dt,
                   cache_rows_final=rows_final, positions=len(prompt) + len(em), stats=stats)
        if a.compare_plain:
            t1 = time.perf_counter()
            with torch.no_grad():
                pl, _n = A.run_ar(model, prompt, len(expected) + 70)
            row.update(plain_seconds=time.perf_counter() - t1, plain_equals_evict=(pl == em),
                       plain_exact=FQ.first_diff(pl, expected) is None)
        rep['rows'].append(row)
        print(json.dumps(row), flush=True)
        if a.output:
            a.output.write_text(json.dumps(rep))
    print(json.dumps(dict(programs=len(rep['rows']), exact=sum(r['exact'] for r in rep['rows']))), flush=True)


if __name__ == '__main__':
    main()
