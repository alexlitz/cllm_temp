"""Gate for the v5 bounded-KV runner: every emitted token vs the reference VM's serialised trace.

  python -m c4_min.run_v5_gate --npz V5.sparse.npz [--jump N] [--no-evict] SPEC...
Specs as in run_v2_program_gate (base:NAME, src:loop_sum:N, asm:pshgapN, c1096:ID) plus
--set corpus1096 [--shard i n].
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, '-m', 'c4_min.run_v5_gate', *sys.argv[1:]],
              {**os.environ, 'PYTHONHASHSEED': '0'})
for _k, _v in [('USE_TF', '0'), ('USE_FLAX', '0'), ('HF_HUB_OFFLINE', '1')]:
    os.environ.setdefault(_k, _v)

import torch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('specs', nargs='*')
    ap.add_argument('--npz', required=True)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--max-steps', type=int, default=20000)
    ap.add_argument('--jump', type=int, default=0)
    ap.add_argument('--no-evict', action='store_true')
    ap.add_argument('--w-tail', type=int, default=70)
    ap.add_argument('--set', default=None)
    ap.add_argument('--shard', type=int, nargs=2, default=None)
    ap.add_argument('--max-tokens', type=int, default=None, help='skip programs whose trace is longer')
    ap.add_argument('--log-every', type=int, default=0)
    ap.add_argument('--spec', action='store_true', help='chunked draft->verify (draft = reference trace)')
    ap.add_argument('--output', type=Path)
    a = ap.parse_args()
    os.environ['LLMVM_05B_NPZ'] = a.npz
    torch.set_num_threads(a.threads)
    from c4_min import fast_qwen05b as FQ
    from c4_min import unbounded_qwen05b as UB
    from c4_min import run_v2_program_gate as G
    from c4_min import validate_autonomous_longrun as LRV
    from c4_min import autonomous_qwen05b_v5_fixes as FX5
    A, V = FQ.load_A()
    vm = FQ.LeanVM(npz=a.npz, device=a.device)
    bvm = UB.BoundedVM(vm, A, evict=not a.no_evict, jump=a.jump, w_tail=a.w_tail)
    jobs = []
    for spec in a.specs:
        jobs.append((spec, G.program(spec, A, V)))
    if a.set:
        entries = FQ.entries_for(V, a.set, A)
        if a.shard:
            i, n = a.shard
            entries = [e for k, e in enumerate(entries) if k % n == i]
        jobs += [(f"{a.set}:{e['id']}", e['code']) for e in entries]
    rows = []
    for spec, code in jobs:
        trace = A.ref_steps(code, max_steps=a.max_steps)
        halted = bool(trace and trace[-1]['halt'])
        prompt, expected = FX5.build_prompt(A, code), LRV.expected_tokens(A, trace, halted)
        if a.max_tokens and len(expected) > a.max_tokens:
            continue
        t0 = time.perf_counter()
        if a.spec:
            out = bvm.run_spec(prompt, code, expected, len(expected) + 70, A.T_HALT, log_every=a.log_every)
        else:
            out = bvm.run(prompt, code, len(expected) + 70, A.T_HALT, log_every=a.log_every)
        dt = time.perf_counter() - t0
        bad = FQ.first_diff(out, expected)
        rows.append(dict(spec=spec, status='halted' if halted else 'not_halted', prompt_tokens=len(prompt),
                         tokens=len(expected), emitted=len(out), exact=bad is None, first_bad_token=bad,
                         last_position=bvm.position(len(prompt) + len(expected) - 1),
                         max_cached_rows=bvm.max_cached, end_cached_rows=bvm.cached_rows(),
                         end_cached_floats=bvm.cached_floats(), live_bytes=len(bvm.latest),
                         seconds=round(dt, 1), tok_s=round(len(out) / max(dt, 1e-9), 1),
                         got=None if bad is None or bad >= len(out) else out[bad],
                         want=None if bad is None or bad >= len(expected) else expected[bad],
                         timeline=bvm.timeline or None))
        print(json.dumps({k: v for k, v in rows[-1].items() if k != 'timeline'}), flush=True)
    rep = dict(npz=a.npz, spec=a.spec, weights_sha256=vm.info['state_dict_sha256'], jump=a.jump, evict=not a.no_evict,
               w_tail=a.w_tail, programs=len(rows), exact=sum(r['exact'] for r in rows), rows=rows)
    print(json.dumps({k: v for k, v in rep.items() if k != 'rows'}))
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
