"""I/O gate on the v5 + I/O build (docs/REBUILD_05B_V5_UNBOUNDED.md §10): every emitted token vs the
I/O reference VM (c4_min/io05b_oracle), stdout vs the reference and gcc.  Bounded-KV runner with eviction
(input rows are store keys in the latest-writer map), optional speculation, NO compaction and NO
re-prefill.  Programs with mid-run input requests (T_TOOL_CALL) are out of scope here: they need the
host to append input rows, which this runner does not do (reported as such).

  python -m c4_min.run_v5_io_gate --npz V5IO.sparse.npz --set asm stdout stdin [--spec]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, '-m', 'c4_min.run_v5_io_gate', *sys.argv[1:]],
              {**os.environ, 'PYTHONHASHSEED': '0'})
for _k, _v in [('USE_TF', '0'), ('USE_FLAX', '0'), ('HF_HUB_OFFLINE', '1')]:
    os.environ.setdefault(_k, _v)

import torch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--mode', default='neural')
    ap.add_argument('--set', nargs='+', default=['asm'])
    ap.add_argument('--names', nargs='*', default=[])
    ap.add_argument('--spec', action='store_true')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--gcc', action='store_true')
    ap.add_argument('--appends', action='store_true', help='answer READ requests by appending input rows (no re-prefill)')
    ap.add_argument('--relative', action='store_true', help='delivery-relative input (§12): each delivery replaces the previous one')
    ap.add_argument('--onnx', default=None, help='run every forward in onnxruntime on this graph '
                    '(c4_min/onnx_qwen05b.py export --pos-mask); docs/ONNX_05B.md')
    ap.add_argument('--names-from', type=int, nargs=2, default=None, help='shard i n over the case list')
    ap.add_argument('--output', type=Path)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.relative:
        os.environ['LLMVM_IO_DELIVERY'] = 'relative'
    os.environ['LLMVM_05B_NPZ'] = a.npz
    from c4_min import fast_qwen05b as FQ
    from c4_min import unbounded_qwen05b as UB
    from c4_min import autonomous_qwen05b_io as IO
    from c4_min import io05b_run as R
    from c4_min import io05b_gate as GT
    EP = IO.EP
    if a.onnx:
        import numpy as _np
        from c4_min import onnx_qwen05b as OX
        sess = OX.session(a.onnx, a.threads)
        b = OX.make_bounded(sess, EP, evict=True)
        b.prefill_rows = 256         # prompt in 256-row pieces, no eviction between them (= one prefill forward)
        sha = json.loads(bytes(_np.load(a.npz)['meta']).decode())['state_dict_sha256']
    else:
        vm = FQ.LeanVM(npz=a.npz)
        b = UB.BoundedVM(vm, EP, evict=True)
        sha = vm.info['state_dict_sha256']
    b.io = IO
    meta = json.loads(open(a.npz + '.json').read())
    fr = meta.get('fetch_readout') or {}
    b.readout_group = (int(fr.get('layer', 1)), int(fr.get('kv_group', 0)))
    rows = []
    for k, c in enumerate(GT.cases(a.mode, a.set)):
        if a.names and c['name'] not in a.names:
            continue
        if a.names_from and k % a.names_from[1] != a.names_from[0]:
            continue
        blocks = [list(x) for x in (c.get('blocks') or [])]
        tool = a.mode == 'tool'
        mk_runner = (lambda: R.ToolRunner(*(c.get('runner') or ({}, b'')))) if tool else (lambda: None)
        ref_runner = mk_runner()
        ref = R.reference(c['code'], a.mode, c['input'], stdin_blocks=[list(x) for x in blocks], tool_runner=ref_runner)
        if (blocks or ref['appended']) and not a.appends:
            rows.append(dict(name=c['name'], set=c['set'], skipped='mid-run input request'))
            print(json.dumps(rows[-1]), flush=True)
            continue
        b.blocks = blocks if (a.appends and not tool) else None
        b.tool_runner = mk_runner() if (a.appends and tool) else None
        b.keep_input_rows = a.appends
        b.requests = 0
        exp = ref['tokens']
        prompt = IO.build_prompt_io(c['code'], c['input'], v5=True)
        t0 = time.perf_counter()
        if a.spec:
            got = b.run_spec(prompt, c['code'], exp, len(exp) + 70, EP.T_HALT)
        else:
            got = b.run(prompt, c['code'], len(exp) + 70, EP.T_HALT)
        dt = time.perf_counter() - t0
        bad = FQ.first_diff(got, exp)
        out = bytes(got[i + 1] - EP.VBASE for i in range(len(got) - 1) if got[i] == IO.T_THINK_END)
        ref_out = bytes(ref['stdout'])
        calls_equal = None
        if tool:
            out = bytes(b.tool_runner.stdout)
            ref_out = bytes(ref_runner.stdout)
            calls_equal = b.tool_runner.log == ref_runner.log
        gcc = None
        if a.gcc and c.get('src'):
            g = GT.gcc_run(c['src'], c.get('stdin'), c.get('files'), c.get('argv'))
            gcc = g.get('stdout') == out if g and 'stdout' in g else None
        rows.append(dict(name=c['name'], set=c['set'], input_rows=len(c['input']), steps=ref['steps'],
                         tokens=len(exp), exact=bad is None, first_bad=bad, stdout=out.decode('latin-1'),
                         stdout_equals_reference=out == ref_out, stdout_equals_gcc=gcc,
                         max_cached_rows=b.max_cached, live_bytes=len(b.latest), requests=b.requests, reference_requests=len(ref['appended']),
                         tool_calls_equal=calls_equal, tool_calls=(len(ref_runner.log) if tool else None),
                         relative=bool(b.relative), deliveries=getattr(b, 'deliveries', 0), seconds=round(dt, 1)))
        print(json.dumps(rows[-1]), flush=True)
    ran = [r for r in rows if 'skipped' not in r]
    rep = dict(npz=a.npz, weights_sha256=sha, onnx=a.onnx,
               runtime=('onnxruntime CPUExecutionProvider, ORT_DISABLE_ALL, prepacking off' if a.onnx else 'torch LeanVM'),
               mode=a.mode, spec=a.spec, relative=a.relative, programs=len(ran), exact=sum(r['exact'] for r in ran),
               stdout_ok=sum(r['stdout_equals_reference'] for r in ran), skipped=len(rows) - len(ran), rows=rows)
    print(json.dumps({k: v for k, v in rep.items() if k != 'rows'}))
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
