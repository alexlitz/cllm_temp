"""The 1,096-program corpus on the 0.5B I/O build, I/O on (docs/IO_05B.md).

Every program runs with the I/O protocol active: prompt = program + input section [T_IEOF]
(empty stdin) + seed frame, I/O build weights.  Every emitted token is compared with the I/O
reference VM (io05b_oracle) and the stdout (tokens after </think>) with the reference stdout
(empty for this corpus: no program calls an I/O function).

  --stage lanes : programs whose prompt + trace fit the 32,768 window, LaneStepper lanes
  --stage long  : the rest (and --ids), host loop with frame-selection compaction
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path

if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, 'PYTHONHASHSEED': '0'})
os.environ.setdefault('HF_HUB_OFFLINE', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))

import torch  # noqa: E402

from c4_min import autonomous_qwen05b_io as IO, io05b_oracle as O, io05b_run as R  # noqa: E402
from c4_min import fast_qwen05b as FQ  # noqa: E402

NPZ = Path(os.path.expanduser(os.environ.get('IO05B_DIR', '~/c4_runs/io05b'))) / 'llmvm_qwen05b_io_neural.sparse.npz'



def corpus():
    from c4_min import run_corpus1096 as RC
    from test_suite_1000 import generate_test_programs
    out = []
    for idx, (src, expected, desc) in enumerate(generate_test_programs()):
        code, mp, dl = RC.compile_case(src)
        assert not RC.classify(code, mp, dl), idx          # no I/O op, no data segment, no argv
        out.append(dict(id=idx, desc=desc, code=code, expected_exit=expected & 0xFFFFFFFF))
    return out


def work_items(ids=None, shard=(0, 1)):
    items = []
    for e in corpus():
        if ids and str(e['id']) not in ids:
            continue
        inp = [IO.T_IEOF]
        ref = O.run(e['code'], 'neural', inp, max_steps=20000)
        assert ref['status'] == 'halted' and ref['stdout'] == b'', e['id']
        prompt = IO.build_prompt_io(e['code'], inp)
        items.append(dict(e, input=inp, prompt=prompt, expected=ref['tokens'], steps=ref['steps'],
                          exit_ok=(ref['exit'] & 0xFFFFFFFF) == e['expected_exit']))
    items.sort(key=lambda w: len(w['prompt']) + len(w['expected']))
    return items[shard[0]::shard[1]]


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='lanes', choices=['lanes', 'long'])
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--linear', default='csr')
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--graph', action='store_true')
    ap.add_argument('--ids', nargs='*', default=[])
    ap.add_argument('--shard', type=int, nargs=2, default=[0, 1])
    ap.add_argument('--max-total', type=int, default=32768)
    ap.add_argument('--compact-tokens', type=int, default=0, help='long: prompt + this (default 9000)')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--npz', type=Path, default=NPZ, help='I/O neural build sparse export (manifest alongside)')
    ap.add_argument('--spec', action='store_true',
                    help='sound speculation, draft = the I/O reference VM stream (spec_qwen05b SpecLanes / '
                         'io05b_run.SpecLeanEngine)')
    ap.add_argument('--S', type=int, default=140)
    ap.add_argument('--sync', type=int, default=4)
    ap.add_argument('--rowblock', type=int, default=0)
    ap.add_argument('--max-tokens', type=int, default=0, help='lanes: only programs with trace <= this')
    ap.add_argument('--min-tokens', type=int, default=0, help='lanes: only programs with trace > this')
    a = ap.parse_args()
    NPZ_ = a.npz
    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    man = json.loads(Path(str(NPZ_).replace('.sparse.npz', '.manifest.json')).read_text())
    items = work_items(set(a.ids) or None, tuple(a.shard))
    rows, t0 = [], time.perf_counter()
    if a.stage == 'lanes':
        vm = FQ.LeanVM(npz=NPZ_, device=a.device, linear=a.linear, head='dedup', attn='compact')
        items = [w for w in items if len(w['prompt']) + len(w['expected']) <= a.max_total]
        if a.max_tokens:
            items = [w for w in items if len(w['expected']) <= a.max_tokens]
        if a.min_tokens:
            items = [w for w in items if len(w['expected']) > a.min_tokens]
        for i in range(0, len(items), a.batch):
            bt = items[i:i + a.batch]
            limits = [len(w['expected']) + 70 for w in bt]
            cap = max(len(w['prompt']) + lim for w, lim in zip(bt, limits)) + 8
            if a.spec:
                cap += a.S * (a.sync + 2)
            if a.device.startswith('cuda'):
                per = sum(len(d) for ly in vm.layers for d in ly['kd'] + ly['vd']) * cap * 2 * 4 / 2 ** 20
                FQ.wait_gpu(a.device, per * len(bt) + (2500 if a.spec else 1500), minutes=600)
            if a.spec:
                from c4_min import spec_qwen05b as SQ
                st = SQ.SpecLanes(vm, [w['prompt'] for w in bt], [w['expected'] for w in bt], limits,
                                  IO.EP.T_HALT, a.S, cap, graph=a.graph, rowblock=a.rowblock)
                streams = st.run(sync=a.sync)
            else:
                st = FQ.LaneStepper(vm, [w['prompt'] for w in bt], cap, graph=a.graph)
                streams = st.run(limits, IO.EP.T_HALT)
            for w, s in zip(bt, streams):
                bad = first_diff(s, w['expected'])
                out = bytes(s[k + 1] - IO.VBASE for k in range(len(s) - 1) if s[k] == IO.T_THINK_END)
                rows.append(dict(id=w['id'], desc=w['desc'], steps=w['steps'], tokens=len(w['expected']),
                                 emitted=len(s), exact=bad is None, first_bad=bad, stdout_empty=out == b'',
                                 no_io_tokens=not any(t in (IO.T_THINK_END, IO.T_THINK_START, IO.T_TOOL_CALL)
                                                      for t in s),
                                 exit_matches_corpus=w['exit_ok']))
            print(json.dumps(dict(done=len(rows), exact=sum(r['exact'] for r in rows),
                                  seconds=round(time.perf_counter() - t0))), flush=True)
            del st
    else:
        eng = R.LeanEngine(NPZ_, device=a.device, linear=a.linear)
        if not a.ids:
            items = [w for w in items if len(w['prompt']) + len(w['expected']) > a.max_total]
        for w in items:
            use = R.SpecLeanEngine.on(eng, w['expected'], S=a.S) if a.spec else eng
            run = R.run_io(use, w['code'], 'neural', w['input'], max_tokens=len(w['expected']) + 70,
                           compact_tokens=(len(w['prompt']) + (a.compact_tokens or 9000)))
            s = run['emitted']
            bad = first_diff(s, w['expected'])
            rows.append(dict(id=w['id'], desc=w['desc'], steps=w['steps'], tokens=len(w['expected']),
                             emitted=len(s), exact=bad is None, first_bad=bad, stdout_empty=run['stdout'] == b'',
                             no_io_tokens=not any(t in (IO.T_THINK_END, IO.T_THINK_START, IO.T_TOOL_CALL) for t in s),
                             exit_matches_corpus=w['exit_ok'], compactions=run['compactions'],
                             max_context=run['max_context'], termination=run['termination'],
                             seconds=round(run['seconds'], 1)))
            print(json.dumps(rows[-1]), flush=True)
    rep = dict(stage=a.stage, device=a.device, linear=a.linear, graph=a.graph, batch=a.batch, shard=a.shard,
               spec=a.spec, S=a.S, rowblock=a.rowblock, npz=str(NPZ_),
               weights=dict(sha256=man['state_dict_sha256'], nonzero=man['nonzero']),
               programs=len(rows), exact=sum(r['exact'] for r in rows),
               all_ok=sum(r['exact'] and r['stdout_empty'] and r['no_io_tokens'] for r in rows),
               tokens=sum(r['emitted'] for r in rows), seconds=time.perf_counter() - t0,
               not_exact=[(r['id'], r['first_bad']) for r in rows if not r['exact']], rows=rows)
    a.output.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != 'rows'}))


if __name__ == '__main__':
    main()
