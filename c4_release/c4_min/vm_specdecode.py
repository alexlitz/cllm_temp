"""Teacher-forced draft->verify for the autonomous stock-Qwen2.5-0.5B VM.

WHAT THIS IS.  The reference interpreter (validate_autonomous_corpus88.reference)
produces the whole step trace; it is serialised with the validator's own
35-token frame serialisation; the model then reads prompt + draft in large
causal forwards (input_ids only, default causal attention, KV cache between
chunks) and we accept the longest prefix where the model's argmax at every
position equals the next draft token.  This VERIFIES a draft the reference
interpreter produced.  It is a throughput number, not autonomous generation:
the model never has to produce a token it was not shown the answer to, except
in the sense that every accepted position's argmax was computed from the
correct prefix (exactly the situation in greedy generation when all earlier
tokens were right).

Lanes are right-padded only.  Attention is causal, so right padding cannot
change any earlier position; no attention mask is passed.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path

if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, *sys.argv],
              {**os.environ, 'PYTHONHASHSEED': '0'})
for key, value in [('USE_TF', '0'), ('USE_FLAX', '0'), ('HF_HUB_OFFLINE', '1'),
                   ('OMP_NUM_THREADS', '2'), ('MKL_NUM_THREADS', '2')]:
    os.environ.setdefault(key, value)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'c4_release'))
sys.path.insert(0, str(ROOT / 'hf_release/c4-vm-minflop'))
sys.path.insert(0, str(ROOT / 'c4_release/tests'))

from c4_min import validate_autonomous_corpus88 as V     # noqa: E402
from c4_min import run_corpus1096 as R                   # noqa: E402

DEFAULT_MODEL = Path(__file__).with_name('autonomous_qwen05b_divmod_endpark.py')


def gpu_state():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                              '--format=csv,noheader,nounits'], capture_output=True,
                             text=True, timeout=10).stdout.strip().splitlines()
        return [dict(zip(('gpu', 'mem_mib', 'util_pct'), map(int, l.split(',')))) for l in out]
    except Exception as exc:                              # pragma: no cover
        return [dict(error=str(exc))]


def draft(A, code, max_steps):
    """Reference interpreter -> (prompt, expected token stream incl. T_HALT)."""
    ref = V.reference(code, max_steps, A.SP_INIT)
    expected = [t for state in ref['trace'] for t in V.frame_tokens(A, state)]
    if ref['status'] == 'halted':
        expected.append(A.T_HALT)
    return A.build_prompt(code), expected, ref


def verify(A, model, lanes, chunk, max_positions=None):
    """lanes: list of (prompt, expected).  Returns per-lane dicts and stats.

    One batch; every lane's input is prompt + expected[:-1], right-padded.
    Forwards carry input_ids, past_key_values and use_cache only.
    """
    import torch
    from transformers import DynamicCache
    device = next(model.parameters()).device
    inputs = [p + e[:-1] for p, e in lanes]
    length = max(len(x) for x in inputs)
    if max_positions is not None:
        length = min(length, max_positions)
    pad = A.T_END
    ids = torch.tensor([x[:length] + [pad] * (length - len(x[:length])) for x in inputs],
                       dtype=torch.long, device=device)
    original = model.forward
    shapes = []

    def guarded(*args, **kwargs):
        assert not args and set(kwargs) == {'input_ids', 'past_key_values', 'use_cache'}
        assert kwargs['input_ids'].dtype == torch.long
        shapes.append(list(kwargs['input_ids'].shape))
        return original(**kwargs)

    model.forward = guarded
    cache = DynamicCache()
    preds = []
    torch.cuda.reset_peak_memory_stats(device) if device.type == 'cuda' else None
    t0 = time.perf_counter()
    try:
        with torch.no_grad():
            for start in range(0, length, chunk):
                out = model(input_ids=ids[:, start:start + chunk],
                            past_key_values=cache, use_cache=True)
                preds.append(out.logits.argmax(dim=-1))
                del out
        pred = torch.cat(preds, dim=1).cpu()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    finally:
        model.forward = original
    forward_s = time.perf_counter() - t0
    peak = (torch.cuda.max_memory_allocated(device) / 2 ** 20) if device.type == 'cuda' else None
    del cache
    t1 = time.perf_counter()
    results = []
    for lane, (prompt, expected) in enumerate(lanes):
        base = len(prompt) - 1                 # position whose argmax is expected[0]
        covered = max(0, min(len(expected), length - base))
        got = pred[lane, base:base + covered].tolist()
        bad = next((i for i, (a, b) in enumerate(zip(got, expected)) if a != b), None)
        accepted = covered if bad is None else bad
        results.append(dict(expected_tokens=len(expected), covered_tokens=covered,
                            accepted_tokens=accepted, accepted_steps=accepted // 35,
                            exact=(bad is None and covered == len(expected)),
                            first_bad=None if bad is None else dict(
                                index=bad, step=bad // 35, offset=bad % 35,
                                field=R.frame_field(bad % 35),
                                actual=got[bad], expected=expected[bad]),
                            predicted=got))
    compare_s = time.perf_counter() - t1
    return results, dict(batch=len(lanes), positions=length, chunk=chunk,
                         forwards=len(shapes), forward_seconds=forward_s,
                         compare_seconds=compare_s, peak_alloc_mib=peak)


def load(model_source, device):
    import torch
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    A, src = V.load_model_source(Path(model_source))
    t0 = time.time()
    cap = os.environ.get('VMSD_GPU_CAP_GB')
    if cap and str(device).startswith('cuda'):
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(cap) * 2 ** 30 / total), device)
    vm = A.build(device=device)
    vm.model.eval()
    return A, vm, src, time.time() - t0


def corpus88_entries():
    sample = json.loads(V.SAMPLE.read_text())
    out = []
    for s in sample:
        code, _packaged, _mem, row = V.compile_case(s)
        out.append(dict(id=s['id'], desc=s['desc'], code=code,
                        expected_exit=s['expected'] & V.MASK))
    return out


def corpus1096_entries():
    from test_suite_1000 import generate_test_programs
    out = []
    for idx, (src, expected, desc) in enumerate(generate_test_programs()):
        code, mp, dl = R.compile_case(src)
        if R.classify(code, mp, dl):
            continue
        out.append(dict(id=100000 + idx, idx=idx, desc=desc, code=code,
                        expected_exit=expected & V.MASK))
    return out


def run_set(A, model, entries, batch, chunk, max_steps, max_positions=None, keep_pred=False):
    """Draft every entry, verify in length-sorted batches, time end to end."""
    t0 = time.perf_counter()
    drafted = []
    for e in entries:
        prompt, expected, ref = draft(A, e['code'], max_steps)
        drafted.append((e, prompt, expected, ref))
    draft_s = time.perf_counter() - t0
    order = sorted(range(len(drafted)), key=lambda i: len(drafted[i][1]) + len(drafted[i][2]))
    rows = [None] * len(drafted)
    stats = []
    for start in range(0, len(order), batch):
        idxs = order[start:start + batch]
        res, st = verify(A, model, [(drafted[i][1], drafted[i][2]) for i in idxs], chunk,
                         max_positions)
        stats.append(st)
        for i, r in zip(idxs, res):
            e, prompt, expected, ref = drafted[i]
            if not keep_pred:
                r.pop('predicted')
            r.update(id=e['id'], desc=e['desc'], prompt_tokens=len(prompt), steps=len(ref['trace']),
                     reference_status=ref['status'],
                     reference_exit_ok=(ref['exit'] == e['expected_exit']))
            rows[i] = r
    total = time.perf_counter() - t0
    acc_tokens = sum(r['accepted_tokens'] for r in rows)
    acc_steps = sum(r['accepted_steps'] for r in rows)
    fwd = sum(s['forward_seconds'] for s in stats)
    return rows, dict(
        programs=len(rows), exact=sum(r['exact'] for r in rows), batch=batch, chunk=chunk,
        draft_seconds=draft_s, forward_seconds=fwd,
        compare_seconds=sum(s['compare_seconds'] for s in stats), total_seconds=total,
        forwards=sum(s['forwards'] for s in stats),
        positions_forwarded=sum(s['positions'] * s['batch'] for s in stats),
        accepted_tokens=acc_tokens, accepted_steps=acc_steps,
        expected_steps=sum(r['steps'] for r in rows),
        accepted_steps_per_s_end_to_end=acc_steps / total,
        accepted_tokens_per_s_end_to_end=acc_tokens / total,
        accepted_steps_per_s_forward_only=acc_steps / fwd if fwd else None,
        peak_alloc_mib=max((s['peak_alloc_mib'] or 0) for s in stats))


def serial_rate(A, model, entries, max_steps):
    """Autoregressive generation of the same programs with the validator's own loop."""
    out = []
    for e in entries:
        prompt, expected, ref = draft(A, e['code'], max_steps)
        t0 = time.perf_counter()
        streams, results, shared = V.run_token_batch(A, model, [prompt], [len(expected) + 64],
                                                     1800, 10 ** 9)
        wall = time.perf_counter() - t0
        out.append(dict(id=e['id'], steps=len(ref['trace']), tokens=len(streams[0]),
                        exact=(streams[0] == expected), wall_seconds=wall,
                        steps_per_s=len(ref['trace']) / wall, tokens_per_s=len(streams[0]) / wall,
                        forwards=shared['physical_forward_calls']))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['gate88', 'sweep88', 'serial', 'sample1096', 'long'])
    ap.add_argument('--model-source', type=Path, default=DEFAULT_MODEL)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--batch', type=int, nargs='+', default=[4])
    ap.add_argument('--chunk', type=int, nargs='+', default=[512])
    ap.add_argument('--max-steps', type=int, default=10000)
    ap.add_argument('--sample', type=int, default=120)
    ap.add_argument('--ids', type=int, nargs='*', default=[])
    ap.add_argument('--ar-report', type=Path,
                    default=ROOT / 'c4_release/analysis/autonomous_qwen05b/corpus88_divmod_endpark.json')
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()

    A, vm, src, build_s = load(a.model_source, a.device)
    model = vm.model
    report = dict(stage=a.stage, model_source=dict(path=src['path'], sha256=src['sha256']),
                  device=a.device, build_seconds=build_s, gpu_state_start=gpu_state(),
                  what='teacher-forced verification of a reference-interpreter draft; '
                       'throughput, not autonomous generation')

    if a.stage == 'gate88':
        entries = corpus88_entries()
        rows, summary = run_set(A, model, entries, a.batch[0], a.chunk[0], a.max_steps,
                                keep_pred=True)
        ar = {p['id']: p for p in json.loads(a.ar_report.read_text())['programs']}
        agree = same_tokens = 0
        for r in rows:
            p = ar[r['id']]
            ar_pass = (p['verdict'] == 'pass')
            r['ar_verdict'] = p['verdict']
            r['verdict_agrees'] = (ar_pass == r['exact'])
            r['tokens_equal_ar_emitted'] = (r['predicted'] == p['emitted_ids'])
            agree += r['verdict_agrees']
            same_tokens += r['tokens_equal_ar_emitted']
        # negative control: corrupt one draft token in the longest program
        longest = max(entries, key=lambda e: len(draft(A, e['code'], a.max_steps)[1]))
        prompt, expected, _ = draft(A, longest['code'], a.max_steps)
        controls = []
        for where in (len(expected) // 3, len(expected) // 2 + 7):
            bad = list(expected)
            bad[where] = A.T_BYTE((0 if bad[where] != A.T_BYTE(0) else 1))
            res, _st = verify(A, model, [(prompt, bad)], a.chunk[0])
            res[0].pop('predicted')
            controls.append(dict(program=longest['id'], corrupted_index=where,
                                 accepted_tokens=res[0]['accepted_tokens'],
                                 first_bad=res[0]['first_bad'],
                                 stops_at_corruption=(res[0]['accepted_tokens'] == where)))
        for r in rows:
            r.pop('predicted')
        report.update(summary=summary, verdict_agreement=f'{agree}/{len(rows)}',
                      token_streams_equal_ar=f'{same_tokens}/{len(rows)}',
                      negative_controls=controls, programs=rows)

    elif a.stage == 'sweep88':
        entries = corpus88_entries()
        if a.ids:
            entries = [e for e in entries if e['id'] in set(a.ids)]
        runs = []
        for b in a.batch:
            for c in a.chunk:
                g0 = gpu_state()
                try:
                    _rows, summary = run_set(A, model, entries, b, c, a.max_steps)
                    summary['gpu_state'] = g0
                    summary['not_exact'] = [dict(id=r['id'], first_bad=r['first_bad'])
                                            for r in _rows if not r['exact']]
                except Exception as exc:
                    summary = dict(batch=b, chunk=c, error=f'{type(exc).__name__}: {str(exc)[:200]}',
                                   gpu_state=g0)
                    import torch; torch.cuda.empty_cache()
                runs.append(summary)
                print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                                  for k, v in summary.items() if k != 'gpu_state'}), flush=True)
        report.update(runs=runs)

    elif a.stage == 'serial':
        entries = [e for e in corpus88_entries() if e['id'] in set(a.ids)]
        report.update(serial=serial_rate(A, model, entries, a.max_steps))

    elif a.stage == 'sample1096':
        entries = corpus1096_entries()
        step = max(1, len(entries) // a.sample)
        picked = entries[::step][:a.sample]
        rows, summary = run_set(A, model, picked, a.batch[0], a.chunk[0], a.max_steps)
        report.update(runnable=len(entries), picked=len(picked), summary=summary, programs=rows)

    elif a.stage == 'long':
        entries = [e for e in corpus88_entries() if e['id'] in set(a.ids)]
        runs = []
        for e in entries:
            for c in a.chunk:
                g0 = gpu_state()
                try:
                    rows, summary = run_set(A, model, [e], 1, c, a.max_steps)
                    r = rows[0]
                    runs.append(dict(id=e['id'], chunk=c, steps=r['steps'],
                                     positions=summary['positions_forwarded'], exact=r['exact'],
                                     accepted_steps=r['accepted_steps'], first_bad=r['first_bad'],
                                     forward_seconds=summary['forward_seconds'],
                                     total_seconds=summary['total_seconds'],
                                     steps_per_s=summary['accepted_steps_per_s_end_to_end'],
                                     peak_alloc_mib=summary['peak_alloc_mib'], gpu_state=g0))
                except Exception as exc:
                    runs.append(dict(id=e['id'], chunk=c,
                                     error=f'{type(exc).__name__}: {str(exc)[:200]}', gpu_state=g0))
                    import torch; torch.cuda.empty_cache()
                print(json.dumps({k: v for k, v in runs[-1].items() if k != 'gpu_state'}), flush=True)
        report.update(runs=runs)

    report['gpu_state_end'] = gpu_state()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=1))
    s = report.get('summary')
    if s:
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}))
    for k in ('verdict_agreement', 'token_streams_equal_ar', 'negative_controls'):
        if k in report:
            print(k, report[k])
    print('wrote', a.output)


if __name__ == '__main__':
    main()
