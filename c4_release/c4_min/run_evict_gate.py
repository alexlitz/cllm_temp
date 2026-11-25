"""Gate for KV eviction on llmvm-qwen2.5-0.5b (docs/KV_EVICTION_05B.md).

Genuine autoregressive generation with c4_min.evict_qwen05b.EvictVM (input_ids only; each next
input is the model's own argmax); every emitted token is compared with the reference VM's
serialised trace AFTER generation.

    python -m c4_min.run_evict_gate --set corpus1096 --mode drop --shard 0 8 --output out.json
    python -m c4_min.run_evict_gate --specs src:loop_sum:37 --mode drop
    python -m c4_min.run_evict_gate --set corpus88 --mode mask --bitcheck     # lock-step vs plain, every hidden bit
    python -m c4_min.run_evict_gate --specs ... --mutant age70                 # adversarial policy (must be caught)

Modes: drop / mask / off (see evict_qwen05b).  --bitcheck runs an unevicting EvictVM in lock-step and
compares the final hidden state of every forward bit for bit.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path

if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, '-m', 'c4_min.run_evict_gate', *sys.argv[1:]],
              {**os.environ, 'PYTHONHASHSEED': '0'})
for _k, _v in [('USE_TF', '0'), ('USE_FLAX', '0'), ('HF_HUB_OFFLINE', '1')]:
    os.environ.setdefault(_k, _v)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from c4_min import fast_qwen05b as FQ  # noqa: E402
from c4_min import evict_qwen05b as E  # noqa: E402


def mutate(ev, kind):
    """Adversarial policies (the gate must catch them):
       age70   drop every generated row older than 70 tokens in every evicting group (ignores the proof)
       keys0   additionally drop every memory-CAM store key as soon as it is 70 tokens old
       nopair  (control) disable the pair rule: weaker but still sound"""
    for key, gp in ev.pol.items():
        if kind == 'age70':
            gp.minage[:] = gp.A_MIN
        elif kind == 'keys0' and key == (22, 1):
            gp.minage[:] = gp.A_MIN
        elif kind == 'nopair':
            gp.pair = None


def run_longrun_one(vm, A, V, e, a, policy):
    """eviction (any mode, incl. off) composed with frame-selection compaction (run_longrun)."""
    from c4_min import autonomous_longrun as LR
    prompt, expected, ref = FQ.draft(A, V, e['code'], a.max_steps)
    row = dict(id=e['id'], desc=e.get('desc'), prompt_tokens=len(prompt), steps=len(ref['trace']),
               tokens=len(expected), status=ref['status'], longrun=True)
    if ref['status'] != 'halted':
        row['skipped'] = 'not halted'
        return row
    ev = E.EvictVM(vm, policy=policy, mode=a.mode, every=a.every, monitor=not a.no_monitor)
    model = E.EvictAsHF(ev, len(prompt))
    err = None
    t0 = time.perf_counter()
    try:
        run = LR.run_longrun(A, model, e['code'], max_frames=len(ref['trace']) + 8,
                             compact_tokens=a.compact_tokens, compact_every=a.compact_every or None)
        emitted = run.emitted
    except E.EvictionMonitorError as exc:
        err, run, emitted = str(exc), None, []
    dt = time.perf_counter() - t0
    bad = FQ.first_diff(emitted, expected) if err is None else len(emitted)
    row.update(emitted=len(emitted), exact=(bad is None and err is None), first_bad_token=bad, monitor_error=err,
               bitcheck_first_diff='not run', seconds=dt, tokens_per_s=len(emitted) / dt if dt else None,
               evictions=ev.stats['evictions'], dropped=ev.stats['dropped'],
               compactions=run.compactions if run else None, max_context=run.max_context if run else None,
               termination=run.termination if run else 'monitor', cache_floats_max_live=int(model.max_live),
               cache_floats_live=None, cache_floats_plain=None)
    return row


def run_spec_one(vm, A, e, a, policy, prompt, expected, row):
    """eviction + sound speculation (c4_min/spec_evict_qwen05b.py).  --bench-plain also runs the
    plain evicting loop (same policy/mode/every) and requires the two streams to be identical;
    --adversarial also feeds the wrong drafts of spec_qwen05b.corrupt_drafts (each must reproduce
    the plain evicting stream)."""
    from c4_min import spec_evict_qwen05b as SE
    limit = len(expected) + 70

    def one(draft):
        ev = SE.SpecEvictVM(vm, policy=policy, mode=a.mode, every=a.every, monitor=not a.no_monitor)
        if a.mutant:
            mutate(ev, a.mutant)
        t0 = time.perf_counter()
        err = None
        try:
            out = ev.spec_run(prompt, draft, limit, A.T_HALT, S=a.S)
        except E.EvictionMonitorError as exc:
            out, err = [], str(exc)
        return out, err, time.perf_counter() - t0, ev
    out, err, dt, ev = one(expected)
    bad = FQ.first_diff(out, expected) if err is None else len(out)
    final = {k: ev.live(k) for k in ev.K}
    live_floats = sum(final[k] * (ev.K[k].shape[2] + ev.V[k].shape[2]) for k in ev.K)
    full_floats = sum((len(prompt) + len(out)) * (ev.K[k].shape[2] + ev.V[k].shape[2]) for k in ev.K)
    row.update(spec=dict(S=a.S, rounds=ev.rounds, accepted_draft_tokens=ev.accepted),
               emitted=len(out), exact=(bad is None and err is None), first_bad_token=bad, monitor_error=err,
               seconds=dt, tokens_per_s=len(out) / dt if dt else None, evictions=ev.stats['evictions'],
               dropped=ev.stats['dropped'], monitor_checks=ev.stats['monitor_checks'],
               cache_floats_live=int(live_floats), cache_floats_plain=int(full_floats))
    plain = None
    if a.bench_plain or a.adversarial:
        pv = E.EvictVM(vm, policy=policy, mode=a.mode, every=a.every, monitor=not a.no_monitor)
        if a.mutant:
            mutate(pv, a.mutant)
        t0 = time.perf_counter()
        perr = None
        try:
            plain = pv.run(prompt, limit, A.T_HALT)
        except E.EvictionMonitorError as exc:
            plain, perr = None, str(exc)
        tp = time.perf_counter() - t0
        row['plain'] = dict(seconds=tp, tokens_per_s=(len(plain) / tp) if plain else None, monitor_error=perr,
                            evictions=pv.stats['evictions'], dropped=pv.stats['dropped'],
                            spec_equals_plain=(plain == out) if plain is not None else (err is not None),
                            speedup=tp / dt if dt else None)
        row['exact'] = row['exact'] and row['plain']['spec_equals_plain']
    if a.adversarial:
        from c4_min import spec_qwen05b as SQ
        adv = {}
        w = dict(expected=expected)
        for name, (d, _bad_at) in SQ.corrupt_drafts(A, w).items():
            o2, e2, t2, ev2 = one(d)
            adv[name] = dict(output_equals_plain=(o2 == plain) if plain is not None else (e2 is not None),
                             monitor_error=e2, accepted_draft_tokens=ev2.accepted, rounds=ev2.rounds,
                             seconds=t2)
        row['adversarial'] = adv
        row['exact'] = row['exact'] and all(v['output_equals_plain'] for v in adv.values())
    return row


def run_one(vm, A, V, e, a, policy):
    if a.longrun:
        return run_longrun_one(vm, A, V, e, a, policy)
    prompt, expected, ref = FQ.draft(A, V, e['code'], a.max_steps)
    row = dict(id=e['id'], desc=e.get('desc'), prompt_tokens=len(prompt), steps=len(ref['trace']),
               tokens=len(expected), status=ref['status'])
    if ref['status'] != 'halted' or len(prompt) + len(expected) > 32768:
        row['skipped'] = 'not halted' if ref['status'] != 'halted' else 'beyond 32768 positions'
        return row
    if a.no_run:
        return row
    if a.spec:
        return run_spec_one(vm, A, e, a, policy, prompt, expected, row)
    ev = E.EvictVM(vm, policy=policy, mode=a.mode, every=a.every, monitor=not a.no_monitor,
                   log_sizes=True)
    if a.mutant:
        mutate(ev, a.mutant)
    ref_vm = E.EvictVM(vm, mode='off') if a.bitcheck else None
    t0 = time.perf_counter()
    limit = len(expected) + 70
    out, err, bitbad = [], None, None
    try:
        ev.reset(len(prompt))
        if ref_vm:
            ref_vm.reset(len(prompt))
        nxt = ev.prefill(prompt)
        if ref_vm:
            r = ref_vm.prefill(prompt)
        out.append(nxt)
        timeline = [(len(prompt), 0.0, 0)]
        while len(out) < limit and nxt != A.T_HALT:
            if len(out) % 1000 == 0:
                timeline.append((len(prompt) + len(out), time.perf_counter() - t0,
                                 sum(ev.live(k) * (ev.K[k].shape[2] + ev.V[k].shape[2]) for k in ev.K)))
            nxt = ev.forward([nxt])
            if ref_vm:
                r = ref_vm.forward([out[-1]])
                if bitbad is None and not torch.equal(ev.last_x, ref_vm.last_x):
                    bitbad = len(out)
            out.append(nxt)
    except E.EvictionMonitorError as exc:
        err = str(exc)
        timeline = locals().get('timeline', [])
    dt = time.perf_counter() - t0
    bad = FQ.first_diff(out, expected) if err is None else len(out)
    sizes = ev.stats['sizes']
    final = {k: ev.live(k) for k in ev.K}
    full = len(prompt) + len(out)
    dims = {f'{k[0]},{k[1]}': ev.K[k].shape[2] + ev.V[k].shape[2] for k in ev.K}
    live_floats = sum(final[k] * (ev.K[k].shape[2] + ev.V[k].shape[2]) for k in ev.K)
    full_floats = sum(full * (ev.K[k].shape[2] + ev.V[k].shape[2]) for k in ev.K)
    row.update(emitted=len(out), exact=(bad is None and err is None), first_bad_token=bad, monitor_error=err,
               bitcheck_first_diff=bitbad if a.bitcheck else 'not run', seconds=dt,
               tokens_per_s=len(out) / dt if dt else None, evictions=ev.stats['evictions'],
               dropped=ev.stats['dropped'], final_positions=full,
               final_live={f'{k[0]},{k[1]}': final[k] for k in ev.K},
               cache_floats_live=int(live_floats), cache_floats_plain=int(full_floats),
               size_trace=[(t, sum(v[k] * dims[k] for k in v)) for t, v in sizes[::max(1, len(sizes) // 40)]],
               timeline=timeline)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default=None, choices=[None, 'battery', 'corpus88', 'corpus1096'])
    ap.add_argument('--specs', nargs='*', default=[])
    ap.add_argument('--ids', nargs='*', default=[])
    ap.add_argument('--mode', default='drop', choices=['drop', 'mask', 'off'])
    ap.add_argument('--every', type=int, default=120)
    ap.add_argument('--policy', type=Path, default=E.DEFAULT_POLICY)
    ap.add_argument('--bitcheck', action='store_true')
    ap.add_argument('--mutant', default=None, choices=[None, 'age70', 'keys0', 'nopair'])
    ap.add_argument('--no-monitor', action='store_true')
    ap.add_argument('--max-steps', type=int, default=10000)
    ap.add_argument('--max-tokens', type=int, default=0)
    ap.add_argument('--min-tokens', type=int, default=0)
    ap.add_argument('--shard', type=int, nargs=2, default=[0, 1])
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--output', type=Path)
    ap.add_argument('--no-run', action='store_true', help='list only')
    ap.add_argument('--longrun', action='store_true', help='compose with frame-selection compaction')
    ap.add_argument('--compact-tokens', type=int, default=9000)
    ap.add_argument('--compact-every', type=int, default=0)
    ap.add_argument('--min-total', type=int, default=0, help='only programs with prompt+trace > this')
    ap.add_argument('--npz', type=Path, default=FQ.NPZ, help='sparse export (policy must be built for it)')
    ap.add_argument('--spec', action='store_true', help='compose with sound speculation (spec_evict_qwen05b)')
    ap.add_argument('--S', type=int, default=140)
    ap.add_argument('--bench-plain', action='store_true', help='--spec: also run the plain evicting loop')
    ap.add_argument('--adversarial', action='store_true', help='--spec: also run 7 wrong drafts')
    ap.add_argument('--linear', default=None, choices=[None, 'csr', 'dense'])
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    A, V = FQ.load_A()
    vm = FQ.LeanVM(npz=a.npz, device=a.device, linear=a.linear or ('dense' if a.device.startswith('cuda') else 'csr'))
    ents = []
    if a.set:
        ents = FQ.entries_for(V, a.set, A)
    from c4_min import run_v2_program_gate as G
    for s in a.specs:
        ents.append(dict(id=s, desc=s, code=G.program(s, A, V)))
    if a.ids:
        ents = [e for e in ents if str(e['id']) in set(a.ids)]
    if a.min_total:
        ents = [e for e in ents if (lambda d: len(d[0]) + len(d[1]))(FQ.draft(A, V, e['code'], a.max_steps))
                > a.min_total]
    if a.max_tokens or a.min_tokens:
        keep = []
        for e in ents:
            n = 35 * len(FQ.draft(A, V, e['code'], a.max_steps)[2]['trace'])
            if (not a.max_tokens or n <= a.max_tokens) and n > a.min_tokens:
                keep.append(e)
        ents = keep
    ents = ents[a.shard[0]::a.shard[1]]
    rep = dict(config=dict(mode=a.mode, every=a.every, policy=str(a.policy), mutant=a.mutant, spec=a.spec, S=a.S,
                           npz=str(a.npz),
                           bitcheck=a.bitcheck, monitor=not a.no_monitor, device=a.device, threads=a.threads,
                           shard=a.shard),
               weights=vm.info, rows=[])
    t0 = time.time()
    for e in ents:
        row = run_one(vm, A, V, e, a, a.policy)
        rep['rows'].append(row)
        print(json.dumps({k: v for k, v in row.items() if k not in ('size_trace', 'final_live', 'timeline')}),
              flush=True)
        if a.output:
            a.output.parent.mkdir(parents=True, exist_ok=True)
            a.output.write_text(json.dumps(rep))
    rows = [r for r in rep['rows'] if 'skipped' not in r]
    for r in rows:
        r.setdefault('bitcheck_first_diff', 'not run')
    rep['summary'] = dict(programs=len(rows), exact=sum(r['exact'] for r in rows),
                          skipped=len(rep['rows']) - len(rows),
                          tokens=sum(r['emitted'] for r in rows),
                          seconds=sum(r['seconds'] for r in rows),
                          monitor_errors=sum(1 for r in rows if r['monitor_error']),
                          bitcheck_diffs=sum(1 for r in rows if isinstance(r['bitcheck_first_diff'], int)),
                          not_exact=[(r['id'], r['first_bad_token'], r['monitor_error']) for r in rows
                                     if not r['exact']],
                          wall=time.time() - t0)
    print(json.dumps(rep['summary']), flush=True)
    if a.output:
        a.output.write_text(json.dumps(rep))


if __name__ == '__main__':
    main()
