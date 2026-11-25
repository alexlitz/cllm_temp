#!/usr/bin/env python3
"""Build the class tables from real forwards and compute the eviction rules (docs/KV_EVICTION_05B.md).

    python3 analysis/kv_evict_05b/analyze.py --programs default --out analysis/kv_evict_05b/results/policy.json
Writes the policy JSON consumed by c4_min/evict_qwen05b.py (tables + per-class bad-distance sets +
pair-rule margins) and prints a summary.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
os.environ.setdefault('PYTHONHASHSEED', '0')

import numpy as np
import torch

import capture as C
import dominance as Dm

ATTN_LAYERS = None


def program_set(name, A, V):
    from c4_min import run_v2_program_gate as G
    from c4_min import fast_qwen05b as FQ
    specs = []
    if name in ('default', 'wide'):
        specs += [f'base:{k}' for k in A._programs()]
        specs += ['src:loop_sum:3', 'src:loop_mix:2', 'asm:pshgap3']
    if name == 'wide':
        specs += [f'c88:{e["id"]}' for e in FQ.entries_for(V, 'corpus88', A)]
    out = []
    c88 = {str(e['id']): e for e in FQ.entries_for(V, 'corpus88', A)} if name == 'wide' else {}
    for s in specs:
        if s.startswith('c88:'):
            code = c88[s[4:]]['code']
        else:
            code = G.program(s, A, V)
        out.append((s, code))
    return out


def run_captures(vm, A, V, progs, max_steps, max_tokens):
    caps = []
    layers = [L for L, ly in enumerate(vm.layers) if len(ly['heads'])]
    for spec, code in progs:
        prompt, expected, ref = C.FQ.draft(A, V, code, max_steps)
        ids = prompt + expected[:-1]
        if len(ids) > max_tokens:
            ids = ids[:max_tokens]
        cap = C.capture(vm, ids, chunk=1024, want_layers=layers)
        n = len(ids) - len(prompt) + 1
        exact = bool((cap['argmax'][len(prompt) - 1:len(ids)] == np.array(expected[:n])).all())
        caps.append((spec, cap, len(prompt), exact, len(ids)))
    return caps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--programs', default='default', choices=['default', 'wide'])
    ap.add_argument('--max-steps', type=int, default=4096)
    ap.add_argument('--max-tokens', type=int, default=12000)
    ap.add_argument('--out', type=Path, default=HERE / 'results' / 'policy.json')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--gmax', type=int, default=4096)
    ap.add_argument('--save-tables', type=Path)
    ap.add_argument('--eps-rel', type=float, default=0.0)
    ap.add_argument('--eps-abs', type=float, default=0.0)
    ap.add_argument('--check', type=Path, default=None,
                    help='recompute everything and require equality with this policy file (proof mode)')
    ap.add_argument('--groups', nargs='*', default=None, help='only these "L,g" groups')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    Dm.EPS_REL, Dm.EPS_ABS = a.eps_rel, a.eps_abs
    t0 = time.time()
    A, V = C.FQ.load_A()
    vm = C.FQ.LeanVM()
    progs = program_set(a.programs, A, V)
    caps = run_captures(vm, A, V, progs, a.max_steps, a.max_tokens)
    print(f'captures: {len(caps)} programs, {sum(c[4] for c in caps)} tokens, '
          f'teacher-forced exact {sum(c[3] for c in caps)}/{len(caps)}, {time.time()-t0:.0f}s', flush=True)
    tabs = Dm.inflate_norms(Dm.build_tables(vm, [(c[1], c[2]) for c in caps]))
    del caps
    if a.save_tables:
        import pickle
        pickle.dump(tabs, open(a.save_tables, 'wb'))
    theta = Dm.inv_freq_f32()
    etab = Dm.table_error(theta)
    report = dict(weights=vm.info, programs=[p[0] for p in progs], T_REQ=Dm.T_REQ, A_MIN=Dm.A_MIN,
                  EPS_REL=Dm.EPS_REL, EPS_ABS=Dm.EPS_ABS,
                  HMAX=Dm.HMAX, etab=etab.tolist(), groups={})
    for (L, g), tb in sorted(tabs.items()):
        if a.groups is not None and f'{L},{g}' not in a.groups:
            continue
        t1 = time.time()
        bad, worst, tails, qbad = Dm.tail_rule(tb, theta, etab)
        if (L, g) == (22, 1):
            qbad22, bad22 = qbad, bad
        minage = Dm.min_age_table(bad)
        grp = dict(table=Dm.tables_to_json({(L, g): tb})[f'{L},{g}'],
                   prompt_heads=Dm.prompt_heads(tb), prompt_lb=Dm.PROMPT_LB,
                   bad=[np.nonzero(b)[0].astype(int).tolist() for b in bad],
                   worst_max=[float(w[Dm.A_MIN:].max()) for w in worst])
        summ = []
        for ci in range(len(tb.kclasses)):
            offs = sorted(o for o, s in tb.koff.items() if ci in s)
            b = np.nonzero(bad[ci][Dm.A_MIN:])[0] + Dm.A_MIN
            summ.append(dict(cls=ci, offsets=offs, nbad=int(len(b)), lastbad=int(b.max()) if len(b) else None,
                             minage_pk1000=int(minage[ci, 1000]), minage_pk20000=int(minage[ci, 20000])))
        grp['summary'] = summ
        report['groups'][f'{L},{g}'] = grp
        print(f'L{L}g{g} heads {tb.heads} kclasses {len(tb.kclasses)} ({time.time()-t1:.0f}s)', flush=True)
        for s in summ:
            print('   ', s, flush=True)
    # pair rules for the memory CAM group: sinks and store keys (non-content class vectors)
    tb = tabs.get((22, 1))
    if tb is not None and (a.groups is None or '22,1' in a.groups):
        pr = {}
        for a_ in range(len(tb.kclasses)):
            nb = np.nonzero(bad22[a_][Dm.A_MIN:])[0]
            if not len(nb):
                continue                                   # tail rule alone drops it at age A_MIN
            gmax = int(nb.max()) + Dm.A_MIN + 1
            # only same-class pairs: the runtime pairs an entry only with a newer entry of the same
            # content bucket (same decoded address, or no content at all for sinks), so the content
            # lanes cancel up to the charged difference; across classes they would not.
            for b_ in (a_,):
                m, cov = Dm.pair_rule(tb, theta, etab, a_, b_, qbad22, gmax)
                ok = np.nonzero(m[1:] >= Dm.T_REQ)[0]
                pr[f'{a_},{b_}'] = dict(margin=m[1:].tolist(), covered=bool(cov), gmax=gmax,
                                        first_ok=int(ok[0]) + 1 if len(ok) else None)
                print(f'pair L22g1 {a_}<-{b_}: gmax {gmax} covered {cov} first ok gap '
                      f'{pr[f"{a_},{b_}"]["first_ok"]}, margin@35 {m[35]:.1f} @70 {m[70]:.1f} @140 {m[140]:.1f}',
                      flush=True)
        report['pair_L22g1'] = pr
    if a.check is not None:
        return check(report, a.check, time.time() - t0)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report))
    print('wrote', a.out, f'{time.time()-t0:.0f}s')


def check(report, path, secs):
    raw = path.read_bytes()
    ref = json.loads(raw)
    sha = hashlib.sha256(raw).hexdigest()
    probs = []
    if ref['weights'] != report['weights']:
        probs.append('weights differ')
    for k in ('T_REQ', 'A_MIN', 'HMAX', 'programs', 'EPS_REL', 'EPS_ABS'):
        if ref.get(k, 0.0) != report[k]:
            probs.append(f'{k} differs')
    if set(ref['groups']) != set(report['groups']):
        probs.append('group set differs')
    ngroups = nclasses = 0
    for key, grp in report['groups'].items():
        r = ref['groups'].get(key)
        if r is None:
            continue
        ngroups += 1
        if r['table'] != grp['table']:
            probs.append(f'{key}: class tables differ')
        for ci, (b1, b2) in enumerate(zip(grp['bad'], r['bad'])):
            nclasses += 1
            # the policy may be MORE conservative (more bad distances), never less
            if not set(b1) <= set(b2):
                probs.append(f'{key} class {ci}: policy omits {len(set(b1) - set(b2))} bad distances')
    pr, rp = report.get('pair_L22g1', {}), ref.get('pair_L22g1', {})
    for ab, rec in rp.items():
        mine = pr.get(ab)
        if mine is None or (rec['covered'] and not mine['covered']) or rec['gmax'] != mine['gmax']:
            probs.append(f'pair {ab}: missing/coverage differs')
            continue
        m1, m2 = np.asarray(mine['margin']), np.asarray(rec['margin'])
        if not np.all(m2 <= m1):
            probs.append(f'pair {ab}: policy margin exceeds recomputed margin at {int(np.sum(m2 > m1))} gaps')
    if probs:
        print('PROOF_RESULT: REFUTED ' + '; '.join(probs)[:2000])
        return 1
    print(f'PROOF_RESULT: PROVEN policy {path.name} (sha256 {sha[:16]}) is implied by the real weights '
          f'{report["weights"]["state_dict_sha256"][:8]}: for all {ngroups} kv groups, {nclasses} key classes, every '
          f'query class of every output head, every relative distance 0..{Dm.HMAX}: each distance the policy treats '
          f'as droppable has fp32 score (any summation order of the cached lanes, table error measured + analytic '
          f'<=4ulp) >= {Dm.T_REQ} nats below the lower bound of the best entry of the query\'s own tail; pair-rule '
          f'margins (L22 memory CAM, {len(rp)} class pairs) never exceed the recomputed ones; class tables equal '
          f'(from real forwards of {len(report["programs"])} programs). Hypotheses checked at run time by the '
          f'runner monitors: every generated row key / every query lies in the class tables. ({secs:.0f}s)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
