"""Turn a result JSON of run_evict_gate / io05b_corpus / run_paged_emulation / run_selfhost_05b into
the proof queue's PROOF_RESULT line (TEST jobs).  Usage: qcheck.py KIND RESULT.json [label]"""
import json, sys

kind, path = sys.argv[1], sys.argv[2]
label = sys.argv[3] if len(sys.argv) > 3 else path
d = json.load(open(path))
if kind == 'evict':
    s = d['summary']
    rows = [r for r in d['rows'] if 'skipped' not in r]
    ok = s['programs'] > 0 and s['exact'] == s['programs'] and s['monitor_errors'] == 0
    extra = ''
    if rows and 'plain' in rows[0]:
        sp = sum(r['plain']['spec_equals_plain'] for r in rows)
        extra += f", {sp}/{len(rows)} spec == plain evicting loop"
        pt = sum(r['plain']['seconds'] for r in rows)
        extra += f", plain {s['tokens'] / pt:.1f} tok/s"
    if rows and 'adversarial' in rows[0]:
        n = sum(len(r['adversarial']) for r in rows)
        g = sum(v['output_equals_plain'] for r in rows for v in r['adversarial'].values())
        extra += f", adversarial {g}/{n} == plain"
    line = (f"{label}: {s['exact']}/{s['programs']} exact (every token vs reference), {s['tokens']} tokens, "
            f"spec {s['tokens'] / s['seconds']:.1f} tok/s{extra}; weights {d['weights']['state_dict_sha256'][:8]}, "
            f"mode {d['config']['mode']}, spec={d['config'].get('spec')}")
elif kind == 'evict_mutant':
    s = d['summary']
    ok = s['programs'] > 0 and s['exact'] < s['programs']
    line = (f"{label}: mis-evicting mutant {d['config']['mutant']} under speculation is caught: "
            f"{s['programs'] - s['exact']}/{s['programs']} programs leave the reference stream {s['not_exact']}")
elif kind == 'iocorpus':
    ok = d['programs'] > 0 and d['all_ok'] == d['programs']
    line = (f"{label}: {d['all_ok']}/{d['programs']} exact + empty stdout + no I/O token, {d['tokens']} tokens, "
            f"{d['tokens'] / d['seconds']:.1f} tok/s, weights {d['weights']['sha256'][:8]}, spec={d.get('spec')}")
elif kind == 'paged':
    rows = d['rows'] if 'rows' in d else [d]
    ok = bool(rows) and all(r['exact'] for r in rows) and all(r.get('gate', 'PASS') == 'PASS' for r in rows)
    line = f"{label}: " + '; '.join(f"{r['label']} exact={r['exact']} tokens={r['tokens']} "
                                     f"term={r['termination']} {r['tokens_per_second']} tok/s" for r in rows)
else:
    raise SystemExit(f'unknown kind {kind}')
print(f"PROOF_RESULT: {'PROVEN' if ok else 'REFUTED'} {line}")
sys.exit(0 if ok else 1)
