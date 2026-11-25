"""Tables for docs/SPEC_05B_EVERYWHERE.md, generated from the result JSONs (results/) and the queue's
done/ records.  python3 make_report.py > tables.md"""
import glob, json, os
from pathlib import Path

H = Path(__file__).resolve().parent
R = H / 'results'
Q = Path(os.path.expanduser('~/c4_runs/proof_queue/done'))
QL = Path(os.path.expanduser('~/c4_runs/spec05b_everywhere/localq/done'))
SHA = {'8306321d': 'v2', 'e7aad237': 'v3', '3528187f': 'v3v4b', '5bccf8bb': 'v1',
       'c188dc7f': 'v2 I/O', '61f0c8ad': 'v2 I/O tool', '4e34b665': 'v3v4b I/O', 'decd848c': 'v3v4b I/O tool', 'cffb9405': 'v3 I/O'}


def J(name):
    p = R / f'{name}.json'
    return json.loads(p.read_text()) if p.exists() else None


def f(x, n=0):
    return '—' if x is None else (f'{x:,.{n}f}')


def lanes_row(name):
    d = J(name)
    if d is None:
        return None
    w = d['weights']['state_dict_sha256'][:8]
    c = d['config']
    return (f"| {SHA.get(w, w)} `{w}` | {d['programs']} | **{d['exact']}/{d['programs']}** | {f(d['tokens'])} | "
            f"B={c['batch']} S={c['S']} rowblock={c['rowblock'] or 'off'} graph={c['graph']} | "
            f"{f(d['total_seconds'])} s | {f(d['tokens_per_s'])} | {f(d['steps_per_s'], 1)} |")


def main():
    print('### corpus1096 lanes (GPU)\n')
    print('| weights | programs | exact | tokens | config | wall | tok/s | VM steps/s |')
    print('|---|---|---|---|---|---|---|---|')
    for p in sorted(glob.glob(str(R / 'q05b_*_c1096_*.json'))):
        n = Path(p).stem
        if 'longrun' in n:
            continue
        r = lanes_row(n)
        if r:
            print(r + f' `{n}`')
    print('\n### DIV/MOD shape sweep, no rowblock (64 shortest DIV/MOD programs)\n')
    print('| weights | B×S | exact |')
    print('|---|---|---|')
    for p in sorted(glob.glob(str(R / 'q05b_*_divmod64_*.json'))):
        d = json.loads(Path(p).read_text())
        w = d['weights']['state_dict_sha256'][:8]
        c = d['config']
        print(f"| {SHA.get(w, w)} | {c['batch']}×{c['S']} | {d['exact']}/{d['programs']} |")
    print('\n### compaction (spec_longrun, GPU host engine B=1)\n')
    print('| weights | programs | exact | tokens | compactions | wall | tok/s |')
    print('|---|---|---|---|---|---|---|')
    for p in sorted(glob.glob(str(R / 'q05b_*longrun*.json'))):
        d = json.loads(Path(p).read_text())
        w = d['weights']['state_dict_sha256'][:8]
        print(f"| {SHA.get(w, w)} | {d['programs']} | **{d['exact']}/{d['programs']}** | {f(d['tokens'])} | "
              f"{d['compactions']} | {f(d['seconds'])} s | {f(d['tokens_per_s'])} | `{Path(p).stem}`")
    print('\n### GPU B=1 vs package run_ar / lean one-token loop (3 programs)\n')
    for p in sorted(glob.glob(str(R / 'q05b_*_3prog_*.json'))):
        d = json.loads(Path(p).read_text())
        w = d['weights']['state_dict_sha256'][:8]
        pk = d.get('plain_package_compare', {})
        ln = d.get('plain_lean_compare', {})
        pt = sum(r['plain_seconds'] for r in pk.get('rows', []))
        ptok = sum(r['tokens'] for r in pk.get('rows', []))
        print(f"* {SHA.get(w, w)}: spec {f(d['tokens'])} tokens in {f(d['total_seconds'], 1)} s = "
              f"**{f(d['tokens_per_s'])} tok/s**, {d['exact']}/{d['programs']} == reference; package run_ar "
              f"{f(ptok / pt if pt else None, 1)} tok/s ({f(pt)} s), spec == package {pk.get('identical')}/{pk.get('of')}; "
              f"lean graph-less one-token loop {f(ln.get('plain_tokens_per_s'), 1)} tok/s, spec == lean "
              f"{ln.get('identical')}/{ln.get('of')}")
    print('\n### queue jobs (TEST)\n')
    print('| job | where | verdict | wall | detail |')
    print('|---|---|---|---|---|')
    for p in sorted(list(Q.glob('spec05b-*.json')) + list(QL.glob('spec05b-*.json')), key=lambda p: p.name):
        d = json.loads(p.read_text())
        where = 'local' if 'localq' in str(p) else 'queue'
        print(f"| `{d['id']}` | {where} | {d['verdict']} | {f(d['wall_s'])} s | {d['detail'][:400]} |")


if __name__ == '__main__':
    main()
