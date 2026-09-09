#!/usr/bin/env python3
"""Bucket the in-subset FAILS of a ctorture32 conformance JSON by CONSTRUCT.

For each in-subset fail, detect the C-language features present in the ORIGINAL
source (from /tmp/c_torture/NAME.c) that are candidate root causes, and combine
with the proximate harness error to assign a construct bucket + a
FIXABLE-vs-GENUINE-OOB hypothesis.

Usage: python3 analyze_fails.py CONFORMANCE.json [--corpus /tmp/c_torture]
"""
import json, re, sys, os
from collections import Counter, defaultdict

CORPUS = "/tmp/c_torture"

# ---- feature detectors over the ORIGINAL C source -------------------------
def features(src):
    f = set()
    # bit-fields:  `type name : N ;`  inside a struct/union
    if re.search(r':\s*\d+\s*[;,}]', src) and re.search(r'\b(struct|union)\b', src):
        # crude but effective: a colon-number inside a struct body
        if re.search(r'\b(unsigned|signed|int|char|long|short|_Bool)\b[^;{}]*:\s*\d+', src):
            f.add('bitfield')
    # K&R / old-style function definition: `foo(a, b) type a; type b; {`
    if re.search(r'\)\s*\n\s*(?:register\s+)?(?:unsigned\s+|signed\s+|struct\s+\w+\s+|union\s+\w+\s+|int|char|long|short|float|double|\w+)\s*\*?\s*\w+\s*;', src):
        # heuristic: an identifier-list param decl block between ) and {
        if re.search(r'\)\s*\n\s*\w', src):
            f.add('knr_params_maybe')
    # long long (64-bit)
    if re.search(r'\blong\s+long\b', src): f.add('longlong')
    # float/double
    if re.search(r'\b(float|double)\b', src): f.add('float')
    # plain `long` used as a 64-bit-expecting value (const > 2^32 or long arith)
    if re.search(r'\blong\b', src) and not re.search(r'\blong\s+long\b', src): f.add('long')
    # 64-bit-wide integer literal (needs 64-bit)
    if re.search(r'0x[0-9a-fA-F]{9,}', src) or re.search(r'\b\d{10,}[uUlL]*\b', src): f.add('wide_literal')
    # function pointer
    if re.search(r'\(\s*\*\s*\w*\s*\)\s*\(', src): f.add('fnptr')
    # varargs
    if re.search(r'\bva_(list|start|arg|end)\b', src) or re.search(r'\.\.\.', src): f.add('varargs')
    # struct/union passed or returned BY VALUE (function proto with struct/union type arg, no *)
    if re.search(r'\b(struct|union)\s+\w+\s+\w+\s*[,)]', src): f.add('struct_byval_maybe')
    # bare typedef-struct value:  `typedef struct {...} U;` then `U foo(U x)` etc -- detect typedef names
    # VLA:  `type name[expr]` where expr isn't a constant (has an identifier) at block scope
    # __builtin_*
    bi = re.findall(r'__builtin_\w+', src)
    if bi: f.add('builtin:' + ','.join(sorted(set(bi))[:3]))
    # GNU statement-expr ({ ... })
    if re.search(r'\(\s*\{', src): f.add('gnu_stmt_expr')
    # nested function definition
    # computed goto (&&label)
    if re.search(r'&&\s*\w+', src) and re.search(r'goto\s*\*', src): f.add('computed_goto')
    # labels-as-values
    if re.search(r'goto\s*\*', src): f.add('computed_goto')
    # setjmp/longjmp
    if re.search(r'\b(setjmp|longjmp|jmp_buf)\b', src): f.add('setjmp')
    # attribute
    if re.search(r'__attribute__', src): f.add('attribute')
    # complex/vector/SIMD
    if re.search(r'_Complex|__complex__|vector_size|__vector', src): f.add('complex_vector')
    # signal/SIGFPE
    if re.search(r'\b(signal|SIGFPE|SIGSEGV)\b', src): f.add('signal')
    # file io / stdout FILE*
    if re.search(r'\b(FILE|stdout|stderr|fopen|fprintf)\b', src): f.add('stdio_FILE')
    # wide char
    if re.search(r'\b(wchar_t|L"|L\')', src): f.add('widechar')
    # designated initializers (.field = / [idx] =)  -- C99
    if re.search(r'\.\w+\s*=', src) and re.search(r'=\s*\{', src): f.add('designated_init_maybe')
    if re.search(r'\[\s*\d+\s*\]\s*=', src): f.add('designated_init_array')
    # typedef used as type
    return f

def proximate(det, stage):
    if stage == 'MISMATCH':
        return 'MISMATCH'
    m = re.match(r'([A-Za-z_]\w*):\s*(.*)', det or '')
    if not m: return f'{stage}:?'
    et, msg = m.group(1), m.group(2)
    # normalize
    m2 = re.search(r'Expected (\d+), got (\d+)', msg)
    if m2:
        return f'{stage}:Expected {m2.group(1)} got {m2.group(2)}'
    m3 = re.search(r'Unexpected token: (\d+)', msg)
    if m3:
        return f'{stage}:Unexpected {m3.group(1)}'
    m4 = re.search(r'Undefined function: (\w+)', msg)
    if m4:
        return f'{stage}:Undef-fn {m4.group(1)}'
    m5 = re.search(r'Undefined: (\w+)', msg)
    if m5:
        return f'{stage}:Undefined-sym'
    if 'did not halt' in msg:
        return f'{stage}:no-halt'
    return f'{stage}:{et}:{msg[:40]}'

def main():
    path = sys.argv[1]
    d = json.load(open(path))
    res = d['results']
    FAIL={'MISMATCH','compile_error','transpile_error','vm_error'}
    fails=[r for r in res if r.get('oos') is None and r.get('stage') in FAIL]
    print(f'in-subset fails: {len(fails)}')
    rows=[]
    for r in fails:
        nm = r['name']
        base = nm[4:] if nm.startswith('cts_') else nm  # strip cts_
        cpath = os.path.join(CORPUS, base + '.c')
        src = open(cpath, errors='replace').read() if os.path.exists(cpath) else ''
        feat = features(src)
        prox = proximate(r.get('detail',''), r['stage'])
        rows.append((nm, r['stage'], prox, tuple(sorted(feat)), r.get('category','')))
    # bucket by (proximate, dominant-feature)
    def dom(feat):
        # pick the most-decisive feature
        order = ['bitfield','longlong','float','complex_vector','setjmp','computed_goto',
                 'builtin','signal','widechar','varargs','fnptr','knr_params_maybe',
                 'struct_byval_maybe','wide_literal','long','stdio_FILE','gnu_stmt_expr',
                 'attribute','designated_init_array','designated_init_maybe']
        for o in order:
            for ff in feat:
                if ff.startswith(o): return ff
        return feat[0] if feat else '(none)'
    bucket = Counter()
    detail_by_bucket = defaultdict(list)
    for nm, st, prox, feat, cat in rows:
        b = (prox, dom(feat))
        bucket[b]+=1
        detail_by_bucket[b].append(nm)
    print('\n=== BUCKETS (proximate-error, dominant-feature) ===')
    for (prox,feat),v in bucket.most_common(60):
        names = detail_by_bucket[(prox,feat)][:5]
        print(f'{v:4d}  [{prox}] x [{feat}]   e.g. {names}')
    # save rows
    out = [{'name':nm,'stage':st,'proximate':prox,'features':list(feat),'category':cat}
           for nm,st,prox,feat,cat in rows]
    json.dump(out, open('/tmp/fail_analysis.json','w'), indent=1)
    print('\nwrote /tmp/fail_analysis.json')

if __name__=='__main__':
    main()
