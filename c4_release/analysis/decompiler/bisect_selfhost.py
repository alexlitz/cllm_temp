#!/usr/bin/env python3
"""bisect_selfhost.py — localize the misdecompiled function in the selfhost
round-trip by splicing ORIGINAL source functions into the decompiled source
(all names adapted: orig function name -> fN, orig global name -> gN)."""
import sys, os, re, json
_R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (_R, os.path.join(_R, "src"), os.path.join(_R, "examples")):
    if p not in sys.path:
        sys.path.insert(0, p)
import compiler32 as C
from analysis.decompiler.roundtrip import compile_source_like_driver
from analysis.decompiler._trace_ref import ref_traced

SRC = open(os.path.join(_R, "examples/transpiler_m5/selfhost.c")).read()
STDLIB = open(os.path.join(_R, "src/stdlib/memory.c4")).read()
ALL = SRC + "\n" + STDLIB


def strip_comments(t):
    return re.sub(r'/\*.*?\*/', '', t, flags=re.S)


def orig_functions():
    """name -> source text of each top-level function (in order).  Functions
    are contiguous at top level, so function i's text spans from its match to
    the next match (braces inside string literals make depth-counting wrong)."""
    t = strip_comments(ALL)
    ms = list(re.finditer(r'\n(?:int|char)(?:[* ])*?(\w+)\s*\([^;]*?\)\s*\{', t))
    out = []
    for i, m in enumerate(ms):
        end = ms[i + 1].start() + 1 if i + 1 < len(ms) else len(t)
        out.append((m.group(1), t[m.start() + 1:end].strip() + "\n"))
    return out


def symbol_maps():
    """function entry->name, global addr->name from an instrumented compile."""
    comp = C.Compiler32()
    bc, data = comp.compile(ALL)
    entries = [i for i in range(len(bc)) if (int(bc[i]) & 0xFF) == 6]
    funcs = orig_functions()
    assert len(entries) == len(funcs), (len(entries), len(funcs))
    fmap = {e: n for e, (n, _) in zip(entries, funcs)}     # raw entry -> name
    gmap = {}
    for name, sym in comp.symbols.items():
        if sym.sclass == 'Glo':
            gmap[name] = sym.value
    return fmap, gmap, entries, funcs, bytes(data)


def build(fmap_r, gmap_name2addr, gdec, decomp_src):
    """rename maps for splicing ORIGINAL text into decompiled source."""
    f2f = {name: f"f{e}" for e, name in fmap_r.items()}
    a2g = {}
    for name, addr in gmap_name2addr.items():
        a2g[addr] = name
    g2g = {name: gdec[addr] for name, addr in gmap_name2addr.items()
           if addr in gdec}
    return f2f, g2g


def adapt(text, f2f, g2g):
    # order: longest names first to avoid prefix clobbers; keep `main` named
    m2 = {k: v for k, v in {**f2f, **g2g}.items() if k != 'main'}
    for m in sorted(m2, key=len, reverse=True):
        text = re.sub(r'\b%s\b' % re.escape(m), m2[m], text)
    return text


def run(src, argv, stdin):
    rc, rm, _ = compile_source_like_driver(src, argv)
    regs, mm, runner = ref_traced(rc, 3_000_000, stdin, rm)
    return bytes(runner.stdout), regs


def main():
    dec = open('/tmp/c4_decomp/selfhost.decompiled.c').read()
    fmap, gmap, entries, funcs, data = symbol_maps()
    # decompiled global names: parse the decompiled source's global decls
    gdec = {}
    for m in re.finditer(r'^int (g\d+); /\* @ 0x([0-9a-f]+) \*/$', dec, re.M):
        gdec[int(m.group(2), 16)] = m.group(1)
    f2f, g2g = build(fmap, gmap, gdec, dec)
    name2text = dict(funcs)
    tin = b'int main(){printf("hi");return 0;}\n'
    base_out, _ = run(dec, ['selfhost', 'in.c'], tin)
    # split decompiled source into functions by header
    parts = re.split(r'(?=^int (?:f\d+|main)\()', dec, flags=re.M)
    # find which fN each part is
    part_of = {}
    for part in parts:
        m = re.match(r'int (f\d+|main)\(', part)
        if m:
            part_of[m.group(1)] = part
    fmap_rev = {v: k for k, v in f2f.items()}      # fN -> orig name

    def hybrid(names):
        out = dec
        for n in names:
            fn = fmap_rev.get(n)
            if fn is None or fn not in name2text:
                continue
            repl = adapt(name2text[fn], f2f, g2g)
            out = out.replace(part_of[n], repl + "\n")
        return out

    # bisection over the fN functions
    import itertools
    fns = [k for k in part_of if k != 'main' and k in fmap_rev]
    # first: does replacing ALL fix it?
    all_src = hybrid(fns)
    out_all, _ = run(all_src, ['selfhost', 'in.c'], tin)
    orig_out, _ = run(SRC, ['selfhost', 'in.c'], tin)
    print('orig   :', orig_out[:40])
    print('decomp :', base_out[:40])
    print('all-fix:', out_all[:40])
    if out_all != orig_out:
        print('replacing all functions does NOT fix -> bug in globals/main shape')
        return
    lo = 0
    # bisect the smallest set: greedy: try each function alone first
    culprits = []
    for fn in fns:
        o, _ = run(hybrid([fn]), ['selfhost', 'in.c'], tin)
        if o == orig_out:
            culprits.append(fn)
            print('SOLE CULPRIT:', fn, '->', fmap_rev.get(fn))
    if not culprits:
        print('no single-function fix; interaction — trying cumulative')
        cur = []
        for fn in fns:
            o, _ = run(hybrid(cur + [fn]), ['selfhost', 'in.c'], tin)
            if o != base_out:
                cur.append(fn)
                print('needed so far:', [fmap_rev.get(x) for x in cur])


if __name__ == "__main__":
    main()
