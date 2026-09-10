#!/usr/bin/env python3
"""Run the REAL compiler32 against the REAL sbase `cat` closure (cat.c + the
libutil objects it links) and report the transpiler frontier, same method as
probe_musl_frontier.py."""
import os, re, sys
REPO = "/home/alexlitz/Documents/misc/c4_release/.wt-musl-c4/c4_release"
SBASE = os.path.join(REPO, "third_party", "sbase")
sys.path.insert(0, os.path.join(REPO, "src"))
import compiler32 as C

# real sbase `cat` link closure: cat.o + libutil objects it references
# (concat, eprintf/weprintf, enprintf, ARGBEGIN uses argv0 from libutil).
CAT_CLOSURE = [
    "cat.c",
    "libutil/concat.c",
    "libutil/eprintf.c",
    "arg.h",         # header: ARGBEGIN/ARGEND macro machinery
    "util.h",
]

CONSTRUCTS = {
    "#include": re.compile(r'^\s*#\s*include', re.M),
    "#if/#define/macro": re.compile(r'^\s*#\s*(if|ifdef|ifndef|define|elif|else|endif|undef)', re.M),
    "ARGBEGIN/ARGEND macro": re.compile(r'\bARG(BEGIN|END|C|F|NUM)\b'),
    "struct": re.compile(r'\bstruct\b'),
    "typedef": re.compile(r'\btypedef\b'),
    "size_t/ssize_t": re.compile(r'\b[sS]?size_t\b'),
    "unsigned": re.compile(r'\bunsigned\b'),
    "long": re.compile(r'\blong\b'),
    "void keyword": re.compile(r'\bvoid\b'),
    "static": re.compile(r'\bstatic\b'),
    "const": re.compile(r'\bconst\b'),
    "for loop": re.compile(r'\bfor\s*\('),
    "switch": re.compile(r'\bswitch\b'),
    "varargs (va_/...)": re.compile(r'\bva_(arg|list|start|end)\b|\.\.\.'),
    "sizeof-on-type": re.compile(r'\bsizeof\s*\('),
}

def census(src):
    return {k: len(v.findall(src)) for k, v in CONSTRUCTS.items() if v.findall(src)}

print("=" * 90)
print("REAL compiler32 (c4-subset) vs REAL sbase `cat` closure")
print("=" * 90)
ok = 0; total = 0
for rel in CAT_CLOSURE:
    p = os.path.join(SBASE, rel)
    if not os.path.exists(p):
        print(f"  [missing] {rel}"); continue
    total += 1
    src = open(p).read(); cen = census(src)
    try:
        if rel.endswith(".h"):
            verdict = "HEADER (not a translation unit)"
        else:
            code, data = C.compile_c(src, link_stdlib=False)
            verdict = f"COMPILED ({len(code)} ops)"; ok += 1
    except SyntaxError as e:
        verdict = "SyntaxError: " + str(e)[:80]
    except Exception as e:
        verdict = type(e).__name__ + ": " + str(e)[:70]
    print(f"\n[{'OK' if verdict.startswith('COMPILED') else 'FAIL'}] {rel}")
    print(f"        verdict: {verdict}")
    if cen:
        print("        constructs: " + ", ".join(f"{k}×{n}" for k, n in sorted(cen.items(), key=lambda x:-x[1])))
print("\n" + "=" * 90)
print(f"RESULT: {ok}/{total-2} sbase cat .c translation units compile on c4-subset compiler32")
print("=" * 90)
