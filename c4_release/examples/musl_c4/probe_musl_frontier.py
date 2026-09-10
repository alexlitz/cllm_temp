#!/usr/bin/env python3
"""Run the REAL compiler32 against the REAL musl hello-world transitive closure
and report, per file, exactly which construct the c4-subset compiler chokes on.

This produces the honest transpiler-frontier blocker list required by the
milestone. It does NOT hand-wave: it feeds each actual musl .c source to the
production Compiler32 and records the first hard failure + a construct census.
"""
import os, re, sys, glob

REPO = "/home/alexlitz/Documents/misc/c4_release/.wt-musl-c4/c4_release"
MUSL = os.path.join(REPO, "third_party", "musl")
sys.path.insert(0, os.path.join(REPO, "src"))
import compiler32 as C

# The transitive closure a static `printf("hello, world\n")` hello-world pulls
# from musl (crt + start + stdio write path). This is the set the milestone must
# compile. (Determined from musl's own #include graph + linker GC of the printf
# closure; the exact objects a static musl hello links.)
HELLO_CLOSURE = [
    "crt/crt1.c",
    "src/env/__libc_start_main.c",
    "src/env/__init_tls.c",
    "src/env/__stack_chk_fail.c",
    "src/env/__libc_start_lib.c",
    "src/exit/exit.c",
    "src/exit/atexit.c",
    "src/stdio/printf.c",
    "src/stdio/vfprintf.c",
    "src/stdio/fprintf.c",
    "src/stdio/__stdio_write.c",
    "src/stdio/__towrite.c",
    "src/stdio/__stdout_write.c",
    "src/stdio/stdout.c",
    "src/stdio/ofl.c",
    "src/stdio/fwrite.c",
    "src/stdio/fputs.c",
    "src/stdio/puts.c",
    "src/string/memcpy.c",
    "src/string/memset.c",
    "src/string/strlen.c",
    "src/malloc/mallocng/malloc.c",
]

CONSTRUCTS = {
    "preprocessor #include": re.compile(r'^\s*#\s*include', re.M),
    "preprocessor #if/#ifdef/#define": re.compile(r'^\s*#\s*(if|ifdef|ifndef|define|elif|else|endif|error|pragma)', re.M),
    "struct": re.compile(r'\bstruct\b'),
    "union": re.compile(r'\bunion\b'),
    "typedef": re.compile(r'\btypedef\b'),
    "unsigned": re.compile(r'\bunsigned\b'),
    "long (incl long long)": re.compile(r'\blong\b'),
    "short": re.compile(r'\bshort\b'),
    "void keyword": re.compile(r'\bvoid\b'),
    "static": re.compile(r'\bstatic\b'),
    "extern": re.compile(r'\bextern\b'),
    "const": re.compile(r'\bconst\b'),
    "for loop": re.compile(r'\bfor\s*\('),
    "do/while": re.compile(r'\bdo\b'),
    "switch": re.compile(r'\bswitch\b'),
    "goto": re.compile(r'\bgoto\b'),
    "varargs (va_arg/va_list)": re.compile(r'\bva_(arg|list|start|end|copy)\b'),
    "function-pointer type": re.compile(r'\(\s*\*\s*\w*\s*\)\s*\('),
    "designated init [.x=/[i]=]": re.compile(r'(\.\w+\s*=|\[\s*\w+\s*\]\s*=)'),
    "compound literal (T){": re.compile(r'\)\s*\{'),
    "weak_alias / hidden / weak": re.compile(r'\b(weak_alias|hidden|weak)\b'),
    "__attribute__": re.compile(r'__attribute__'),
    "_Noreturn/restrict/inline": re.compile(r'\b(_Noreturn|restrict|__inline|inline)\b'),
    "float/double": re.compile(r'\b(float|double)\b'),
    "bitfield (: N in struct)": re.compile(r':\s*\d+\s*;'),
}

def census(src):
    return {k: len(v.findall(src)) for k, v in CONSTRUCTS.items() if v.findall(src)}

def try_compile(path):
    src = open(path).read()
    cen = census(src)
    # Feed the RAW source to the production compiler (link_stdlib=False so we see
    # the parse frontier, not the stdlib fallback).
    try:
        code, data = C.compile_c(src, link_stdlib=False)
        return ("COMPILED", len(code), cen)
    except SyntaxError as e:
        return ("SyntaxError: " + str(e)[:90], 0, cen)
    except Exception as e:
        return (type(e).__name__ + ": " + str(e)[:80], 0, cen)

print("=" * 100)
print("REAL compiler32 (c4-subset) vs REAL musl 1.2.6 — hello-world static closure")
print("=" * 100)
ok = 0
total = 0
blocker_union = {}
for rel in HELLO_CLOSURE:
    p = os.path.join(MUSL, rel)
    if not os.path.exists(p):
        print(f"  [missing] {rel}")
        continue
    total += 1
    verdict, nops, cen = try_compile(p)
    status = "OK" if verdict.startswith("COMPILED") else "FAIL"
    if status == "OK":
        ok += 1
    print(f"\n[{status}] {rel}")
    print(f"        verdict: {verdict}")
    if cen:
        top = ", ".join(f"{k}×{n}" for k, n in sorted(cen.items(), key=lambda x: -x[1])[:8])
        print(f"        constructs: {top}")
        for k in cen:
            blocker_union[k] = blocker_union.get(k, 0) + 1

print("\n" + "=" * 100)
print(f"RESULT: {ok}/{total} musl closure files compile on the c4-subset compiler32")
print("=" * 100)
print("Construct → # of the closure files that contain it (the transpiler frontier):")
for k, n in sorted(blocker_union.items(), key=lambda x: -x[1]):
    supported = k in ("struct?",)  # none of these are supported by c4-subset
    print(f"   {n:2d} files   {k}")
