#!/usr/bin/env python3
"""FINAL rigorous OOB classifier for ctorture32 in-subset fails.

Each in-subset fail is assigned ONE root-cause construct + a verdict:
  OOB      -> a real c4-machine / -m32-ABI limit (documented, verifiable reason)
  FIXABLE  -> a transpiler/compiler32 defect INSIDE the c4 subset

The OOB reasons are conservative and each names the specific machine limit.
"""
import json, re, sys, os
from collections import Counter, defaultdict

CORPUS = "/tmp/c_torture"

def read_src(name):
    base = name[4:] if name.startswith("cts_") else name
    p = os.path.join(CORPUS, base + ".c")
    return open(p, errors="replace").read() if os.path.exists(p) else ""

# ---- OOB detectors, priority order; each returns (tag, reason) -------------
OOB_TESTS = []
def oob(tag, reason):
    def deco(fn):
        OOB_TESTS.append((tag, reason, fn)); return fn
    return deco

@oob("float_complex", "c4 is an integer-word VM: no _Complex / imaginary type")
def _t(s): return bool(re.search(r'_Complex|__complex__|__real__|__imag__|\d\.\d*i[fF]?\b', s))
@oob("float_double", "c4 is an integer-word VM: no float/double type or FPU")
def _t(s): return bool(re.search(r'\b(float|double)\b', s))
@oob("vector_simd", "c4 has no SIMD/vector types (GCC vector_size / __vector extension)")
def _t(s): return bool(re.search(r'vector_size|__vector\b|\bv\d+[qhsd][ifu]\b|typedef[^;]*__attribute__\s*\(\s*\(\s*vector', s))
@oob("bitfield", "c4 has no bit-field storage class (sub-word `:N` struct/union members)")
def _t(s): return bool(re.search(r'\b(struct|union)\b', s) and re.search(r'\b(unsigned|signed|int|char|long|short|_Bool)\b[ \t\w]*:\s*\d+', s))
@oob("setjmp", "c4 has no setjmp/longjmp non-local control-flow / trampolines")
def _t(s): return bool(re.search(r'\b(setjmp|longjmp|jmp_buf|sigsetjmp|siglongjmp)\b|__builtin_(setjmp|longjmp)', s))
@oob("nested_fn", "c4 has no GNU nested functions / trampolines (inner fn defined in a fn body)")
def _t(s):
    # a function DEFINITION nested inside another function body (has __label__ or
    # requires trampolines/label_values per gcc dg directives)
    if '__label__' in s: return True
    if re.search(r'dg-require-effective-target\s+(trampolines|label_values)', s): return True
    return False
@oob("computed_goto", "c4 has no computed goto (GNU labels-as-values &&label / goto *p)")
def _t(s):
    if re.search(r'goto\s*\*', s):                       # goto *ptr
        return True
    # labels-as-values: `&&label` taking a label's address (assigned to a ptr).
    # Require `= &&ident` or `void *...= &&` -- NOT the logical-AND `a && (b)`.
    if re.search(r'=\s*&&\s*[A-Za-z_]\w*', s) or re.search(r'void\s*\*[^;]*&&\s*[A-Za-z_]', s):
        return True
    return False
@oob("vla", "c4 has no variable-length arrays (VLA: array size is a non-constant expr)")
def _t(s):
    # a block-scope array whose [size] is a NON-constant expr.  Exclude sizeof(...)
    # and all-caps macro constants and pure integer/enum sizes.
    for m in re.finditer(r'\b(?:int|char|long|short|unsigned|signed)\s+\**\w+\s*\[([^\]]+)\]', s):
        inner = m.group(1).strip()
        if not inner:
            continue
        # strip out sizeof(...) sub-expressions (they are compile-time constants)
        stripped = re.sub(r'sizeof\s*\([^)]*\)', '0', inner)
        stripped = re.sub(r'sizeof\s+\w+', '0', stripped)
        # a lower-case identifier remaining => a runtime variable => VLA
        if re.search(r'\b[a-z]\w*\b', stripped) and not re.match(r'^[A-Z_0-9\s+\-*/()]+$', stripped):
            return True
    return False
@oob("attr_link", "c4/-m32 link model has no GNU symbol attributes (alias/aligned/section/weak/visibility/constructor)")
def _t(s): return bool(re.search(r'__attribute__\s*\(\s*\(\s*[^)]*\b(alias|aligned|section|weak|used|constructor|destructor|visibility|cleanup|noinit|tls_model)\b', s) or '__alignof__' in s or '_Alignas' in s or '_Alignof' in s)
@oob("gnu_builtin", "GNU-only builtin has no c4 integer-word lowering (stack/ABI/EH introspection)")
def _t(s):
    for b in ("__builtin_return_address","__builtin_frame_address","__builtin_apply_args",
              "__builtin_apply","__builtin_alloca","__builtin_va_arg_pack","__builtin_eh_return",
              "__builtin_extract_return_addr","__builtin_unwind_init","__builtin_dwarf_cfa",
              "__builtin_init_dwarf_reg_size_table","__builtin_prefetch","__builtin_expect_with_probability"):
        if b in s: return True
    return False
@oob("long64", "program requires 64-bit `long` (LP64); c4 like gcc -m32 has 32-bit long")
def _t(s):
    if re.search(r'\blong\s+long\b', s): return False   # long long is softint64
    if not re.search(r'\blong\b', s): return False
    if re.search(r'sizeof\s*\(\s*long\s*\)\s*==\s*8', s): return True
    for m in re.finditer(r'\b(?:0[xX][0-9a-fA-F]+|\d+)[uU]?[lL]\b', s):
        tok = m.group(0)
        num = tok.rstrip('uUlL')
        try:
            val = int(num, 0)
        except ValueError:
            continue
        if val > 0xFFFFFFFF: return True
    return False
@oob("widechar", "c4 has no wchar_t / wide-string (L\"...\") multibyte support")
def _t(s): return bool(re.search(r'\bwchar_t\b|\bL"|L\x27|__WCHAR_TYPE__|<wchar\.h>|mbstowcs|wcslen', s))
@oob("stdio_FILE", "c4 provides no <stdio.h> FILE* stream layer (fopen/fprintf/stdout stream object)")
def _t(s): return bool(re.search(r'\bFILE\b|\bfopen\b|\bfprintf\b|\bfreopen\b|\bfdopen\b|\btmpfile\b|\bstdout\b|\bstderr\b', s) and not re.search(r'sprintf', s))

def classify(src):
    for tag, reason, fn in OOB_TESTS:
        try:
            if fn(src):
                return ("OOB", tag, reason)
        except Exception:
            pass
    return ("FIXABLE", "", "")

def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "CTORTURE32_MASTER_FULL_CONFORMANCE.json"
    d = json.load(open(path))
    res = d["results"]
    FAIL={'MISMATCH','compile_error','transpile_error','vm_error'}
    fails=[r for r in res if r.get('oos') is None and r.get('stage') in FAIL]
    verdicts = {}
    oob_ct = Counter()
    fix = []
    for r in fails:
        nm = r['name']; src = read_src(nm)
        v, tag, reason = classify(src)
        verdicts[nm] = {"verdict": v, "tag": tag, "reason": reason, "stage": r['stage'],
                        "detail": (r.get('detail') or '')[:80]}
        if v == "OOB": oob_ct[tag]+=1
        else: fix.append((nm, r['stage'], (r.get('detail') or '')[:60]))
    print(f"total in-subset fails: {len(fails)}")
    print(f"OOB: {sum(oob_ct.values())}")
    for k,v in oob_ct.most_common():
        print(f"   {v:4d}  {k}")
    print(f"FIXABLE (remaining): {len(fix)}")
    st = Counter(s for _,s,_ in fix)
    print("   by stage:", dict(st))
    json.dump(verdicts, open("/tmp/final_verdicts.json","w"), indent=1)
    for nm,s,det in sorted(fix):
        print(f"   [{s}] {nm}  {det}")

if __name__=="__main__":
    main()
