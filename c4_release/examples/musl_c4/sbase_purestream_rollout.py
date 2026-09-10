#!/usr/bin/env python3
r"""task #958 — roll out the REAL MIT sbase pure-stream coreutils on the MIN-FLOP
transformer, byte-exact, with GENUINE varargs printf (transpile.py lower_varargs).

Pipeline per util:
  gcc -E (musl c4 include tree) -> cpp_normalize.py -> transpile.py (VARARGS pass)
  -> src/compiler32.py (WORD=4) -> c4 bytecode -> min-flop Fp32LimbFullISAVM.

For each util we:
  1. compile the REAL sbase util (+ needed libutil deps) + a shared c4-subset libc
     (examples/musl_c4/c4_libc.c) + the genuine variadic stdio (c4_stdio.c) +
     the real sbase eprintf shape (EPRINTF_REAL).  Everything is transpiled in ONE
     link unit so the varargs pass sees the variadic DEFINITIONS and marshals the
     callers' variadic args.
  2. GATE A (compile proof): c4-VM stdout == native `gcc`-built sbase util.
  3. GATE B (min-flop): CPU Fp32LimbFullISAVM byte-exact — reg/mem L-inf==0 vs the
     pure reference AND stdout == that.  op64/op65 == 0.

Run:
  PYTHONHASHSEED=0 C4_VM_CACHE_DIR=/media/data/c4_musl_cache \
    python examples/musl_c4/sbase_purestream_rollout.py [--util echo] [--no-minflop]
"""
import argparse
import os
import re
import subprocess
import sys

REPO = "/home/alexlitz/Documents/misc/c4_release/.wt-sbase-rollout/c4_release"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get(
    "C4_ID_PORT", "/home/alexlitz/Documents/misc/c4_doom/id_port"))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "src"))
os.environ.setdefault("C4_VM_CACHE_DIR", "/media/data/c4_musl_cache")
os.environ.setdefault("PYTHONHASHSEED", "0")
# sbase pure-stream does NOT build Doom -> enable the correct switch-nested-loop
# `break` lowering (content-gated OFF for the Doom golden).  tail's taketail
# backward scan needs it.
os.environ.setdefault("C4_SWITCH_NESTED_LOOP_BREAK", "1")

import cpp_normalize as N
import transpile as T
import compiler32 as C
from c4_min import isa  # noqa
import examples.coreutils_on_minflop_cpu as CU

SBASE = REPO + "/third_party/sbase"
MUSL = REPO + "/third_party/musl"
_HERE = os.path.dirname(os.path.abspath(__file__))
_WORK = "/media/data/musl_c4_work"
os.makedirs(_WORK, exist_ok=True)


def cpp_sbase(path):
    # force-include our comma-free arg.h override ahead of the sbase headers (its
    # ARG_H__ guard suppresses the stock comma-operator EARGF/ARGF/ARGNUMF).
    cmd = ["gcc", "-E", "-std=c90", "-nostdinc", "-U__GNUC__", "-D_XOPEN_SOURCE=700",
           "-include", os.path.join(_HERE, "c4_arg.h"),
           "-I" + SBASE] + \
        ["-I" + MUSL + "/" + d for d in ["arch/c4", "arch/generic", "obj/src/internal",
                                         "src/include", "src/internal", "obj/include", "include"]] + \
        [path]
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


# ---- the real sbase eprintf.c varargs core (xvprintf -> vfprintf), argv0 prefix.
EPRINTF_REAL = r'''
char *argv0;

int xvprintf(char *fmt, int ap) {
    if (argv0 != 0) {
        if (strncmp(fmt, "usage", 5) != 0) {
            fprintf(2, "%s: ", argv0);
        }
    }
    vfprintf(2, fmt, ap);
    return 0;
}

void eprintf(char *fmt, ...) {
    int ap;
    va_start(ap, fmt);
    xvprintf(fmt, ap);
    va_end(ap);
    exit(1);
}

void enprintf(int status, char *fmt, ...) {
    int ap;
    va_start(ap, fmt);
    xvprintf(fmt, ap);
    va_end(ap);
    exit(status);
}

void weprintf(char *fmt, ...) {
    int ap;
    va_start(ap, fmt);
    xvprintf(fmt, ap);
    va_end(ap);
}
'''


# =========================================================================== #
# Per-util recipe: which sbase TUs to compile, argv, stdin, expected-note.
# `deps` are libutil sources joined into the same link unit (normalized).  The
# stream utils are exercised on the stdin path (no fopen) for the byte-exact
# gate; the c4-VM gate can use any input.
# =========================================================================== #
UTILS = {
    "echo": dict(src="echo.c", deps=["libutil/putword.c", "libutil/fshut.c"],
                 argv=["echo", "hello", "world"], stdin=b"",
                 stubs=["fflush"]),
    "wc": dict(src="wc.c", deps=["libutil/fshut.c"],
               argv=["wc", "-l"], stdin=b"a\nb\nc\n"),
    "head": dict(src="head.c", deps=["libutil/fshut.c"],
                 argv=["head", "-n", "2"], stdin=b"l1\nl2\nl3\nl4\n"),
    "rev": dict(src="rev.c", deps=["libutil/fshut.c"],
                argv=["rev"], stdin=b"abc\ndef\n"),
    "uniq": dict(src="uniq.c", deps=["libutil/fshut.c"], struct_line=True,
                 argv=["uniq"], stdin=b"a\na\nb\nb\nb\nc\n"),
    "cut": dict(src="cut.c", deps=["libutil/fshut.c", "libutil/unescape.c"],
                struct_line=True, range=True,
                argv=["cut", "-d", ":", "-f", "2"], stdin=b"a:b\n"),
    "nl": dict(src="nl.c", deps=["libutil/fshut.c"], struct_line=True,
               argv=["nl"], stdin=b"x\n"),
    "tail": dict(src="tail.c", deps=["libutil/fshut.c"], tail_fnptr=True,
                 argv=["tail", "-n", "2"], stdin=b"l1\nl2\nl3\nl4\n"),
    "tr": dict(src="tr.c", deps=["libutil/fshut.c", "libutil/unescape.c"],
               argv=["tr", "abc", "xyz"], stdin=b"cab\n"),
    # qsort tier
    "sort": dict(src="sort.c", deps=["libutil/fshut.c", "libutil/getlines.c",
                                     "libutil/linecmp.c", "libutil/unescape.c"],
                 argv=["sort"], stdin=b"pear\nfig\nkiwi\n"),
}


# c4-subset overrides that must be DEFINED (win over the sbase TU) — e.g. utils
# that reference rune/regex/soft-float we cannot lower are given a genuine
# ASCII/32-bit substitute here.  Documented per-util.
def _util_shims(name):
    shims = ""
    if name == "wc":
        # wc uses efgetrune/isspacerune/Runeerror (real UTF tables OOB).  Provide
        # an ASCII byte reader that returns one byte as the "rune" (rlen=1) and 0
        # at EOF — byte-exact for ASCII input (the -c/-l/-w counts).
        shims += r'''
int Runeerror;
int efgetrune(int *r, int fp, char *name) {
    char one[4]; int n;
    n = read(fp, one, 1);
    if (n <= 0) { *r = 0; return 0; }
    *r = one[0] & 255;
    return 1;
}
int isspacerune(int c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == 11; }
'''
    if name == "tr":
        # tr's rune I/O + class fnptr table.  ASCII substitute: efgetrune/efputrune
        # one byte; the class checks are unused for the simple set1/set2 map case.
        shims += r'''
int efgetrune(int *r, int fp, char *name) {
    char one[4]; int n;
    n = read(fp, one, 1);
    if (n <= 0) { *r = 0; return 0; }
    *r = one[0] & 255;
    return 1;
}
int efputrune(int *r, int fp, char *name) { __pc(*r); return 1; }
int utflen(char *s) { return strlen(s); }
int utftorunestr(char *s, int *r) {
    int i; i = 0; while (s[i] != 0) { r[i] = s[i] & 255; i = i + 1; } r[i] = 0; return i;
}
int fullrune(char *s, int n) { return 1; }
int islowerrune(int c) { return c >= 'a' && c <= 'z'; }
int isupperrune(int c) { return c >= 'A' && c <= 'Z'; }
int tolowerrune(int c) { if (c >= 'A' && c <= 'Z') return c + 32; return c; }
int toupperrune(int c) { if (c >= 'a' && c <= 'z') return c - 32; return c; }
'''
    if name == "cut":
        shims += r'''
int fullrune(char *s, int n) { return 1; }
'''
    return shims


def _split_stmt_commas(src):
    r"""Front-end pre-pass: rewrite the sbase argv-parse comma-OPERATOR statements
    (which the classic-c4 parser rejects; NOT a change to transpile.py) into plain
    statement sequences.  Only fires on the two idioms sbase uses at statement
    level:
      `argv0 = *argv, argv0 ? (argc--, argv++) : (void *)0;`
        -> `argv0 = *argv; if (argv0) { argc--; argv++; }`
      `argc--, argv++;`  ->  `argc--; argv++;`
    Comma operators inside `for(...)` update clauses are legal and untouched."""
    # the echo `argv0 = *argv, ... ? (argc--, argv++) : (void*)0;` idiom
    src = re.sub(
        r'argv0\s*=\s*\*argv\s*,\s*argv0\s*\?\s*\(\s*argc--\s*,\s*argv\+\+\s*\)\s*:\s*\([^)]*\)\s*0\s*;',
        'argv0 = *argv; if (argv0) { argc = argc - 1; argv = argv + 1; }', src)
    # standalone `argc--, argv++;`  (not inside a for-clause -> preceded by ; or })
    src = re.sub(r'(^|[;{}\n])(\s*)argc--\s*,\s*argv\+\+\s*;',
                 r'\1\2argc = argc - 1; argv = argv + 1;', src)
    # musl's stdio.h expands stdin/stdout/stderr to `(&__stdin_FILE)` etc (a FILE*
    # struct pointer).  Our FILE* model IS the integer fd, so map them to 0/1/2.
    src = src.replace("(&__stdin_FILE)", "0").replace("(&__stdout_FILE)", "1") \
             .replace("(&__stderr_FILE)", "2")
    src = re.sub(r'&\s*__stdin_FILE', '0', src)
    src = re.sub(r'&\s*__stdout_FILE', '1', src)
    src = re.sub(r'&\s*__stderr_FILE', '2', src)
    # HARD RULE #1 (min-flop): putchar/getchar must NOT emit op65/op64.  Route the
    # sbase `putchar(c)` calls to our __pc (PRTF one byte); `getchar()` is unused
    # by these stream utils (they read via read()/getline).  Word-boundary rewrite
    # avoids touching e.g. `fputc`.
    src = re.sub(r'\bputchar\b', '__pc', src)
    # multi-assignment comma statements `a = 0, b = 0, c = 0;` -> `a=0; b=0; c=0;`
    # (only the pure `lhs = rhs` sequence form; classic-c4 rejects the comma-op).
    # Non-consuming leading boundary so ADJACENT statements both match.
    src = re.sub(r'(?:(?<=[;{}\n])|^)([^;{}\n]*);',
                 lambda m: _multi_assign_stmt2(m), src)
    # 64-bit integer literals (LLONG_MAX / SIZE_MAX etc.) the c4 front-end can't
    # tokenise -> clamp to 32-bit signed max.  ALSO clamp 0xffffffff (SIZE_MAX
    # 32-bit): the c4 compare is SIGNED, so `MIN(2, 0xffffffff)` would pick
    # 0xffffffff(==-1) instead of 2 (tail's `-n` count).  These appear only as the
    # unused lo/hi bounds of our 32-bit estrtonum / as SIZE_MAX ceilings.
    # Documented OOB (true 64-bit / unsigned size_t).
    src = re.sub(r'0x[0-9a-fA-F]{9,}', '0x7fffffff', src)
    src = re.sub(r'\b0x[fF]{8}\b', '0x7fffffff', src)
    src = re.sub(r'\b\d{10,}\b', '2147483647', src)
    return src


def _split_top_level(s, sep):
    out, depth, buf = [], 0, ""
    for c in s:
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        if c == sep and depth == 0:
            out.append(buf); buf = ""
        else:
            buf += c
    out.append(buf)
    return out


def _multi_assign_stmt2(m):
    body = m.group(1)
    # only rewrite a balanced-paren statement body (never a for/while header, whose
    # first `;` sits inside parens -> unbalanced body here).
    if body.count('(') != body.count(')') or body.count('[') != body.count(']'):
        return m.group(0)
    segs = _split_top_level(body, ',')
    if len(segs) > 1 and all(('=' in s and '==' not in s and
                              '<=' not in s and '>=' not in s and '!=' not in s and
                              re.match(r'\s*[A-Za-z_]\w*\s*=', s))
                             for s in segs):
        return "; ".join(s.strip() for s in segs) + ";"
    return m.group(0)


_SLV_N = [0]


def _split_functions_simple(src):
    """Split into a list of (is_func, text) chunks at top-level `{...}` bodies.
    A function chunk is the run from the prior top-level boundary through its
    closing brace; everything else is a non-func chunk (globals/decls)."""
    chunks = []
    depth = 0
    start = 0
    i = 0
    n = len(src)
    body_open = -1
    while i < n:
        c = src[i]
        if c in '"\'':
            q = c
            i += 1
            while i < n:
                if src[i] == '\\':
                    i += 2
                    continue
                if src[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == '{':
            if depth == 0:
                body_open = i
            depth += 1
        elif c == '}':
            depth -= 1
            if depth == 0:
                chunks.append(src[start:i + 1])
                start = i + 1
                body_open = -1
        i += 1
    if start < n:
        chunks.append(src[start:])
    return chunks


def _uniqueify_struct_line_values(src):
    """Rename each function-local `struct line NAME;` value var to a unique name
    within that function's chunk, so a later global `&NAME` rewrite can't collide
    with an unrelated same-named var in another function."""
    # names that ALSO appear as a `char *NAME` local somewhere (collision set).
    charptr_names = set(re.findall(r'\bchar\s*\*\s*([A-Za-z_]\w*)\b', src))
    chunks = _split_functions_simple(src)
    out = []
    for ch in chunks:
        # only FUNCTION-BODY chunks (contain a top-level `{`) get local renames;
        # a file-scope `static struct line prevl;` lives in a non-body chunk and
        # is shared across functions -> must keep its name.
        if '{' not in ch:
            out.append(ch)
            continue
        brace = ch.index('{')
        body = ch[brace:]
        names = re.findall(r'\b(?:static\s+)?struct\s+line\s+([A-Za-z_]\w*)\s*;', body)
        for nm in names:
            if nm not in charptr_names:
                continue  # no collision -> keep the name (byte-identical)
            _SLV_N[0] += 1
            newnm = "__slv%d" % _SLV_N[0]
            ch = ch[:brace] + re.sub(r'\b' + re.escape(nm) + r'\b', newnm, ch[brace:])
        out.append(ch)
    return "".join(out)


def _lower_struct_line(src):
    r"""Lower sbase `struct line` (a fixed 2-word struct {char *data; size_t len;})
    to plain word-slot access, so the classic-c4 front-end (no struct/`->`/`.`
    support, and whose Doom-shaped struct pass mis-collapses this 2-field struct
    to one scalar) compiles it byte-exactly.

    Layout: slot0 = data (char* / word), slot1 = len (word).
      struct line *l    -> int *l        (l[0]=data, l[1]=len)
      struct line X;    -> int X[2];     (block; &X[0]==X)
      X->data / X.data  -> ((char *)(X)[0])   (as a char pointer, indexable)
      X->len  / X.len   -> (X)[1]
      &X.data / &X->data-> (X)            (address of the data slot == block base)
      X.data = V        -> (X)[0] = (int)(V)   (lvalue store, no cast)
    This is a self-contained front-end lowering (NOT a transpile.py change).
    """
    # 0a) PER-FUNCTION uniqueify a struct-line VALUE var whose name COLLIDES with a
    #     `char *NAME` local in another function (cut's parselist `char *s` vs
    #     cut()'s `struct line s`), so the later `&NAME` block-address rewrite is
    #     scope-safe.  Only collisions are renamed -> non-colliding utils (uniq)
    #     are byte-identical to before.
    src = _uniqueify_struct_line_values(src)
    # 0) declarations: `struct line *NAME` -> `int *NAME`; `struct line NAME;` /
    #    `static struct line NAME;` -> `int NAME[2];`.  Collect the VALUE-struct
    #    names so `&NAME` (passing the struct's address) becomes just `NAME`
    #    (after lowering + transpile, NAME is already a pointer to the 2-word
    #    block, so its address-of would wrongly take the pointer variable's addr).
    val_names = set(re.findall(r'\b(?:static\s+)?struct\s+line\s+([A-Za-z_]\w*)\s*;', src))
    src = re.sub(r'\bstruct\s+line\s*\*\s*', 'int *', src)
    src = re.sub(r'(\b(?:static\s+)?)struct\s+line\s+([A-Za-z_]\w*)\s*;',
                 r'\1int \2[2];', src)
    # 1) &X.data / &X->data / &X.len  (address of a slot).  &X.data / &X->data ==
    #    block base; &X.len == block+1.  Negative lookbehind for `&` so the `&&`
    #    logical-and is never eaten.  MUST run before the bare `&NAME` rule.
    src = re.sub(r'(?<![&])&\s*([A-Za-z_]\w*)\s*(?:->|\.)\s*data\b', r'(\1)', src)
    src = re.sub(r'(?<![&])&\s*([A-Za-z_]\w*)\s*(?:->|\.)\s*len\b', r'((\1)+1)', src)
    # bare `&NAME` for a struct-line VALUE var == the block pointer itself (NAME
    # after lowering is already a pointer to the 2-word block).  Not when followed
    # by `.`/`->` (already handled above).
    for vn in val_names:
        src = re.sub(r'(?<![&\w])&\s*' + re.escape(vn) + r'\b(?!\s*(?:\.|->))',
                     '(' + vn + ')', src)
    # 2) lvalue stores to .data/.len, incl COMPOUND assigns (`X.data += n`,
    #    `X.len -= n`, `X.data = ...`).  The slot is a bare word lvalue (no cast).
    src = re.sub(r'\b([A-Za-z_]\w*)\s*(?:->|\.)\s*data\s*([-+*/]?=)(?!=)',
                 r'(\1)[0] \2 ', src)
    src = re.sub(r'\b([A-Za-z_]\w*)\s*(?:->|\.)\s*len\s*([-+*/]?=)(?!=)',
                 r'(\1)[1] \2 ', src)
    # 3) rvalue reads:  X.data / X->data  -> ((char*)(X)[0]);  .len -> (X)[1]
    src = re.sub(r'\b([A-Za-z_]\w*)\s*(?:->|\.)\s*data\b', r'((char *)(\1)[0])', src)
    src = re.sub(r'\b([A-Za-z_]\w*)\s*(?:->|\.)\s*len\b', r'(\1)[1]', src)
    return src


def _lower_designated_array_init(src):
    r"""Lower a designated-initializer char/int array (unescape.c's
    `static const char escapes[256] = { ['"']='"', ['n']='\n', ... };`) — which
    the classic-c4 front-end can't parse — into a bare array decl + per-index
    assignments.  Runs on the util/dep source BEFORE transpile (transpile then
    hoists the assignments into c4_static_init).  Only fires on the `[K] = V`
    designated form."""
    hdr = re.compile(r'(\b(?:static\s+)?(?:const\s+)?(?:unsigned\s+)?'
                     r'(?:char|int)\s+)([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]\s*=\s*\{')
    out = []
    pos = 0
    for m in hdr.finditer(src):
        # find the matching closing brace
        j = m.end()
        depth = 1
        while j < len(src) and depth:
            if src[j] == '{':
                depth += 1
            elif src[j] == '}':
                depth -= 1
            j += 1
        body = src[m.end():j - 1]
        # only fire if the body uses designated `[...] = ...` entries
        if '[' not in body or '=' not in body:
            continue
        entries = _split_top_level(body, ',')
        assigns = []
        ok = True
        for e in entries:
            e = e.strip()
            if not e:
                continue
            dm = re.match(r'\[\s*(.+?)\s*\]\s*=\s*(.+)$', e, re.S)
            if not dm:
                ok = False
                break
            assigns.append("%s[%s] = %s;" % (m.group(2), dm.group(1), dm.group(2)))
        if not ok:
            continue
        # bare array decl + top-level index assignments (transpile hoists the
        # latter into c4_static_init so the table is genuinely initialized).
        decl = "%s%s[%s];\n" % (m.group(1), m.group(2), m.group(3))
        out.append(src[pos:m.start()])
        out.append(decl + "\n".join(assigns) + "\n")
        pos = j
    out.append(src[pos:])
    return "".join(out)


def _lower_tail_fnptr(src):
    r"""Lower tail.c's `int (*tail)(int, const char *, size_t) = taketail;` +
    `tail = dropinit;` + `tail(a,b,c)` to an EXPLICIT 2-way dispatch (tail is a
    tag: 0=taketail, 1=dropinit).  The classic-c4 compiler has no indirect call
    (`fp(...)` -> "Not a function"); this reproduces the exact runtime behavior
    for the two possible targets without a generic fn-pointer.  Self-contained
    front-end lowering (NOT a transpile.py change; this is the SAME shape the
    Doom __actions__ dispatcher uses, hand-applied for tail's 2 targets)."""
    src = re.sub(r'int\s*\(\s*\*\s*tail\s*\)\s*\([^)]*\)\s*=\s*taketail\s*;',
                 'int tail; tail = 0;', src)
    src = re.sub(r'\btail\s*=\s*dropinit\s*;', 'tail = 1;', src)
    # dispatch each `tail(A, B, C)` call
    src = re.sub(r'\btail\s*\(\s*([^;]+?)\s*\)(?=\s*[<)])',
                 r'(tail ? dropinit(\1) : taketail(\1))', src)
    return src


def _lower_range(src):
    r"""Lower cut's `Range` linked-list node (typedef struct Range {size_t min,max;
    struct Range *next;}) to 3-word slots.  Used only through pointers (->min/max/
    next) and `Range *` decls; `r++` on a Range* strides 3 words.  Self-contained
    front-end lowering; NOT a transpile.py change."""
    # drop the typedef/struct definition
    src = re.sub(r'typedef\s+struct\s+Range\s*\{[^}]*\}\s*Range\s*;', '', src, flags=re.S)
    # declarations `Range *NAME` / `struct Range *NAME` -> `int *NAME`
    src = re.sub(r'\b(?:struct\s+)?Range\s*\*\s*', 'int *', src)
    # sizeof(*r) / sizeof(**set) etc for a Range* -> 3 words.  cut allocates via
    # ereallocarray(.., n, sizeof(*r)); make the element size 3 words.
    src = re.sub(r'sizeof\s*\(\s*\*\s*r\s*\)', '(3 * sizeof(int))', src)
    # field access ->min/->max/->next  -> word slots 0/1/2
    src = re.sub(r'\b([A-Za-z_]\w*)\s*->\s*min\b', r'(\1)[0]', src)
    src = re.sub(r'\b([A-Za-z_]\w*)\s*->\s*max\b', r'(\1)[1]', src)
    src = re.sub(r'\b([A-Za-z_]\w*)\s*->\s*next\b', r'(\1)[2]', src)
    # `insert(r++)` : advance a Range* by 3 words.  Rewrite `r++` (as a full arg)
    # into a pre-advance sequence is hard inline; cut only does `insert(r++)`, so
    # lower it to `insert(r); r = r + 3;` at statement level.
    src = re.sub(r'\binsert\s*\(\s*r\+\+\s*\)\s*;', 'insert(r); r = r + 3;', src)
    return src


def _stub_sys_structs(src):
    r"""Stub system-struct LOCALS (`struct stat st1, st2;`) the c4 front-end can't
    size, as int scratch buffers.  Only reached on file-arg branches that our
    stdin-path byte-exact fixtures never execute (documented OOB: stat/fstat).
    struct line/range/keydef (the sbase data structs) are NOT touched here."""
    # erase the leaked `struct stat { ... };` definition first (brace-balanced),
    # then map the remaining `struct stat` type refs to int scratch.
    def _erase_def(s, tag):
        pat = "struct " + tag
        while True:
            i = s.find(pat)
            if i < 0:
                break
            j = s.find('{', i)
            # only a DEFINITION has a `{` before the next `;`
            semi = s.find(';', i)
            if j < 0 or (0 <= semi < j):
                break
            depth = 0
            k = j
            while k < len(s):
                if s[k] == '{':
                    depth += 1
                elif s[k] == '}':
                    depth -= 1
                    if depth == 0:
                        k += 1
                        break
                k += 1
            while k < len(s) and s[k] in ' \n\t':
                k += 1
            if k < len(s) and s[k] == ';':
                k += 1
            s = s[:i] + s[k:]
        return s
    src = _erase_def(src, "stat")
    src = re.sub(r'\bstruct\s+stat\b', 'int', src)   # `struct stat x;` -> `int x;`
    # stat-struct member reads (`st1.st_mode`, `st2.st_size`) live ONLY in tail's
    # unreached file branch -> collapse to the scalar int placeholder so they
    # parse (documented OOB: fstat/stat).
    src = re.sub(r'\b([A-Za-z_]\w*)\s*\.\s*st_[a-z]+\b', r'(\1)', src)
    # regex_t (nl's -p type; the DEFAULT type=n/t/n never runs regexec) -> int
    # scratch.  `regex_t preg[3];` -> `int preg[3];`.  Documented OOB (regex).
    src = re.sub(r'\bregex_t\b', 'int', src)
    # `char NAME[N] = "str";` (string-initialized char array; classic-c4 lacks it)
    # -> `char *NAME = "str";` (pointer to the literal).  nl's default format
    # "%*ld" is read-only on the default path; the -n branch that rewrites it in
    # place is unused by the byte-exact fixture (documented).
    src = re.sub(r'\bchar\s+([A-Za-z_]\w*)\s*\[\s*\d*\s*\]\s*=\s*("(?:[^"\\]|\\.)*")',
                 r'char *\1 = \2', src)
    return src


def build_util(name, argv=None):
    rec = UTILS[name]
    argv = argv or rec["argv"]
    stdio_src = open(os.path.join(_HERE, "c4_stdio.c")).read()
    libc_src = open(os.path.join(_HERE, "c4_libc.c")).read()

    def _pre(text):
        text = _split_stmt_commas(N.normalize(text))
        text = _lower_designated_array_init(text)
        if rec.get("tail_fnptr"):
            text = _lower_tail_fnptr(text)
        if rec.get("range"):
            text = _lower_range(text)
        if rec.get("struct_line"):
            text = _lower_struct_line(text)
        return text

    parts = [stdio_src, EPRINTF_REAL, libc_src, _util_shims(name)]
    for dep in rec.get("deps", []):
        parts.append(_pre(cpp_sbase(SBASE + "/" + dep)))
    parts.append(_pre(cpp_sbase(SBASE + "/" + rec["src"])))
    raw = "\n".join(p for p in parts if p.strip())

    raw = _stub_sys_structs(raw)
    all_c = T.transpile(raw)
    # POST-transpile: transpile.py hoists file-scope multi-declarator inits into
    # c4_static_init() AS comma-operator assignment statements (`tc=0, tl=0, tw=0;`).
    # Split those into a plain sequence the classic-c4 parser accepts.
    all_c = re.sub(r'(?:(?<=[;{}\n])|^)([^;{}\n]*);',
                   lambda m: _multi_assign_stmt2(m), all_c)
    # transpile's header_macros can (re)introduce SIZE_MAX/LLONG_MAX literals AFTER
    # our pre-pass -> clamp the 64-bit + the SIZE_MAX(0xffffffff) forms here too
    # (the c4 compare is signed, so an unclamped 0xffffffff == -1 breaks the
    # `MIN(count, SIZE_MAX)` size ceilings).  Documented OOB (64-bit / unsigned).
    all_c = re.sub(r'0x[0-9a-fA-F]{9,}', '0x7fffffff', all_c)
    all_c = re.sub(r'\b0x[fF]{8}\b', '0x7fffffff', all_c)
    all_c = re.sub(r'\b\d{10,}\b', '2147483647', all_c)
    combined = all_c
    # rename the util's main -> __c4_user_main, install the argv-seeding driver.
    combined = re.sub(r'\bint\s+__c4_user_main', 'int __UM', combined)
    combined = re.sub(r'\bint\s+main\s*\(', 'int __c4_user_main(', combined, count=1)

    nm_decls = "".join('  char *nm%d;\n' % i for i in range(len(argv)))
    nm_sets = "".join('  nm%d = "%s";\n' % (i, a) for i, a in enumerate(argv))
    argv_c = "".join('  av[%d] = nm%d;\n' % (i, i) for i in range(len(argv)))
    combined += (
        "int main(){ int *av;\n" + nm_decls +
        "  c4_static_init();\n" + nm_sets +
        "  av = malloc(%d);\n" % (4 * (len(argv) + 1)) + argv_c +
        "  av[%d] = 0;\n" % len(argv) +
        "  return __c4_user_main(%d, av); }\n" % len(argv))

    # auto-stub the remaining cross-TU libc symbols not provided above.
    stubs_f, stubs_g, seen = [], [], set()
    src = combined
    pre = ""
    open(os.path.join(_WORK, "sbase_%s_raw.c" % name), "w").write(combined)
    for _ in range(600):
        pre = "".join("int %s;\n" % g for g in stubs_g) + \
              "".join("int %s(){return 0;}\n" % f for f in stubs_f)
        try:
            bc, data = C.compile_c(pre + src, link_stdlib=True)
            break
        except SyntaxError as e:
            s = str(e)
            mf = re.search(r"Undefined function: (\w+)", s)
            mg = re.search(r"Undefined: (\w+)", s)
            if mf and mf.group(1) not in seen:
                seen.add(mf.group(1)); stubs_f.append(mf.group(1)); continue
            if mg and mg.group(1) not in seen:
                seen.add(mg.group(1)); stubs_g.append(mg.group(1)); continue
            raise
    open(os.path.join(_WORK, "sbase_%s.c" % name), "w").write(pre + src)
    return bc, data, stubs_f, stubs_g, (pre + src)


def native_sbase(name, argv, stdin):
    """Build the real sbase util with host gcc (its own libutil) and run it."""
    exe = os.path.join(_WORK, "native_" + name)
    # Compile the util + the whole libutil (simplest: all libutil .c) against the
    # host system headers.  We only need stdout to match.
    libutil = [os.path.join(SBASE, "libutil", f) for f in os.listdir(os.path.join(SBASE, "libutil"))
               if f.endswith(".c")]
    libutf = [os.path.join(SBASE, "libutf", f) for f in os.listdir(os.path.join(SBASE, "libutf"))
              if f.endswith(".c")]
    cmd = ["gcc", "-static-libgcc", "-w", "-D_GNU_SOURCE", "-I" + SBASE,
           os.path.join(SBASE, name + ".c")] + libutil + libutf + ["-o", exe]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        # fall back: compile just the util + libutil, ignoring warnings; if it
        # still fails, surface the error.
        raise RuntimeError("native %s build failed:\n%s" % (name, r.stderr[-1500:]))
    p = subprocess.run([exe] + argv[1:], input=stdin, capture_output=True)
    return p.stdout


def _assert_varargs_lowered(combined, name):
    for tok in ("va_start", "va_end", "va_copy", "va_list"):
        assert not re.search(r"(?<![\w])" + tok + r"\b", combined), \
            "%s survived (%s)" % (tok, name)
    assert not re.search(r"(?<!__c4_)va_arg\b", combined), "bare va_arg survived (%s)" % name


def run_c4vm(bc, data, stdin, max_steps=4000000):
    ops = [int(w) & 0xFF for w in bc]
    imms = [int(w) >> 8 for w in bc]
    op64, op65 = ops.count(64), ops.count(65)
    code = CU.tag_syscalls(ops, imms, len(ops))
    mem = {CU.DATA_BASE + i: int(b) & 0xFF for i, b in enumerate(data or [])}
    _, _, run = CU.ref_trace_compiler_abi(code, max_steps, stdin, dict(mem))
    return bytes(run.stdout), op64, op65, code, mem


def run_minflop(code, mem, stdin, max_steps=4000000, B=1):
    vm = CU._build_limb(code, B, stdin, dict(mem))
    CU._run_to_halt(vm, max_steps, CU._sp_of_limb)
    out = bytes(vm.io.runner.stdout)
    limb_ax = CU._join32_int(vm.AXhi, vm.AXlo) & CU._MASK32
    limb_sp = CU._join32_int(vm.SPhi, vm.SPlo)
    limb_bp = CU._join32_int(vm.BPhi, vm.BPlo)
    # pure reference for reg/mem L-inf
    ref_regs, ref_mem, ref_runner = CU.ref_trace_compiler_abi(
        code, max_steps, stdin, dict(mem), sp_init=CU.STACK_TOP)
    reg_linf = max(abs(limb_ax - (ref_regs["ax"] & CU._MASK32)),
                   abs(limb_sp - ref_regs["sp"]), abs(limb_bp - ref_regs["bp"]))
    shim = CU.Fp32LimbFullISAVM._CAMemShim(vm)
    mem_linf = 0
    for addr in sorted(ref_mem.keys()):
        rv = ref_mem[addr] & CU._MASK32
        gv = shim.load_int(addr, 4)
        if gv != rv:
            mem_linf = max(mem_linf, abs(int(gv) - int(rv)))
    lanes_ok = all(bool((t == t[0]).all()) for t in
                   (vm.PChi, vm.PClo, vm.SPhi, vm.SPlo, vm.BPhi, vm.BPlo, vm.AXhi, vm.AXlo))
    import torch
    fp32_ok = all(t.dtype == torch.float32 for t in
                  (vm.PChi, vm.PClo, vm.SPhi, vm.SPlo, vm.BPhi, vm.BPlo, vm.AXhi, vm.AXlo))
    return out, reg_linf, mem_linf, lanes_ok, fp32_ok, bytes(ref_runner.stdout)


def _first_diff(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i, a[i], b[i]
    if len(a) != len(b):
        return n, (a[n] if n < len(a) else None), (b[n] if n < len(b) else None)
    return None


def do_util(name, do_minflop=True, verbose=True):
    rec = UTILS[name]
    argv, stdin = rec["argv"], rec["stdin"]
    row = dict(util=name, compiles=False, c4_eq_native=False, minflop_exact=False,
               op64=None, op65=None, stubs=[], note="")
    try:
        bc, data, stubs_f, stubs_g, combined = build_util(name, argv)
        _assert_varargs_lowered(combined, name)
        row["compiles"] = True
        row["stubs"] = stubs_f
    except Exception as e:
        import traceback
        row["note"] = "COMPILE FAIL: " + repr(e)[:200]
        if verbose:
            print("  [%s] COMPILE FAIL" % name)
            traceback.print_exc()
        return row

    nat = native_sbase(name, argv, stdin)
    c4, op64, op65, code, mem = run_c4vm(bc, data, stdin)
    row["op64"], row["op65"] = op64, op65
    row["c4_eq_native"] = (c4 == nat)
    if verbose:
        print("  [%s] compiled ops=%d op64=%d op65=%d autostub=%d" %
              (name, len(bc), op64, op65, len(stubs_f)))
        print("      native sbase: %r" % nat)
        print("      c4-VM       : %r" % c4)
    if c4 != nat:
        d = _first_diff(c4, nat)
        row["note"] = "c4!=native first-diff %r" % (d,)
        if verbose:
            print("      c4 != native first-diff:", d)
        return row

    if do_minflop:
        mf, reg_linf, mem_linf, lanes_ok, fp32_ok, ref = run_minflop(code, mem, stdin)
        row["reg_linf"], row["mem_linf"] = reg_linf, mem_linf
        exact = (mf == nat and mf == ref and reg_linf == 0 and mem_linf == 0
                 and lanes_ok and fp32_ok and op64 == 0 and op65 == 0)
        row["minflop_exact"] = exact
        if verbose:
            print("      min-flop    : %r  reg_linf=%d mem_linf=%d lanes=%s fp32=%s" %
                  (mf, reg_linf, mem_linf, lanes_ok, fp32_ok))
        if not exact and verbose:
            print("      min-flop MISMATCH first-diff:", _first_diff(mf, nat))
    else:
        row["minflop_exact"] = None
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--util", default=None)
    ap.add_argument("--no-minflop", action="store_true")
    ap.add_argument("--list", default=None, help="comma list of utils")
    a = ap.parse_args()

    if a.util:
        names = [a.util]
    elif a.list:
        names = a.list.split(",")
    else:
        names = list(UTILS.keys())

    rows = []
    for name in names:
        print("=== %s ===" % name, flush=True)
        rows.append(do_util(name, do_minflop=not a.no_minflop))

    print("\n%-8s %-9s %-16s %-15s %-8s %s" %
          ("util", "compiles", "c4==native", "minflop-exact", "op64/65", "stubs/note"))
    for r in rows:
        print("%-8s %-9s %-16s %-15s %-8s %s" %
              (r["util"], r["compiles"], r["c4_eq_native"], r["minflop_exact"],
               "%s/%s" % (r["op64"], r["op65"]), (r["note"] or "")[:60]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
