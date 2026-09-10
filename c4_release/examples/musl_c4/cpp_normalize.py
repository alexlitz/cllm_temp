"""Doom-safe cpp-output normalizer for the classic-c4 parser (does NOT touch
transpile.py or Doom).  Operates on POST-cpp .i text BEFORE transpile.py.

The classic-c4 front-end (src/compiler32.py, src/compiler.py) accepts a subset
of C90 that does NOT include: abstract-declarator prototypes (`int f(int*)`),
the `restrict`/`__restrict` qualifier, `__attribute__((...))`, or varargs
`...`.  `gcc -E` emits ~150 lines of such libc header prototypes ahead of the
real code.  These are declaration-only noise: the c4 compiler resolves calls
positionally / auto-stubs, so the prototypes can be dropped.  A function
DEFINITION (proto text immediately followed by `{`) is always kept.

This is exactly the declaration-handling a real c4 front-end would do; it is a
pre-pass, not a change to transpile.py, so Doom is untouched.
"""
import re
import sys


def _strip_attributes(src: str) -> str:
    out = []
    i, n = 0, len(src)
    while i < n:
        m = re.match(r'__attribute__\s*\(', src[i:])
        if m:
            j = i + m.end() - 1  # at first '('
            depth = 0
            while j < n:
                if src[j] == '(':
                    depth += 1
                elif src[j] == ')':
                    depth -= 1
                    if depth == 0:
                        j += 1
                        break
                j += 1
            i = j
            continue
        out.append(src[i])
        i += 1
    return "".join(out)


def normalize(src: str) -> str:
    src = re.sub(r'(?m)^\s*#.*$', '', src)          # cpp line-markers
    src = _strip_attributes(src)
    src = re.sub(r'\b__restrict\b', '', src)
    src = re.sub(r'\brestrict\b', '', src)
    # C99 qualifiers the classic-c4 parser lacks (task-hint: macro-strippable)
    src = re.sub(r'\b__inline__\b', '', src)
    src = re.sub(r'\b__inline\b', '', src)
    src = re.sub(r'\binline\b', '', src)
    src = re.sub(r'\b_Noreturn\b', '', src)
    src = re.sub(r'\b__volatile__\b', '', src)
    src = re.sub(r'\bvolatile\b', '', src)
    out = []
    depth = 0
    buf = ""
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c in '"\'':
            q = c
            buf += c
            i += 1
            while i < n:
                buf += src[i]
                if src[i] == '\\' and i + 1 < n:
                    buf += src[i + 1]
                    i += 2
                    continue
                if src[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == '{':
            if depth == 0:
                out.append(buf)   # function head TYPE name(params)
                buf = ""
                out.append('{')
            else:
                buf += c
            depth += 1
            i += 1
            continue
        if c == '}':
            depth -= 1
            buf += c
            if depth == 0:
                out.append(buf)
                buf = ""
            i += 1
            continue
        if c == ';' and depth == 0:
            stmt = buf.strip()
            is_proto = bool(re.search(r'[A-Za-z_]\w*\s*\(', stmt)) and '=' not in stmt
            if not is_proto:
                out.append(buf + ';')
            buf = ""
            i += 1
            continue
        buf += c
        i += 1
    out.append(buf)
    res = "".join(out)
    res = re.sub(r'\n{3,}', '\n\n', res)
    return res.strip() + "\n"


if __name__ == "__main__":
    sys.stdout.write(normalize(open(sys.argv[1]).read()))
