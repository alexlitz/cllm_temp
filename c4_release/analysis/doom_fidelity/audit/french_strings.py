#!/usr/bin/env python3
"""french_strings.py VANILLA_DIR OUT.json -- the value of every dstrings macro under -DFRENCH and
under the vanilla default (English), via gcc -E.  *[draft -- AI-written, pending review]*"""
import ast, json, re, subprocess, sys, tempfile
from pathlib import Path
v = Path(sys.argv[1])
names = sorted(set(re.findall(r"^#define\s+(\w+)\s+\S", (v / "d_french.h").read_text(encoding="latin-1"), re.M))
               & set(re.findall(r"^#define\s+(\w+)\s+\S", (v / "d_englsh.h").read_text(encoding="latin-1"), re.M)))
src = '#include "doomdef.h"\n#include "dstrings.h"\n' + "".join(f"@@{i}@@ {n}\n" for i, n in enumerate(names))
def expand(extra):
    with tempfile.NamedTemporaryFile("w", suffix=".c", dir=str(v), delete=False) as f:
        f.write(src); fn = f.name
    try:
        out = subprocess.run(["gcc", "-E", "-P", *extra, fn], capture_output=True, text=True, encoding="latin-1").stdout
    finally:
        Path(fn).unlink()
    vals = {}
    for m in re.finditer(r"@@(\d+)@@ (.*)", out):
        body = m.group(2).strip()
        lits = re.findall(r'"((?:[^"\\]|\\.)*)"', body)
        if lits and re.fullmatch(r'(\s*"(?:[^"\\]|\\.)*"\s*)+', body):
            vals[names[int(m.group(1))]] = "".join(cdecode(l) for l in lits)
    return vals
def cdecode(s):
    """C string-literal body -> str (latin-1 code points)."""
    out, i = [], 0
    simple = {"n": "\n", "t": "\t", "r": "\r", "0": "\0", "\\": "\\", '"': '"', "'": "'", "a": "\a", "b": "\b"}
    while i < len(s):
        c = s[i]
        if c != "\\":
            out.append(c); i += 1; continue
        d = s[i + 1]
        if d == "x":
            j = i + 2
            while j < len(s) and s[j] in "0123456789abcdefABCDEF": j += 1
            out.append(chr(int(s[i + 2:j], 16) & 255)); i = j
        elif d in "01234567":
            j = i + 1
            while j < len(s) and j < i + 4 and s[j] in "01234567": j += 1
            out.append(chr(int(s[i + 1:j], 8) & 255)); i = j
        else:
            out.append(simple.get(d, d)); i += 2
    return "".join(out)
fr, en = expand(["-DFRENCH"]), expand([])
pairs = {n: [fr[n], en[n]] for n in names if n in fr and n in en and fr[n] != en[n]}
json.dump(pairs, open(sys.argv[2], "w"), indent=0, ensure_ascii=False)
print(len(pairs), "macros differ between French and English")
