"""(round 11) static check of evaluator v13's store-write guard (docs/FRAMES_DOOM_FAITHFUL.md §3.25).
*[draft -- AI-written, pending review]*

v13 launches a records chunk's store commit before the host has read the chunk's premise flags; the write is made inert
on the device by replacing the chunk's slot keys sk[0:NE] with INT32_MAX when the sticky abort flag is set.  Claims,
checked on the REAL sources (cuda/ht12.cu, gpu_frames12.py, gpu_frames13.py; nothing retyped):
  G1  k_commit (ht12.cu) performs no memory write before the statement `if (s > cmask) return;`, and `s` is sk[j] (the
      first executable statements: j, the bound test on j, s = sk[j], the cmask test) -- every write of the kernel is
      after that test;
  G2  the slot mask cmask is Ch.size(0) - 1 with Ch the chunk index of capacity cc (a power of two, gpu_frames12._run12:
      cc = smallest power of two >= 2 * NE) and v13 asserts cc - 1 < INT32_MAX before the masked fill -> an aborted
      chunk's every thread returns at the cmask test;
  G3  v13's masked fill targets exactly the commit's `sk` argument (cargs[0] of _ht_pend == b["sk"], the tensor passed as
      k_commit's sk) over [0, NE) with NE the commit's entry count (cargs[2] == NE);
  G4  the guard precedes the write: in V13Runner.commit_pending the masked fill is issued before super().commit_pending()
      (which launches the write, gpu_frames12.V12Runner.commit_pending), on the same stream (no stream argument).
Negative controls (--negative): a write moved before the cmask test, the fill after the write, the fill over the wrong
tensor -> each REFUTED by the same checker.
"""
import argparse
import ast
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def kernel_body(src, name):
    i = src.index(f"__global__ void {name}(")
    j = src.index("{", i)
    depth, k = 0, j
    while True:
        if src[k] == "{":
            depth += 1
        elif src[k] == "}":
            depth -= 1
            if depth == 0:
                return src[j + 1:k]
        k += 1


def g1(cu):
    body = kernel_body(cu, "k_commit")
    stmts = [s.strip() for s in re.sub(r"//[^\n]*", "", body).split(";")]
    allowed = [r"^const int64_t j = blockIdx\.x \* \(int64_t\)blockDim\.x \+ threadIdx\.x$",
               r"^if \(j >= NE\) return$",
               r"^const int32_t s = sk\[j\]$"]
    for k, s in enumerate(stmts):
        if s == "if (s > cmask) return":
            pre = stmts[:k]
            bad = [p for p in pre if not any(re.match(a, p) for a in allowed)]
            return (not bad and len(pre) == 3), dict(before_test=pre, unexpected=bad)
    return False, dict(error="no cmask test")


def g2(gf12, gf13):
    a = ("cc = 1" in gf12 and "while cc < 2 * max(NE, 1):" in gf12 and "cc <<= 1" in gf12
         and 'Ch = b["Ch"][:cc]' in gf12)
    b = "INT32_MAX = (1 << 31) - 1" in gf13 and "assert int(cargs[3].shape[0]) - 1 < INT32_MAX" in gf13
    return a and b, dict(capacity_rule=a, assert_present=b)


def _method(src, cls, name):
    t = ast.parse(src)
    for n in ast.walk(t):
        if isinstance(n, ast.ClassDef) and n.name == cls:
            for m in n.body:
                if isinstance(m, ast.FunctionDef) and m.name == name:
                    return ast.get_source_segment(src, m)
    return None


def g3(gf12, gf13):
    cargs = re.search(r'cargs = \(b\["sk"\], b\["ord"\], NE, Ch,', gf12) is not None
    pend = 'self._ht_pend = (cargs, NE)' in gf12
    cm = _method(gf13, "V13Runner", "commit_pending") or ""
    fill = re.search(r"cargs\[0\]\[:NE\]\.masked_fill_\(self\._abort13\[0\] != 0, INT32_MAX\)", cm) is not None
    unpack = "cargs, NE = hp" in cm and "hp = self._ht_pend" in cm
    return cargs and pend and fill and unpack, dict(cargs=cargs, pend=pend, fill=fill, unpack=unpack)


def g4(gf12, gf13):
    cm = _method(gf13, "V13Runner", "commit_pending") or ""
    i_fill = cm.find("masked_fill_")
    i_sup = cm.find("super().commit_pending()", i_fill if i_fill >= 0 else 0)
    first_sup = cm.find("super().commit_pending()")
    # the lazy branch: the fill comes before the (only) super() call that follows it; the early return for non-lazy
    # chunks is the call before (return super().commit_pending())
    lazy_ok = i_fill >= 0 and i_sup > i_fill and "return super().commit_pending()" in cm[:i_fill]
    c12 = _method(gf12, "V12Runner", "commit_pending") or ""
    w = c12.find("ext12().commit(0,")
    s12 = c12.find("super().commit_pending()")
    write_in_super = w > s12 >= 0
    no_stream = "torch.cuda.stream" not in cm
    return lazy_ok and write_in_super and no_stream, dict(fill_before_write=lazy_ok, write_after_v11_commit=write_in_super,
                                                          same_stream=no_stream, first_super=first_sup)


def check(cu, gf12, gf13):
    out = {}
    for name, fn, args in (("G1", g1, (cu,)), ("G2", g2, (gf12, gf13)), ("G3", g3, (gf12, gf13)), ("G4", g4, (gf12, gf13))):
        ok, info = fn(*args)
        out[name] = dict(ok=bool(ok), info=info)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--negative", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cu = (HERE / "cuda" / "ht12.cu").read_text()
    gf12 = (HERE / "gpu_frames12.py").read_text()
    gf13 = (HERE / "gpu_frames13.py").read_text()
    res = check(cu, gf12, gf13)
    ok = all(v["ok"] for v in res.values())
    neg = {}
    if a.negative:
        body = kernel_body(cu, "k_commit")
        mut1 = cu.replace(body, body.replace("    const int32_t s = sk[j];", "    Hn[0] = 0;\n    const int32_t s = sk[j];", 1))
        cm = _method(gf13, "V13Runner", "commit_pending")
        lines = cm.split("\n")
        fi = [i for i, l in enumerate(lines) if "masked_fill_" in l][0]
        si = [i for i, l in enumerate(lines) if l.strip() == "super().commit_pending()"][0]
        ind = lines[si][:len(lines[si]) - len(lines[si].lstrip())]
        fill = lines[fi].strip()
        moved = lines[:fi] + [lines[fi][:len(lines[fi]) - len(lines[fi].lstrip())] + "pass"] + lines[fi + 1:si + 1] + [
            ind + "if hp is not None and NE:", ind + "    " + fill] + lines[si + 1:]
        mut2 = gf13.replace(cm, "\n".join(moved))
        mut3 = gf13.replace("cargs[0][:NE].masked_fill_", "cargs[1][:NE].masked_fill_")
        for name, (c_, a_, b_) in dict(write_before_test=(mut1, gf12, gf13), fill_after_write=(cu, gf12, mut2),
                                       wrong_tensor=(cu, gf12, mut3)).items():
            r = check(c_, a_, b_)
            neg[name] = "REFUTED" if not all(v["ok"] for v in r.values()) else "NOT CAUGHT"
        ok = ok and all(v == "REFUTED" for v in neg.values())
    rep = dict(claims=res, negative=neg)
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep)[:2000])
    print("PROOF_RESULT:", "PROVEN" if ok else "REFUTED",
          "G1-G4 on the real sources" + (" ; negative controls refuted" if a.negative else ""))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
