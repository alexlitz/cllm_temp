"""Default loader byte-identity over the 1,096 corpus: package code before vs after the heap-pointer change.
*[draft — AI-written, pending review]*  docs/CLOSEOUT_2026_12_18.md §2.2.

For every corpus program (tests/test_suite_1000.generate_test_programs, 1,096 C sources) and each
package (fp64 c4-vm-minflop, fp32, mixed), hash
  * compiler32.compile_c(src) -> (code words, data bytes)       (what the frame-network corpus is built from,
                                                                  with abi.tag_syscalls: c4_min/run_corpus1096.py)
  * abi.tag_syscalls of those words                              (the instruction list)
  * api.compile_c(src) -> (code, mem_init)                       (the default loader)
  * api.reference_run_c(src) -> (stdout, exit)                   (default layout, reference VM, 2M steps)
under the OLD package tree (--old, e.g. a `git archive` of minflop-canonical) and the NEW one, and compares.

    python analysis/closeout/heap_ptr_default_identity.py --old /tmp/old --new <repo> --out X.json
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PKGS = {"fp64": ("c4-vm-minflop", "c4vm_minflop"), "fp32": ("c4-vm-minflop-fp32", "c4vm_minflop_fp32"),
        "mixed": ("c4-vm-minflop-mixed", "c4vm_minflop_mixed")}


def worker(root, pkg, out):
    d, mod = PKGS[pkg]
    sys.path.insert(0, str(Path(root) / "hf_release" / d))
    sys.path.insert(0, str(ROOT / "c4_release" / "tests"))
    C = __import__(mod + ".compiler32", fromlist=["x"])
    A = __import__(mod + ".abi", fromlist=["x"])
    api = __import__(mod + ".api", fromlist=["x"])
    assert str(Path(api.__file__).resolve()).startswith(str(Path(root).resolve())), api.__file__
    from test_suite_1000 import generate_test_programs
    progs = generate_test_programs()
    assert len(progs) == 1096
    H = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True, default=str).encode()).hexdigest()[:16]  # noqa
    rows = []
    for i, (src, exp, desc) in enumerate(progs):
        r = dict(i=i)
        try:
            w, data = C.compile_c(src, link_stdlib=True)
            r["c32"] = H([list(map(int, w)), list(map(int, data or []))])
            code = A.tag_syscalls([int(x) & 255 for x in w], [int(x) >> 8 for x in w], len(w))
            r["tag"] = H([(int(x.op), int(x.imm)) for x in code])
            code, mem = api.compile_c(src)
            r["api"] = H([[(int(x.op), int(x.imm)) for x in code], sorted(mem.items())])
            rr = api.reference_run_c(src, max_steps=2_000_000)
            r["ref"] = H([rr.stdout.hex(), rr.exit_code])
        except Exception as e:  # noqa
            r["error"] = repr(e)[:200]
        rows.append(r)
    Path(out).write_text(json.dumps(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", type=Path)
    ap.add_argument("--new", type=Path, default=ROOT)
    ap.add_argument("--pkg", nargs="+", default=list(PKGS))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--worker", nargs=3)
    a = ap.parse_args()
    if a.worker:
        worker(*a.worker)
        return 0
    rep = {}
    for p in a.pkg:
        res = {}
        for tag, root in (("old", a.old), ("new", a.new)):
            f = a.out.with_suffix(f".{p}.{tag}.tmp.json")
            subprocess.run([sys.executable, __file__, "--out", str(a.out), "--worker", str(root), p, str(f)],
                           check=True)
            res[tag] = json.loads(f.read_text())
            f.unlink()
        diff = [o["i"] for o, n in zip(res["old"], res["new"]) if o != n]
        errs = sum("error" in o for o in res["old"])
        rep[p] = dict(programs=len(res["new"]), identical=len(res["new"]) - len(diff), differing=diff[:20],
                      compile_or_run_errors_same_in_both=errs)
        print(p, json.dumps(rep[p]), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1))
    ok = all(v["identical"] == v["programs"] == 1096 for v in rep.values())
    print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ") +
          "default loader byte-identity, 1,096 corpus: " +
          "; ".join(f"{p} {v['identical']}/{v['programs']} identical (compile_c, tag_syscalls, api.compile_c, "
                    f"reference_run_c)" for p, v in rep.items()))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
