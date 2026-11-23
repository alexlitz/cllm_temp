"""Full 1,096-program corpus through a SHIPPED min-param package (exit code + stdout vs the
package's own reference interpreter and the corpus' expected value) — the same check as
the package logs ``tests/corpus_full_1096_run.log``.

    python3 corpus_pkg.py --pkg <package dir> --module c4vm_minflop [--limit N] [--shard i/n]

Prints one final ``PROOF_RESULT:`` line (PROVEN = every selected program passed,
REFUTED = first failing program, INCONCLUSIVE = a slice smaller than the full corpus
was requested and passed).  Also prints the sha256 of the package's code files so the
run can be tied to a package build.
"""
import argparse
import hashlib
import importlib
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))           # c4_release/
M32 = 0xFFFFFFFF


def code_hash(pkg_dir, module):
    h = hashlib.sha256()
    root = os.path.join(pkg_dir, module)
    for dp, dn, fn in sorted(os.walk(root)):
        dn[:] = sorted(d for d in dn if d != "__pycache__")
        for f in sorted(fn):
            if f.endswith((".py", ".c", ".c4", ".json")):
                p = os.path.join(dp, f)
                h.update(os.path.relpath(p, root).encode())
                h.update(open(p, "rb").read())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--module", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    pkg = os.path.abspath(a.pkg)
    sys.path.insert(0, pkg)
    sys.path.insert(0, os.path.join(REPO, "tests"))
    m = importlib.import_module(a.module)
    from test_suite_1000 import generate_test_programs
    progs = generate_test_programs()
    full = len(progs)
    i, n = (int(x) for x in a.shard.split("/"))
    sel = [(k, p) for k, p in enumerate(progs) if k % n == i]
    if a.limit:
        sel = sel[:a.limit]
    print(f"package {pkg} module {a.module} code_sha256 {code_hash(pkg, a.module)}", flush=True)
    print(f"corpus {full} programs; selected {len(sel)} (shard {a.shard}, limit {a.limit})", flush=True)
    t0 = time.time()
    ok = 0
    for j, (k, (src, expected, desc)) in enumerate(sel):
        r = m.run_c(src)
        ref = m.reference_run_c(src)
        exp = expected & M32
        good = r.halted and r.exit_code == exp == ref.exit_code and r.stdout == ref.stdout
        if not good:
            print(f"FAIL #{k} {desc}: machine={r.exit_code} halted={r.halted} ref={ref.exit_code} "
                  f"expected={exp} stdout_eq={r.stdout == ref.stdout}", flush=True)
            print(f"PROOF_RESULT: REFUTED program #{k} ({desc}) machine exit {r.exit_code} vs "
                  f"expected {exp} (ref {ref.exit_code}); {ok}/{j + 1} passed before it")
            sys.exit(1)
        ok += 1
        if (j + 1) % 50 == 0:
            print(f"{j + 1}/{len(sel)} ok ({time.time() - t0:.0f}s)", flush=True)
    wall = time.time() - t0
    if len(sel) == full:
        print(f"PROOF_RESULT: PROVEN full corpus {ok}/{full} exit+stdout exact vs reference; {wall:.0f}s")
        sys.exit(0)
    print(f"PROOF_RESULT: INCONCLUSIVE slice {ok}/{len(sel)} passed (shard {a.shard}, limit {a.limit}) "
          f"of {full}; {wall:.0f}s")
    sys.exit(3)


if __name__ == "__main__":
    main()
