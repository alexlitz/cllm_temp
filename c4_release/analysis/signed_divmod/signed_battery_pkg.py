"""Signed DIV/MOD battery on a min-param package (BATTERY, not a proof).

C programs of the form   a = A; b = B; printf("%d %d\\n", a / b, a % b);   (many pairs
per program) are run three ways and compared line by line:

  machine    the package's run_c (host-compiled c4 bytecode on the package machine),
  reference  the package's reference_run_c (plain Python c4 interpreter, signed DIV/MOD),
  gcc        gcc -m32 -O0 native build (C semantics) — pairs with b == 0 or INT_MIN / -1
             (undefined in C) are excluded from the gcc program and checked against the
             ISA definition instead (0, 0 and INT_MIN, 0).

Pairs: every combination of an edge set (0, +-1, +-2, +-3, +-7, +-255, +-256, +-65535,
+-65536, INT_MAX, INT_MIN, INT_MIN+1, ...) plus uniform/log-uniform random pairs of both
signs.  Also a negative control: the same programs on the UNSIGNED predecessor package
(fp64 v2 / fp32 v1) must disagree with gcc on negative operands.

    python3 signed_battery_pkg.py --pkg fp64 --random 400 --out res.json
"""
import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PKG = {"fp64": ("c4-vm-minflop-v3", "c4vm_minflop", "c4-vm-minflop-v2"),
       "fp32": ("c4-vm-minflop-fp32-v2", "c4vm_minflop_fp32", "c4-vm-minflop-fp32")}
M = 0xFFFFFFFF
IMIN = -2 ** 31


def lit(v):
    """c4-subset literal for a signed 32-bit value."""
    if v == IMIN:
        return "(0-2147483647-1)"
    return str(v) if v >= 0 else f"(0-{-v})"


def c_trunc(a, b):
    q = abs(a) // abs(b)
    q = -q if (a < 0) != (b < 0) else q
    return q, a - q * b


def edge_values():
    base = [0, 1, 2, 3, 7, 10, 255, 256, 65535, 65536, 2 ** 31 - 1, 2 ** 24, 12345678]
    vals = set(base) | {-v for v in base} | {IMIN, IMIN + 1}
    return sorted(vals)


def pairs(nrand, seed):
    ev = edge_values()
    ps = [(a, b) for a in ev for b in ev]
    rng = random.Random(seed)
    for _ in range(nrand):
        def r():
            k = rng.randrange(3)
            x = rng.getrandbits(32) if k == 0 else rng.getrandbits(rng.randrange(1, 32))
            x = x - 2 ** 32 if x >= 2 ** 31 else x
            return -x if (k and rng.random() < 0.5) else x
        ps.append((r(), r()))
    return ps


def program(ps):
    body = "".join(f"a = {lit(a)}; b = {lit(b)}; printf(\"%d %d\\n\", a / b, a % b);\n"
                   for a, b in ps)
    return "int main() { int a; int b;\n" + body + "return 0; }\n"


def gcc_lines(ps):
    src = "#include <stdio.h>\nint main(void){ volatile int a, b;\n" + "".join(
        f"a = {a if a != IMIN else '(-2147483647-1)'}; b = {b}; printf(\"%d %d\\n\", a / b, a % b);\n"
        for a, b in ps) + "return 0; }\n"
    with tempfile.TemporaryDirectory() as d:
        c, exe = os.path.join(d, "t.c"), os.path.join(d, "t")
        open(c, "w").write(src)
        subprocess.run(["gcc", "-m32", "-O0", "-w", "-o", exe, c], check=True,
                       stderr=subprocess.DEVNULL)
        out = subprocess.run([exe], check=True, capture_output=True).stdout
    return out.decode().splitlines()


def load(dirname, mod):
    sys.path.insert(0, os.path.join(ROOT, "hf_release", dirname))
    m = __import__(mod)
    sys.path.pop(0)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", choices=list(PKG), required=True)
    ap.add_argument("--random", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--per-program", type=int, default=120)
    ap.add_argument("--control", action="store_true", help="also run the unsigned predecessor")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    new_dir, mod, old_dir = PKG[a.pkg]
    pkg = load(new_dir, mod)
    ps = pairs(a.random, a.seed)
    t0 = time.time()
    res = dict(pkg=new_dir, pairs=len(ps), negative_operand_pairs=sum(x < 0 or y < 0 for x, y in ps),
               machine_eq_reference=0, gcc_checked=0, gcc_eq=0, isa_corner_checked=0, isa_corner_eq=0,
               programs=0, machine_steps=0, fails=[])
    for k in range(0, len(ps), a.per_program):
        chunk = ps[k:k + a.per_program]
        src = program(chunk)
        r = pkg.run_c(src, max_steps=10 ** 7)
        ref = pkg.reference_run_c(src, max_steps=10 ** 7)
        res["programs"] += 1
        res["machine_steps"] += r.steps
        ml, rl = r.stdout.decode().splitlines(), ref.stdout.decode().splitlines()
        defined = [(x, y) for x, y in chunk if y != 0 and not (x == IMIN and y == -1)]
        gl = iter(gcc_lines(defined))
        for j, (x, y) in enumerate(chunk):
            got = ml[j] if j < len(ml) else None
            want_ref = rl[j] if j < len(rl) else None
            res["machine_eq_reference"] += got == want_ref
            if y == 0 or (x == IMIN and y == -1):
                want = "0 0" if y == 0 else f"{IMIN} 0"
                res["isa_corner_checked"] += 1
                res["isa_corner_eq"] += got == want
            else:
                want = next(gl)
                q, rr = c_trunc(x, y)
                assert want == f"{q} {rr}", (x, y, want)
                res["gcc_checked"] += 1
                res["gcc_eq"] += got == want
            if got != want or got != want_ref:
                res["fails"].append(dict(a=x, b=y, machine=got, reference=want_ref, want=want))
        print(f"{k + len(chunk)}/{len(ps)} pairs, {len(res['fails'])} fails, {time.time() - t0:.0f}s",
              flush=True)
    if a.control:
        old = None
        for key in list(sys.modules):
            if key == mod or key.startswith(mod + "."):
                del sys.modules[key]
        old = load(old_dir, mod)
        neg = [(x, y) for x, y in ps if (x < 0 or y < 0) and y != 0 and not (x == IMIN and y == -1)]
        neg = neg[:a.per_program]
        r = old.run_c(program(neg), max_steps=10 ** 7)
        gl = gcc_lines(neg)
        ol = r.stdout.decode().splitlines()
        res["control_unsigned_pkg"] = old_dir
        res["control_pairs"] = len(neg)
        res["control_disagree_with_gcc"] = sum(1 for j in range(len(neg)) if j >= len(ol) or ol[j] != gl[j])
    res["wall_s"] = round(time.time() - t0, 1)
    ok = (not res["fails"] and res["machine_eq_reference"] == len(ps)
          and (not a.control or res["control_disagree_with_gcc"] > 0))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "fails"}, indent=1))
    print(f"PROOF_RESULT: {'PROVEN' if ok else 'REFUTED'} {new_dir} signed DIV/MOD battery: "
          f"{len(ps)} pairs ({res['negative_operand_pairs']} with a negative operand) machine == "
          f"reference {res['machine_eq_reference']}/{len(ps)}, == gcc -m32 {res['gcc_eq']}/"
          f"{res['gcc_checked']}, ISA corners (b=0, INT_MIN/-1) {res['isa_corner_eq']}/"
          f"{res['isa_corner_checked']}"
          + (f"; control {old_dir}: {res['control_disagree_with_gcc']}/{res['control_pairs']} "
             f"differ from gcc" if a.control else ""))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
