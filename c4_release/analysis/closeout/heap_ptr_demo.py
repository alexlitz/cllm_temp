"""The stdlib heap pointer inside a large data segment: a minimal program, default vs above_data loader.
*[draft — AI-written, pending review]*  docs/CLOSEOUT_2026_12_18.md §2.2.

The program's first string literal is 70,000 bytes, so the data segment (DATA_BASE = 0x10000) covers
0x20000, where the c4 stdlib's malloc starts by default (`__heap_ptr` = 0x20000). It mallocs 256 bytes,
fills them with 'Z', then hashes the literal's bytes 65,520 .. 65,775 (addresses 0x1FFF0 .. 0x200EF) and
prints the hash. gcc -m32 gives the ground truth. Under the default loader the malloc'd buffer lies on
the literal, so the hash differs; under layout="above_data" (the loader gives `__heap_ptr` its initial
value above the data segment and the stack) it must equal gcc.

Runs on each package's reference VM (plain Python c4 interpreter) and on each package's machine
(api.run_c: the fp64 / fp32-limb / mixed machine, stepped instruction by instruction). Neither is the
token-level frame network.

    python analysis/closeout/heap_ptr_demo.py --pkg fp64 fp32 mixed --machine --out X.json
"""
import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PKGS = {"fp64": ("c4-vm-minflop", "c4vm_minflop"), "fp32": ("c4-vm-minflop-fp32", "c4vm_minflop_fp32"),
        "mixed": ("c4-vm-minflop-mixed", "c4vm_minflop_mixed")}


def program(n=70000, seed=1):
    rnd = random.Random(seed)
    alpha = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXY0123456789"
    lit = "".join(rnd.choice(alpha) for _ in range(n))
    return ('int main() { char *s; char *b; int i; int h;\n'
            f'  s = "{lit}";\n'
            '  b = malloc(256); i = 0; while (i < 256) { b[i] = 90; i = i + 1; }\n'
            '  h = 0; i = 0; while (i < 256) { h = (h * 31 + s[65520 + i]) & 16777215; i = i + 1; }\n'
            '  printf("%d\\n", h); return 0; }\n')


def gcc(src):
    with tempfile.TemporaryDirectory() as d:
        c = Path(d) / "p.c"
        c.write_text("#include <stdio.h>\n#include <stdlib.h>\n" + src)
        subprocess.run(["gcc", "-m32", "-w", "-o", str(Path(d) / "p"), str(c)], check=True)
        return subprocess.run([str(Path(d) / "p")], capture_output=True).stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", nargs="+", default=["fp64"])
    ap.add_argument("--machine", action="store_true", help="also run each package's machine (api.run_c)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    src = program()
    want = gcc(src)
    rows = []
    for k in a.pkg:
        d, mod = PKGS[k]
        sys.path.insert(0, str(ROOT / "hf_release" / d))
        api = __import__(mod + ".api", fromlist=["api"])
        lay = api.loader_layout(src, "above_data")
        for runner in (["reference"] + (["machine"] if a.machine else [])):
            for layout in ("default", "above_data"):
                t = time.time()
                f = api.reference_run_c if runner == "reference" else api.run_c
                r = f(src, max_steps=2_000_000, layout=layout)
                row = dict(pkg=k, runner=runner, layout=layout, stdout=r.stdout.decode(), gcc=want.decode(),
                           equals_gcc=r.stdout == want, exit=r.exit_code, steps=r.steps, s=round(time.time() - t, 1))
                rows.append(row)
                print(json.dumps(row), flush=True)
        # control: the previous above_data loader (argv + MALC heap moved, __heap_ptr not preset)
        code, mem = api.compile_c(src, None, argv_base=lay["argv_base"])
        regs, _m, run = api.ref_trace_compiler_abi(code, 2_000_000, b"", mem, sp_init=api.STACK_TOP,
                                                   heap=lay["heap"])
        row = dict(pkg=k, runner="reference", layout="above_data_without_heap_ptr (control)",
                   stdout=bytes(run.stdout).decode(), gcc=want.decode(), equals_gcc=bytes(run.stdout) == want)
        rows.append(row)
        print(json.dumps(row), flush=True)
        sys.path.pop(0)
    rep = dict(heap_ptr=hex(lay["heap_ptr"]), rows=rows)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rep, indent=1))
    ok = all(r["equals_gcc"] == (r["layout"] == "above_data") for r in rows)   # controls must differ too
    print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ") +
          f"heap_ptr demo: above_data == gcc on {sum(r['layout'] == 'above_data' and r['equals_gcc'] for r in rows)}"
          f"/{sum(r['layout'] == 'above_data' for r in rows)} runs; default != gcc (the overlap) on "
          f"{sum(r['layout'] == 'default' and not r['equals_gcc'] for r in rows)}/{sum(r['layout'] == 'default' for r in rows)}; "
          f"old above_data without the heap pointer != gcc on "
          f"{sum(r['layout'].startswith('above_data_without') and not r['equals_gcc'] for r in rows)}"
          f"/{sum(r['layout'].startswith('above_data_without') for r in rows)}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
