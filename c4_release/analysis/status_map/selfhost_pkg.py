"""Self-host gate for a shipped min-param package (the fp32 package's tests/test_selfhost.py,
parameterised by package): the machine compiles C with its own system-prompt compiler, the
bytecode must equal the host compiler's word for word (mod 2^32), and the machine-compiled
program must run to the expected exit code.

    python3 selfhost_pkg.py --pkg <dir> --module c4vm_minflop [--src oneliner|ifelse|loop]
"""
import argparse
import importlib
import os
import sys
import time

SRCS = {
    "oneliner": ("int main(){ return 6*7; }", 42),
    "ifelse": ("int main(){ int a; a = 5; if (a > 3) { a = a * 2; } else { a = a - 1; } return a; }", 10),
    "loop": ("int main(){ int i; int s; s = 0; i = 0; while (i < 10) { s = s + i; i = i + 1; } return s; }", 45),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--module", required=True)
    ap.add_argument("--src", default="oneliner")
    ap.add_argument("--max-steps", type=int, default=2_000_000)
    a = ap.parse_args()
    sys.path.insert(0, os.path.abspath(a.pkg))
    C = importlib.import_module(a.module + ".compiler32")
    api = importlib.import_module(a.module + ".api")
    src, want = SRCS[a.src]
    t0 = time.time()
    words, data, r = api.compile_on_machine(src, max_steps=a.max_steps)
    t1 = time.time()
    if not r.halted:
        print(f"PROOF_RESULT: REFUTED on-machine cc did not halt in {r.steps} steps ({a.src})")
        sys.exit(1)
    raw, _ = C.compile_c(api.link_stdlib(src), link_stdlib=False)
    m = [int(w) & 0xFFFFFFFF for w in words]
    h = [int(w) & 0xFFFFFFFF for w in raw]
    print(f"{a.src}: on-machine cc {r.steps} steps {t1 - t0:.0f}s; {len(m)} words machine, {len(h)} host")
    if m != h:
        k = next((i for i, (x, y) in enumerate(zip(m, h)) if x != y), min(len(m), len(h)))
        print(f"PROOF_RESULT: REFUTED {a.src}: machine bytecode differs from host at word {k}")
        sys.exit(1)
    rr = api.run_program([int(w) for w in words], [int(b) for b in data], max_steps=1_000_000)
    if not (rr.halted and rr.exit_code == want):
        print(f"PROOF_RESULT: REFUTED {a.src}: compiled program exit {rr.exit_code} != {want}")
        sys.exit(1)
    print(f"PROOF_RESULT: PROVEN self-host {a.src}: {r.steps} machine steps, bytecode == host "
          f"({len(m)} words mod 2^32), compiled program exits {want}; {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
