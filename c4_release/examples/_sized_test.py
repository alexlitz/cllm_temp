"""Actually run the coreutils at a reasonable (~1 KB) input on the fp64-whole
GPU-fused path and print REAL timings + byte-exact-vs-gcc.  Measure-only."""
import os, sys, time
os.environ.setdefault("PYTHONHASHSEED", "0")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from examples.coreutils_fp64_gpu_fused import gpu_fused_verify_fp64
from examples.coreutils_on_minflop_cpu import gcc_run

def mk_lines(nbytes):
    ws = ["apple", "fig", "kiwi", "pear", "lime", "plum", "date", "pea", "corn", "rice"]
    out = []; tot = 0; i = 0
    while tot < nbytes:
        ln = ws[(i * 7) % len(ws)] + str((i * 13) % 97)
        out.append(ln); tot += len(ln) + 1; i += 1
    return ("\n".join(out) + "\n").encode()

def mk_dups(nbytes):
    ws = ["aaa", "aaa", "bbb", "ccc", "ccc", "ccc", "ddd"]
    out = []; tot = 0; i = 0
    while tot < nbytes:
        ln = ws[i % len(ws)]; out.append(ln); tot += len(ln) + 1; i += 1
    return ("\n".join(out) + "\n").encode()

def mk_colon(nbytes):
    out = []; tot = 0; i = 0
    while tot < nbytes:
        ln = "f%d:w%d:z%d" % (i % 50, (i * 3) % 50, (i * 7) % 50)
        out.append(ln); tot += len(ln) + 1; i += 1
    return ("\n".join(out) + "\n").encode()

SZ = 1024
TXT = mk_lines(SZ)
CASES = [
    ("wc",   ["wc"],                     TXT),
    ("rev",  ["rev"],                    TXT),
    ("sort", ["sort"],                   TXT),          # n log n mergesort now
    ("cut",  ["cut", "-f", "2", "-d", ":"], mk_colon(SZ)),
    ("head", ["head", "-n", "20"],       TXT),
    ("seq",  ["seq", "1", "200"],        b""),
    ("uniq", ["uniq"],                   mk_dups(SZ)),
    ("nl",   ["nl"],                     TXT),
    ("echo", ["echo"] + ["word%d" % i for i in range(40)], b""),
]

print("util   in_bytes  steps   forwards  warm_ms  us/step  ==gcc")
print("-" * 62)
for key, argv, stdin in CASES:
    util = argv[0]
    try:
        gcc = gcc_run(util, argv, stdin)
        g = gpu_fused_verify_fp64(util, argv, stdin, 16384, "cuda:0",
                                  max_steps=6000000, graphed=True)
        ok = (g["minflop_stdout"] == gcc) and g["all_matched"]
        inb = len(stdin) if stdin else sum(len(a) + 1 for a in argv[1:])
        print("%-6s %8d %7d %8d %8.2f %8.3f  %s" % (
            key, inb, g["n_steps"], g["forwards"],
            g["warm_wall_s"] * 1e3, g["warm_us_per_step"],
            "OK" if ok else "FAIL(%r vs %r)" % (g["minflop_stdout"][:20], gcc[:20])))
    except Exception as e:
        print("%-6s  ERROR: %r" % (key, e))
        import traceback; traceback.print_exc()

print()
print("sort scaling (n log n mergesort): bytes -> lines, steps, warm_ms")
print("-" * 62)
import math
for sz in (256, 1024, 4096):
    s = mk_lines(sz)
    nlines = s.count(b"\n")
    try:
        g = gpu_fused_verify_fp64("sort", ["sort"], s, 16384, "cuda:0",
                                  max_steps=20000000, graphed=True)
        gcc = gcc_run("sort", ["sort"], s)
        ok = (g["minflop_stdout"] == gcc) and g["all_matched"]
        spb = g["n_steps"] / max(nlines, 1)
        print("%5dB  lines=%4d  steps=%8d  steps/(n log2 n)=%6.1f  warm_ms=%7.2f  %s" % (
            sz, nlines, g["n_steps"],
            g["n_steps"] / max(nlines * math.log2(max(nlines, 2)), 1),
            g["warm_wall_s"] * 1e3, "OK" if ok else "FAIL"))
    except Exception as e:
        print("%5dB  ERROR %r" % (sz, e))
