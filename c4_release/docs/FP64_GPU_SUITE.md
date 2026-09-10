# The full byte-exact sbase coreutils suite on the fp64-whole GPU-fused path (task #966)

**Verdict: the complete pure-stream sbase suite runs BYTE-EXACT and INTERACTIVE
(sub-1 ms warm) on the fp64 WHOLE-VALUE GPU-fused + CUDA-graph datapath.** This
completes the interactive-coreutils arc opened by #965 (echo/wc): 10/10 utils pass the
full byte-exact gate (GPU-fused == CPU fp64-whole == gcc `-m32 -std=c90`), all matched,
register/write L-inf = 0, and every one warm-replays **under 1.1 ms** — an order of
magnitude inside the sub-10 ms interactive target.

Measured on an RTX A5000 (GPU 0), warm CUDA-graph replay, `--K 8192 --graph
--cross-check`, `PYTHONHASHSEED=0`, driver `examples/coreutils_fp64_gpu_fused.py`
(unchanged from #965), fp64-whole runtime `examples/clever_fp64_whole_runtime.py`.

## The per-util table

| util | steps (verified / io) | kernels/step (CUDA) | per-op big-K (µs/step) | warm wall | byte-exact | sub-10 ms |
|------|-----------------------|---------------------|------------------------|-----------|------------|-----------|
| echo   |  549 (537 / 12)  | 396 | 1.62 | **0.87 ms** | PASS | YES |
| echo-n |  212 (210 /  2)  | 396 | 3.80 | **0.80 ms** | PASS | YES |
| wc     | 3311 (3268 / 43) | 396 | 0.31 | **1.02 ms** | PASS | YES |
| rev    | 1049 (1028 / 21) | 396 | 0.85 | **0.88 ms** | PASS | YES |
| head   |  618 (605 / 13)  | 396 | 1.45 | **0.88 ms** | PASS | YES |
| seq    |  639 (629 / 10)  | 396 | 1.40 | **0.88 ms** | PASS | YES |
| cut    | 1868 (1851 / 17) | 396 | 0.51 | **0.94 ms** | PASS | YES |
| sort   | 2389 (2358 / 31) | 396 | 0.42 | **0.98 ms** | PASS | YES |
| nl     | 2199 (2153 / 46) | 396 | 0.45 | **0.96 ms** | PASS | YES |
| uniq   | 1304 (1287 / 17) | 396 | 0.70 | **0.90 ms** | PASS | YES |

- **byte-exact** = `all_matched=True`, register L-inf = 0, write L-inf = 0, GPU-fused
  stdout == CPU fp64-whole stdout == `gcc -m32 -std=c90`, `op64_getchar=0`,
  `op65_putchar=0`, genuine cell (fp64 / on-device / no-fp32-tripwire = 0), and
  **graph == per-batch byte-identical** (the CUDA-graph dispatch matches the eager
  per-batch fused forward — a dispatch optimization, not a semantics change).
- **warm wall** = median of 11 warm CUDA-graph replays over the resident schedule (the
  interactive-relevant number; excludes the one-time ~200 ms graph CAPTURE included in
  the tool's `verify_wall`). All utils here fit in ONE fused forward (`forwards=1`) at
  `K=8192`, so the warm wall is a single graph replay.
- **per-op big-K** = `warm_wall / verified_steps` — the amortized per-step cost when the
  whole trace is packed into one batched forward.

## kernels/step is a datapath constant — 396 CUDA kernels / fused forward

Measured with `torch.profiler` (CPU + CUDA activities) on one fused `verify_batch`
forward at matched batch K=256, the **same method as #964/#965**. Every util profiles at
**exactly 396 CUDA kernel launches and 1227 CPU aten dispatches per forward** — the count
is util-INDEPENDENT because the fused `verify_batch` computes the FULL 40-op whole-value
candidate set on every forward and selects with a one-hot commit; which opcode actually
fires per lane does not change the kernel set. (The ~24-launch difference vs #965's 420 is
memcpy/memset accounting in the counting path; same order, same root cause.)

This is the #965 result, reconfirmed across the whole suite: the GPU-fused wall is
LAUNCH-bound, not FLOP-bound. fp64-whole issues ~396 kernels/forward vs the fp32-limb
path's ~10.5k (25× fewer) because DIV/MOD is the §653 log-sink reciprocal (one batched
softmax1 sink + §555 magic floor + 2-round ±1) instead of a 32-round long division, MUL is
the §593 direct 16-bit half-product instead of an 8-limb radix-256 schoolbook, bitwise is
ONE batched (K,32) bit-explosion instead of a bit-serial loop, and each field is ONE fp64
scalar instead of two fp32 half-limbs. The CUDA graph then collapses those 396 kernels into
O(1) host launches per replay, which is why the warm wall is sub-ms regardless of util.

## sort: NO qsort / fn-ptr gap — it composes fully in the fused step

The task flagged sort's qsort/fn-ptr dispatch as a possible gap in the fused step. **There
is no gap.** `examples/coreutils/sort.c` does NOT use `qsort` or any function pointer: it
reads all lines into a pool, records each line start in a pointer array, then does
**selection output** — repeatedly scanning for the lexicographically smallest
not-yet-emitted line via a direct `scmp` call (O(n²), byte-exact, C-locale unsigned-byte
order). `scmp` is an ordinary direct function call that lowers to the same JSR/ENT/LEV +
LI/SI/CMP/branch opcodes every other util uses, all inside the 40-op fused candidate
datapath. sort PASSes byte-exact (`pear/fig/apple` → `apple\nfig\npear\n`) at 0.98 ms warm,
396 kernels/step, with NO op outside the fused kernel. (A true `qsort` + fn-ptr-table
dispatch would need an indirect-call opcode; the c4 ISA / this sort.c don't exercise one, so
the question is moot for the suite.)

## No util needs an op outside the fp64-whole fused kernel

All 10 utils run entirely on the shared 40-op whole-value fused candidate datapath (ADD/SUB
§591, MUL §593, DIV/MOD §653 log-sink, bitwise §593 bit-explosion, SHL/SHR §597, signed/
unsigned CMP, LEA/IMM/JMP/JSR/BZ/BNZ/ENT/ADJ/LEV/LI/SI/PSH/EXIT). The only non-fused steps
are the I/O syscalls (PRTF/READ, op 30–33), which are accept-points — the draft performs the
identical OS effect and they are a tiny fraction of steps (2–46 of hundreds-to-thousands,
see the `io` column). No util hit a candidate gap; no fp32 crept in (tripwire = 0).

## The two newly-authored utils (nl, uniq)

`nl` and `uniq` had no c4 source in the repo (the #966 brief's prior-rollout sources were
never committed), so they were written fresh in the identical min-flop pure-stream style
(PRTF/READ only, no putchar/getchar — HARD RULE #1) and validated byte-for-byte against
real GNU `nl` / `uniq` as well as the in-suite gcc oracle:

- **nl** — body style "t" (number non-empty lines only), field width 6 right-justified +
  TAB separator; an unnumbered (empty) line emits the 6-wide blank field + one blank
  separator column = 7 spaces, no TAB (matches GNU nl byte-for-byte, verified on 5 inputs
  incl. all-empty and trailing-no-newline); supplies the missing final newline.
- **uniq** — collapse ADJACENT identical lines, print the first of each run; full-line
  byte comparison; terminates every emitted line with a newline. Matches GNU uniq.

Both compile under `gcc -m32 -std=c90 -w` AND `src/compiler32.py`, and PASS the full
byte-exact fp64-whole GPU-fused gate.

## Constraints honored

- Golden `1c04c3fd` / `e50521f3` / `174ece66` UNCHANGED — `tools/_isa_golden_hash.py`
  reports `1c04c3fd58f4c814…` after the change. Everything touched is in `examples/`
  (+ this doc): the `CASES` dict in `coreutils_minflop_gpu_fused.py` (+8 lines) and two
  new C sources; the model build path is untouched (`examples/` is off every build path).
- NEVER dense — the fp64-whole datapath is the genuine gather/whole-value cell; the fp64
  genuine-cell probe (fp64 / on-device) passes on every util, no-fp32 tripwire = 0.
- ≤ 2 model-loading procs; the fp64-whole cell is tiny; caches → `/media/data`;
  `PYTHONHASHSEED=0`.

## Run

```
PYTHONHASHSEED=0 C4_VM_CACHE_DIR=/media/data/c4_fp64gpu_cache \
  python examples/coreutils_fp64_gpu_fused.py --device cuda:0 --K 8192 --graph --cross-check
# single util: --util sort   (keys: echo echo-n wc rev head seq cut sort nl uniq)
```
