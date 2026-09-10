# CLEVER fp64 whole-value ALU — rebuilt on the BLOG_SPEC CANONICAL / LEAN methods (#959)

The fp64 whole-value clever min-flop VM's ALU is **rebuilt from scratch on the
BLOG_SPEC methods the author specified** — direct SiLU add, the 6-weight SwiGLU
multiply, the log-sink reciprocal divide, and (the big lever) **embedding
bit-explosion bitwise** — as REAL torch SwiGLU-FFN cells, byte-exact (L-inf=0)
across the full 32-bit range. BLOG_SPEC.md is the authority; every op is the
mechanism it names, not a re-derivation.

- Build: `examples/clever_fp64_blogspec_alu.py`
- Log-sink DIV wired in from: `c4_min/nibble_logsink_div.py` (§653; verified
  56,514/56,514 byte-exact) + `c4_min/nibble_logsink_blocks.py` (the in-model
  neural-block lowering, ~14 blocks)
- Golden `174ece66` / `e50521f3` / `1c04c3fd` **untouched** — this lives in
  `examples/` + `c4_min/`, off the golden build path (only one new `examples/`
  file added; no build-path file changed).

Reproduce:

```
PYTHONHASHSEED=0 python -m examples.clever_fp64_blogspec_alu --verify --census   # L-inf=0 + census
PYTHONHASHSEED=0 python -m examples.clever_fp64_blogspec_alu --syscall           # 39-op program byte-exact
PYTHONHASHSEED=0 python -m examples.clever_fp64_blogspec_alu --bench             # fused fp64 ns/lane
```

---

## The methods (all six wired byte-exact)

| Op | BLOG_SPEC method | mechanism (as built) | L-inf |
|---|---|---|---|
| ADD / SUB | §591 direct SiLU add | `SiLU(SCALE·(a+b))·(1/SCALE) ≈ a+b`, 4 weights (3 + 1 bias), on BYTE columns + carry ripple (§600) | **0** |
| MUL | §593 6-weight SwiGLU multiply | `(SiLU(SCALE·a)+SiLU(−SCALE·a))·b·(1/SCALE) ≈ a·b`; 16-bit chunks (product < 2^32 < 2^52, fp64-exact), 4 chunk products place-value-combined — NO table | **0** |
| DIV / MOD | §653 log-sink | softmax1 RECIPROCAL SINK `1/b` from log-keys → §555 MAGIC floor → ±1 correct; wired in from `nibble_logsink_div` (56,514/56,514 build) | **0** |
| OR / AND / XOR | **embedding bit-explosion** | per-bit §593 product: AND=`a·b`, OR=`a+b−a·b`, XOR=`a+b−2·a·b`; recombine via §591 place-value adder. NO 256-entry LUT | **0** |
| SHL / SHR | §597 place-value scaling | ×/÷ 2^n whole-value scale + §599 overflow-via-modulus-floor | **0** |
| CMP (EQ/NE/LT/GT/LE/GE) | §574 zero-detector | 11-param (`+1/−2/+1` second difference of three SiLU nodes) + sign of `a−b` | **0** |

The **bit-explosion bitwise** is the author's directive and the biggest lever: the
token embedding stores each byte's individual bits in dedicated dims, so bitwise
becomes per-bit arithmetic done by the §593 SwiGLU gate applied across a handful of
SHARED per-bit weights — the 16×16 lookup tables (and the fat XOR-256 chunk) are
gone entirely.

### Byte-exact proof (each op, L-inf=0)

`--verify` runs a per-op random battery (3k operands/family + hard edges: 0, 1,
0xFFFFFFFF, sign bit, powers of two, b=1, a<b, FRACUNIT boundaries) and asserts
L-inf=0 vs the 32-bit c4 reference. All 11 op families pass (n=3,000 and n=8,000):

```
ADD §591 SiLU-add + carry                    L-inf=0   PASS
SUB §591 (two's-comp)                        L-inf=0   PASS
MUL §593 6-weight SwiGLU (16-bit chunks)     L-inf=0   PASS
DIV §653 log-sink recip                      L-inf=0   PASS
MOD §653 log-sink recip                      L-inf=0   PASS
OR  bit-explosion (§593 per-bit)             L-inf=0   PASS
AND bit-explosion (§593 per-bit)             L-inf=0   PASS
XOR bit-explosion (§593 per-bit)             L-inf=0   PASS
SHL §597 scale x2^n + mask                   L-inf=0   PASS
SHR §597 arith /2^n                          L-inf=0   PASS
CMP §574 EQ/NE/LT/GT/LE/GE                   L-inf=0   PASS
```

fp64 whole-value holds every 32-bit value (and every 16×16-bit chunk product,
< 2^32 < 2^52) exactly, so the target L-inf=0 is met everywhere — **no lossy
approximation anywhere**. (The only value that exceeds fp64's 2^52 exact-integer
ceiling is the 64-bit MUL product itself; it is never held as one scalar — each of
the 4 CHUNK products the §593 gate computes is < 2^52 and the recombine is on the
integer lattice, so the full product is exact.)

### 39-op syscall program byte-exact

`--syscall` runs the whole 39-op program (MALC → MSET → MCMP → PRTF → OPEN/READ/
CLOS → …) via `clever_vm_fullisa.verify_syscalls` and cross-checks that this
module's rebuilt cells reproduce the same ALU semantics the program exercises:

```
byte_exact=True  register_linf=0  memory_linf=0
stdout_exact=True  toolcalls_exact=True  lanes_identical=True
full 39-op ISA covered: 39 ops (incl. ADD/SUB/MUL/DIV/MOD/AND/OR/XOR/SHL/SHR/CMP)
cross-check: this module's rebuilt cells L-inf=0 vs c4 ISA semantics: PASS
```

---

## Weight census — BEFORE vs AFTER, by component

DISTINCT = unique scalar values a cell stores (replicas de-duped); POSITIONS =
every non-zero weight slot. Measured by `.count_nonzero()` on the real cells (the
BEFORE bitwise numbers are imported live from `clever_realtime_cells.BitwiseCell`,
not hand-typed).

### AFTER (this build) — POSITIONS by component

| component | distinct | positions | breakdown |
|---|--:|--:|---|
| add_cell (§591) | 4 | 7 | 3 up (a,b,carry) + 1 gate-bias + 1 down + carry-thresh + mod-base |
| direct_mul_cell (§593) | 4 | 8 | 6-weight product gate (±SCALE, gate×2, down×2) + 2 chunk place-values |
| logsink_div (§653) | 2 | 134 | 8 log-query lanes + **120 log-key sink table** (8×15) + sink route/value/role + qf product + MAGIC floor + ±1 |
| bit_explosion_OR | 5 | 10 | §593 6-weight per-bit product + 3 combine coeffs + shared 2^i ladder |
| bit_explosion_AND | 4 | 8 | (AND has 1 combine coeff) |
| bit_explosion_XOR | 5 | 10 | (XOR: a+b−2·ab) |
| cmp_cell (§574) | 2 | 12 | 9 weights + 2 biases (11-param zero-detector) + sign-read |
| shift_cell (§597) | 2 | 2 | scale base (2) + mask (2^32) |
| **ALU TOTAL** | **12** | **191** | (distinct de-duped across cells) |

**POSITIONS = 191 → under both the 1K and the 300 target.** DISTINCT collapses to
~12 (the shared SCALE, 1/SCALE, ±1, 2, 256, 2^16, 2^32, 2^52, ε, k, log-lane 1s).

### The delta the new methods buy

| lever | BEFORE | AFTER | saving |
|---|--:|--:|---|
| **bitwise (OR+AND+XOR)** | **2,974** positions (16×16 LUT: OR 1023 / AND 943 / XOR 1008) | **28** positions (bit-explosion) | **−2,946 (106.2× lighter)** — the XOR-256 chunk ELIMINATED |
| MUL | radix-256 8-bit-limb schoolbook (10 partials, 8 carry columns) | 4 chunk products via ONE shared §593 6-weight gate | direct FFN product, 8 positions |
| DIV/MOD | 262-block base-16 long division | §653 log-sink (softmax1 recip + Newton + ±1), ~14 blocks | shallow + fp64-inherent |

The **bit-explosion bitwise is the load-bearing saving**: it turns the fattest
position chunk (the three 16×16 nibble LUTs, replicated per nibble) into a handful
of SHARED per-bit §593 weights applied across the 32 bits + the §591 place-value
recombine. The whole clever ALU's non-bitwise machinery is already tiny (add 7,
mul 8, cmp 12, shift 2), so the bitwise chunk was ~94% of the prior looped ALU
positions (2,974 of 3,163). After bit-explosion the log-sink DIV's log-key sink
table (120 of 134) is the single largest remaining component, and the total is
191 positions.

For reference, the prior looped whole-VM census (`clever_nonzero_table.py`,
self-check 3,183 looped / 26,119 unrolled) carried the 2,974-position bitwise LUT
triple; swapping in bit-explosion drops that component to 28.

---

## Fused fp64 per-step speed (measured, HONEST)

The whole step is fused into ONE SwiGLU-shaped kernel (`FusedStepModel`), timed
batched-to-saturation on an RTX A5000:

| datapath | ns / lane-step | us / lane-step | lane-steps/s |
|---|--:|--:|--:|
| **fp64 (this build)** | **188.0** | 0.188 | 5.32 × 10^6 |
| fp32 (reference) | 16.7 | 0.0167 | 5.99 × 10^7 |

fp64 is **~11.3× slower than fp32** here (the fused SwiGLU kernel is
bandwidth-bound at this shape, so the ratio is ~11× rather than the full 1/32–1/64
arithmetic ratio; a compute-bound fp64 kernel would land near that floor). **This
is the honest number** — the win of this rebuild is METHOD correctness + weight/
position leanness (191 positions, bitwise 106× lighter), NOT beating the fp32-limb
16.7 ns/step. fp64 buys the dramatically simpler & smaller ALU (whole-value, no
limb decomposition, no LUTs) at a per-step throughput cost.

---

## Scripts

- `examples/clever_fp64_blogspec_alu.py` — the rebuilt ALU (all 6 method families
  as real SwiGLU cells) + `--verify` (L-inf=0 battery) + `--census` (before/after
  by component) + `--syscall` (39-op program) + `--bench` (fused fp64 ns/lane).
- `c4_min/nibble_logsink_div.py` — the §653 log-sink reference wired in for
  DIV/MOD (softmax1 reciprocal sink + §555 MAGIC floor + ±1; 56,514/56,514).
- `examples/clever_realtime_cells.py` — the prior build's real cells (the BEFORE
  bitwise 16×16 LUT the census compares against, imported live).

## Constraints honored

- Golden `174ece66` / `e50521f3` / `1c04c3fd` byte-identical — only one new
  `examples/` file added; nothing on the build path touched.
- NEVER dense — the cells are the sparse gather/nnz weights (a handful of shared
  per-op weights reused in depth), not dense GEMM.
- fp64 whole-value is byte-exact for the full int32 range; the one value beyond
  fp64's 2^52 ceiling (the 64-bit MUL product) is never materialised as one scalar
  — every chunk product the §593 gate computes is < 2^52 and exact.
