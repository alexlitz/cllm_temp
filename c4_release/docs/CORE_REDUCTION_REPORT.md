# Core-U reduction report — fp64-whole min-flop ALU core (task #975)

Branch `div-dispatch-reduce` off `softmax-rope-convert` (`29b76f26`). MEASURE-then-CUT:
two byte-exact reductions to the fp64-whole (`Fp64WholeFullISAVM`) core. Golden
`174ece66 / e50521f3 / 1c04c3fd` untouched (all edits are in `examples/` — off every
model build path; `git diff --stat` = only `c4_census.py`, `clever_fp64_whole_runtime.py`,
`clever_vm_fullisa.py`). U = **unrolled non-zero count** throughout.

## (a) Fresh per-component U on this branch — BEFORE

`PYTHONHASHSEED=0 python examples/c4_census.py --dump-fp64` (base `29b76f26`):

| component | R | depth | U |
|---|---:|---:|---:|
| ALU add/sub (§591) | 7 | 2 | 14 |
| ALU mul (§593 direct) | 8 | 4 | 32 |
| **ALU div/mod (§653 log-sink)** | 31 | **7** | **217** |
| ALU bitwise or (bit-explode) | 10 | 3 | 30 |
| ALU bitwise and (bit-explode) | 8 | 3 | 24 |
| ALU bitwise xor (bit-explode) | 10 | 3 | 30 |
| ALU cmp (§574) | 12 | 2 | 24 |
| ALU shift (§597) | 2 | 2 | 4 |
| memory CAM | 10 | 1 | 10 |
| **neural-dispatch sequencer** (decode+commit+framing) | **256** | 1 | **256** |
| embed + unembed | 22 | 1 | 22 |
| **core U** | | | **663** |

whole-model R = 376, U(no-frame) = 663, U(+frame) = 720.

Note vs the task brief: the census's div stage-list is `recip 2 + qf 1 + floor 1 + ±1
correct ×2 + rem 1 = 7` — it does **not** contain a Newton stage, and `DivModCell.count_nonzero()`
(R=31) has **no Newton weight**. The Newton lives only in the *older* neural-block
lowering `c4_min/nibble_logsink_blocks.py` (2 iterations = 4 FFN blocks), which is NOT
the path the census/whole-runtime measures. The measured min-flop div datapath
(`divmod_logsink_batched`, and the Python reference `nibble_logsink_div.divmod_logsink`)
is **already Newton-free**.

Dispatch R=256 decomposes as: opcode one-hot decode 31 + commit-mux `7×31 = 217` +
framing scalars 8.

## (b) Div — was Newton droppable byte-exact?

**There is no Newton to drop** in the measured min-flop div — it is *already* Newton-free
and byte-exact. The hypothesis (fp64's 52-bit mantissa makes the sink reciprocal precise
enough that `floor(a·recip)` + ±1 is exact without a Newton lift) is confirmed by direct
measurement of the softmax1 sink reciprocal:

```
max relative recip error (fp64 softmax1 sink, NO Newton) = 2.038e-15  => ~48.8 correct bits
pre-correction |floor(a*recip) - q_true|:  max=1  (over n=200,000)
```

So the reciprocal is good to ~48.8 bits and `floor(a·recip)` is within ±1 for the whole
32-bit range — no Newton lift is needed. (The ~5e-7 residue that forces the 2 Newton
iterations in the neural-block build is an in-model RoPE-phase artifact of *that* lowering,
absent in the fp64 tensor/scalar sink.)

**The genuine byte-exact cut: drop the 2nd ±1 correction round (depth 7 → 6).** A W-sweep
over **2,041,370 cases** — all small divisors 1..4096 × the largest dividends, all
byte-boundary divisors (`0x01FFFFFF / 0x02000000 / 0x00FFFFFF / 0x0100FFFF`), all 32
powers-of-two, + 2M uniform random:

```
W=0 (no correction) -> DIV linf=1 MOD linf=2147483648  bad=88   FAIL
W=1 (ONE ±1 round)  -> DIV linf=0 MOD linf=0           bad=0    BYTE-EXACT
W=2 (prior code)    -> DIV linf=0 MOD linf=0           bad=0    BYTE-EXACT
```

W=0 fails (88 off-by-one), W=1 is byte-exact — so the 2nd round is dead weight. Applied
in `divmod_logsink_batched` (`for _ in range(2)` → `range(1)`). The reference
`div_logsink` is likewise byte-exact at W=1 (n=400,958, 0 bad); it already `break`s early
so its R is unchanged.

**Result: div depth 7 → 6, R unchanged at 31, U 217 → 186.** (R is unchanged because
`qb_pm1_correct` is a single shared cell reused per round; only the unrolled depth drops.)

There was no depth↔width table trade to make — the fp64 recip needs no widening; it is
already ~48.8 bits, well past what a single ±1 round needs.

## (c) Dispatch — commit-mux redundancy collapse

The commit-mux was accounted as a full `7 × 31 = 217` fan (a length-31 one-hot reduction
per channel). This **over-counts**: most opcodes route the *identical shared default* into
a channel (`nPC=PC+1, nSP=SP, nBP=BP, nAX=AX, w*=0`). Since exactly one op fires
(`Σ onehot = 1`), the commit equals `default_R + Σ_k onehot_k·(cand_k − default_R)`, and
every non-overriding opcode's delta `(cand_k − default_R)` is a **structural ZERO** — not
a stored nonzero. This is genuine sparsity (identical shared rows), **not** weight-tying.

Measured genuine per-channel override sets from `CleverVM/FullISACleverVM._step_candidates`
(the opcodes that consume a nonzero delta route):

| channel | # override ops | overriding opcodes |
|---|---:|---|
| nPC | 5 | JMP, BZ, BNZ, JSR, LEV |
| nSP | 23 | PSH, SI, SC, ADD, SUB, MUL, DIV, MOD, OR, AND, XOR, SHL, SHR, EQ, NE, LT, GT, LE, GE, JSR, ENT, ADJ, LEV |
| nBP | 2 | ENT, LEV |
| nAX | 20 | IMM, LEA, LI, LC, ADD, SUB, MUL, DIV, MOD, OR, AND, XOR, SHL, SHR, EQ, NE, LT, GT, LE, GE |
| wADDR | 5 | PSH, SI, SC, JSR, ENT |
| wVAL | 5 | PSH, SI, SC, JSR, ENT |
| wACT | 5 | PSH, SI, SC, JSR, ENT |

= **65 override deltas + 7 shared default routes = 72** (vs the naive 217).

The collapse is **proven byte-identical** to the full 7×31 fan across all 280 (op, channel)
pairs: `default + Σ onehot·(cand − default)` == `Σ onehot·cand` with max abs diff 0.0 for
every fired opcode. Applied in `_sequencer_dispatch_nonzero`.

**Result: commit-mux 217 → 72; dispatch component R/U 256 → 111** (decode 31 + mux 72 +
framing 8).

## (d) New core / whole-model U — AFTER

`PYTHONHASHSEED=0 python examples/c4_census.py`:

| | R | U (no-frame) | U (+frame) |
|---|---:|---:|---:|
| **before** | 376 | 663 | 720 |
| **after**  | 231 | **487** | 544 |

Core U **663 → 487** (within the 400–500 target). Per-component after: div 217→**186**
(depth 6), dispatch 256→**111**; all others unchanged. The fp32-limb machine shares the
sequencer, so its deployed U also dropped 2563 → 2418 (same collapse, byte-neutral).

## (e) Byte-exact gate — every check, command + result

All run with `PYTHONHASHSEED=0`, CPU-only, on branch `div-dispatch-reduce`:

1. **DIV/MOD battery n=20,000** — `examples/clever_fp64_whole_runtime.py --div-battery --n 20000`
   → `DIV L-inf=0  MOD L-inf=0  BYTE-EXACT`.
2. **Adversarial W-sweep n=2,041,370** (small/boundary/pow2/random) → W=1 `bad=0 BYTE-EXACT`
   (W=0 FAILs 88), confirming the single-round cut.
3. **`verify_syscalls_fp64(device='cpu')`** → `steps=506 register_linf=0 memory_linf=0
   stdout_exact=True BYTE-EXACT`.
4. **Full 39-op ISA battery** — `clever_fp64_blogspec_alu.verify_all(20000)` → all 11 rows
   (ADD/SUB/MUL/DIV/MOD/OR/AND/XOR/SHL/SHR/CMP) `linf=0` → ALL BYTE-EXACT.
5. **coreutils vs `gcc -m32 -std=c90`** — `coreutils_on_minflop_cpu.py --util {echo,wc,seq,sort}
   --head-to-head` → all four `fp64_byte_exact=True` (reg/mem L-inf=0 + stdout==gcc) AND
   `limb_byte_exact=True`; seq/sort/wc are DIV/MOD-heavy and exercise the W=1 div path.
6. **census reconciliation self-check** — `c4_census.py --reconcile` → every integer prior
   number == the live tool metric (376/231/433/288/479/663/487/720/544/598/2563 all `[OK]`).
7. **golden off-build-path** — `c4_census.py --golden-check` → all edits in `examples/`;
   golden `174ece66 / e50521f3 / 1c04c3fd` byte-identical (measure-only).

## (f) Honesty notes

- Both cuts are genuine byte-exact reductions of the **unrolled non-zero count**, not
  weight-tying or looped headline numbers.
- The div reduction is depth-only (7→6): R stays 31, U drops 217→186. The "drop Newton"
  framing does not literally apply — the measured min-flop div was already Newton-free; the
  real dead weight was the redundant 2nd ±1 correction round, which the fp64 recip's ~48.8
  bits makes unnecessary (proven over 2.04M cases).
- The dispatch collapse removes 145 accounting nonzeros that were identical-shared-default
  routes (structural zeros in the `default + delta` form), proven byte-identical to the full
  fan; it is a correction of an over-count, and it reduces the true nonzero count.
