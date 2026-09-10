# FP32-NATIVE RoPE SINK HEAD — fp32-limb → normal-softmax + RoPE by default

**Branch:** `fp32-rope-head` (off `div-dispatch-reduce` @ `d2a12d06`: normal-softmax+RoPE
fp64-whole default, core U fp64-whole=487 / fp32-limb=2,246).
**Scope:** make the min-flop RoPE READ/dispatch sink head **fp32-precision** (drop its
fp64 dependency) so the **fp32-limb** canonical runtime (`Fp32LimbFullISAVM`, contract
"NO fp64 on the datapath", enforced by `_Fp64Tripwire`) can also switch to
normal-softmax+RoPE **BY DEFAULT**, byte-exact. Supersedes the fp32-limb deferral in
[`SOFTMAX_ROPE_CONVERSION_REPORT.md`](SOFTMAX_ROPE_CONVERSION_REPORT.md) §(d)/(e).

All runs `PYTHONHASHSEED=0`, CPU-only, RSS < 20 GB. Golden `174ece66 / e50521f3 /
1c04c3fd` untouched (the min-flop examples are structurally off the golden build path —
`c4_census.py --golden-check` confirms).

## VERDICT: **DONE** — the fp32-native RoPE sink head is byte-exact; fp32-limb converted to RoPE by default; fp64-whole unified onto the SAME fp32 head.

---

## (a) The fp32 head design + the Δ margin + 256/2K byte-exact

**Design.** `IOPositionBuffer._read_run_rope_sink` (in `c4_min/nibble_io_position.py`)
is made dtype-parametric via a `compute_dtype` argument threaded from
`read_run_neural(..., compute_dtype=)`. `compute_dtype=torch.float32` runs the WHOLE
attention forward on fp32 tensors and **creates NO fp64 tensor** — the `Attn` module is
built/cast fp32, the residual `x`/keys/query are fp32, and `nibble_rope.apply_rope` is
also made dtype-parametric (`compute_dtype=`) so its rotation runs on the fp32 tensor
too. The per-lane rotary factors `cos/sin(θ_k·p)` are computed by python's scalar
`math` (host fp64 scalars, NOT torch tensors) and multiplied into the fp32 tensor.

**Why fp32 is byte-exact (the load-bearing insight, MEASURED not asserted):**

1. *The select stays exactly hard.* Under the normal-softmax BOS 0-logit sink, the
   matched key self-scores `SCALE = 60` (post the `head_dim^-0.5` attn scale — `alpha`
   is sized so this holds exactly), the sink is `exp(0)=1`, and the best competing key
   is Δ below. The matched-key softmax weight is `1/(1 + Σ e^-Δ_i)`. In fp32,
   `1 + e^-Δ` rounds to **exactly 1.0** once Δ ≳ 16.6 (`e^-Δ < fp32_eps/2 ≈ 6e-8`),
   so the residual mass underflows and the select is exactly hard:
   ```
   PYTHONHASHSEED=0 python -c "import torch,math
   for d in (10,20,30,40): x=torch.tensor(math.exp(-d),dtype=torch.float32)
   ...  # delta=10 -> 1+e^-d != 1; delta>=20 -> 1+e^-d == 1.0 exactly (fp32 eps 1.19e-7)"
   ```
2. *The argmax is dtype-invariant.* The query for offset `o` and the key of the byte at
   offset `o` are BOTH `apply_rope(pos_unit(), o+1, ...)` — the SAME imprecise-in-fp32
   `cos/sin(θ_k·(o+1))` scalars. So even where a high frequency `θ_k=2^31` times a large
   distance is a huge angle with no fp32 fractional precision, the query and its own key
   share the identical value → the self-score is unaffected and stays the strict maximum.

**The measured Δ margin (real `Attn` forward, fp32):**

| buffer N | n_freqs | self-logit | self−sink gap | min(self−best_cross) Δ | clear-bit max value | decode margin to 0.5 |
|---------:|--------:|-----------:|--------------:|-----------------------:|--------------------:|---------------------:|
| 256      | 16      | 60.0000    | 60.0000       | 35.45                  | 0.000000            | 0.500000             |
| 2048     | 16      | 60.0000    | 60.0000       | 7.51                   | 0.000603            | 0.499397             |

The self-vs-sink gap is **60** (huge); the tightest self-vs-best-cross Δ is 7.5 at
N=2048, but the *aggregate* non-match mass leaks only ≤6e-4 into any clear bit — far
below the `≥0.5` bit-decode threshold. So the effective decode margin is **0.499**
(worst case), i.e. the hard select never breaks.

**256/256 + 2K byte-exact + tripwire (real run):**
```
PYTHONHASHSEED=0 python -c "import torch,random
from examples.clever_minflop_fp32_runtime import _Fp64Tripwire
from c4_min.nibble_io_position import IOPositionBuffer, ATTN_MODE_ROPE
d=list(range(256)); b=IOPositionBuffer(0,8); b.extend(d)
t=_Fp64Tripwire()
with t: g=b.read_run_neural(0,256,attn_mode=ATTN_MODE_ROPE,compute_dtype=torch.float32)
print('256:',sum(x!=y for x,y in zip(g,d)),'tripwire',t.hits)"
# -> 256: 0 tripwire 0
```
- **256 all byte values: 0 mismatch, 0 fp64-tripwire hits.**
- **2048 random bytes: 0 mismatch, 0 fp64-tripwire hits.**
- Buffer-size sweep 1 … 20,000 bytes: **0 mismatch at every size.**
- fp64 default path unchanged and still byte-exact (`compute_dtype=None` → fp64;
  fp32 output == fp64 output on every buffer).

## (b) fp32-limb: default flipped to RoPE + all byte-exact checks

Default flipped: `Fp32LimbFullISAVM.__init__` now resolves its READ head via
`nibble_io_position._default_attn_mode()` (RoPE unless `C4_ATTN_LEGACY=1`) and builds
`NeuralIO(..., read_compute_dtype=torch.float32)`. The legacy softmax1+ALiBi head stays
selectable via `attn_mode="softmax1_alibi"` / `C4_ATTN_LEGACY=1`.

**fp32-limb own verifier — `python examples/clever_minflop_fp32_runtime.py --verify`:**
- 31-op fullisa (8-bit): register L-inf=0, memory L-inf=0 → BYTE-EXACT.
- 39-op syscall program (32-bit; MALC→MSET→MCMP→PRTF→OPEN/READ/CLOS→neural-READ→FREE):
  vs fp64 whole-value: register L-inf=0, memory L-inf=0 (49 cells), stdout exact,
  toolcalls exact; vs reference oracle: register L-inf=0, memory L-inf=0.
  **`overall_ok=True`, `all_registers_fp32=True`, `no_fp64_tripwire_hits=0`,
  `all_lanes_identical=True`.**
- Confirmed the fp32 RoPE sink head IS invoked on the datapath: `_read_run_rope_sink`
  called with `compute_dtype=torch.float32`, tripwire = 0 hits.

**coreutils vs `gcc -m32 -std=c90` — `python examples/coreutils_on_minflop_cpu.py --util <u> --batch 2`:**

| util | steps | reg L-inf | mem L-inf | stdout==gcc | fp64-tripwire | verdict |
|------|------:|----------:|----------:|:-----------:|:-------------:|:-------:|
| echo |   549 | 0 | 0 | True | 0 | PASS |
| seq  |   639 | 0 | 0 | True | 0 | PASS |
| sort |  2839 | 0 | 0 | True | 0 | PASS |
| wc   |  2676 | 0 | 0 | True | 0 | PASS |

(`sort`/`wc` read stdin, so the neural RoPE READ head is exercised; the coreutils PASS
gate itself asserts `no_fp64_tripwire_hits==0`.)

**Whole-model U (from `python examples/c4_census.py --read-head`):**

| | core U | READ head U | whole-model U |
|---|---:|---:|---:|
| fp32-limb, **before** (legacy softmax1+ALiBi 256-one-hot) | 2,246 | **536** | **2,782** |
| fp32-limb, **after** (RoPE fp32 compact 8-bit band, DEFAULT) | 2,246 | **80** | **2,326** |

The READ head shrinks **536 → 80** exactly as the fp64-whole's did. (Head U 80 =
W_q 32 + W_k 32 + W_v 8 + W_o 8, at the deployed `n_freqs=16`, i.e. `d_pos=32`; the
probe's "48" was for `n_freqs=8`. The core U 2,246 is head-agnostic, unchanged.)

## (c) fp64-whole unification — DONE (byte-exact)

The fp64-whole runtime (`Fp64WholeFullISAVM`) is unified onto the **same** fp32-native
RoPE head (`NeuralIO(..., read_compute_dtype=torch.float32)`). The head returns a byte
(an exact small int 0..255), so feeding an fp32-head byte into the fp64 datapath is
byte-identical; the fp32 head's byte output == the fp64 head's byte output on every
buffer (256/256, 2K, 20K). Byte-exact after unification:
- `verify_syscalls_fp64` (`python examples/clever_fp64_whole_runtime.py`): register
  L-inf=0, memory L-inf=0, stdout exact → BYTE-EXACT; §653 log-sink DIV/MOD L-inf=0.
- Full 39-op ISA (`python examples/clever_vm_fullisa.py --verify`): every opcode
  byte-exact, register/memory L-inf=0, all 8 syscalls byte-exact → ALL OK.
- coreutils head-to-head (`--head-to-head`): echo, sort both `fp64 BE=True` (and
  fp32-limb `BE=True`), stdout==gcc.

**KEPT** the unification (one shared head, simpler). fp64-whole whole-model U =
core 487 + head 80 = **567** — unchanged by the unification (the fp64→fp32 head swap
does not change the nonzero count; it only removes the fp64 dependency).

## (d) Anything left on legacy + the exact reason

**Nothing.** Both runtimes default to normal-softmax + RoPE with the fp32-native head,
byte-exact on every gate. The legacy softmax1+ALiBi 256-one-hot head is retained ONLY
as a *selectable fallback* (`C4_ATTN_LEGACY=1` / `attn_mode="softmax1_alibi"`) for the
generic-runtime bounded-KV oracle that relies on softmax1's exact-0 sink — not because
any op or runtime fails byte-exact under the fp32 RoPE head. The legacy path itself was
re-verified byte-exact under `C4_ATTN_LEGACY=1` (0 tripwire hits, it is fp32-clean too).

## (e) Files changed

- `c4_min/nibble_rope.py` — `apply_rope(..., compute_dtype=)`: dtype-parametric rotation
  (default fp64 preserved; fp32 creates no fp64 tensor).
- `c4_min/nibble_io_position.py` — `read_run_neural`/`_read_run_rope_sink`
  `compute_dtype=` threading (default fp64 preserved).
- `c4_min/nibble_filesys.py` — `InputKVStream(compute_dtype=)` plumbing.
- `examples/clever_vm_fullisa.py` — `NeuralIO(read_compute_dtype=)`; fp64-whole unified
  onto the fp32 head.
- `examples/clever_minflop_fp32_runtime.py` — fp32-limb default flipped to RoPE
  (`_default_attn_mode`), `read_compute_dtype=FP`.
- `examples/c4_census.py` — `--read-head` census (READ head U + whole-model U).
