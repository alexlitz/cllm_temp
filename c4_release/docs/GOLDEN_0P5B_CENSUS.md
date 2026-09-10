# GOLDEN_0P5B_CENSUS.md — the D/R/N weight census of the GOLDEN full-ISA c4-VM

**Measure-only.** This documents the D/R/N weight census of the **golden
vanilla-full-ISA c4-VM** — the full-ISA transformer that fits inside Qwen2-0.5B
(`state_dict_sha256 = 1c04c3fd…`, the default `compile_full_vm_dynamic()` build,
== the historical golden `174ece66` / `e50521f3` / `1c04c3fd` lineage). It uses
the SAME D/R/N standard as [`CENSUS_STANDARD.md`](CENSUS_STANDARD.md) /
`examples/c4_census.py`, computed by the read-only tool
[`examples/golden_0p5b_census.py`](../examples/golden_0p5b_census.py).

Golden is **byte-identical** before and after (the tool lives under `examples/`,
off every build path; `tools/_isa_golden_hash.py` reports `1c04c3fd…` unchanged —
see the confirmation at the bottom). Nothing here touches a build path.

> **MEMORY SAFETY.** The golden's *weights* are a normal ~0.5B **dense
> state_dict** — measured peak RSS to build on CPU + census = **~2.7 GB**, far
> under the 20 GB cap. The infamous ~108 GB OOM is a **dense-RUNTIME/forward**
> materialization (a different path); this census NEVER runs a forward and NEVER
> calls `to_dense()`. It reads each state_dict tensor with sparse-safe accessors
> only: `count_nonzero` (dense) / `count_nonzero(.coalesce().values())` (sparse),
> `numel` from `tuple(shape)` (works on sparse without densifying), and N is an
> integer formula. The default build stores **0 sparse tensors** (dense storage,
> 0.12 % non-zero density).

---

## Geometry (read from the built model, not hardcoded)

| field | value | note |
|-------|-------|------|
| `d_model` | **1221** | auto-widened from the ~872 base by the registered op-local residual bands (IO/tool-call/PRTF/carry bands). The `d_model=872` in `CLAUDE.md` is stale. |
| `vocab` | **276** | matches `Token.VOCAB_SIZE`. |
| logical layers | **17** | `AutoregressiveVM(n_layers=17)`. |
| physical blocks | **60** | `17 -> 60` after `_expand_wrapper_blocks` (the deep ALU pipelines — ADD/SUB/DIV/MOD/SHIFT stages — expand into their own blocks). The `37 physical` in `CLAUDE.md` is stale. |
| total FFN hidden units | **41,672** | after `_right_size_ffns` trim (54,645 → 41,672). |
| RMSNorm params | **0** | golden default `use_rms_norm=False` → no `attn_norm`/`ffn_norm` tensors. |

---

## The three metrics (measured)

| metric | value | meaning |
|--------|-------|---------|
| **D** distinct | **579** | unique NON-ZERO scalar values, globally deduped @1e-9. |
| **R** realized | **625,129** | non-zero stored weight POSITIONS across the model's actual weights. |
| **N** dense | **518,463,696** | total tensor entries incl. zeros (from shapes). The "fits inside 0.5B" number (≈518 M). |

Density **R/N = 0.1206 %** (the model is 99.88 % zeros — a sparse gather baked
into a dense Qwen2-0.5B host).

### R component breakdown

| component | R (nnz) | N (dense) | density | #tensors |
|-----------|--------:|----------:|--------:|---------:|
| embed     |   1,589 |    336,996 | 0.472 % | 1 |
| attn (Q/K/V/O) | 14,621 | 361,597,375 | 0.004 % | 300 |
| ffn (incl. nested ALU pipelines) | 604,808 | 156,192,053 | 0.387 % | 576 |
| lm-head   |   4,111 |    337,272 | 1.219 % | 2 |
| **TOTAL** | **625,129** | **518,463,696** | **0.121 %** | 879 |

Attention is 70 % of the DENSE N (4·d² per block × 60 blocks at d=1221) but only
2.3 % of the realized nnz — the attention heads are extremely sparse one-hot
gathers. The FFN carries 97 % of the realized weights (569 K in the main
per-layer FFNs, the rest in the ADD/SUB/DIV/MOD/SHIFT sub-pipelines).

### R by op-family

| op-family | R (nnz) |
|-----------|--------:|
| FFN main (per-layer) | 569,144 |
| FFN add/sub pipeline | 23,004 |
| attention (Q/K/V/O) | 14,621 |
| FFN shift pipeline | 10,808 |
| lm-head | 4,111 |
| embedding | 1,589 |
| FFN ALU stage (getobd/flat) | 768 |
| FFN post-op/pipeline (other) | 700 |
| FFN div/mod pipeline | 384 |

---

## The comparison: golden-0.5B vs min-flop fp64-whole

fp64-whole figures from [`CENSUS_STANDARD.md`](CENSUS_STANDARD.md) (no-frame):
D=21, R=376, geometry d_model=64/vocab=276/hidden=64 → N-tied = 276·64 +
(4·64² + 2·64·64) = **42,240**.

| metric | golden-0.5B | min-flop fp64-whole | ratio (golden / min-flop) |
|--------|------------:|--------------------:|--------------------------:|
| **D** distinct | 579 | 21 | **27.6×** |
| **R** realized | 625,129 | 376 | **1,662.6×** |
| **N** dense | 518,463,696 | 42,240 | **12,274.2×** |

### Reconciling the interim numbers

The task's interim estimate was *golden ~164K R / ~500M N / d872* vs *min-flop
376 R / 42,240 N / d64 → ~436× R, ~12,000× N*. Corrections from the measurement:

- **N ✓ confirmed.** ~500 M → measured **518,463,696** ≈ 518 M. The ratio
  ~12,000× is confirmed (measured **12,274×**). This is the "fits inside 0.5B"
  number, and it fits (Qwen2-0.5B is ~500 M dense).
- **R ✗ corrected.** The interim **~164K** is **wrong for the default golden** —
  the true realized nnz is **625,129** (≈3.8× larger). The R-ratio is therefore
  **~1,663×**, not ~436×. (The min-flop R=376 is confirmed against the standard.)
- **d_model ✗ corrected.** Not 872 — the golden auto-widens to **d_model=1221**
  (op-local residual bands). Physical blocks are **60**, not 37.

**Where did "~164K nnz / 242 blocks" come from?** It is a stale memory-ledger
figure for a *different, much older architecture* (242 physical blocks vs the
current 60; 17→60 is the current logical→physical expansion). It does not appear
in any current doc and does not match the golden `1c04c3fd` build. The measured
number to use going forward is **R = 625,129, 60 blocks, d_model=1221**.

---

## The ~800-vs-625K reconciliation (D vs R)

The BLOG_SPEC's headline **"~800 unique non-zero weights"**
([`BLOG_SPEC.md`](BLOG_SPEC.md):213-229) is a **weight-SHARING ideal**, not the
realized artifact size. The blogspec's own table gives three "Non-Zero" counts
under increasing degrees of op-class tying:

| Counting Method | Tensor Size | Non-Zero |
|-----------------|------------:|---------:|
| Naive (all ops separate) | 153,232 | 5,487 |
| With nibble/layer sharing | 153,232 | 1,397 |
| With full op-class sharing | 88,548 | **~800** |

The **~800 is a fully weight-TIED (Universal-Transformer-style) count** — one
physical copy of each op-class cell, reused per nibble / per layer / per KV
access. It is therefore the analogue of **D** (distinct values), NOT R.

The **production golden is a distinct-LAYER transformer** — it is NOT weight-tied.
Every op's cell is realized separately per layer / per digit-place / with its
byte-exact correctors, so the realized positions **R = 625,129** are the "5,487
reported"-style count blown up by the real layer count + the corrective-rule
overhead that makes the run byte-exact.

So, precisely:

- **~800 (blogspec) ≈ D** — distinct *values* under full op-class sharing. The
  measured golden **D = 579** is actually *tighter* than the ~800 ideal: many
  correctors reuse the same magnitude constants (the S=100 framing scale, the
  OUTPUT-band amplification factors, one-hot 1.0, nibble anchors), so the set of
  distinct *values* dedupes below 800 even though there are far more *positions*.
- **625,129 = R** — realized positions in the un-tied, with-corrector production
  model. This is the "size of the artifact" number.
- **518,463,696 = N** — the dense Qwen2-0.5B host size (99.88 % of which is zero).

The D distinct-value set spans framing/one-hot/nibble anchors (116 values with
|v|≤20) up to the large OUTPUT-band amplification magnitudes (±~1e21, ~1e11) that
the correctors use to out-vote leaks. Full list dumped by the tool.

---

## Reproduce

```
PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES="" python examples/golden_0p5b_census.py
```

Peak RSS ~2.7 GB. Deterministic (PYTHONHASHSEED=0, fixed 1e-9 rounding for D).

## Golden-unchanged confirmation

`tools/_isa_golden_hash.py` on the default build reports

```
C4_BP_SAVE_DUMP=1 state_dict_sha256=1c04c3fd58f4c814ecf20811298d6b5f682dfcd7b3ca971a3da400fd18339d01
```

i.e. golden **`1c04c3fd`** — unchanged. `examples/golden_0p5b_census.py` and this
doc live under `examples/` + `docs/`, off every model build path; the census is
measure-only and never modifies or densifies the golden.
