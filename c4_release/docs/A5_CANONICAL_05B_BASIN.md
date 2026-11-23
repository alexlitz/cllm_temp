# A5 — stability of the actual canonical 0.5B weights (2026-11-23)

*Every number here is from a run; scripts and JSONs are named at the end.*

**Read this first.** The canonical build (`c4_min/autonomous_qwen05b_divmod_endpark.py`) was **not** constructed from the #910 bounded softmax-LUT primitives. It uses saturated gates, large-gain attention selects and weights spanning many orders of magnitude. A narrow basin is therefore the expected result for this construction, and it says nothing against the bounded-LUT method — that method's own basins are measured in `SGD_FULLISA_ATTRACTOR.md` (3e-4 to 5e-4 in relative weight noise). This document measures how narrow the real model's is.

## What was measured

- **Model:** stock `Qwen2ForCausalLM`, 24 layers, hidden 896, FFN 4864, tied embeddings True, float32, **494,032,768 parameters, 881,546 exactly non-zero** in this build (the ~423K figure quoted elsewhere is an earlier build; of these, 611,183 are in the tied embedding and 43,904 are norm weights).
- **Gate:** the 34-program divmod gate of `validate_divmod_integrated.py` — token-only input, no masks, each sequence feeds its own argmax; a program passes only if its whole emitted stream equals the reference.
- **Perturbation:** only the non-zero weights are touched; exact zeros stay zero.
- **Execution:** the sweeps run the same module with each `nn.Linear` applied through a CSR view of its weight (CPU; the GPUs were full for the whole session, so nothing here ran on CUDA). The unperturbed model passes 34/34 through the validator's own dense `run_batch` and through the CSR execution. Under perturbation the two executions can disagree — see "Execution order" below.

## Static basin

### The requested grid (σ = 1e-5 … 1e-2): 0/34 everywhere

| noise model | σ = 1e-5 | 3e-5 | 1e-4 | 3e-4 | 1e-3 | 3e-3 | 1e-2 |
|---|---|---|---|---|---|---|---|
| σ × (RMS of the tensor's non-zeros) × N(0,1) | 0/34 | 0/34 | 0/34 | 0/34 | 0/34 | 0/34 | 0/34 |
| per-weight multiplicative, w·(1+σ·N(0,1)) | 0/34 | 0/34 | 0/34 | 0/34 | 0/34 | 0/34 | 0/34 |

5 seeds per cell; every seed scored 0/34. The basin is below this grid by several orders of magnitude.

### Below the grid

| noise model | σ | weights changed bit-wise (of 881,546) | programs byte-exact (mean of 5 seeds) | min | seeds at 34/34 |
|---|---|---|---|---|---|
| per-tensor RMS | 1e-16 | ~23495 | 18.8/34 | 15 | 0% |
| per-tensor RMS | 1e-14 | ~158372 | 0.0/34 | 0 | 0% |
| per-tensor RMS | 1e-12 | not counted | 0.0/34 | 0 | 0% |
| per-tensor RMS | 1e-10 | not counted | 0.0/34 | 0 | 0% |
| per-tensor RMS | 1e-09 | not counted | 0.0/34 | 0 | 0% |
| per-tensor RMS | 1e-08 | not counted | 0.0/34 | 0 | 0% |
| per-tensor RMS | 1e-07 | not counted | 0.0/34 | 0 | 0% |
| per-tensor RMS | 1e-06 | not counted | 0.0/34 | 0 | 0% |
| multiplicative | 1e-09 | ~0 | 34.0/34 | 34 | 100% |
| multiplicative | 1e-08 | ~1260 | 27.8/34 | 19 | 0% |
| multiplicative | 3e-08 | ~162117 | 0.0/34 | 0 | 0% |
| multiplicative | 1e-07 | ~580513 | 0.0/34 | 0 | 0% |
| multiplicative | 3e-07 | not counted | 0.0/34 | 0 | 0% |
| multiplicative | 1e-06 | not counted | 0.0/34 | 0 | 0% |
| multiplicative | 3e-06 | not counted | 0.0/34 | 0 | 0% |

- Per-tensor-RMS noise breaks the model at σ = 1e-16 (mean 18.8/34) and kills it by 1e-14. Tensors here span up to twelve orders of magnitude (`gate_proj` from 1 to 8.8e12, the embedding from 6e-17 to 2.5e7), so noise scaled to a tensor's RMS is enormous relative to its unit-scale entries. This noise model mostly measures dynamic range.
- Multiplicative noise at σ = 1e-9 changes **no** weight (float32 resolution is 6e-8), so its 34/34 is the unperturbed model. At 1e-8 about 1,260 weights round to a neighbouring float and the gate drops to 27.8/34; at 3e-8 it is 0/34.
- So in relative terms the basin is **below one float32 ulp per weight**. The useful question becomes how many weights can move by one ulp.

### One-ulp perturbations (the resolution that matters)

A random fraction f of the non-zero weights is moved by exactly one float32 ulp in a random direction; the rest stay bit-identical.

| fraction f | weights moved | programs byte-exact (mean of 5 seeds) | min | seeds at 34/34 |
|---|---|---|---|---|
| 1e-05 | 5–12 | 34.0/34 | 34 | 100% |
| 0.0001 | 80–91 | 33.8/34 | 33 | 80% |
| 0.001 | 874–907 | 28.6/34 | 24 | 0% |
| 0.01 | 8,779–8,954 | 11.0/34 | 6 | 0% |
| 0.1 | 88,048–88,611 | 1.2/34 | 0 | 0% |
| 1 | 881,546–881,546 | 0.0/34 | 0 | 0% |

**Static basin (34/34 in every seed): about ten weights moved by one ulp.** At ~85 weights one seed in five loses a program; at ~890 weights (0.1%) every seed fails, averaging 28.6/34; moving every weight by one ulp gives 0/34.

Same sweep on the **dense stock forward** (unmodified `nn.Linear`, CPU, 3 seeds, same perturbations as seeds 0–2 above):

| fraction f | weights moved | programs byte-exact (mean) | min | seeds at 34/34 |
|---|---|---|---|---|
| 1e-06 | 0–0 | 34.0/34 | 34 | 100% |
| 1e-05 | 5–9 | 34.0/34 | 34 | 100% |
| 0.0001 | 80–91 | 32.3/34 | 29 | 67% |
| 0.001 | 874–899 | 21.3/34 | 17 | 0% |

The dense forward gives the same basin (34/34 through ~10 one-ulp changes) and is somewhat more fragile past it (29/34 on a seed the CSR execution passed at ~85 weights; mean 21.3/34 against 28.6/34 at ~890).

## Which parts break first

One family or one layer at a time, **every** weight in it moved by one ulp (2 seeds), everything else bit-identical:

| tensor family | non-zeros | programs byte-exact (seed 0, seed 1) |
|---|---|---|
| `down_proj.weight` | 58,782 | 0/34, 0/34 |
| `embed(tied lm_head)` | 611,183 | 0/34, 0/34 |
| `gate_proj.weight` | 127,326 | 0/34, 0/34 |
| `up_proj.weight` | 35,113 | 6/34, 2/34 |
| `post_attention_layernorm.weight` | 21,504 | 9/34, 0/34 |
| `input_layernorm.weight` | 21,504 | 11/34, 8/34 |
| `o_proj.weight` | 698 | 11/34, 10/34 |
| `v_proj.weight` | 300 | 13/34, 10/34 |
| `final_norm.weight` | 896 | 34/34, 34/34 |
| `k_proj.weight` | 180 | 34/34, 34/34 |
| `q_proj.weight` | 4,060 | 34/34, 34/34 |

- **Break completely (0/34):** the tied embedding / LM head, `gate_proj`, `down_proj`.
- **Badly damaged:** `up_proj`, both layer-norm weight families, `o_proj`, `v_proj`.
- **Unaffected (34/34):** `q_proj`, `k_proj` and the final norm — the attention query/key side tolerates a one-ulp change to every weight; the damage is in the MLPs, the norms and the embedding.

Same attribution with only a fraction of each family's weights moved (2 seeds; seed 0 / seed 1 of 34):

- f = 0.01: `gate_proj.weight` 17/16; `embed(tied lm_head)` 31/19; `up_proj.weight` 30/20; `input_layernorm.weight` 34/21; `down_proj.weight` 30/28; `post_attention_layernorm.weight` 34/30; `final_norm.weight` 34/34; `k_proj.weight` 34/34; `o_proj.weight` 34/34; `q_proj.weight` 34/34; `v_proj.weight` 34/34
- f = 0.1: `embed(tied lm_head)` 0/0; `gate_proj.weight` 8/6; `post_attention_layernorm.weight` 7/16; `up_proj.weight` 13/11; `v_proj.weight` 7/23; `down_proj.weight` 16/16; `o_proj.weight` 19/20; `input_layernorm.weight` 34/18; `final_norm.weight` 34/34; `k_proj.weight` 34/34; `q_proj.weight` 34/34

| layer | non-zeros | seed 0, seed 1 |  | layer | non-zeros | seed 0, seed 1 |
|---|---|---|---|---|---|---|
| embedding | 611,183 | 0/34, 0/34 |  | 12 | 4,712 | 25/34, 30/34 |
| 0 | 2,230 | 34/34, 34/34 |  | 13 | 7,973 | 24/34, 24/34 |
| 1 | 3,918 | 10/34, 7/34 |  | 14 | 5,754 | 24/34, 25/34 |
| 2 | 5,061 | 9/34, 8/34 |  | 15 | 7,360 | 34/34, 34/34 |
| 3 | 34,346 | 33/34, 32/34 |  | 16 | 10,653 | 27/34, 28/34 |
| 4 | 15,673 | 23/34, 23/34 |  | 17 | 8,402 | 29/34, 25/34 |
| 5 | 4,004 | 12/34, 15/34 |  | 18 | 10,036 | 34/34, 34/34 |
| 6 | 4,192 | 23/34, 24/34 |  | 19 | 4,585 | 32/34, 32/34 |
| 7 | 19,846 | 27/34, 27/34 |  | 20 | 6,203 | 31/34, 31/34 |
| 8 | 21,723 | 8/34, 9/34 |  | 21 | 6,332 | 30/34, 31/34 |
| 9 | 24,066 | 31/34, 29/34 |  | 22 | 12,827 | 34/34, 34/34 |
| 10 | 9,271 | 18/34, 16/34 |  | 23 | 18,650 | 0/34, 0/34 |
| 11 | 21,650 | 21/34, 15/34 |  | final norm | 896 | 34/34, 34/34 |

All 24 decoder layers are covered. Most fragile: 23, 1, 2, 8, 5 (layer 23, the last, goes to 0/34). Fully tolerant (34/34 both seeds): 0, 15, 18, 22. Fragility does not track the number of non-zeros: layer 3 has the most and loses 1–2 programs, while layers 1, 2 and 8 lose about 25.

## Execution order matters as much as the weights

Two results show the model's exactness sits at float-rounding resolution, not merely near it:

- **Same weights, different summation order.** Applying the *unperturbed* weights through a COO sparse matmul (mathematically the same linear maps, different order of additions) gets **37 of 6,089 teacher-forced positions wrong**. The CSR order and the dense order both get 0 wrong.
- **Dense vs CSR on perturbed weights** (validator's dense `run_batch` vs the CSR gate, same perturbed weights):

| perturbation | CSR execution | dense stock forward | same verdicts? |
|---|---|---|---|
| 1 ulp, f = 0.001, seed 0 | 24/34 | 18/34 | no |
| 1 ulp, f = 0.0001, seed 3 | 33/34 | 33/34 | yes |
| 1 ulp, f = 0.01, seed 1 | 6/34 | 8/34 | no |

And at fixed weights the dense and CSR teacher-forced logits agree on every argmax in 5 of 6 checks (the sixth is per-tensor-RMS noise at 1e-5, where the CSR gate already scores 0/34).



Consequence: the sweep numbers above are for the CSR execution on CPU. A different execution (dense CPU, CUDA) of the same perturbed weights can score several programs differently. The basin itself — roughly ten one-ulp changes — came out the same on the CSR and dense CPU executions; the counts past it differ. The unperturbed model has only been shown exact on the orders actually gated (dense CPU and CSR CPU here; dense CUDA per the gate result recorded in `AUTONOMOUS_ENDPARK_A1_A3.md`).

## Recovery experiment (one run)

- **Start:** 1-ulp perturbation at f = 0.0001, seed 3 — 86 weights moved, gate 33/34 (the mildest failing point in the sweep, just outside the basin).
- **Loss:** hinge margin loss over all 6,089 teacher-forced reference positions of the 34 programs, margin m = 3.26e+06 (half the unperturbed model's smallest margin, 6.51e+06).
- **Gradient:** restricted to the non-zero support (zeros are not parameters), through a CSR autograd function whose forward is the gated execution and whose gradients were unit-checked against dense autograd.
- **Update:** weights are at float resolution, so an ordinary learning rate is meaningless here; each step moves the 16 supported weights with the largest first-order gain |g|·ulp by one ulp against the gradient.

| step | loss | positions wrong | gate | gradient norm | weights differing from the original |
|---|---|---|---|---|---|
| 0 | 1938 | 1 | 33/34 | 4e+08 | 86 |
| 1 | 1931 | 1 | not run | 3.4e+15 | 116 |
| 2 | 5.707e+05 | 73 | 5/34 | 9.7e+25 | 133 |
| 3 | 6.097e+06 | 1221 | not run | 5.4e+26 | 121 |
| 4 | 1.603e+07 | 1497 | 0/34 | 2.3e+26 | 136 |

**It does not return to 34/34; it diverges.** One step lowers the loss by 0.3%; the next raises it 300-fold and the gate falls from 33/34 to 5/34, then 0/34. The gradient norm moves across eighteen orders of magnitude between steps, so a first-order step is not predictive even at one-ulp size. Stopped by hand after step 4 (steps 5–10 not run). This is one optimiser, one start point, one seed: it shows this procedure fails, not that no procedure could work.

## Verdict

- **Static basin of the real 0.5B weights:** about ten non-zero weights moved by one float32 ulp. In relative σ it is below 1e-8 (multiplicative) and below 1e-16 (per-tensor RMS) — three to eleven orders of magnitude under the requested 1e-5 … 1e-2 grid, where it scores 0/34 throughout.
- **First to break:** the tied embedding / LM head and the MLP `gate_proj` / `down_proj`; the attention query/key projections and the final norm are the only families that tolerate a one-ulp change everywhere.
- **Recovery:** the one experiment run diverged.
- **Not an SGD-stable attractor, and not expected to be:** this build was not made from the bounded-LUT primitives. Fine-tuning or training anything that shares these weights would destroy exactness at once; an SGD-stable carrier would have to be rebuilt from the bounded primitives (the composed machine in `SGD_FULLISA_ATTRACTOR.md` holds a 5e-4 basin).

## Not done

- No CUDA run (both GPUs were full throughout); the 88-corpus validator was not used as a perturbation gate (one pass took 2,955 s on a GPU per `AUTONOMOUS_ENDPARK_A1_A3.md`).
- No Lipschitz estimate. Recovery: one configuration only.
- Attribution used 2 seeds per cell, CSR execution only.

## Files

`c4_min/_agent_a5_canonical_basin.py` (stages `static`, `attrib`, `crosscheck`, `recover`; modes `tensor_rms`, `elementwise`, `ulp`; `--exec sparse|dense`). Results: `c4_min/_agent_a5_canonical_basin_*.json`.
