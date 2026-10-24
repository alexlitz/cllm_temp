# INTERP_SAE — sparse-autoencoder interpretability on the hand-built min-flop machine

> **BROAD-BATTERY RETEST (2026-10-24):** every verdict in this doc was re-run on broad seeded batteries — see [`INTERP_BATTERY_RETEST.md`](INTERP_BATTERY_RETEST.md) for SURVIVES / BATTERY-CONDITIONAL labels per claim.

Branch `task-sae` @ 3bed8790 + this commit. Code: `analysis/interp_sae/`
(`minflop_machine.py`, `collect.py`, `dictionaries.py`, `sweep_align.py`,
`bakeoff.py`, `probe.py`, `machineb.py`, `summarize.py`). Raw run artifacts in
`analysis/interp_sae/results/`. Analysis-only: no model-build path touched,
goldens untouched. `PYTHONHASHSEED=0`, activations fp64 -> fp32, SAEs on
cuda:0, intermediates /dev/shm.

## 1. The testbed (why it is the cleanest possible)

The deployed min-flop cells (`examples/clever_fp64_blogspec_alu.py`) are
composed into ONE genuine transformer-style layer machine
(`minflop_machine.py`, d_model=64):

```
x0  = EMBED(op,a,b,imm)          op one-hot(12), values, byte cols, bit explosion
xa  = x0 + ATTN_sink             §653 softmax1 log-sink head (8 lanes + 1/b + a/b)
h   = SwiGLU(xa)                 25 DESIGNED hidden units (§591 add/sub, §593
                                 mul pos/neg pairs + per-bit products, §574
                                 zero-detector triple) — genuine W_up/W_gate/
                                 W_down fp64 matrices, every row a §-construction
x1  = xa + W_down h              shared OUTPUT bus: 4 add columns superpose in
                                 dim52, 4 sub in dim53, mul pairs in dim54,
                                 zd second-difference (+1,-2,+1)/k in dim57,
                                 bit products place-valued in dim59
out = READOUT(x1)                layer-2 §-nodes: §600 carry chain, §555 magic
                                 floor, ±1 correct, sign read, dispatch mux
```

Byte-exact: L-inf = 0 vs the 32-bit reference for all 12 ops (ADD/SUB/MUL/
DIV/MOD/AND/OR/XOR/SHL/SHR/EQ/LT) over the whole train split. The §-unit
arithmetic is verbatim from the deployed constructions (SCALE=1e6, _ZD_*,
magic 2^52); the residual WIRING is ours and fixed. No training noise exists
anywhere in the machine — every unit's true activation series is exact.

**Ground truth = 63 designed-unit series per token**: 25 MLP hidden columns,
10 attention-sink lanes (incl. sinkval=1/b, down to 2.3e-10, and a/b), 25
down-projection contribution series (the 1/SCALE-weighted writes), 3 layer-2
nodes (carry_out, q0, sign).

## 2. Corpora

* **Machine A** (main): 60k train / 15k eval stratified `(op,a,b,imm)` tokens
  (uniform 35%, small-byte 15%, equal-operand 8%, pow-2 divisors 10%,
  exact-division correlated 10%, large-divisor→tiny-recip 7%, remainder
  uniform) + a real-VM mixed-run stratum (replayed ALU steps of the deployed
  39-op syscall program). Eval tokens are a FRESH RNG draw (no leakage);
  SAE training sees only train; all alignment/probe/ablation metrics on eval.
* **Machine B** (cross-check): the REAL deployed runtimes
  `Fp64WholeFullISAVM` and `Fp32LimbFullISAVM` (`examples/
  clever_fp64_whole_runtime.py` / `clever_minflop_fp32_runtime.py`) running
  the syscall program: 506 steps each, 64-d step-state vector (op one-hot,
  imm, AX, SP, PC, stack-top), units = the per-op next-AX candidate series
  computed by `_step_candidates`/`_candidates` every step (the designed
  dispatch-delta units). The two runtimes produce BYTE-IDENTICAL state
  traces (both byte-exact on the same program) — a cross-machine check in
  itself. Caveat: 506 steps is small; machine-B numbers are indicative only.

## 3. The sweep

Sizes {2,4,8,16,32}×d (x1: 128..2048; h: 50..800) plus K=d for the bake-off.
Methods: SAE-L1 (ReLU, unit-norm decoder cols, λ ∈ {0.3,1,3}×σ_data —
absolute λ is meaningless across sites; 3 seeds), SAE-TopK (k∈{4,8,16}),
NMF (sklearn, K≤d only — NMF cannot go overcomplete), archetypal analysis
(own ALS w/ simplex projection). RAW and per-dim-standardized (std) variants
— std separates "fails because of dynamic range" from superposition.
260 sweep runs total. Metrics: FVU, L0, dead atoms, per-unit best |corr| of
atom-vs-unit activation series (aligned ≥0.95; dedicated if the atom's
2nd-best unit ≤0.8), decoder-direction cosine vs the unit's true write
direction, and ridge-probe R² from the atom code to each unit series.

## 4. Results

### (a) Do designed units become monosemantic atoms? NO — mostly not, at any size

Mean fraction of the 63 units aligned (over 9 SAE-L1 runs per point):

| site | K=128 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|
| x1 raw | .03 | .03 | .03 | .03 | .03 |
| x1 std | .13 | .14 | .15 | .15 | .14 |
| h std | .11 | .10 | .11 | .11 | .10 |

**There is no knee.** Alignment is FLAT in dictionary size from 2d to 32d:
extra atoms become dead (x1 raw dead fraction .73→.29 only because the code
also densifies), not unit features. Best single config anywhere: TopK-8 on
h/std = .25 aligned / .25 dedicated (with 75% dead atoms at K=800). On the
raw residual (the machine's actual scale) essentially nothing aligns (.03).

Per-family verdict (h/std + x1/std, best configs):
* **§653 div, large-magnitude lane: YES.** `qf=a·(1/b)` and `q0` (magic
  floor) get dedicated atoms with corr = 1.00 — they are the
  highest-variance dims of the residual.
* **§593 mul pos-product units: YES at the hidden site** (corr 1.00,
  ll/lh/hl pos atoms) — the gated products are the sparsest large units.
* **§591 add/sub byte nodes: MIXED.** corr 0.72–0.90 (probe-R2 0.8–1.0:
  information present), never a dedicated atom — they are dense linear
  relays and SAEs prefer sparser marginals (op one-hots, bits).
* **§574 zd triple, per-bit products, carry, sign, all attn sink lanes:
  NO atom at any size** (corr ≤0.85; bitp/zd probe-R2 <0.1 at h — for the
  bit products the information is genuinely absent from the code, not just
  superposed).
* **Machine B (real runtimes):** per-op dispatch-candidate units 0–8%
  aligned (best NMF K=64, .05–.08); the state trace carries op one-hots and
  register values, not compute-unit structure.

### (b) Minimum dictionary size for clean recovery

Does not exist on this substrate up to 32×d. Recovery is not capacity-bound
but STRUCTURE-bound: the units that align (div lane, mul products) align
already at K≈2–4d; the rest never do.

### (c) Dead atoms

Abundant in a machine with only ~63 real features: x1 raw 55–73% dead
(SAE-L1); TopK K=2048 k=4 → 99.5% dead; even NMF K=64 leaves 35/64 dead.
Overcompleteness buys dead atoms, not designed features — the "hundreds of
features ⇒ utilization fills up" prior fails here.

### (d) The ±1/SCALE tiny-weights finding (headline)

> **ERRATUM (2026-10-16, wave 3 — see `INTERP_TRANSCODERS.md` §0; independently
> re-checked on `/dev/shm/sae_corpus.pt`, 15,000 eval rows).** The 16 "tiny"
> units are NOT the sink lanes / 1/b as described below. 14/16 are the −SCALE
> SwiGLU neg-half units (`mul_{ll,lh,hl}_neg`, `bitp{0..3}_neg`) and their
> `contrib_*_neg` series — **identically 0.0 on every row** (silu(−1e6·x) = −0.0
> for integer x ≥ 1), dead by construction (cf. INTERP_ACDC neg-half pruned,
> optimizer P1 proof). Their "probe R² > 0.9" is the `ss_tot.clamp(min=1e-30)`
> 0/0 in `probe.py` on a constant target; their "corr = 0" is undefined-on-constant.
> Only **2/16 are live and load-bearing**: `contrib_add_b0_dim52` /
> `contrib_sub_b0_dim53` (max 1.19e-7) — and those get no atom/feature in any
> SAE or transcoder run. Corrected headline: **2/2 live tiny units invisible;
> 14/16 were dead constants.** Separately, this substrate's `readout()`
> recomputes results from the integer operands (reads `x1` only at `sinkval`),
> so "load-bearing" in §(f) below means "moves the residual", not "changes the
> output"; INTERP_TRANSCODERS §1.1 adds an x1-only readout for output-level tests.

16/63 units have |series|max < 1e-5 (the 8 sink lanes, sinkval=1/b with
range [2.3e-10, 1], the 1e-6-weighted mul/bit contribution series). Across
ALL 260 runs: **tiny_aligned = 0.00** — not one tiny-but-load-bearing unit
ever gets a dedicated atom. The L1/MSE objective is variance-weighted, so
1e-9-scale dims are free to sacrifice (raw-x1 FVU floors at ~0.0036, which
is exactly the unreconstructed tiny-dim mass). Yet 14/16 tiny units are
LINEARLY PROBEABLE from the same atom code (R²>0.9): their information is
present, superposed across atoms — a direction is invisible to sparsity
while its content rides other features. The §653 sink works BECAUSE of a
2.3e-10 weight; an SAE audit of this machine would report that lane dead.

### (e) Dictionary-vs-dictionary bake-off (matched sizes K=d, 2d)

| method | x1 raw fvu | x1/std aligned | notes |
|---|---|---|---|
| SAE-L1 | .005–.007 | .13–.19 | flat in K; dead atoms grow |
| SAE-TopK | .007 | .21–.25 (best alignment of all) | 30–75% dead |
| NMF (K=64) | **.0000** (L0 3.5!) | .19 | parts-based split matches the nonneg one-hot/bit structure; CANNOT go overcomplete (K≤d) — the >d regime is SAE/AA-only by construction |
| AA | ~1.01 | .00 | degenerate: convex codes are dense (L0=K), FVU≈1 on a mean-shifted criterion; alignment 0 |

NMF at K=d achieves near-perfect reconstruction and SAME low alignment as
SAEs: perfect reconstruction ≠ unit recovery. No method in the bake-off
recovers compute units as monosemantic atoms.

### (f) Ablation validation + where SAEs mislead

For the best-correlated atoms of the §591 add units (corr 0.57–0.77, x1
K=1024): zeroing the ATOM removes ~0.3% (≈0.003, sometimes negative) of the
unit's true contribution variance — the atom is correlated but NOT causally
carrying the unit — while zeroing the UNIT moves the residual by up to 2.0
(load-bearing). High-corr-but-ablates-to-nothing is the default failure
here, not an exception. Conversely the two corr=1.00 atoms (qf, q0) match
because they ARE the dominant variance dims — alignment found magnitude,
not semantics.

### Honest caveats

* The residual WIRING of the composed machine is ours (documented in
  `minflop_machine.py`); the §-unit arithmetic is the deployed construction
  verbatim. A different wiring (e.g. every unit its own dim) would make
  alignment trivially easy — the shared-bus wiring mirrors the real
  machine's OUTPUT/ALU band sharing, which is the interesting case.
* Thresholds: aligned = corr≥0.95, dedicated = 2nd-best ≤0.8; the qualitative
  picture is insensitive to ±0.05.
* Machine B corpus is 506 steps (whole syscall program) — indicative only.
* The first probe run had an ill-conditioned ridge on raw-scale codes
  (negative R²); fixed by λ scaled to the code magnitude (`probe.py`), and
  the corrected numbers are the ones reported.
* `results/sweep_compact.json` is a rebuild from the preserved log: the
  original per-unit dump of the full sweep was clobbered by a concurrent
  `--ablate` run writing the same filename; all headline metrics survive in
  `results/sweep_full.log` and per-unit detail in `results/probe.json`.

## 5. Reproduce

```bash
python analysis/interp_sae/collect.py          # corpus -> /dev/shm/sae_corpus.pt
python analysis/interp_sae/sweep_align.py      # full sweep (~2h GPU-shared)
python analysis/interp_sae/bakeoff.py          # K=d/2d method bake-off
python analysis/interp_sae/probe.py            # atom-space linear probes
python analysis/interp_sae/machineb.py         # real-runtime trace analysis
```
