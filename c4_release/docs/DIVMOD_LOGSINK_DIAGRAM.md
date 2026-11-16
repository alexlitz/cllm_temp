# The efficient DIV/MOD (§653 log-sink reciprocal divide) — and how it fits the 0.5B model

One page, diagrams first. Sources: `FITS05B_LEAN_DIVIDE_REPORT.md` (the 0.5B port),
`INTERP_PROOF.md` L9/L10 (the ∀ proofs), `INTERP_OPT_PROOF.md` (the magic-fold pass),
`clever_fp64_blogspec_alu.DivModCell` / `c4_min/nibble_logsink_div` (the code).

## 1. The algorithm — four cheap steps instead of digit recurrence

```mermaid
flowchart LR
    A["b (divisor)"] -->|"decompose b-1<br/>into 8 nibbles"| N["nib₀..nib₇"]
    N --> L["logitsⱼ = log(16ʲ·nibⱼ)<br/>(8 lanes)"]
    L --> S["§653 softmax1<br/>WITH the BOS sink lane"]
    S -->|"sink weight =<br/>exp(−mx)/denom"| R["r = 1/b<br/>exact in ℝ"]
    A2["a (dividend)"] --> Q["qf = a · r<br/>(one attention write)"]
    R --> Q
    Q --> F["round-to-nearest<br/>(plain .round())"]
    F --> C["±1 correctors<br/>qi·b vs a in exact int64<br/>rem = a − qi·b"]
    C --> OUT["q = a÷b, r = a mod b"]
```

**Why the reciprocal is free.** The softmax1 denominator over the nibble lanes plus the
sink lane is `exp(−mx)·(1 + Σⱼ nibⱼ·16ʲ) = exp(−mx)·b` — because `Σⱼ nibⱼ·16ʲ` *is*
`b−1`. So the sink lane's normalized weight is exactly `1/b` in real arithmetic: the
reciprocal the divide needs falls out of the attention normalization. No division op,
no table lookup — one head, 8 log-key lanes, and the softmax does the work. In fp64 the
relative error is `ε_r ≤ 2.109e−15` — **exhausted over every divisor b ∈ [1, 2³²)**
(interp_proof L9, all 4,294,967,295).

**The rounding step.** The original §555 magic floor (`((qf − 0.5) + 2⁵²) − 2⁵²)` — proven
unconditionally in Z3 and Lean — is **folded out of the deployed path** by the default-ON
optimizer pass (W-B proved the fold ∀ 2⁶⁴ pairs): the production code uses a plain
`.round()` call, and the ±1 correctors carry correctness. The 0.5B pipeline never used it.

**Why ±1 correctors finish it.** `|qf − a/b| ≤ 2³²·ε_r ≈ 1e−5 ≪ 0.5` (L10), so the
rounded value lands within ±1 of `a//b`; the correctors compare `qi·b` vs `a` in **exact int64**
(`qi·b ≤ a + b < 2³³` — provably never overflows) and fix the off-by-one. Lemma proven
in both Z3 and Lean (`div_corrector`). MOD is the remainder of the same computation.

## 2. Inside the 0.5B model (the #923 whole-ISA pipeline)

**⚠ Correction (2026-11-16): the 0.5B token pipeline does NOT compute the reciprocal in-model.**
"Host-seeded" means the *runner* computes the exact fp64 `1/b` and writes it into the `LS_RECIP`
activation band at runtime (`c4_min/_token_pipeline_divmod.py:392-409`, the seed block is an
identity passthrough; `:553` / `:687` write `x[ext.RECIP] = recip`); `RECIP2 := RECIP` skips the
Newton steps. It is not baked into the weights and is not an efficiency construction — it was a
test harness choice to exercise the downstream chain "without re-baking the RoPE-lane sink CAM".
The genuine in-model §653 softmax1-sink reciprocal runs byte-exact in the **single-forward build**
(`_e2e_battery_916`, 42/42) — which is 113 layers, not the 0.5B's 24. Wiring the sink head into the
0.5B token pipeline (one attention op, 8 digit lanes; expected to fit) is **not yet built or
measured**. So: everything *after* the reciprocal fits the 0.5B per-token (≤24 L/token); the
reciprocal itself is host-supplied there.

The 0.5B registers are **nibble-encoded** (8×4-bit per value), so the port keeps that
spine but pays three per-digit decomposes the fp64 cell never needs:

```mermaid
flowchart TB
    subgraph spine ["the §653 spine (shared with the fp64 cell)"]
        R1["reciprocal-sink attn → r = 1/b"] --> NW["+2 Newton steps<br/>(0.5B pipeline: runner supplies<br/>exact 1/b — NOT in-model)"]
        NW --> QF["qf = a·r → q-seed"]
    end
    subgraph nib ["nibble-band adaptations (unavoidable)"]
        QF --> LSQ["ls-q: decompose QF<br/>→ clean quotient nibbles"]
        LSQ --> QSC["qsc: recombine nibbles<br/>→ scalar Q = Σ Q_c·16ᶜ"]
        QSC --> QB["qb = q·b as ONE fp64 SiLU multiply<br/>(q·b &lt; 2³³ is exactly representable —<br/>the 16.3k-nnz schoolbook product is GONE)"]
        QB --> COR["±1 correct → rem"]
        COR --> LSD["ls-d / ls-m: decompose q, rem<br/>→ DIV_RES / MOD_RES nibbles<br/>(offset-0 seed: RMSNorm ε snapped<br/>by round-to-nearest)"]
    end
```

**The load-bearing subtlety** (found + fixed during the port): the single-forward
model's FFN input is RMSNorm-normalized, so a quotient-scale scalar (~2¹⁵..2³²) carries
a ~1e−9 residual; seeding the result decompose at `QSC2 − 0.5` rounded the wrong way
(`65535/2 → 32766`). The fix seeds at **offset 0** and lets the low-nibble
round-to-nearest snap `N−ε → N`.

## 3. What it bought — and where the proof layer sits

| quantity | schoolbook baseline | compact log-sink | |
|---|---|---|---|
| DIVMOD nnz / blocks | 51,367 / 127 (**74% of FFN**) | **8,127 / 87** | 6.3× leaner divide |
| CORE non-zero U | 69,223 | **25,983** | 2.66× leaner model |
| single-forward geometry | 153 L, inter 2422 | 113 L, inter 1124 | shallower + narrower |
| 0.5B token pipeline | ≤24 L/token | **≤24 L/token** (fits Qwen2.5-0.5B's 24 layers) | |
| tokens per DIV | 6 | **4** | |
| byte-exactness | 42/42 + 400/400 wide | same, **plus** 16/16 full-32-bit named, 600/600 random | no accuracy cost |

Fit in stock Qwen2.5-0.5B: per-token `d_model 411 ≤ 896`, `FFN-hidden 1124 ≤ 4864`,
`≤ 24 layers/token` — the whole-ISA pipeline fits **with the compact divide**; with the
schoolbook it did not (the divide alone was three-quarters of the FFN).

```mermaid
flowchart LR
    subgraph proofs ["the proof layer underneath (all ∀, all machine-checked)"]
        P1["L9: ε_r over ALL<br/>2³²−1 divisors"] --> P4["DIV/MOD byte-exact<br/>∀ pairs, b ≥ 1"]
        P2["L10 margin + Z3/Lean<br/>div_corrector"] --> P4
        P5["W-B: .round() + correctors<br/>∀ 2⁶⁴ pairs<br/>(no magic floor)"] --> P4
    end
```

## 4. The extremely-few-params version

The minimal form is the min-flop `DivModCell` itself: the whole-value fp64 cell whose
**reciprocal core is ~186 nnz** (the log-sink head's census in
`CLEVER_FP64_BLOGSPEC_ALU`) plus a handful of corrector units — the §653 head, one
multiply, a `.round()`, two compares. Everything else in the 0.5B port's 7.1k–8.1k
divmod nnz is *nibble-band adaptation* (the three decomposes + recombine), not divide
math. That ~186-nnz core is exactly the construction the proof layer certifies ∀.

Escape hatches: `C4_DIVMOD_SCHOOLBOOK=1` restores the digit-recurrence form; the
golden builds never reach this path (`_div_logsink()` false in production defaults) —
the compact divide lives on the log-sink / whole-ISA branch only.
