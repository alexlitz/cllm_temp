# SOFTMAX + ROPE FEASIBILITY PROBE — min-flop c4-on-transformer VM

**Branch:** `softmax-rope-probe` (off `iohead-narrow` @ `2ddf0934`, whole-model U=1,199).
**Scope:** de-risk switching the canonical min-flop head from **softmax1 + ALiBi**
to **normal softmax + RoPE** (genuine stock-Qwen2 attention). This is a
FEASIBILITY PROBE (single read + single dispatch step), NOT the conversion.
All runs `PYTHONHASHSEED=0`, CPU-only, fp64, RSS < 20 GB. No core cell / runtime /
`nibble_io_position.py` edits; probe lives in `examples/_softmax_rope_probe.py`.

## VERDICT: **YES** — normal-softmax + RoPE is byte-exact for the min-flop reads + dispatch.

And the switch is not merely neutral: it **unlocks** the previously-declared-
unreachable ~700-800 whole-model target by shrinking the READ value band 256 → 8.

## Command (one run reproduces every number)
```
cd <repo>/c4_release
PYTHONHASHSEED=0 python -m examples._softmax_rope_probe
```

---

## Q1 — normal-softmax matched read is byte-exact (+ required logit gap Δ)

Built a standalone position-addressed read over positions with NORMAL softmax +
a guaranteed 0-logit SINK key (`softmax_with_sink` = plain softmax over
`[0-sink, logits]`, drop the sink weight — this IS `softmax1_via_bos_sink`). The
position match is the same additive ALiBi-signature difference the softmax1 head
uses, SHARPENED so one unit of position error costs a margin Δ and the exact
match sits at +Δ.

Compared against the softmax1+ALiBi reference read
(`IOPositionBuffer.read_run_neural`) over edge bytes `{0x00,0x7f,0x80,0xff}` at
several addresses (10-byte buffer). **read-region L-inf = 0 at every Δ ≥ 5.**

| Δ | read_region_linf | min matched weight |
|---|---|---|
| 5 | **0** | 0.980 |
| 10 | **0** | 0.99986 |
| 20 | **0** | 1.0 |
| 40 | **0** | 1.0 |

**Required sharpness:** Δ ≈ 10 already gives a hard select (weight > 0.999); Δ ≈
20-40 gives weight = 1.0 (non-match mass ~ N·e^-Δ ≈ 0 in fp64's ~52-bit mantissa).
**Recommend Δ = 40** for margin. Chosen Δ (linf=0 AND w>0.999) = **10**.

## Q2 — no-match read is byte-exact (exact ZFOD default, not smeared)

With normal softmax + the sink key, out-of-range / empty reads return the EXACT
default `0` — the sink absorbs all mass (real-token weight < 0.5 ⇒ return 0),
identical to what softmax1's zero-sink returns today.

| case | ref (softmax1 ZFOD) | normal-softmax | sink weight | ok |
|---|---|---|---|---|
| oor offset 3 (len-3 buf) | 0 | 0 | 0.5 | YES |
| oor offset 5 | 0 | 0 | 1.0 | YES |
| oor offset 99 | 0 | 0 | 1.0 | YES |
| empty buffer | 0 | 0 | 1.0 | YES |

The BOS 0-logit sink is the exact plain-softmax realisation of softmax1's `+1`
(already proven in `blogspec_model.softmax1_via_bos_sink`); the probe confirms it
end-to-end for the read.

## Q3 — RoPE + content-CAM survives, AND the compact-byte-band unlock (THE CRUX)

### RoPE-CAM handling (native re-derivation, one-hot value band, 10-byte buffer)

The min-flop READ is POSITION-addressed (byte `o` at distance `o+1` from marker),
so the natural fit is to encode the target distance directly as a RoPE position
(`nibble_rope.rope_encoding`, θ_k = 2^k) and query the same distance.

| handling | read_region_linf | min matched weight |
|---|---|---|
| **(a) address dims in a RoPE-rotated subspace** (rotate key by phase(dist)) | **0** | 1.0 |
| **(b) RoPE relative-rotation as the position signal** (natural fit) | **0** | 1.0 |
| (c) partial-RoPE, address dims left unrotated | 255 (FAIL) | 0.1 |

(a) and (b) are byte-exact; here they are the same rotary self-score
(address == position == distance). **(c) FAILS** as expected — leaving the
address dims unrotated removes the relative signal, so every store scores
identically and nothing can be selected (this is the documented "naive in-place"
failure; native re-derivation via (a)/(b) sidesteps it). **Recommend (b).**

This **confirms** the prior-art warning was about the naive in-place path: native
re-derivation of the read for RoPE from scratch is byte-exact (refutes the ~25%
cap for the re-derived construction).

### The compact-byte-band unlock (48-address battery `{00,7f,80,ff,41,42,43,44}×6`)

The current 256-wide one-hot value band is load-bearing ONLY because the existing
read uses a SOFT, non-normalized softmax1 weight (measured peak **~0.57**, blends
~5 neighbouring positions). Measured mismatch counts for a **compact scalar/8-bit
value band**:

| head | compact-band mismatch |
|---|---|
| SOFT softmax1 + ALiBi (real `read_run_neural` weights, peak ~0.57) | **47/48** (reproduces the documented "48/48") |
| SHARP normal-softmax (Δ=40), compact scalar band | **0/48** |
| SHARP RoPE (b), compact scalar band | **0/48** |

**The 48/48-mismatch result flips to 0 once the select is HARD rather than
soft-blended.** The soft head's single pass is offset 0 (marker + first byte blend
happens to round back); every other address corrupts under the blend.

### End-to-end through a REAL `blogspec_model.Attn` forward

Verified the compact band in ONE genuine `Attn` forward (`sink="bos_sink"` = normal
softmax):

- **8-BIT band, ALiBi position match, normal-softmax BOS sink:** mismatch **0**,
  reads OK. Head nonzero: `W_q=8, W_k=8, W_v=8, W_o=8, alibi_slopes=8` → **head U = 40**.
- **8-BIT band, RoPE(b) position-address lanes, normal-softmax BOS sink,
  single head:** mismatch **0**, reads OK. Head nonzero: `W_q=16, W_k=16, W_v=8,
  W_o=8` → head U = 48 (16 = 2·n_freqs rotary lanes; needs no multi-slope ladder).

### Resulting U

The 256 one-hot lanes were load-bearing only under the soft blend. A hard select
lets the value band go **256 → 8** byte-exact:

| | current (256 one-hot) | compact 8-bit (sharp select) |
|---|---|---|
| READ head U | 536 | **40** (ALiBi variant) / 48 (RoPE variant) |
| whole-model U | 1,199 | **~703** (core 663 + head 40) |

**This reaches the ~700-800 target the IO-head-narrow report declared "not
reachable byte-exact"** — because that report was constrained to the SOFT
softmax1 head, where the band genuinely could not shrink. Under a hard
normal-softmax select the constraint dissolves.

## Q4 — one dispatch step (opcode-decode → register-commit)

Built the opcode select as a content-addressed CAM over the 40-op dispatch band
with NORMAL softmax + sink (`logit_k = Δ·(1 − |op − k|)`, exact opcode row = +Δ),
then ran the real `CleverVM` commit (`commit_onehot` over the per-op candidates)
for a 4-step program (IMM, PSH, IMM, ADD) and compared next-state to the softmax1
(exact-integer one-hot) reference.

| step | op | next PC | next AX | next SP | decoded L-inf | raw commit L-inf |
|---|---|---|---|---|---|---|
| 0 | IMM | 1 == 1 | 42 == 42 | 65536 == 65536 | **0** | 1.18e-30 |
| 1 | PSH | 2 == 2 | 42 == 42 | 65532 == 65532 | **0** | 0 |
| 2 | IMM | 3 == 3 | 8 == 8 | 65532 == 65532 | **0** | 1.18e-30 |
| 3 | ADD | 4 == 4 | 50 == 50 | 65536 == 65536 | **0** | 0 |

**VM-visible (int(round), masked) next-state L-inf = 0** — byte-exact for PC/SP/BP/
AX and the memory write channel. **Honest caveat:** the RAW pre-round commit
carries **~1.18e-30** sub-ULP dust (the ~e^-Δ non-match softmax leak; the
exact-integer one-hot the model bakes has zero leak). This is 30 orders of
magnitude below the round/decode margin, so it vanishes in the VM's
`int(...round())` register read. It does NOT accumulate: each step commits a fresh
rounded register value (the VM reads registers back as integers), so there is no
drift path. If a future full conversion wanted a literally-zero raw commit, the
dispatch one-hot can stay the exact-integer equality indicator (`one_hot_opcode`)
— the sink/softmax question is only load-bearing for the *memory/IO reads*, not
the opcode decode, which is a closed 40-way equality over a bounded integer.

---

## Working construction (for the next-pass conversion)

- **Sink:** a prepended 0-logit BOS sink key under plain softmax, weight dropped
  = `softmax1_via_bos_sink`. Absorbs no-match mass ⇒ exact ZFOD `0`. Already in
  `blogspec_model.Attn(sink="bos_sink")`.
- **Logit sharpness:** Δ ≈ 40 per unit position error (Δ ≥ 10 already hard-selects;
  40 gives weight = 1.0, non-match mass ~ e^-40 ≈ 0 in fp64).
- **RoPE-CAM handling:** **(b)** — encode the target distance/address as a genuine
  rotary position (`rope_encoding`, θ_k = 2^k) in the Q/K lanes; query the same
  distance ⇒ self-score SCALE, others decorrelate; bias by −0.75·SCALE for ZFOD.
  (a) is equivalent; **(c) partial-RoPE FAILS** (no relative signal).
- **Value band:** **8-bit** (bit lanes) instead of 256 one-hot — byte-exact under
  the hard select, verified through a real `Attn` forward.

## Estimated payoff (byte-exact)

- READ head U: **536 → 40** (ALiBi position match + 8-bit band) or 48 (RoPE(b)).
- Whole-model U: **1,199 → ~703** — reaches the ~700-800 target.

## NO items / residual

- **None that block feasibility.** The only non-YES observable is Q4's ~1e-30 raw
  commit dust (a normal-softmax artifact of the opcode-decode leak), which is
  below the decode margin and does not accumulate. If desired, keep the opcode
  decode as the exact-integer one-hot and use normal-softmax + RoPE only for the
  memory/IO CAM reads (where the U win lives).
- Handling **(c) partial-RoPE is a genuine NO** (read_region_linf=255) — do not use
  it; the address dims must be rotated (a)/(b).

Golden `174ece66 / e50521f3 / 1c04c3fd` untouched (probe is off every model build
path; it only reads `blogspec_model` / `nibble_rope` / `nibble_io_position` /
`clever_vm_runtime` as libraries).
