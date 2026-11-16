# De-entangle the residual — break the 202-level dead-FFN mega-chain? FINDINGS

Base `consolidate-0.5b` @ `e28935ba`. GPU: A5000 (24 GB, 768 GB/s HBM). Harness:
`_agent_dep_map.py`, `_agent_relay_probe.py`, `_agent_deentangle_doom_verify.py`,
`_agent_deentangle_battery.py`, `_agent_megablock_deeploop.py`. Flag:
`C4_DEENTANGLE_RESIDUAL` (default OFF) + `C4_DEENTANGLE_MODE={exact,bus}` in
`fused_megablock.py`.

## Verdict up front

**De-entangling the residual does NOT break the occupancy wall byte-exactly.** The
202-level depth is a REAL property of the ADDITIVE residual, not an artifact of a
write-only OUTPUT bus. The byte-exact wave schedule (respecting RAW+WAR+WAW hazards)
is **205 waves, max parallel wave 3** — essentially identical to the serial chain, no
occupancy gain. The aggressive "residual trick" (privatize the broadcast bus) DOES
collapse to **30 waves / 154-way parallelism**, but it **corrupts the AX register
decode** (residual L-inf 6e5–9e5; AX decode-band error 15–35, far above the
nibble-snap margin ~0.5). So the named lever is implementable but NOT byte-exact —
the 202-level chain is the genuine floor.

## 1. The dependency map — what serializes the chain

`_agent_dep_map.py` on the real 239-block doom dead-FFN chain (dim=3404):

- **202 dependency levels, max wave 3** confirmed (matches a1796e16). The correct
  byte-exact depth (adding the WAR/WAW hazards a1796e16 missed) is **205 waves, max
  wave 3** — the undercount was ~3 levels, structurally the same.
- **The serializer is a 9-dim broadcast hub at residual dims 3182–3193** (`SH_KEEP`
  region, past the shifter pipeline): written by **58 blocks**, read by **68**
  (writers×readers ≈ 3944–4130 — 5× the next hub). A second bus at dims 2858–2865
  (20 writers × 40 readers). These are the OUTPUT/scratch-bus dims the entanglement
  audit predicted.
- **334 "broadcast-bus" dims** (≥5 writers). Privatizing ONLY these collapses the
  depth 202 → 27, max wave 3 → 155. Blocking bus+mid (753 dims) → 10 waves. To reach
  depth 1 needs privatizing ~1489/1491 serializer dims.
- Budget: 5859 total (block,dim) write slots; a full private-band scheme needs up to
  5859 dims (2× the current d_model).

## 2. Is the relay load-bearing? YES (the decisive finding)

`_agent_relay_probe.py`: of the 1491 serializer dims, **1420 are INTRA-CHAIN
CONSUMERS** — a later block's W_up/W_gate genuinely READS the value earlier blocks
accumulated into that dim. Only 71 are frame-input-only (privatize for free). The
top-9 hub: dim 3182 is written by blocks 33–197 and read by 33–198, with **67/68
readers consuming a value an earlier block already wrote**.

**Root cause:** the c4 residual is ADDITIVE (`y += W_down @ (silu(W_up@y)·W_gate@y)`).
Every hub dim is a RUNNING SUM that later FFNs compute on mid-chain. This is NOT the
"write-only OUTPUT bus decoded only at step end" the byte-neutrality claim in the
entanglement audit assumed (that audit was about the BIG neural-VM compiler's
`register_residual_band`; the c4_min compact chain's OUTPUT band is consumed in-chain).

## 3. Empirical de-entangle — three schedules on the real chain

`_agent_deentangle_doom_verify.py` (serial reference vs de-entangled, K=64/517):

| mode   | waves | max wave | residual L-inf | AX decode-band L-inf | byte-exact? |
|--------|-------|----------|----------------|----------------------|-------------|
| serial | (205) | 3        | —              | —                    | reference   |
| exact  | 205   | **3**    | **0.000**      | 0.0 (all bands 0)    | **YES**     |
| bus    | 30    | **154**  | 6e5–9e5        | **14.9 / 34.7**      | **NO**      |

- **`exact`** (RAW+WAR+WAW hazard waves) is BYTE-EXACT (L-inf 0, all register bands 0)
  — and confirms the true parallel ceiling is 3-way. No occupancy win.
- **`bus`** (privatize the 334-dim broadcast bus) gets the 8× depth collapse and
  154-way parallelism the hypothesis wanted, but the AX register decode-band drifts
  14.9–34.7 — the nibble argmax `argmax_n(2nx−n²)` flips at |Δx|>0.5, so this
  **provably corrupts the decoded AX byte**. The residual trick trades correctness
  for parallelism here.

Deep-loop decode-fidelity (`_agent_megablock_deeploop.py`, per-step re-embed):
- serial 64/64, **exact 64/64 byte-exact**, bus 64/64 ONLY because that loop's AX is
  constant (=5) and doesn't stress the AX bus. On the varied-op battery the bus error
  lands on the AX band (above).

## 4. Why the naive "202→1" residual trick fails byte-exactness

The write→read levelization a1796e16 used only counts `W_down active_rows ∩
W_up/W_gate in_cols` for `i<j` in BLOCK ORDER. It MISSES:
  (a) **WAR/WAW hazards** — a block j can be assigned a higher level than a block
      i>j that writes a dim j reads, reordering execution and injecting i's write into
      j's snapshot that serial never saw (traced to block 7 reading dim 2342, writer
      block 234 wrongly scheduled into an earlier wave).
  (b) the **additive-passthrough** dependency — because `y_out = y_in + Δ`, a block
      "reads" every dim through the residual identity; deferring a bus dim's writes to
      wave-end changes what every later consumer sees.
Adding WAR+WAW gives the byte-exact schedule → 205 waves, L-inf 0 (verified).

## 5. Payoff vs the 1.116 µs/step / 43% HBM baseline

- **Byte-exact de-entangle (exact):** 205 waves, max parallel 3 → **NO occupancy gain,
  NO fps change** (same 1.116 µs/step, 43% HBM, ~2.5 fps 1-GPU / ~5 fps 2-GPU as
  a1796e16). VRAM peak of the eager wave prototype 17.7 GB (clone-per-wave; a real
  kernel needn't clone — but there's no speed reason to build it).
- **Non-exact de-entangle (bus):** 30 waves / 154-way parallelism WOULD fill the GPU
  and approach the ~0.483 µs/step HBM floor / ~0.0071 µs FLOP floor — but it BREAKS
  the AX decode, so it is not a usable doom path.

## Honest verdict

The 202-level (byte-exact 205-wave) sequential depth is the **genuine floor** of the
additive dead-FFN residual, not a removable entanglement. The `SH_KEEP` broadcast bus
(9 hub dims, 334 bus dims) IS the serializer, but its cross-block relay is
**load-bearing** (1420/1491 dims are consumed mid-chain), so privatizing it corrupts
the register decode. De-entangling to a parallel wave structure is only byte-exact at
3-way parallelism (no occupancy win); the 154-way "residual trick" is a
non-byte-exact approximation that fails the VM correctness gate. The remaining ~2.3×
to the roofline is NOT reachable by residual de-entanglement — it is bounded by the
additive-accumulator data dependency itself. This matches and closes a1796e16's
conclusion: the model-build residual structure would have to change the OP SEMANTICS
(a non-additive / write-once OUTPUT band per block, i.e. re-authoring the ops), not
just re-band the existing additive writes, to break the wall — and that is a
correctness-breaking weight change, not a scheduling lever.

## Golden / flag safety
- Flag-OFF golden UNCHANGED: `069cc32f` (`CUDA_VISIBLE_DEVICES="" python -m
  c4_min._fingerprint_build`). `C4_DEENTANGLE_RESIDUAL` is pure-runtime, default OFF.
- `exact` mode byte-exact (L-inf 0 residual + decode + deep-loop 64/64).
