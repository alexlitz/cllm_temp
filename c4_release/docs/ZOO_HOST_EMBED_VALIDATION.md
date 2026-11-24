# Zoo-host embed validation — the fit constructions, executed (2026-11-20)

The "fits inside" row of `docs/FEATURE_MATRIX.md` was a STATIC fit: the model_subsets
`le` lattice (per-edge zero/one-weight constructions) plus axis dominance over 1,80
real checkpoints. Nothing had ever been executed inside the named hosts. This run
executes the load-bearing constructions on the two named hosts and reports exactness.

Hosts (downloaded, fp32, CPU):

| host | arch | axes (from live weights) | checkpoint params |
|---|---|---|---|
| AI4PD/ProtGPT3-MSA | MixtralForCausalLM (MoE, 8 experts) | h512, 8L, 8q/8kv, head 64, vocab 37 | **109,131,264** |
| Azurro/APT3-275M-Base | LlamaForCausalLM | h768, 32L, 12q/12kv, head 64, vocab 31,980 | 275,663,616 |

NOTE: the matrix's "21.0M" for ProtGPT3-MSA is the dense-MLP FORMULA count over its
config — the actual MoE checkpoint is 109M (the host_fit JSON's own documented MoE
undercount). Corrected in the matrix.

## What was executed (all PASS; `analysis/host_fit/validate_zoo_embed.py`, results
`analysis/host_fit/results/zoo_embed_validation.json`)

- **T2 depth padding — EXACT (max|Δ| = 0.0), both hosts.** Zeroing every decoder
  layer ≥ 6's attn `o_proj` + (mlp `down_proj` | every expert `w2`) makes those
  layers bit-exact identity on the residual: the full model's logits equal
  `lm_head(norm(hidden_states[6]))` from the same forward. This is the fit's
  "extra layers are zeroed" edge, executed.
- **T5 MoE→dense — 3.1e-6, ProtGPT3-MSA.** With every expert set equal, ANY routing
  gives the same layer output (top-k softmax weights sum to 1): a dense FFN rides in
  the experts regardless of the router — the `le` MoE edge, executed. (Measured
  caution en route: naive gate-value forcing is input-dependent — the router reads
  the post-attention hidden state, whose dim-sum sign flips which experts win top-k.)
- **T4a RoPE buffer — PASS.** `inv_freq` is a settable buffer on the real APT3
  checkpoint (overwrite takes effect; cache invalidated via `max_seq_len_cached`).
- **T4b head padding — 4.1e-5, APT3.** An 8-active-dim "VM head" inside APT3's
  64-dim head 0: q/k confined to 8 of 64 per-head dims (zero padding), `W_q`
  rescaled by √(64/8) = 2.828 (softmax-scale absorption), RMSNorm weight √(16/768)
  on the used dims (norm-width compensation; zero padding contributes nothing to the
  sum of squares). The host's attention contribution equals the MANUAL 8-dim
  computation (softmax at 1/√8 scale, causal) to 4.1e-5. Methodological note: a
  scratch tiny-Llama "reference model" was built first and DEVIATED from the manual
  math (0.52) while the host matched it — the manual formula is the reference; the
  host-side construction is exact.

## What is NOT validated here (stated plainly)

The **full VM running its corpus inside these hosts** was not executed. That needs
the min-param machines materialized as HF weight maps placed by this recipe — the
vanilla-Qwen2 build in flight elsewhere. What IS now established: every construction
the fit relies on (depth identity, width/head zero padding with scale absorption,
norm-width compensation, MoE degeneration, RoPE buffer control) executes exactly on
the two named real checkpoints. The remaining step is placement of the VM's weights,
not any new mechanism.

Host-native outputs (measured, T6): ProtGPT3-MSA predicts token id 5 for all three
protein probes (MEEPQDTSPK / MGSKLL / MKVLPAALLL — a protein-LM `<>`-style
continuation); APT3 predicts 132 / 15 for the Japanese probes. Under a full VM embed
these are replaced by construction — the host's computation is overwritten; only the
zero-padding identity parts are value-preserving.

## Reproduce

    PYTHONHASHSEED=0 python analysis/host_fit/validate_zoo_embed.py

transformers 4.57.6, torch CPU fp32, peak RSS < 2 GB.
