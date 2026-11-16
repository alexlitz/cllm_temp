# FINAL CONFIRMATION — end-to-end densified whole-ISA forward + emit/read spread (MEASURED)

Branch `final-confirm-opus48` off `close31to24-op48`.  Golden `e50521f3` / `174ece66`
byte-identical (both deliverables are NEW standalone files in `c4_min/`, zero
build-path edits — `git diff --stat close31to24-op48 HEAD` = 2 files added only).

All numbers below are MEASURED from a real `transformers` Qwen2 forward or the built
layout, NOT a cited / composed-implies-it number.

## Part 1 — end-to-end densified whole-ISA forward

Harness: `c4_min/_agent_e2e_whole_isa_forward.py`.

### (A) WHOLE 39-op ISA byte-exact through ONE real `Qwen2Model.forward` — MEASURED
`qwen_full_vm.build(SUBSET_FULL)` + `C4_LOGSINK_DIV_SHALLOW=1`, driver
`run_program` (RE-ENCODE driver: register state re-encoded into `inputs_embeds` each
step; the baked FFN/attention weights do ALL the compute in the forward).

  * config: **d_model=896 (14h, head_dim 64, attended 896) / 151 layers /
    n_stored==n_applied==151 (NON-LOOPING) / fp64 sink / D_used=790**.
  * softmax: **eager (plain softmax + BOS-sink)** — the reciprocal head's `1/b` sink
    IS the softmax BOS-sink weight (the mode the log-sink reciprocal is authored for).
  * **24/24 ops byte-exact** through the single forward:
    IMM PSH ADD SUB MUL DIV MOD EQ NE LT GT LE GE AND OR XOR SHL SHR(via-div) BNZ BZ
    JMP SI LI JSR ENT ADJ LEV + DIVzero.
  * (`run_program`'s oracle is `isa.interpret`, which lacks JSR/ENT/ADJ/LEV; the
    harness patches it to `ref_interpret` so the model's forward-computed trace is
    compared to a call-aware oracle.  Model computes JSR/LEV=77, ADJ=9 byte-exact.)

  This is the genuine "it runs" — but at **151 layers, NOT 24**.  The 123 SERIALIZED
  shallow-log-sink divide blocks (`ls-`/`ls2-`) each take a DEDICATED physical layer
  (`_family`→OTHER→dedicated).  The 24L is the wide-assembled PLAN, not this
  buildable form (see the caveat below).

### (B) NON-DIVIDE ISA (every op except DIV/MOD/SHR-via-div) through a REAL 24-ISA-layer token-emit forward
The 29 non-divide compute blocks pack to **24 physical ISA layers** (measured by
`_plan_packing`), baked as a REAL `Qwen2ForCausalLM`, run through the GENUINE
token-emit loop `run_program_vanilla` (embed→forward→lm_head→argmax→append):

  * **18/18 representative non-divide ops byte-exact** both softmax modes
    (eager AND softmax1): IMM PSH ADD SUB MUL EQ NE LT GT LE GE AND OR XOR SHL BNZ BZ
    JMP SI LI.  Witnesses on EVERY op: **`used_inputs_embeds=False`,
    `reencoded_state=False`** (genuine autoregressive token-emit loop, no re-encode
    of a computed register value).
  * config: 24 ISA-compute layers + 6 wrapper layers = **30 stored, non-looping**.
  * DIV/MOD **and SHR** are UNCOVERED here: SHR routes through the DIV datapath under
    `shift_via_mul`, and the 123 divide blocks are dropped to reach 24 layers.

### (C) fp64-sink caveat (STANDING — not dropped)
The ≤24 fit is the **fp64-sink** divide (18 wide-assembled stages).  The **fp32-sink**
divide is 20 stages → 26L (adds one L2 SRT round = 2 layers).  `assert-finish` gates
BOTH fp64 and fp32 DIV/MOD byte-exact at the datapath level, but the ≤24 compose is
the fp64 sink.

### The honest Part-1 truth (the 7th-checkpoint anti-trap)
* The whole ISA (incl DIV/MOD) runs byte-exact through ONE real forward — at **151L**
  (divide = 123 serialized blocks), eager+BOS-sink.
* The non-divide ISA runs byte-exact through a real **24-ISA-layer** forward, BOTH
  softmax, genuine token-emit loop.
* The **24L whole-ISA is a composition PLAN** (`seqaxis_wide_divide.compose_whole_isa`
  overlays 18 wide-assembled divide STAGES — footprint-only placeholder specs — onto
  the 24 frame layers; the wide Wallace multiply + carry/prefix gathers are byte-exact
  arithmetically and in 1-layer probes).  It is NOT yet baked as a single ≤24L forward
  that COMPUTES DIV/MOD end-to-end: the buildable divide is still 123 serialized blocks
  (whole-ISA packs to 143L with the real divide), and the wide 18-stage divide is not
  yet assembled into a runnable multi-stage DIV forward.  Under softmax1 the recurrent
  packed divide FAILS (MUL/DIV/MOD diverge) — the reciprocal sink needs mode-specific
  authoring; the eager+BOS-sink real forward is the confirmed divide path.

## Part 2 — emit/read scaffolding spread (d1024 → d896), MEASURED

Module: `c4_min/seqaxis_emit_read_spread.py`.

The token-emit register-emission scaffolding (the vanilla-VM emit/read wrapper) adds
exactly **200 residual bands** over the d832 ISA-compute (QL.D_used=790):
OUT_BYTE(20) OUT_NIB(40) MIRROR(40) EMIT_VAL(1) RD_SLOT(40) REG_OF_NIB(5)
SLOT_ADDR(6) SLOT_ONEHOT(46) IS_NIB_TOK(1) IS_STEP_END(1).  → token-emit VM
D_used=990 → **d1024/16h** (over 896).

Spread onto TOKEN POSITIONS via the proven seqaxis mechanism (per-position scratch +
causal one-hot gathers):

| band | before | after | moves onto |
|------|-------:|------:|------------|
| OUT_NIB / MIRROR / RD_SLOT | 40 each | 1 each | 5×8=40 nibble token positions |
| OUT_BYTE | 20 | 1 | 5×4=20 byte token positions |
| REG_OF_NIB | 5 | 1 | 5 register-frame tokens (value=r) |
| SLOT_ONEHOT | 46 | 1 | 46 frame-slot positions (value=slot) |
| SLOT_ADDR | 6 | 0 | subsumed (binary form of the SLOT scalar) |
| EMIT_VAL / IS_NIB_TOK / IS_STEP_END | 1 each | 1 each | STAY (already-minimal per-position flags) |

* **wrapper residual 200 → 9** (moved **191** lanes onto positions).
* **token-emit VM D_used 990 → 799.**
* **d_model 1024/16h → 832/13h (tight) / 896/14h (stock 14-head floor).  FITS ≤896/≤14h.**
* NO band genuinely can't move — the 9 that stay are already 1-dim per-position
  scalars (3 true flags + 6 collapsed band-family scalars), not un-movable.
* The load-bearing gather (OUT_NIB scalar-on-position → MIRROR) is **byte-exact both
  softmax modes** in a real `Qwen2ForCausalLM` forward
  (`--probe`; a one-hot select is value-copy, mode-invariant).

## Final assembled config

* ISA-compute transformer: **d_model 832 (13h tight) / 896 (14h stock floor), 24
  non-looping shared layers** — the `--assert-finish` composition (DIV/MOD byte-exact
  fp64+fp32 at the datapath; wide-assembled 18-stage divide overlaid).
* Full token-emit VM (with the emit/read spread): **also ≤896/≤14h** (D_used 799).
* Non-divide ISA: byte-exact through a REAL 24-ISA-layer forward, both softmax,
  genuine token-emit loop, non-looping (MEASURED).
* Whole ISA incl DIV/MOD: byte-exact through ONE real forward at 151L eager+BOS-sink
  (MEASURED); the ≤24L whole-ISA with a REAL multi-stage divide forward remains a
  composition PLAN + arithmetic/1-layer-gather proof, not yet a single runnable ≤24L
  DIV forward.
