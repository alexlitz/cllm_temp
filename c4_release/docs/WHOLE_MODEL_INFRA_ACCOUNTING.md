# WHOLE_MODEL_INFRA_ACCOUNTING.md — does R=376 capture ALL learned weights of `Fp64WholeFullISAVM`?

**Task.** MEASURE-ONLY audit of the fp64-whole clever min-flop VM
(`Fp64WholeFullISAVM`, `examples/clever_fp64_whole_runtime.py`; base
`FullISACleverVM` in `examples/clever_vm_fullisa.py`; ALU cells in
`examples/clever_fp64_blogspec_alu.py`). Confirm the census's `R=376`
(`examples/c4_census.py`, `--dump-fp64`) is the COMPLETE learned/baked weight
set INCLUDING all transformer infrastructure — attention, norm, bias, positional,
frame — or find what it misses. **No model changes.** Golden
`174ece66 / e50521f3 / 1c04c3fd` byte-identical (this doc + the analysis tool are
under `docs/` + `tools/`, off every model build path; `--golden-check` asserts it).

Every number below is **computed from the actual cells** by
`tools/whole_model_infra_accounting.py` (and cross-checked against
`examples/c4_census.py`), not hand-typed.

---

## TL;DR

- **R = 376** (the census headline) is CORRECT for the scope the census defines:
  the ALU + memory-CAM + dispatch-sequencer + embed/unembed op-cell union of the
  neural datapath. **+30-token register frame → R = 433.**
- The machine is **procedural**, not an `nn.Module` transformer: `PC/SP/BP/AX`
  are fp64 scalars, one `step()` = fetch → one-hot decode → per-op candidates →
  one-hot commit. So there is **no per-layer norm/attention/bias tensor stack**
  to miss — those categories are genuinely **parameter-free / structural** (see §3).
- **The ONE genuinely-used baked-weight piece OUTSIDE R=376** is the **neural
  stdin `READ(0)` head** (`blogspec_model.Attn`, §704-712) that the live VM builds
  and runs whenever a program does `READ(fd=0)`: **2,328 nonzero** (n_heads=8),
  of which **2,048 is identity value-passthrough** (`W_v`) and only **280** is
  non-passthrough (`W_q`+`W_k`+`W_o`+ALiBi). The census standard *acknowledges*
  this head carries weights but does **not** roll it into the R breakdown.
- **Complete learned/baked total, whole model** = `433 (+frame) + 2,328 (stdin
  head) = 2,761` nonzero positions. Compute-vs-infra: **ALU 88 vs infra 288**
  (CAM 10 + dispatch 256 + embed 22), plus the 2,328 I/O-boundary head if you
  count the READ(0) path.
- **N-dense** (all scaffolding materialized, standard dense transformer of the
  same geometry, tied) = **42,240**; N-unrolled (depth 7, untied) = **207,360**.
  Never materialized (integer formula).

---

## 1. Method

The running machine is **not** a torch `nn.Module` with a `named_parameters()` /
`named_buffers()` graph. It is a procedural fetch-decode-execute loop
(`CleverVM.step` → `FullISACleverVM` → `Fp64WholeFullISAVM`):

- Registers `PC/SP/BP/AX` are single fp64 scalars per lane (whole 32-bit value).
- Memory is `SortedWholeCAMMemory` (a per-lane `dict` + `bisect` searchsorted
  read) — a byte-exact host collapse of a softmax1+ALiBi latest-write-wins CAM.
- Each opcode's next-state is a pure fp64 expression; the commit is
  `Σ_k onehot_k · candidate_k` (a mul-add reduction == a one-hot gather).

So the "weights" are the **nonzero tensor entries of the op-cell torch modules**
the datapath's arithmetic is realized by (the census's `_nz(cell)` =
`Σ cell.count_nonzero()`), PLUS the enumerated structural framing/dispatch/embed
scalars. That is exactly what the census enumerates. This audit therefore:

1. re-runs the census component enumeration (below, all live),
2. explicitly checks each transformer-infra category (attention / norm / bias /
   positional / frame / dispatch / embed) for a stored tensor the census omits,
3. enumerates the **one** genuinely-used baked head outside the op-cells (stdin
   READ), and
4. restates N-dense.

Run: `PYTHONHASHSEED=0 python tools/whole_model_infra_accounting.py`
(and `PYTHONHASHSEED=0 python examples/c4_census.py --dump-fp64`).

---

## 2. The full accounting table

| category | component | realized nnz (R) | dense (N contribution) | learned or structural |
|---|---|---:|---|---|
| compute/ALU | ALU add/sub (§591) | 7 | — | learned (baked SwiGLU consts) |
| compute/ALU | ALU mul (§593 direct) | 8 | — | learned (baked SwiGLU consts) |
| compute/ALU | ALU div/mod (§653 log-sink) | 31 | — | learned (baked log-sink + §555 magic + ±1) |
| compute/ALU | ALU bitwise OR (bit-explode) | 10 | — | learned (baked per-bit §593 + combine) |
| compute/ALU | ALU bitwise AND (bit-explode) | 8 | — | learned |
| compute/ALU | ALU bitwise XOR (bit-explode) | 10 | — | learned |
| compute/ALU | ALU cmp (§574 zero-detector) | 12 | — | learned (baked 3-SiLU 2nd-difference) |
| compute/ALU | ALU shift (§597) | 2 | — | learned (scale-2 + 2^32 mask) |
| **compute/ALU subtotal** | | **88** | | |
| infra/memory | memory CAM (LI/LC/SI/SC) | 10 | — | learned (8 match-lanes + temp + value-read) |
| infra/dispatch | neural-dispatch sequencer | 256 | — | structural (one-hot decode 31 + 7-ch commit 217 + 8 framing scalars) |
| infra/embed | embed + unembed (LM-head) | 22 | — | structural (12 token-embed + 10 LM-head decode) |
| **infra subtotal** | | **288** | | |
| **CENSUS TOTAL R (no frame)** | | **376** | N-tied 42,240 / N-unrolled 207,360 | |
| frame *(--frame)* | 30-token nibble register frame | +57 | — | structural (reused cells; small-int nibble ids) |
| **CENSUS TOTAL R (+frame)** | | **433** | | |
| I/O infra *(un-counted in R)* | neural stdin `READ(0)` `Attn` head | **2,328** | — | baked, near-all identity passthrough (see §4) |
| **WHOLE-MODEL learned/baked total (+frame + stdin head)** | | **2,761** | | |

The census asserts `R == looped == positions` for these weight-tied machines (one
physical copy of each cell). The dispatch 256 = `31` one-hot decode rows +
`7 × 31 = 217` commit-mux rows (PC/SP/BP/AX + write addr/val/active) + `8` shared
framing scalars.

---

## 3. Each transformer-infra category, explicitly

The 7 categories the task asks about, each checked against the actual code:

1. **Attention Q/K/V/O (the datapath).** The compute datapath has **no learned
   attention matrices** — register/ALU state is scalar arithmetic, the memory
   read is a `dict`+`bisect` CAM (`SortedWholeCAMMemory`). The census's "memory
   CAM = 10" is the representative footprint of that CAM *read method*
   (`MemoryCAMptr` `MemoryCAMCell`: 8 nibble match-lanes + 1 temperature + 1
   value-read). The **only** real Q/K/V/O matrices in the running model are in
   the stdin READ head (§4), which is I/O-boundary, not the ALU datapath.
   → In R only as the 10-nnz CAM; the READ head's Q/K/V/O are un-counted (§4).

2. **RMSNorm / LayerNorm.** **NONE.** `blogspec_model` is explicit: *"No RMSNorm
   (the c4 weights are hand-baked so LayerNorm-free residual streams)."* An
   `RMSNorm` class exists but is unused on this path; the stdin `Attn` is built
   `norm=none`. → **parameter-free** (a fixed compensator lane would be structural
   even if enabled). Zero per-layer norm weights to count.

3. **Biases.** **NONE at the module level.** `Attn.forward` is
   `F.linear(x, self.W_q)` with **no bias argument** (same for K/V/O). The SwiGLU
   ALU "biases" the spec references (the gate-bias `1.0`, the up-bias) are **not**
   separate bias vectors — they are already inside each ALU cell's
   `count_nonzero()` (e.g. `AddSubCell.b_gate`, the §574 `zd_up_biases`), so they
   are **counted in the 88**. No un-counted bias tensor.

4. **Positional.** **ALiBi**, and it is **parameter-free**: `Attn` registers
   `alibi_slopes` as a **buffer** (`register_buffer`), a fixed geometric ladder
   `2^(-8/H·(k+1))` recomputed each forward — no learned positional embedding
   table anywhere. → structural. (The census counts the `n_heads` slope *values*
   as part of the stdin-head footprint in §4 only because that head copies them
   in; on the ALU datapath there is no positional tensor at all.)

5. **The 30-token register frame (#963, +57 positions).** Shared reused cells
   (value→byte→nibble split 3 + emit fetch head 4 + ingest slot-decode 8 + 5
   per-register read CAMs 20 + 6 frame markers + 16 nibble-token LM-head rows =
   **57**). → **counted in R=433-with-frame** (`--frame`), structural (small-int
   nibble ids). Not learned matrices.

6. **The dispatch/sequencer (256).** This **is** the full control unit for the
   neural datapath: opcode one-hot **decode** (31), the **commit** mux for
   PC/SP/BP/AX + the 3 memory-write channels (7 × 31 = 217), and the 8 shared
   per-step framing scalars (PC+1, SP±4 stride, value-fold `mask+1`, sign base,
   JSR+1, ENT frame 0, branch gate 0, LEV +8). Fetch/decode/commit/PC-SP-BP are
   ALL here — no control logic lives elsewhere on the datapath. → structural
   (one-hot `1.0` gather + framing consts), counted.

7. **Embed/unembed (22).** = 12 token-embed + 10 LM-head decode. It is the
   digit-anchor **encode** (face-value rows 0..9) + LM-head **decode**, NOT a full
   `vocab × d_model` table — values are scalars, so no dense embedding matrix
   exists (correct: the sparse machine stores anchors, not a 276×64 table). → in R.

---

## 4. The one un-counted genuinely-used baked head: neural stdin `READ(0)`

`Fp64WholeFullISAVM.__init__` builds `NeuralIO(neural_stdin=True)`
(`clever_vm_fullisa.py:518`) → `InputKVStream(neural=True, n_heads=8)` →
`IOPositionBuffer`. When a program dispatches `READ(fd=0)`, the boundary calls
`IOPositionBuffer.read_run_neural`, which builds a **real `blogspec_model.Attn`**
(softmax1 + ALiBi) and runs a genuine attention forward over the input token
stream (a shared BOS-key marker + one row per buffered byte). This is a
genuinely-used baked head, and it is **NOT** in R=376.

Its realized nonzero (built exactly as `read_run_neural` / the census's
`_neural_io_head_nonzero(8)`):

| tensor | nnz | role |
|---|---:|---|
| `W_q` (shared BOS key, per head) | 8 | 1 scalar/head — the reference key |
| `W_k` (shared BOS key, per head) | 8 | 1 scalar/head |
| `W_v` (value passthrough, 256/head) | 2,048 | 256-wide **identity** passthrough of the byte one-hot, per head |
| `W_o` (head-0 value fold, 256) | 256 | head-0 **identity** fold back to the read lane |
| `alibi_slopes` | 8 | parameter-free geometric ladder (buffer) |
| **total (n_heads=8)** | **2,328** | |

**Character of these weights:** near-all (2,048 of 2,328) is **identity
value-passthrough** — `W_v` copies the byte one-hot straight through, `W_o` folds
head-0 straight back. Only **280** (`W_q 8 + W_k 8 + W_o 256 + alibi 8`) is
non-passthrough, and `alibi` is parameter-free. So this head adds **no new
learned numerical constants** beyond identity/one-hot/BOS-key routing — it is I/O
scaffolding, which is why the census scopes it out of the ALU-datapath R. But it
**is** a real attention module the live VM instantiates and runs, so a
*whole-model* count must list it. It is the **only** such omission.

The other 3 syscalls (OPEN/CLOS/PRTF file + stdout) and MALC/FREE/MSET/MCMP are
tool-call / inlined-bytecode → **0 new neural weights** (proven in
`clever_vm_fullisa._lib_subroutine_new_params`: every opcode in each inlined body
is one the 31-op dispatch already carries).

---

## 5. Compute-vs-infra split (refined)

- **ALU compute = 88** (add 7, mul 8, div 31, bitwise 28, cmp 12, shift 2).
- **Infra = 288** = memory CAM 10 + dispatch/sequencer 256 + embed/unembed 22.
  (Norm 0, bias 0, positional 0 — all parameter-free/structural.)
- **+ frame = 57** (structural) when `--frame`.
- **+ stdin READ head = 2,328** (I/O-boundary attention, mostly identity) if the
  READ(0) path is included in a whole-model count.

So the previously-quoted **ALU 88 vs infra 288** stands *for the census scope*;
the honest whole-model refinement adds the frame (57, structural) and the stdin
head (2,328, I/O infra) — and confirms there is **no** un-counted norm / bias /
positional / per-layer attention weight stack.

---

## 6. N-dense (all scaffolding materialized)

Standard dense transformer densification of the same geometry
`(vocab=276, d_model=64, hidden=64)`, integer formula, never materialized:

- **N-tied = 42,240** — `embed(276·64) + 1·(attn 4·64² + FFN 2·64·64) + tied unembed(0)`.
- **N-unrolled = 207,360** — depth = deepest op-chain (DIV/MOD = 7), untied unembed.

This is the ~3-4-orders-larger dense equivalent (the OOM-flavoured number) that
the sparse weight-tied machine avoids; R=376 (≈180× smaller than N-tied) is the
actual on-disk/in-memory artifact size.

---

## 7. Genuinely parameter-free (no stored weights)

- **ALiBi slopes** — fixed geometric ladder, `register_buffer`, recomputed per forward.
- **softmax1** — the implicit `+1` ZFOD sink in the denominator.
- **Identity register routing** — `PC/SP/BP/AX` are scalars + floor/mask; the
  memory read is `dict`+`bisect`; the commit is a one-hot mul-add gather (value `1.0`).
- **RMSNorm compensator** — unused on this path (model is norm-free).
- **dispatch one-hot `1.0` gather** — the selection value, a structural constant.

---

## 8. Verdict

1. **R=376 captures all learned weights of the neural ALU datapath + its control
   fabric + embed** (ALU 88 + CAM 10 + dispatch 256 + embed 22). **+frame → 433.**
   It does **not** miss any norm / bias / positional / per-layer-attention tensor
   — those are genuinely parameter-free/structural (the machine is norm-free,
   bias-free, ALiBi-buffer, procedural-scalar).
2. **The one genuinely-used baked head OUTSIDE R** is the neural stdin `READ(0)`
   `Attn` head: **2,328 nonzero** (2,048 identity value-passthrough + 280
   non-passthrough incl. parameter-free ALiBi). A whole-model count should list
   it as I/O-boundary infra.
3. **Complete whole-model learned/baked total = 433 (+frame) + 2,328 (stdin head)
   = 2,761** nonzero positions.
4. **Compute-vs-infra = ALU 88 vs infra 288** (census scope); + frame 57 + stdin
   head 2,328 for the whole model.
5. **N-dense (tied) = 42,240** (all scaffolding materialized); N-unrolled = 207,360.

Measure-only; golden `174ece66 / e50521f3 / 1c04c3fd` byte-identical
(`examples/c4_census.py --golden-check` OK; this doc + tool are off the build path).
