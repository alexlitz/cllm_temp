# The Generic c4-on-transformer Runtime — design + consolidation plan

**Status:** DESIGN + CONSOLIDATION-PLAN (no model load, CPU/code-reading only).
**Branch/SHA:** `realwidth-fullstack-fps-2026-08-21` @ `8fb362f7` (worktree branch
`worktree-agent-accc6f97318007ede`).
**Golden:** `174ece66` — UNTOUCHED (this doc + the optional skeleton are off the
model build path; nothing here bakes weights or reads env at build time).
**Constraint:** `PYTHONHASHSEED=0`, no dense/108GB path, local commit do-not-push.

Bottom line up front (the answer to the brief):

> **Design one `run(bytecode, stdin, *, max_steps) -> stdout` that is program-agnostic
> and byte-exact, and it already has a working core.** The generic runtime is a thin
> program-agnostic façade over the **family-(b) draft→verify pipeline** that is ALREADY
> built and composes most levers: `pf_speculative.speculative_run` (native-c4
> `draft_pf_program` → whole-stream like-op/block-batched neural `verify_blocks`), with
> block-skip / direct-CAM / sorted-KV / bounded-KV / banded-attn / selective-fp64 /
> eviction / pos-sparse all wired as env-gated levers on THIS path. The two "model
> families" do NOT need to unify to ship `run()`: **the runtime targets family (b)
> (`nibble_pure_forward_complete` → `compact_alloc`, golden `174ece66`), and family
> (a)'s only unique asset — the 81-block lean radix-16 divide — is ported in as a
> DIV/MOD *block set*, not by merging the two model builders.** The honest incremental
> build cost of the façade + a cross-program test harness is **~1.5–2.5k LOC of glue
> (2–4 focused sessions)**; the DIV-block port is a **separate, larger, byte-exactness-
> gated effort (~1–2 sessions once the divide-block interface is pinned)** that is
> OPTIONAL for a v1 runtime (family (b)'s existing base-16 long division is already
> byte-exact — the lean divide is a *speed* upgrade for DIV-heavy programs, not a
> correctness requirement).

---

## 0. The three execution substrates (the thing the brief's "two families" undercount)

Reading the code surfaces **three** substrates, not two. This matters for the design
because the levers are split across them and the generic runtime must pick ONE forward
engine and treat the others as the *draft* or as *alternatives*:

| substrate | what it is | where the forward runs | role in `run()` |
|---|---|---|---|
| **native-c4 draft** | the deterministic ISA interpreter (`isa.interpret`, `draft_pf_program`) | Python/C, zero neural forwards | the **draft** side of draft-verify — proposes the whole token stream + store_log for free |
| **transformer verify (families a/b)** | the neural block stack that ACCEPTS/REJECTS the draft byte-exactly | PyTorch `model.forward` on GPU | the **authoritative** side — the "on-transformer" claim lives here |
| **all-C runtime** (`onnx_runtime_nibble_allc.c`) | the WHOLE transformer VM (COO weights `.incbin`'d) ported to C, zero Python | native C, pthreads | a **self-contained deployment** of the SAME neural forward; carries its own `ALLC_*` levers |

The all-C runtime is why `#768/#769/#770` (burst-I/O, block-skip, eviction) show up in
`onnx_runtime_nibble_allc.c` and not in the Python tree — they are the *native-C mirror*
of the Python levers (`C4_IO_BURST` ↔ `--io-burst`, `C4_STEP_BLOCK_SKIP` ↔
`--block-skip`, `C4_EXACT_EVICT` ↔ `--evict`). **The generic `run()` targets the Python
draft→verify path** (it is the flexible, GPU-accelerated, all-lever-composable one); the
all-C runtime is the *shippable static-binary* variant of the same design and is served
by the SAME lever set (see §6).

---

## 1. Lever inventory (file / flag / family / status)

Every lever below is proven byte-exact somewhere. "Family" is which forward engine it
attaches to: **(b)** = the standalone-transformer draft-verify path (the runtime base),
**(a)** = the fused-Qwen VM, **draft** = the native-c4 draft, **allc** = the C runtime,
**render** = the render-fixture megakernels (a family-(b) block-0/megablock structure).

### 1.1 Block-skip / opcode-routed MoE (only the active op's blocks fire)

| lever | file | flag | family | status |
|---|---|---|---|---|
| per-op live-block NAME schedule | `c4_min/step_block_skip.py` (`StepBlockSkipRunner`, `build_live_index`) | `C4_STEP_BLOCK_SKIP` (+ `C4_KV_STACK` on) | (b) | **in-tree, byte-exact** (cumulative-sound set, corpus-verified) |
| batched per-op live-mask | `c4_min/_step_block_skip_fast.py` / `C4_BATCHED_BLOCK_SKIP` | `C4_BATCHED_BLOCK_SKIP` | (b) | in-tree |
| opcode-routed megablock (Fix B #938) | `_agent_opcode_routed_megablock.py` (branch `consolidate-perstep-levers`@`2fb643b0`) | — | (b) | branch-only, measured |
| ALLC per-op block-skip (#769) | `onnx_runtime_nibble_allc.c` | `ALLC_BLOCK_SKIP` / `--block-skip` | allc | in-tree (`.c`), echo 40.9× fewer blocks |
| conditional block sparsity (per-op active-unit gather → dense GEMM) | `c4_min/perlayer_conditional_sparse.py` (`ConditionalBlockLean`) | — (thr=0 always L∞=0) | (a) | in-tree, L∞=0 vs dense |

`step_block_skip.build_live_index` is the canonical schedule: `{op → [block_idx]}`, a
`None` key = full-block fallback. DIV/MOD are operand-dependent → run the whole
contiguous `alu-div*` span (static, CUDA-graphable). This is THE block-skip lever the
runtime composes first (it picks the block set every other lever then operates on).

### 1.2 Whole-program like-op / position batching + native-c4 draft-verify

| lever | file | flag | family | status |
|---|---|---|---|---|
| draft (native-c4, zero forwards) | `c4_min/pf_speculative.py` (`draft_pf_program`) | — | draft | **in-tree, the run pivot** |
| block-wise neural verify | `c4_min/pf_speculative.py` (`verify_blocks`, `speculative_run`) | `block_steps`=K arg; `C4_GPU_VERIFY`, `C4_BATCHED_DECODE` | (b) | **in-tree, the run pivot** |
| whole-frame like-op batching | `_agent_wholeframe_likeop_fps.py` (branch `render-on-transformer-realtime`@`44811fb6`, a624644a) | — | render/(b) | branch-only, measured (== gcc render) |
| FFN-only block-span → one masked graph (#880) | `c4_min/pf_kbatch.py` (`KBatchBoundedBlock`) | `C4_WHOLESTEP_GRAPH` | (b) | in-tree |
| block-0 S-chunk-loop → one graph | `c4_min/whole_step_graph.py` | `C4_WHOLE_STEP_GRAPH` | (b) | in-tree ⚠ name collides w/ above |

`speculative_run` is the existing top-level family-(b) API: draft the stream, verify it
block-wise on the sparse model, PASS iff every decoded step-register matches the draft
AND final AX == expected. The soundness contract is proven (42/42 corruption cases
reject, never accept-wrong). This is the pipeline the generic `run()` wraps.

### 1.3 Render kernels (depth-fusion / rows-per-warp / v→o pre-collapse)

| lever | file | flag | family | status |
|---|---|---|---|---|
| depth-fused register-band megablock | `_agent_depthfused_registerband.py` (branch `render-on-transformer-realtime`@`44811fb6`, `worktree-agent-adb7100497`@`c66e1301`) | — | render/(b) | branch-only |
| rows-per-warp compact broadcast-MAC | `_agent_persistent_occupancy_base.py` (`worktree-agent-ac1b4f23`@`d4bbb7be`) | — | render/(b) | branch-only, **the load-bearing 3×** (base 5.0→1.68 ns) |
| v→o linear pre-collapse | `_agent_base_fused_registerband.py` (same branch) | — | render/(b) | branch-only |
| consolidated stack API | `render_on_transformer_realtime.py` (branch `render-on-transformer-realtime`@`44811fb6`) | — | render/(b) | branch-only, e2e 39 fps @2-GPU |

**These are family-(b) kernels.** They were measured on the render *fixtures*
(`_agent_truly_fused_megakernel.py`: `ConnectedBlock0` block-0 structure, `MegaOpChain`,
`SortedKV`, the doom render histogram), which mirror the family-(b) block-0 + megablock
residual-band structure. They are Triton/CUDA replacements for the *inner GEMM* of a
family-(b) block; they do not change semantics (byte-exact, fp32 sum-order noise 33–52×
under the 0.5-nibble decode margin). **Porting cost to the generic runtime = wiring them
as the block-0 / megablock kernel behind an env flag; no re-derivation.** They live only
on the render branch today.

### 1.4 Sorted-KV / direct-CAM O(1) reads

| lever | file | flag | family | status |
|---|---|---|---|---|
| sorted-KV (searchsorted O(log S) + int-CAM) | `SortedKV` in `_agent_truly_fused_megakernel.py` (render branch); #933 | — | render/(b) | branch-only, measured (reads 1796→~2 ns) |
| direct-CAM batched (Doom O(1) address-CAM) | `c4_min/direct_cam_batched.py` | `C4_DIRECT_CAM_BATCHED`, `C4_DIRECT_CAM_VEC`, `C4_DIRECT_LOCAL_CAM` | (b) | **in-tree, byte-exact** |
| direct-CAM read (global-CAM softmax → gather) | `c4_min/nibble_evict_schedule.py` (`resolve_load_rows`) + `ComposedFastPath` (`bench_composed_fast_path.py`) | `C4_DIRECT_CAM_READ` | (b) | in-tree |
| self-emu direct-CAM (#831) | `c4_min/selfemu_direct_cam.py` (`gather_global_ctx`) | `C4_SELFEMU_DIRECT_CAM` | (b) bounded/K-batch | in-tree |

The byte-exactness argument is identical across all four: a global-CAM head's softmax1
output at a query row is EXACTLY the address-CAM winner's V vector (weight≈1 on the
latest-write-wins winner, +1 sink → ZFOD 0 on an unwritten address). The draft KNOWS
that winner (`resolve_load_rows`), so the read direct-gathers it — makes attention
STATIC (no runtime cache dependence). This is the lever that removes the residual O(S)
attention on read-heavy programs (self-emu, Doom).

### 1.5 Bounded-KV / banded local attention

| lever | file | flag | family | status |
|---|---|---|---|---|
| bounded-KV incremental (#746) | `c4_min/pos_sparse_bounded.py` (`BoundedBlock`), `c4_min/pf_kbatch.py` (`KBatchBoundedBlock`) | via pos-sparse / K-batch path | (b) | **in-tree, byte-exact** |
| banded sliding-window local attn (#780) | `c4_min/banded_local_attn.py` | `C4_BANDED_LOCAL_ATTN` (+ `C4_BANDED_SQ_CHUNK`) | (b) | **in-tree, byte-exact** (O(S·W), W=96, true horizon ≤28) |
| position-sparse bounded forward | `c4_min/pos_sparse_forward.py` | `C4_POS_SPARSE` | (b) | in-tree |

Bounded-KV collapses the LOCAL (ingest) heads' K/V-over-S floor; banded scores only the
last-W keys (byte-exact because a local head's weight past the window is exactly 0). The
GLOBAL address-CAM heads are handled by §1.4 (direct-CAM), not here — the two compose
(bounded/banded for local, direct-CAM for global).

### 1.6 Selective-fp64 (LEA-snap block only, #748)

| lever | file | flag | family | status |
|---|---|---|---|---|
| per-block fp64 override | `c4_min/pf_kbatch.py` (`FP_FRAGILE_BLOCK_NAMES=("lea-addr-nib",)`) | `C4_FP64_BLOCK_NAMES` (default `lea-addr-nib`), `C4_FP64_ALL` | (b) | in-tree |
| CAM division-staircase dtype | `c4_min/baked_attention.py` (`_DTYPE=torch.float64`, hardcoded) | — (should-be-flag) | (b) | in-tree, hardcoded fp64 |

`analyze_fp64_blocks.py` proved exactly ONE block (`lea-addr-nib`) is fp-fragile; the
rest run fp32. The runtime default = fp32 everywhere except the fp64-fragile set (a
config knob).

### 1.7 Eviction / keep-heap (arbitrary-length streams)

| lever | file | flag | family | status |
|---|---|---|---|---|
| O(steps) exact-evict schedule | `c4_min/nibble_evict_schedule.py` | `C4_EXACT_EVICT`, `C4_EVICT_SCHEDULE` | (b) | in-tree |
| free-driven eviction / keep-heap (#770) | `onnx_runtime_nibble_allc.c` | `ALLC_EVICT` / `--evict` / `--evict-w=W` | allc | in-tree (`.c`) |
| KV prune (cosine / faithful) | `pf_speculative.py` (`prune_interval` arg) | `C4_KV_PRUNE_FULL_COSINE`, `C4_FAITHFUL_ATTN_EVICT` | (b) | in-tree |

Eviction keeps RSS FLAT at ~heap+window over arbitrary-length I/O (echo/cat/yes on
megabyte streams). Free-detection is O(steps) off the draft (last-read+1 liveness), NOT
an O(S²) prune. Note: on the per-step re-embed path exact-evict is a NO-OP (fresh embed
each step); it matters on the batched-verify KV path.

### 1.8 Burst I/O + 65535 widening

| lever | file | flag | family | status |
|---|---|---|---|---|
| burst PRTF/READ syscall (#768) | `c4_min/nibble_filesys.py` (draft side) + `onnx_runtime_nibble_allc.c` | `C4_IO_BURST` / `--io-burst` | draft/allc | in-tree, 41.6× echo / 13.9× cat, byte-exact vs unix |
| I/O via §Memory (TOOL_CALL boundary) | `c4_min/nibble_filesys.py` (`OPEN/READ/CLOS/PRTF`, `STDIN_FD=0`) | — | draft | in-tree |
| 65535 / >2^16 widening | `nibble_pure_forward_complete.py` wide gates; commit `ac8091e0`, #789/#790 | `C4_CODE_ADDR_BITS`, `C4_MEM_ADDR_BITS`, `C4_PC_WIDE`, `C4_GLOBAL_ADDR32` | (b)/doom-build | in-tree, gated (golden-neutral off) |

Two I/O modes, both byte-exact: STRICT (one forward per output byte, faithful c4 loop)
and BURST (the runtime does the whole buffer in one op). The draft's I/O runs through
`nibble_filesys` (PRTF → stdout bytes, READ → §Memory KV rows so a later LC reads them).

### 1.9 Per-op precision/radix config (the 4-axis toggle — orthogonal knob surface)

`c4_min/opconfig.py` + `C4_OPCFG_<OP>_{PRECISION,RADIX,EXTRACTION,RECURRENCE}` (see
`docs/TOGGLE_SCHEMA.md`). DEFAULT (all unset) == golden `174ece66`. This is a
SIZING/FITTER surface today (not yet a re-baked running VM), so the runtime exposes it
as a config passthrough but does NOT depend on it for byte-exactness. Recurrence (`tied`)
is only legal on a looped/UT model — REJECTED on stock feed-forward Qwen2.

---

## 2. The two-family split — the decision + porting plan

### 2.1 What the split actually is (from `c4_min/CANONICAL_FULL_ISA_MODEL.md`)

| | **family (a)** | **family (b)** |
|---|---|---|
| build | `qwen_full_vm.build(...)` → `full_native_fast.py` | `nibble_pure_forward_complete` → `compact_alloc.build_compact_sparse_streaming` → `bench_composed_fast_path` |
| base model | real `Qwen2Model.forward` (RMSNorm layers) | standalone blogspec `Transformer` (softmax1 + ALiBi, norm-free) |
| divide | **lean radix-16, 80 blocks** (`div_radix16_lean`, `C4_DIV_LEAN` default); 107 applied/DIV step | base-16 long division, **~186 blocks**; 238 applied/DIV step |
| block-skip | **NOT wired** (runs all 107 with sparse-FFN gather) | **wired** (`step_block_skip`, direct-CAM, `ComposedFastPath`) |
| direct-CAM | no | **yes** |
| golden | its own gate | **`174ece66`** (the release golden) |
| honest ms/step | ~7–9 ms/step B=1 (no per-op skip) | 49 ms/step composed (deeper divide) |

### 2.2 The decision: **base the runtime on family (b).** ✅

Reasons, in priority order:
1. **The golden `174ece66` lives on family (b).** Byte-exactness gating is against this
   family's fingerprint — building on it means the runtime is golden-checkable directly.
2. **Family (b) already has the composition** the brief asks for: block-skip +
   direct-CAM + bounded/banded attn + eviction + pos-sparse + the draft-verify pipeline
   (`speculative_run`) are ALL on this path and proven byte-exact TOGETHER
   (`bench_composed_fast_path`/`ComposedFastPath` verify the composition vs full-238
   dense on the arith/branch/JSR-LEV/memory/mul/div/nested battery).
3. **Family (a) has block-skip NOT wired** — adopting (a) means building the whole
   block-skip + direct-CAM composition from scratch on the Qwen substrate. That is the
   larger, riskier path.
4. The render kernels (§1.3) are family-(b)-shaped (block-0 + megablock band).

### 2.3 What must be ported FROM family (a): the lean divide only

Family (a)'s single unique asset is the **81-block lean radix-16 divide**
(`div_radix16_lean`, 875/875 standalone byte-exact) — it is ~2.3× shallower than family
(b)'s ~186-block base-16 long division, and DIV/MOD is 1% of steps but ~18.7% of family
(b)'s composed weighted cost. Porting plan:

- **Interface:** `div_radix16_lean` is already a standalone block set with a
  `.measure()` byte-exact gate (fp64 AND fp32, 875/875). Port = expose its 80 blocks +
  the 1 result-copy relay as a **DIV/MOD block group** that slots into family (b)'s block
  list where the `alu-div*` span sits today, and update `step_block_skip._SPAN_OPS` /
  `div_span` to point at the lean span instead of the long-division span.
- **Incompatibilities to resolve** (the honest list):
  - **Op decode / operand bands.** `div_radix16_lean` was authored against family (a)'s
    nibble bands (`nibble_alu32` layout); family (b) has its own `PureForwardCompleteLayout`.
    The port must re-address the divide's read/write bands onto (b)'s layout (mechanical
    but must be byte-gated: the divide reads STACK0/AX operand nibbles, writes AX result
    nibbles — same *roles*, different *dim positions*).
  - **Recurrence.** Family (a) folds the 9-block lean iteration body into ONE stored
    block applied 8× (`recurrent_divmod=True`). Family (b) is a plain block stack (unrolled).
    The port lands UNROLLED (80 distinct blocks) unless (b) also grows a recurrent-core
    apply — the unrolled form is byte-identical and is the safe v1.
  - **Norm.** Family (a)'s divide runs inside RMSNorm layers; family (b) is norm-free
    additive residual. The divide gadget is norm-agnostic (it operates on integer nibble
    bands with r≈1 RMSNorm), so this is a no-op in practice but MUST be gated.
- **Cost:** ~1–2 focused sessions once the band-remap is written, all behind the
  existing byte-identity gate (`div_radix16_lean.measure()` + a family-(b) in-VM DIV/MOD
  grid == `isa.interpret`). **This is OPTIONAL for a v1 runtime** — family (b)'s existing
  long-division DIV/MOD is already byte-exact; the lean port is a *speed* upgrade for
  DIV-heavy programs (self-emu, compute), gated behind `C4_DIV_LEAN` on the (b) build.

### 2.4 Do the families need to UNIFY? — **No.**

Unifying the two model BUILDERS (one `Qwen2Model` that is also the standalone blogspec
`Transformer`) is neither necessary nor cheap: the norm structure, block layout, and
divide differ, and unification would be a byte-exactness-breaking rewrite of BOTH
goldens. **The pragmatic, honest recommendation is exactly what the brief anticipated:**
the runtime targets family (b); family (a)'s lean divide is imported as a block set. The
two families continue to co-exist as *builders*; the runtime consumes ONE built model
(family (b), optionally with the lean-divide block group swapped in).

---

## 3. The generic `run()` API + lever composition architecture

### 3.1 High-level API (program-agnostic, byte-exact, all levers by default)

```python
def run(bytecode: bytes,
        stdin: bytes = b"",
        *,
        max_steps: int | None = None,
        config: "RunConfig | None" = None) -> bytes:   # -> stdout
    """Execute ANY c4 bytecode byte-exact on the transformer, all levers composed.

    Program-agnostic: `bytecode` is a c4 program (Doom, self-emu, echo/cat/yes,
    matmul, quine — the program is JUST this arg). Returns the exact stdout the
    reference c4 VM (`./c4`) produces on the same (bytecode, stdin). Byte-exact by
    the draft-verify contract: a native-c4 draft proposes the stream, the family-(b)
    transformer forward ACCEPTS it row-by-row (never copies), stdout is the accepted
    PRTF byte sequence.
    """
```

`bytecode` is decoded to `List[isa.Instr]` via `isa` (the runtime accepts either raw
`(op,imm)` bytes or a pre-assembled `code` list). `stdin` seeds `STDIN_FD=0` for the
draft's `nibble_filesys` READ path.

### 3.2 Lower-level API (exposes the draft-verify pipeline)

```python
def draft(bytecode, stdin=b"", *, max_steps=None) -> "Draft":
    """Native-c4 draft ONLY (zero forwards): the whole token stream + store_log +
    resolved CAM reads + PRTF output. Wraps `pf_speculative.draft_pf_program`."""

def verify(model, L, code, draft, *, config) -> "VerifyResult":
    """Whole-program like-op/block-batched neural verify of a draft. Wraps
    `pf_speculative.verify_blocks` with the lever stack installed per `config`.
    Returns accepted-prefix + first-mismatch (a mismatch is a real model bug)."""

def run_verified(model, L, bytecode, stdin=b"", *, config) -> bytes:
    """draft() → verify() → stdout. The engine `run()` calls once a model is built."""
```

`run()` builds/loads the family-(b) model once (lean-resident, ~1 GB — NOT the 108 GB
dense path), caches it, and calls `run_verified`. `draft()`/`verify()` are exposed so a
caller can pipeline them across GPUs (native-c4 draft ~622M ips runs AHEAD of the
transformer verify; sustained fps = min(draft, verify) ≈ verify-bound).

### 3.3 Lever composition order (how they interact)

The composition is a **pipeline per VM step**, ordered so each lever narrows the work the
next one sees. This is exactly the order `ComposedFastPath` proves byte-exact today, plus
the render kernels and I/O on the ends:

```
bytecode ──► [DRAFT: native-c4]  draft_pf_program
                 │  emits: token-frame stream, store_log, resolved CAM reads,
                 │         PRTF bytes, evict schedule (last-read+1 liveness)
                 ▼
        ┌────────────────────────  per verify block (K steps) ─────────────────────┐
        │ 1. BLOCK-SKIP        step_block_skip.build_live_index[op]                  │
        │                      → the op's live block set (238→~7; DIV = lean span)  │
        │ 2. LIKE-OP BATCH     group the K steps by op-class → one coalesced kernel  │
        │                      per group (whole-frame like-op batching)             │
        │ 3. BLOCK KERNELS     depth-fused register-band + rows-per-warp broadcast-  │
        │                      MAC run the surviving live blocks' GEMMs (render      │
        │                      kernels; the load-bearing 3×), block-sparse-FFN COO   │
        │ 4. READS             direct-CAM (global heads) + sorted-KV (searchsorted)  │
        │                      → O(1)/O(log S) gather, attention STATIC              │
        │ 5. LOCAL ATTN        bounded-KV + banded local attn (score last-W keys)    │
        │ 6. PRECISION         selective-fp64 on the LEA-snap block only; fp32 rest  │
        │ 7. DECODE + ACCEPT   _snap_lane / nibble-argmax; accept iff == draft       │
        └───────────────────────────────────────────────────────────────────────────┘
                 │  (KV path only) EVICTION: exact-evict frees dead rows → RSS flat
                 ▼
        [I/O]  BURST or STRICT: PRTF bytes → stdout ; READ bytes → §Memory KV
                 ▼
             stdout: bytes
```

Interaction invariants (why they compose without breaking byte-exactness):
- **block-skip → like-op batch:** skip makes the live-block SET static PER OP-CLASS, so
  each op-class is a fixed-shape graph → like-op batching groups the K steps by op-class
  and the render kernel runs each group once.
- **direct-CAM → static attention:** direct-CAM removes the runtime-cache dependence of
  the CAM heads, so attention is a static gather → CUDA-graphable with the FFN.
- **exact-evict → removes O(S²):** free-detection is O(steps) off the draft, so the KV
  path never runs an O(S²) prune. (No-op on the per-step re-embed path.)
- **bounded/banded (local) ⟂ direct-CAM (global):** the two attention levers cover
  DISJOINT head sets (local ingest vs global address-CAM) → they compose additively.
- **selective-fp64:** exactly the `lea-addr-nib` block runs fp64; everything else fp32.
  fp32 sum-order noise is 33–52× under the 0.5-nibble decode margin → 0 decode flips.

### 3.4 Config knobs (`RunConfig`)

```python
@dataclass
class RunConfig:
    # speculation / verify
    K: int = 64                 # block_steps — the speculation window (verify_blocks)
    device: str = "cuda:0"
    # address / IO widths
    mem_addr_bits: int | None = None    # C4_MEM_ADDR_BITS (None = build default)
    code_addr_bits: int = 12            # C4_CODE_ADDR_BITS
    io_len_bits: int | None = None      # burst-IO / 65535 widening extent
    io_mode: str = "burst"              # "burst" (C4_IO_BURST=1) | "strict"
    # precision
    fp64_blocks: tuple[str, ...] = ("lea-addr-nib",)   # C4_FP64_BLOCK_NAMES
    # eviction (long streams)
    evict: bool = True
    evict_window: int | None = None     # ALLC_EVICT_W analog
    # divide
    div: str = "longdiv"               # "longdiv" (b default, byte-exact) | "lean" (ported)
    # lever toggles (all default-on in the runtime; each has a kill-switch)
    block_skip: bool = True
    direct_cam: bool = True
    sorted_kv: bool = True
    banded_attn: bool = True
    render_kernels: bool = True        # depth-fused / rows-per-warp block kernels
    # opconfig passthrough (sizing surface; does not affect byte-exactness)
    opcfg: dict[str, str] | None = None
```

Each toggle maps to the env flag in §1 (the runtime SETS them via `setdefault` on the
built model, exactly like `C4_DOOM_FAST`'s `expand_doom_fast()`, so a hand-set env still
wins). **All levers default ON in the runtime** (the whole point); a kill-switch reverts
each to the golden softmax/dense path.

---

## 4. How ONE runtime serves all four program classes

The program is JUST the `bytecode` arg. The SAME `run()` serves all four because the
lever stack adapts to the program's *step mix*, not its identity:

| class | example bytecode | what dominates | levers that carry it |
|---|---|---|---|
| **Doom render (realtime)** | the id linuxdoom port (555K instrs) | render blits, huge like-op groups, heavy §Memory reads | like-op batch + render kernels (rows-per-warp) + direct-CAM/sorted-KV; block-skip on the non-render ops; multi-GPU K-split |
| **self-emu (M steps/s)** | the c4 VM emulating itself | O(S) address-CAM reads (~262k persistent KV/step), DIV-heavy | direct-CAM (#831 selfemu) + bounded-KV + lean divide + exact-evict; block-skip collapses non-DIV to ~7–26 blocks |
| **CLI (echo/cat/yes/eliza)** | the unix util c4 sources | arbitrary-length I/O streams | burst-I/O + eviction (keep-heap, RSS flat) + block-skip (echo 40.9× fewer blocks) |
| **arbitrary compute (matmul/quine)** | any c4 program | ALU mix, JSR/LEV, loops | block-skip + KV-stack (arbitrary depth) + lean/longdiv DIV/MOD; the plain draft-verify |

No program-specific harness: `run(doom_bytecode, ...)`, `run(selfemu_bytecode, ...)`,
`run(echo_bytecode, stdin)`, `run(matmul_bytecode, ...)` all hit the same pipeline. The
per-program harnesses (`render_on_transformer_realtime.py`, the self-emu bench,
`onnx_runtime_nibble_allc.c` CLI mode) are REPLACED by `run()` + a `RunConfig` preset
(the runtime ships `RunConfig.doom()`, `.selfemu()`, `.cli()`, `.compute()` presets that
just pick K / evict-window / io-mode / multi-GPU — the composition is identical).

---

## 5. Cross-program byte-exact verification matrix (plan — do NOT run; model agents busy)

The gate the built runtime must pass. Each row is `run(bytecode, stdin)` == the row's
oracle, byte-for-byte. These are the EXACT test programs + oracles:

| # | program | `bytecode` source | `stdin` | oracle | pass criterion |
|---|---|---|---|---|---|
| 1 | **Doom render slice** | id linuxdoom c4 port, title-frame render slice | — | gcc-compiled c4 ref framebuffer | framebuffer **SHA `5ee3dd86`** == gcc (== the current release gate) |
| 2 | **echo** | `echo.c` → c4 | `b"hello\n"` | `/bin/echo` / unix | stdout byte-identical |
| 3 | **cat** | `cat.c` → c4 | a fixed multi-KB file | `/bin/cat` | stdout byte-identical (both IO modes) |
| 4 | **yes** | `yes.c` → c4 | — (bounded `max_steps`) | `yes | head -cN` | first N bytes identical (streams; evict keeps RSS flat) |
| 5 | **self-emu forward slice** | the c4 VM bytecode emulating a small c4 program | the inner program | `isa.interpret` / numpy ISA reference | decoded register trace + AX == reference at every step |
| 6 | **compute: matmul** | a small integer matmul in c4 | — | numpy `A@B` mod 2^32 | final memory / printed result == reference |
| 7 | **compute: quine** | the c4 quine | — | the quine's own source bytes | stdout == bytecode (self-output byte-exact) |
| 8 | **65535-byte I/O** | echo/cat with a ≥65535-byte buffer | 65535+ random bytes | unix passthrough | stdout byte-identical (exercises `io_len_bits` / >2^16 widening) |

Verification method (per row): run `draft()` (native-c4) to get the reference stream,
then `verify()` (transformer) — the transformer must ACCEPT the whole draft (first
mismatch = FAIL). Row 1 additionally SHA-checks the framebuffer against gcc. Rows 2–4,8
diff stdout against the unix util. Rows 5–7 diff against the numpy/ISA reference. **The
golden `174ece66` fingerprint check runs FIRST** (build the family-(b) model, assert
`_fingerprint_build` == `174ece66`) — if the base model isn't golden, no row is
trustworthy.

Additional gates (borrowed from the existing harness discipline, CLAUDE.md):
- **fp-noise margin check:** assert the fp32 sum-order L∞ on a sample frame is < 0.5
  nibble (the 33–52× margin) so no decode can flip.
- **lever-off equivalence:** each lever's kill-switch must reproduce the same stdout
  (the composition is byte-exact WITH and WITHOUT each lever — the `ComposedFastPath`
  discipline).

---

## 6. Honest build-effort estimate — reusable-as-is vs needs-porting

### 6.1 Reusable AS-IS (in-tree, byte-exact, family (b))
- `pf_speculative.speculative_run` / `draft_pf_program` / `verify_blocks` — **the whole
  draft-verify engine.** This IS ~80% of `run()`.
- `step_block_skip`, `direct_cam_batched`, `selfemu_direct_cam`, `nibble_evict_schedule`,
  `banded_local_attn`, `pos_sparse_bounded`/`pos_sparse_forward`, `block_sparse_ffn`,
  `nibble_filesys` (I/O) — all in-tree, all flag-gated, all byte-exact.
- `compact_alloc.build_compact_sparse_streaming` — the lean-resident family-(b) build.
- `ComposedFastPath` (`bench_composed_fast_path`) — the proven composition of
  block-skip + direct-CAM + block-sparse-FFN on one forward (the composition template).
- `onnx_runtime_nibble_allc.c` — the shippable static-binary variant (its `ALLC_*`
  levers mirror the Python flags 1:1).

### 6.2 Needs PORTING / wiring (the actual new work)
| item | effort | risk | notes |
|---|---|---|---|
| **the `run()`/`draft()`/`verify()` façade + `RunConfig`** | ~800–1200 LOC | low | thin wrapper over `speculative_run`; sets lever env via `setdefault`, builds/caches the family-(b) model, decodes `bytecode`→`code`, seeds `stdin`, collects PRTF→stdout |
| **cross-program test harness (§5, 8 rows)** | ~500–800 LOC | low | mostly assembling the 8 bytecodes + wiring oracles; NO model changes |
| **render kernels → runtime** (§1.3) | ~300–500 LOC glue | med (Triton) | port `_agent_persistent_occupancy_base` / `_agent_depthfused_registerband` from the render branch as the block-0/megablock kernel behind `render_kernels` flag; byte-gate vs the plain GEMM |
| **sorted-KV → runtime** (§1.4) | ~200 LOC | low | `SortedKV` from the render branch; searchsorted + int-CAM, byte-gate vs softmax |
| **lean-divide block port** (§2.3, OPTIONAL v2) | ~1–2 sessions | med | re-address `div_radix16_lean`'s bands onto family-(b) layout; gate w/ `.measure()` + in-VM grid == `isa.interpret` |
| **preset config profiles** (doom/selfemu/cli/compute) | ~150 LOC | low | just pick K / evict / io-mode / multi-GPU |

### 6.3 Bottom-line effort
- **v1 runtime** (`run()` façade + test harness + the in-tree levers, family (b),
  base-16 long-division DIV — already byte-exact): **~1.5–2.5k LOC glue, 2–4 focused
  sessions.** No new byte-exact math; all correctness is inherited from the in-tree
  levers + the draft-verify soundness contract.
- **v2 speedups** (render kernels + sorted-KV wired into `run()`, lean-divide block
  port): **+1–3 sessions**, each behind an existing byte-identity gate. These are speed,
  not correctness — a DIV-heavy or render-heavy program gets faster; stdout is unchanged.
- **What is NOT needed:** unifying the two model builders (byte-exactness-breaking
  rewrite, explicitly rejected in §2.4). Family (a) stays a builder; its lean divide is
  the only thing worth importing, and it imports as a block group.

### 6.4 The single honest caveat
The family-(b) composed number today is 49 ms/step on the DEEP base-16 divide; the
"realtime Doom" and "M steps/s self-emu" headlines depend on the v2 speedups (render
kernels for Doom, lean divide + direct-CAM for self-emu) actually landing in `run()`.
The v1 runtime is **correct (byte-exact) for all four program classes immediately**; it
is **realtime only for the title-render / like-op-batchable slices** until the v2 kernels
are wired. This matches the measured reality in the memory ledger (Doom gameplay realtime
is HARD — needs megakernel AND ~2–3× more step reduction; the runtime is the right home
to compose both, but does not by itself close that gap).

---

## 7. Optional skeleton

A non-building skeleton (`c4_min/c4_transformer_runtime.py`, API stubs only, zero model
calls, off the build path) accompanies this doc. It imports nothing at module top beyond
`isa` + the config dataclass; `run()` lazily imports `pf_speculative` + `compact_alloc`
only when first called, so importing the module touches no weights and cannot move the
golden.

---

## Appendix — one-line lever ledger (file · flag · family)

```
block-skip        step_block_skip.py                 C4_STEP_BLOCK_SKIP      (b)   in-tree ✓
batched-skip      _step_block_skip_fast.py           C4_BATCHED_BLOCK_SKIP   (b)   in-tree
opcode-megablock  _agent_opcode_routed_megablock.py  —                       (b)   branch consolidate-perstep-levers@2fb643b0
cond-sparse       perlayer_conditional_sparse.py     — (thr=0 L∞0)           (a)   in-tree
draft             pf_speculative.draft_pf_program    —                       draft in-tree ✓ (pivot)
verify            pf_speculative.verify_blocks       block_steps=K/C4_GPU_VERIFY (b) in-tree ✓ (pivot)
speculative_run   pf_speculative.speculative_run     —                       (b)   in-tree ✓ (run engine)
likeop-batch      _agent_wholeframe_likeop_fps.py    —                       (b)   branch render-on-transformer-realtime@44811fb6
wholestep-graph   pf_kbatch.py                       C4_WHOLESTEP_GRAPH      (b)   in-tree
depthfused        _agent_depthfused_registerband.py  —                       (b)   branch @44811fb6 / c66e1301
rows-per-warp     _agent_persistent_occupancy_base   —                       (b)   branch @d4bbb7be (load-bearing 3×)
render-stack API  render_on_transformer_realtime.py  —                       (b)   branch @44811fb6
sorted-KV         _agent_truly_fused_megakernel.py   —                       (b)   branch @44811fb6 (#933)
direct-CAM(doom)  direct_cam_batched.py              C4_DIRECT_CAM_BATCHED   (b)   in-tree ✓
direct-CAM(read)  nibble_evict_schedule.py           C4_DIRECT_CAM_READ      (b)   in-tree
direct-CAM(emu)   selfemu_direct_cam.py              C4_SELFEMU_DIRECT_CAM   (b)   in-tree (#831)
bounded-KV        pos_sparse_bounded.py / pf_kbatch  (pos-sparse/K-batch)    (b)   in-tree ✓ (#746)
banded-attn       banded_local_attn.py               C4_BANDED_LOCAL_ATTN    (b)   in-tree ✓ (#780)
pos-sparse        pos_sparse_forward.py              C4_POS_SPARSE           (b)   in-tree
selective-fp64    pf_kbatch.py (FP_FRAGILE...)       C4_FP64_BLOCK_NAMES     (b)   in-tree (#748)
exact-evict       nibble_evict_schedule.py           C4_EXACT_EVICT          (b)   in-tree
allc-evict        onnx_runtime_nibble_allc.c         ALLC_EVICT/--evict      allc  in-tree ✓ (#770)
burst-IO          nibble_filesys.py + allc.c         C4_IO_BURST/--io-burst  draft/allc in-tree ✓ (#768)
allc-block-skip   onnx_runtime_nibble_allc.c         ALLC_BLOCK_SKIP         allc  in-tree ✓ (#769)
65535-widen       nibble_pure_forward_complete.py    C4_*_ADDR_BITS/*_WIDE   (b)   in-tree (ac8091e0, #789/#790)
opcfg(4-axis)     opconfig.py                        C4_OPCFG_<OP>_<AXIS>    both  in-tree (sizing surface)
```
