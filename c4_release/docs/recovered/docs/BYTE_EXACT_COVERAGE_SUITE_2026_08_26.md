# Consolidated byte-exact coverage suite (2026-08-26)

One committed pytest suite that turns the recent byte-exact work — which had been
living as scattered `_agent_*_verify.py` one-offs on separate local branches —
into proper gating pytest, consolidated onto **one branch off `main`**
(`consolidate-byteexact-coverage-2026-08-26`).

Every gate asserts **byte-exact** against its oracle (unix cat/echo/yes, the
reference VM, dense/gather). The suite is **CPU-runnable by default**; every
model / GPU / heavy-build test is `skipif`-gated so `pytest -m cpu` is GREEN on
CPU alone and the GPU gates run only when a device is free (never OOM the box).

## Where it lives

    c4_release/c4_min/tests/
      conftest.py                       # marker registration (cpu / gpu / heavybuild)
      _gates.py                         # skip predicates: cuda_ok / triton_ok / gpu_has_free_mem
      test_byte_level_io.py             # CAPABILITY 1  (CPU byte-exact)
      test_burst_io.py                  # CAPABILITY 2 + 3  (CPU byte-exact + GPU CAM)
      test_selfemu_render_levers.py     # CAPABILITY 4  (CPU census + GPU byte-exact)
      test_render_on_transformer.py     # CAPABILITY 5  (CPU arithmetic + API)
      test_inflight_placeholders.py     # CAPABILITY 6 + 7  (ACTIVE: generic runtime v2 + all-C levers)
    c4_release/c4_min/c4_transformer_runtime.py       # CAP 6: the generic runtime v2 (cherry-picked)
    c4_release/c4_min/test_c4_transformer_runtime.py  # CAP 6: the v2 cross-program harness (6/7)
    c4_release/c4_min/test_render_on_transformer_realtime.py  # folded in (44811fb6): 7 GPU gates

## Markers

| marker       | when it runs                                    | how to run                   |
|--------------|-------------------------------------------------|------------------------------|
| `cpu`        | always — pure CPU/oracle, no torch model, no GPU | `pytest -m cpu`              |
| `gpu`        | needs CUDA + Triton (+ free GPU memory)          | `pytest -m gpu`              |
| `heavybuild` | needs the generated C model header / GB model    | `pytest -m heavybuild` (opt-in) |

Run (always set `PYTHONHASHSEED=0`):

    cd c4_release
    PYTHONHASHSEED=0 pytest c4_min/tests -m cpu            # the byte-exact CPU gates (GREEN)
    PYTHONHASHSEED=0 pytest c4_min/tests \
        c4_min/test_render_on_transformer_realtime.py -m gpu   # GPU byte-exact + fps gates
    PYTHONHASHSEED=0 pytest c4_min/tests \
        c4_min/test_render_on_transformer_realtime.py          # everything (default)

`gpu` tests SKIP (never fail) when CUDA/Triton is unavailable **or** no device has
`>= 3 GiB` free (a live probe-alloc confirms the allocator can actually serve it),
and any run-time GPU OOM / Triton `OutOfResources` (shared-memory) is turned into a
SKIP — so a shared/contended box stays green. The two render **fps** gates are
`xfail(strict=False)` because fps is contention-sensitive (the frame is done when
the slower shared GPU finishes); the byte-exact gates are the hard verdict.

## What is covered (CPU vs GPU-gated)

| # | Capability | Source | CPU gates (always run) | GPU/heavy gates (skip-safe) |
|---|------------|--------|------------------------|-----------------------------|
| 1 | Byte-level user-turn I/O | a93c0e2f `d428e4da` | tokenize identity over all 256 bytes (incl NUL/binary), 1 tok/byte no merges, marker==BOS; READ delivers exact bytes == unix (echo/cat/yes/binary/all-256) == reference VM; 65535-byte READ = 65536 tokens vs 1.96M (30×); binary+NUL round-trip; 65535-byte stream == unix cat | — |
| 2 | 65535-byte burst I/O | ac8091e0 `5d412b49` | VM-semantics burst READ→PRTF byte-exact == unix cat at 256/1024/4096/65535 (fold-like ≤24 steps); default 8-bit strict==burst==unix | CAM (softmax1+ALiBi) resolves 65535 distinct 16-bit addresses, 0 aliasing (lean self-contained head, no model) |
| 3 | Compact-I/O window | ac8091e0 `5d412b49` | 65535-byte READ RSS delta-bounded (<512 MB, not 80 GB) | — |
| 4 | Self-emu render levers | aea8d3ef `fd2f5bf8` | op-mix census (101 fwd/MAC) + per-op megablock depth + bucket-partition math | depth-fused megablock == fragmented == gather == dense (L∞<0.5 nibble); rows-per-warp base + sorted-KV byte-exact |
| 5 | Doom render-on-transformer | `44811fb6` (folded in) | consolidated-module API re-export; draft‖verify pipeline arithmetic (torch-free) | byte-exact rowmac vs gold, 0 decode-flips over the frame, true-compact megablock; fps gates (`xfail`, contention-sensitive) |
| 6 | Generic runtime v2 (cross-program) | `d13df104` (LANDED, cherry-picked) | runtime import + API + presets (torch-free, off build path) — proves Cap 6 wired | **cross-program byte-exact 6/7** via the ONE `run()`/`run_final_ax()`: echo/yes/cat == unix, arith AX=15 == isa.interpret, quine 54B == own source, dot-MAC AX=68 == isa.interpret; doom = documented GAP (`xfail`, needs CFM wide-build). Model/GPU-gated (~3.3 GB lean load; skip <4 GB free / no CUDA). bounded-KV ON so the quine fits (0.33 GB) |
| 7 | all-C CPU runner levers | `af7821fe` (already present) | **lever ON==OFF byte-exact**: echo/yes/cat == unix with block-skip + evict + direct-cam ON == OFF (whole stack + each lever individually), from the gen.h-baked `/tmp/allc_work/` binaries (else `heavybuild` skip); ALLC_FFN_BATCHED serial==batched L∞=0 (`ffn_batch_bench`) | — (the levers are CPU; depth-fusion + compact-nnz are DEFAULT-ON byte-neutral in the runner) |

## Capability 6 + 7 activation (2026-08-26) — placeholders are gone

Both formerly-in-flight capabilities are now **landed + wired as real byte-exact
gates** (`test_inflight_placeholders.py` no longer contains a single `skipif`
placeholder):

- **CAP 6 — generic runtime v2** (`c4_min/c4_transformer_runtime.py` +
  `test_c4_transformer_runtime.py`, cherry-picked from `d13df104`). The harness passes
  **6/7 byte-exact** (echo/yes/cat == unix, arith AX=15, quine 54B == own source,
  dot-MAC AX=68; doom = GAP). The suite drives the SAME 6 classes through the ONE
  `run()`/`run_final_ax()` entry point, **`gpu`/model-gated** (skip <4 GB free / no
  CUDA — the cross-program verify needs the ~3.3 GB lean model load). `bounded_kv` is
  ON by default so the 1199-step quine fits (v2 = 0.33 GB; v1 OOM'd 24 GB). The doom
  class is `xfail(run=False)` with reason "needs CFM wide-build".
- **CAP 7 — all-C runner lever byte-exactness**. `af7821fe` found the all-C runner
  ALREADY carries depth-fusion + compact-nnz + block-skip/evict/windowed-KV/direct-CAM,
  all ON==OFF byte-identical; there is **no** `cpu_render_lever_port` module (the
  placeholder's stale assumption). The gate instead tests the EXISTING runner: echo/yes/
  cat == unix with the levers ON == OFF (whole stack + each lever individually), from
  the gen.h-baked `/tmp/allc_work/allc_echo|allc_yes|allc_cat` binaries. These run on
  **CPU** (the binaries are pre-built; a rebuild would be `heavybuild` — never rebuild
  the ~45 GB model). The CPU FFN-batching finding (`ffn_batch_bench`, `7bc8ba2b`) is
  folded in as `ALLC_FFN_BATCHED serial==batched` L∞=0.

### Conflict resolution

The v2 runtime is **two new files** (`c4_transformer_runtime.py` +
`test_c4_transformer_runtime.py`) — no pre-existing file to conflict with. The
potential all-C conflict was checked and is **NONE**: `onnx_runtime_nibble_allc.c` is
**byte-identical** between the coverage branch and the v2 branch (`diff` = 0 lines), so
the byte-level/burst-16 union already on the coverage branch is unchanged. Every module
the v2 runtime imports (`local_attention` incl. `install_local_attention`,
`pf_speculative`, `compact_alloc`, `_fingerprint_build`, `isa`, `quine_prtf`,
`cli_tools`) is byte-identical across the two branches, so the cherry-pick is clean.

## Golden / safety

- Golden **untouched**: no model/weight/`.nblbin`/`.pt`/`.npz`/state_dict/onnx file
  changed; the branch is additive Python + C-runtime + docs only. The render commit's
  one-line `_golden_gate_base.txt` base-pointer bump was **excluded** to keep the
  branch purely additive. The CAP 6 cherry-pick adds ONLY the two Python runtime files
  (both off the build path — importing `c4_transformer_runtime` touches no weights and
  reads no build-time env, so it cannot move `174ece66`). CAP 7 adds no source at all
  (the all-C file is unchanged); it only reads pre-built binaries.
- Memory-safe: CPU gates use a few MB; GPU gates are lean standalone kernels
  (~1.2 GiB) and skip when the GPU is full. The parent `c4_min/conftest.py` RSS
  watchdog (per-process, 60 GB) still arms around every test.

## Known merge conflict (resolved)

`c4_min/onnx_runtime_nibble_allc.c` conflicted between the byte-level user-turn
commit (`d428e4da`) and the IO-BURST-16 commit (`5d412b49`) — both add I/O features
to the same syscall handlers. Resolved as a **union**: the byte-level user-turn
store path and the 30-token store-frame path both use the burst-16 pointer mask
`amask` (8-bit default, 16-bit under `C4_IO_BURST16`), and the two feature globals /
env flags / status line coexist. Full C compile of this file is `heavybuild`
(needs the generated `allc_gen.h`); it is not exercised by the CPU pytest.
