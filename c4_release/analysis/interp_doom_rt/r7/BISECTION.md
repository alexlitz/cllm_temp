# W-R7 — the D7c 8/4794 decode-assert mismatch: bisection + verdict

Analysis-only wave (no production changes). Machine-readable twin:
`results/r7_verdict.json`. All runs: `PYTHONHASHSEED=0 OMP_NUM_THREADS=2`,
`torch 2.10.0+cu128`, A5000; the pinned aug8 tree / pinned branches /
`c4_doom` working tree were never written (overlay scopes via `make_scope.py`
symlink farms + `git show`-materialized single modules; runtime attribute
wrapping only).

## 1. Reproduction

The harness scope (the exact `proof_e2e.py` D7c subprocess import order
`[aug8_root, c4_doom]`, the real pinned `main()`) reproduces W-SE's finding
exactly — **8/4794, deterministic**, same lanes, same values:

| lane | op (prev) | pc | channel | want (draft) | model (ser) |
|---|---|---|---|---|---|
| 221 | SHR (IMM ax=3) | 552180 | ax | 54 | 0xFFFFFFFF |
| 2084 | SHR (IMM ax=3) | 552180 | ax | 288 | 0xFFFFFFFF |
| 2523 | SHR (IMM ax=3) | 552180 | ax | 63 | 0xFFFFFFFF |
| 2796 | SHR (IMM ax=3) | 552180 | ax | 40 | 0xFFFFFFFF |
| 3190 | SHR (IMM ax=3) | 552180 | ax | 45 | 0xFFFFFFFF |
| 3742 | SHR (IMM ax=3) | 552180 | ax | 32 | 0xFFFFFFFF |
| 4151 | SHR (IMM ax=3) | 552180 | ax | 32 | 0xFFFFFFFF |
| 4560 | SHR (IMM ax=3) | 552180 | ax | 32 | 0xFFFFFFFF |

All 8 are the SAME site (`pc 552180`, a `IMM 8; DIV` → `IMM 3; SHR` #829
pow2-rewrite site, i.e. the `(x+7)>>3` round-up-divide), all shift by k=3, all
ax-only, and the model emits `0xFFFFFFFF` on every one. Built dim 1224, 264
blocks; warmup dispatch == verify dispatch (0 diff lanes).

**The operand predicate is exact**: the window executes this site 36 times; the
28 passing operands all have bit 8 CLEAR, the 8 failing operands
(439, 2311, 511, 327, 367, 263×3) all have bit 8 SET.

## 2. Bisection table

| # | probe | dim | result |
|---|---|---|---|
| 1 | harness scope (pinned aug8) | 1224 | **8/4794** (reproduces; lanes above) |
| 2 | + `C4_PF_STORE_CHECK=0` (kill-switch) | 1224 | 8/4794 — store-check not implicated |
| 3 | aug8 + **all 20 differing `c4_min` modules @HEAD** (pf_speculative incl. W-O oracle fixes + store-check, nibble_pure_forward incl. full-32 default-on, nibble_bitwise incl. the Nov tight-shifter, nibble_pure_forward_complete, nibble_alu32, nibble_unified, nibble_runtime, nibble_logsink_blocks, …; isa.py excepted — HEAD lacks DRAWPATCH) | 1224 | **8/4794, same lanes** — NO Aug-8→HEAD module drift moves it |
| 4 | aug8 + `nibble_bitwise.py@HEAD` only (synthetic battery) | 1224 | identical failures — the Nov SHR fix does not reach this build |
| 5 | repo scope (HEAD `c4_min` first) | — | `ImportError: cannot import name 'doom_drawpatch'` — the DRAWPATCH files exist only in the dangling pins (R1); W-SE's "repo-scope dim-1464" run was therefore not a HEAD build |
| 6 | G1–G5 (843297b7, daea0094, 1b3b9a34, fb6859c0), exp2 (f510d233), READ_SLOT_MAP (863f9790) | — | all in `examples/{clever_vm_runtime, clever_minflop_fp32_runtime, clever_vm_fullisa, coreutils_fp64_gpu_fused}.py` — **absent from the pinned aug8 tree** and imported by nothing in the pipeline's resolved module set (provenance recorded): they cannot participate in D7c |
| 7 | draft-side A/B (aug8 `pf_speculative` vs HEAD, whole window) | — | **0 diff lanes** on pc/ax/sp/bp — the draft targets are scope-invariant; the mismatch is not draft-side |
| 8 | snapshot identity | — | sha256 `3a8fb953…` identical across repo file / `.bak` / aug8 copy (mtime Aug 2) — pinned inputs unchanged |
| 9 | pinned Aug-8 **continuous** harness (`_agent_doom_real_continuous`, pow2 image) | 1224 | **8 mismatches today**: `[BYTE-EXACT] single-dispatch decode vs DRAFT targets mismatches = 8 (MISMATCH!)` while `thread-pipe vs serial = 0` |
| 10 | same, `--image base` (no pow2 rewrite) | — | rejected by its own DIV-free assert (`draft not DIV-free: [38, 99, 154, 221, …]`) — the mode is unrunnable; base-window op census: **DIV 36, SHR 0, SHL 0** |

Synthetic SHR battery (`probe_r7_shr_battery.py`, straight-line
`IMM v; PSH; IMM k; SHR`, self-healing, composed machinery identical to the
harness verify):

| config | valid tests (<2^24) | model failures | predicate | fail value |
|---|---|---|---|---|
| pure aug8 (control) | 225 | 58 | **bit 8 of v set — exact** | 0xFFFFFFFF (all) |
| + all-20 HEAD swap | 225 | 58 | bit 8 — exact | 0xFFFFFFFF |
| + `nibble_bitwise@HEAD` | 225 | 58 | bit 8 — exact | 0xFFFFFFFF |
| continuous-harness levers (no attn-megablock / block0-dk) | 225 | 58 | bit 8 — exact | 0xFFFFFFFF |
| `C4_FULL32_K=1` | 225 | 58 | bit 8 — exact | 0xFFFFFFFF |
| `C4_TIGHT_SHIFT=0` | 225 | **225** | all operands | 0xFFFFFFFF |
| `C4_BARREL_SHIFT=1` | build crash: `compact_alloc.remap_layout → IndexError` (verbatim in log) | | | |
| k-sweep (tiny set) | 12×6 | k=1,2: 6; k=3: 5; k=4,5: 7; **k=8: 11/12** | per-(v,k) sets recorded | 0xFFFFFFFF |

The draft is C-correct on every battery test (`draft_always_correct: true`);
`want == v>>k == c4vm32/gcc` (D7b already proved DIV==SHR at every fired site).

## 3. Root cause

**A structural, weights-level SHR defect in the pinned doom model — not a
numeric drift.** Wrapping the composed decode
(`nibble_pure_forward_gpu._decode_reg_batch`) dumps the raw AX nibble-dim
floats behind each verdict (`results/r7_shr_battery_tiny_margin.json`):

- failing row (v=263, want 32): nibbles
  `[401.999, 631.0, 791.997, 987.001, 1182.0, 1377.0, 1571.997, 1835.001]`
- passing row (v=167, want 20): `[4.0, 1.0, -0.0, 0.0, …]`

The nibble re-quantiser is `argmax_n(2nx − n²)` over n∈[0,16); at x≈631 every
nibble decodes to 15 ⇒ `AX = 0xFFFFFFFF`. The failing band holds values
**30–100× beyond the decode domain**: no torch/CUDA last-bit drift turns
`[4.0, 1.0]` into `[631, 792]`. This is a hard wrong-write into the AX band by
the SHR unit for a per-(v,k) operand class (k=3 ⇒ bit 8 of v; k=8 ⇒ almost all
v), and it is deterministic and torch-independent in the only sense that
matters: it cannot have decoded correctly under Aug-8's torch either.

## 4. Why Aug-8 recorded 0 (the reconciliation)

The Aug-8 byte-exactness evidence that exists in-repo never exercised SHR:

- `DOOM_REALTIME_ACHIEVED.md`'s transformer-half numbers (9.7 ms / 6.8 ms)
  match the **FPS harness** (`07ba1985:_agent_drawpatch_frame_fps.py`), which
  drafts 3,000,000 steps **without** the #829 pow2 rewrite and asserts
  **composed-vs-OFF**, not model-vs-draft.
- The **un-rewritten** 4,794-step window executes **zero SHR** (census: DIV 36,
  SHR 0, SHL 0). The #829 rewrite *creates* the 36 SHR executions — and thereby
  exposes the latent defect at 8 of them.
- The continuous harness's `--image base` mode is unrunnable (its own DIV-free
  assert rejects it), so its model-vs-draft verify only ever ran the pow2
  image — and the pinned continuous harness reports **8 mismatches today** on
  that image.
- The composition-table row "drafted window → transformer dispatch | e2e
  harness L∞=0 assert (Aug 8)" in `docs/INTERP_DOOM_RT_PROOF.md` mis-attributes
  that evidence; no in-repo artifact shows the e2e pipeline's
  (rewrite + model-vs-draft) assert green.

## 5. Verdict: **(a), refined — HEAD is not the cause; the Aug-8 expectation row is stale**

- **(b) REFUTED.** Nothing that changed between Aug-8 and HEAD moves the 8
  lanes: the draft is byte-identical across scopes, the snapshot is unchanged,
  and swapping every differing `c4_min` module to HEAD leaves the mismatch set
  bit-identical. G1–G5 / exp2 / READ_SLOT_MAP are not even importable in the
  harness scope.
- **(c) REFUTED as a remedy.** The pin is faithful: the pipeline file's sha256
  equals `07ba1985`'s version; `c4_min` equals `e33d3023`'s, which equals
  `07ba1985`'s for every model-side module (their diff is only the two
  `_agent_*` harness files); `run_c4_min.py` equals `c4_doom@1c1dfd4`'s; the
  snapshot sha is unchanged since Aug 2. Re-deriving the pins re-pins the same
  defective weights — the 8 mismatches would remain.
- **(a) HOLDS, with the fork class re-identified.** The 8 lanes are *not* one
  of the W-O oracle fork classes (sign-crossing CMP / SHR v<0 n≥32 /
  count ≥ 2^16 / wide MUL) — the draft is right on all of them. They are a
  **model-weights fork, still live at HEAD** in the `c4_min` doom-model family
  (`lib_neural` / `nibble_pure_forward` build): SHR emits out-of-domain
  AX-nibble garbage for a per-(v,k) operand class. The Aug-8 "0" expectation is
  stale/mis-attributed: the verifies that were green never executed SHR.

**Actionable consequence (a model fix, not a pin refresh):** the D7c
byte-exact precondition needs the doom build's SHR unit repaired.
`b123d0bb`'s tight direct-nibble shifter is the in-repo precedent, but it is
*wired for the fits-0.5B/qwen_full_vm full-32 layout family* — the
`nibble_bitwise@HEAD` swap proves it does not reach this build path. Until the
fix, the 60–77 fps claim's byte-exactness precondition holds only for the
un-rewritten (base) image on this window, and the D7c gate should be recorded
as expecting 8 known-defect lanes rather than 0.

## 6. Loose end closed: the dim-1224/1464 split

The harness scope builds **1224** under every faithful variant measured:
harness scope, all-20 HEAD swap, `−C4_DOOM_DRAWPATCH`, env applied
post-import. Default-env builds 2967; CFM-off baked builds scale with code
size (1564 at 49 instrs). HEAD-first crashes on `doom_drawpatch`. W-SE's
dim-1464 run is therefore **not reproducible as a harness-faithful build**; it
was a mixed-scope artifact of the earlier inline replication (W-SE's own note
flags the import-order/draft-path subtleties), and its 0/4794 carries no
evidential weight for HEAD correctness. What *does* characterize HEAD: rows
3–4 of the bisection (HEAD modules, aug8 isa, harness machinery) — identical 8.

## 7. Reproduce

```bash
R7=analysis/interp_doom_rt/r7
# 1. harness-scope reproduction + lane detail (GPU, ~1 min)
CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=0 OMP_NUM_THREADS=2 \
  python $R7/probe_r7_lanes.py --scope harness --out $R7/results/r7_lanes_harness.json
# 2. draft-side A/B (CPU)
python $R7/probe_draft_dump.py --scope-dir <aug8_root> --out $R7/results/draft_aug8.npz
python $R7/probe_draft_dump.py --scope-dir <c4_release> --out $R7/results/draft_head.npz
# 3. single-module bisection scopes
python $R7/make_scope.py --dst /tmp/sc/aug8_head20 --base <aug8_root> \
    --file c4_min/pf_speculative.py@HEAD … (all 20; see results/r7_verdict.json)
# 4. synthetic SHR battery + raw-nibble margin dump (GPU)
CUDA_VISIBLE_DEVICES=0 python $R7/probe_r7_shr_battery.py --path composed \
    --scope-dir /tmp/sc/aug8_head20 --out $R7/results/r7_shr_battery.json
# 5. the pinned Aug-8 continuous harness, both images (GPU)
cd <aug8_root> && python -m c4_min._agent_doom_real_continuous \
    --draft-steps 4794 --n-frames 1 --chunk 4096 --image pow2
```

Wave note: this wave's first worktree (and its uncommitted artifacts) was
removed externally mid-run at ~16:36; everything here was re-created and
re-run on the rebuilt worktree (branch `worktree-agent-a0858d513c456cf10`,
re-based at `minflop-canonical` HEAD).

---

## FX-6 addendum (2026-11-13): the SHR model fix LANDED — root cause + gates

Root cause (per-block replay of the composed row compute, `_fx6_shr_firstbad.py`):
`shift_tight_nibble.build_amount_blocks` block 1 writes `KEEP = 1 − step(N≥32)`
ADDITIVELY (no SET clear).  In the compacted doom build the `TS_SHR_KEEP` slot is
(colouring-legitimately) shared with the SHL chain's scratch, whose stale value is
nonzero exactly for odd nibble 2 of the popped operand (**bit 8 — the exact
predicate**), so `KEEP = 1 + stale` shifts every keep-gated ramp window: first
offender `bw-tshift-SHR-asm` (OUT_NIB[1]=34 for v=263/k=3, want 2), then
`bw-tshift-SHR-signfill` explodes the band to ~[402..1835] → AX decodes 0xFFFFFFFF.
Fix: the one missing `_clear(b1, u, L.KEEP)` (SET semantics — exact on any slot).

Refuted along the way (`_fx6_battery_knob.py`): NOT a colouring bug fixable by
probe coverage — `_default_probe_programs → []` (norefine) and a shift-probe
extension BOTH leave 5/12 tiny fails + dim 1224 unchanged; the standalone gadget
is 0-fail on ALL 16-bit operands × k=3 both before and after the fix (private
slots — the bug is invisible there).

Gates: composed battery 225/225 valid (was 58 fail, bit-8 exact); k-sweep
{1,2,4,5,8} 1,120/1,120 valid; D7c lanes 0/4794 (un-fixed harness scope still
8/4794 same session); standalone SHR/SHL 78,228/78,228 each.  Evidence:
`results/fx6_shr_battery_composed_aug8_fx6fix.json`,
`results/fx6_shr_battery_ksweep_fx6fix.json`, `results/fx6_lanes_aug8_fx6fix.json`,
scope recipe `results/fx6_scope_aug8_fx6fix.json`.
