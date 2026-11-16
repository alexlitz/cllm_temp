# Doom on the EXACT stock Qwen-0.5B geometry — MEASURED bound (2026-09-05)

**Goal:** run Doom on the EXACT stock Qwen-0.5B geometry (hidden 896 / 24 layers /
14 query / 2 KV / head_dim 64) with all byte-exact optimizations composed, and MEASURE
the real fps (title + gameplay) byte-exact vs `./c4`. Honest realtime verdict + the exact
remaining step-reduction gap.

Everything below is MEASURED this run on the assembled models (branch
`doom-exact05b-run1` off `fp32-monolith-opus48`, GPU 0 = RTX A5000, PYTHONHASHSEED=0).
Golden `e50521f3` / `174ece66` untouched; `c4_min/` + `docs/` additions only.

---

## 1. The exact-0.5B substrate is PROVEN — but only for the 21 COMPUTE op-classes

`c4_min/fp32_monolith.py` (the "monolith") is ONE stock-Qwen-0.5B model at the EXACT
geometry, MEASURED this run:

| property | measured |
|---|---|
| hidden_size | **896** (≤896 ✓) |
| layers (n_stored == n_applied, non-looping) | **24** (≤24 ✓) |
| heads | **14 query / 2 KV / head_dim 64** ✓ |
| float64 params | **0** (pure fp32) ✓ |
| D_used | 878 |
| byte-exact op-classes vs `isa.interpret` | **44/44 PASS** |

The 21 op-classes it dispatches byte-exact (ONE `Qwen2ForCausalLM.forward`/VM-step,
op fetched@PC → decoded → dispatched, self-built poisoned-recip divide):
`ADD AND BNZ DIV EQ GE GT IMM LE LI LT MOD MUL NE OR PSH SHL SHR SI SUB XOR`.

**What is MISSING for Doom (the load-bearing gap):** the monolith has NO subroutine
control-flow (JSR/ENT/LEV/JMP/ADJ/LEA) and NO code-from-memory (CFM) and NO I/O
syscalls. The only control-flow present is **BNZ** (conditional branch). Doom's
bytecode (552,351 instrs, `_doom_bytecode_snapshot.json`) opcode mix vs the monolith's
coverage:

- monolith 21 op-classes cover **528,715 / 552,351 = 95.72%** of the static instructions;
- the missing **4.28%** is exactly LEA (2.15%) + BZ (0.60%) + JSR (0.45%) + ADJ (0.39%)
  + LEV (0.23%) + JMP (0.19%) + ENT (0.13%) + SC/LC + I/O (PRTF/READ/OPEN/CLOS/…).

That 4.28% is small by count but **structurally mandatory** — you cannot run a program
(function calls, stack frames, computed jumps, program-in-memory fetch) without it.

## 2. The full ISA (control-flow + CFM) does NOT fit d896/14q/2KV

The full Doom ISA (with JSR/ENT/ADJ/LEV + memory + CFM) exists only on the fused-VM
`qwen_full_vm.QwenFullLayout` substrate. MEASURED layout geometry this run:

| build | D_used | hidden | heads | fits d896/14h? |
|---|---:|---:|---:|:--|
| whole-ISA fused VM, CFM=False | 2563 | **2624** | 41 | **NO** |
| whole-ISA fused VM, CFM=True  | 2591 | **2624** | 41 | **NO** |
| whole-ISA seqaxis MoE overlay (VL, assembled) | 990 | **1024** | 16 | **NO** |
| — ISA-compute region alone (QL, minus divide grid) | 790 | 832 | 13 | fits, but compute-only |
| whole-ISA runnable pure-fp32 (config B, capstone) | — | **1536** | 14 | 103 layers — **NO** |

The exact d896/14q/2KV budget is reachable ONLY by the monolith's trick: replace the
native residual-grid divide (which alone is d3008/110-156L) with the **head-node
reciprocal-CAM divide** (18 stages spread across TOKEN POSITIONS). That trick fits d896
for the 21 compute op-classes — but the full control-flow/CFM datapath has NOT been
ported onto that head-node substrate. Wiring it is a large multi-session build (the
capstone "layout bridge" gap), out of scope for one run.

**Bound (structural):** on the EXACT d896/14q/2KV geometry, only the 21-op arithmetic
substrate exists byte-exact today. The whole-ISA-that-runs-Doom is d1024–d2624 / 16–41
heads — a DIFFERENT geometry.

## 3. The per-step forward wall on the EXACT-0.5B monolith (MEASURED)

One `Qwen2ForCausalLM.forward` per VM step over `[BOS | reg frame | code frame |
div cols | mem slots]`, seqlen 80, eager attention, d896/24L/14q/2KV, warm, median:

| mode | per-step wall | steps/s |
|---|---:|---:|
| eager, unbatched (B=1) | **24.9 ms** | 40 |
| batched, saturated (B=256, VRAM 9.4 GB) | **15.1 ms** | 66 |

Batching only buys ~1.6× — the stock d896/24L eager forward is **compute-bound**, not
launch-bound. This is a whole dense-ish Qwen forward per VM instruction.

**This is the decisive number.** The prior Doom-realtime title result (60–155 fps) ran
on the *production nibble transformer VM* (golden `174ece66`) whose per-step floor is
**~0.43 µs/step** via the sparse-gather + fused-megablock + direct-CAM + precomputed-
schedule stack. The exact-0.5B monolith's per-step is **15.1 ms = ~35,000× that
nibble-VM floor**, because the monolith is a stock dense Qwen forward and the
render-fold/per-step levers are wired to the nibble VM's frame convention
(`direct_cam_batched.py` imports `nibble_pure_forward`), NOT to a stock
`Qwen2ForCausalLM.forward`. They are byte-exact ON THE NIBBLE VM; they are not drop-in
byte-exact on the monolith.

## 4. HONEST fps + realtime verdict on the EXACT-0.5B monolith

fps = 1000 / (steps_per_frame × ms_per_step), at the monolith's measured 15.1 ms/step
(batched floor). Doom step counts are substrate-independent (the FOLD is a step-count
lever; the per-step cost is what differs by substrate):

| frame | steps | fps 1-GPU | fps 2-GPU | realtime? |
|---|---:|---:|---:|:--|
| title, render-folded (DRAWPATCH 1381×) | 4,796 | **0.0138** | 0.0276 | **NO** (~72 s/frame) |
| title, un-folded | 6,627,391 | 1.0e-5 | 2.0e-5 | NO |
| render frame (no title fold) | 358,058 | 1.9e-4 | 3.7e-4 | NO |
| gameplay, render-folded (1.68×) | 5,311,477 | 1.2e-5 | 2.5e-5 | NO |
| gameplay, un-folded | 8,934,938 | 7.4e-6 | 1.5e-5 | NO |

**TITLE realtime on exact-0.5B: NO** — 0.0138 fps 1-GPU (even with the 1381× render-fold
composed as a step-count lever). At 15.1 ms/step the 4,796-step title is 72 s/frame.

**GAMEPLAY realtime on exact-0.5B: NO** — 1.2e-5 fps (render-folded 5.31M).

### The exact step-reduction gap (gameplay)

To clear 35 fps at the monolith's measured 15.1 ms/step, a frame must be
≤ 1000/(35×15.1) = **1.89 steps/frame** — i.e. the whole frame must be ONE forward.
Against the render-folded 5.31M gameplay frame that is a **~2.8-million× step reduction**
still needed. Against the 4,796-step title it is a **~2,540× step reduction** to hit 35
fps. No render-superinstruction fold approaches that; the binding wall on the exact-0.5B
monolith is the **15.1 ms per-step cost**, not the step count.

## 5. Reconciliation with the prior ~27 fps FLOP-floor cap

The prior "~27 fps at the FLOP floor for a 5.31M gameplay frame" (memory
`project_gameplay_realtime_reality_measured`) is a **nibble-VM** number: 5.31M ×
~0.0071 µs/step (theoretical FLOP floor of the sparse-gather kernel) ÷ 1 ≈ 26.5 fps.
That cap is meaningful only on the sparse-gather nibble substrate whose per-step is
sub-microsecond. On the EXACT-0.5B monolith the per-step is 15.1 ms = **~2.1 million ×
that FLOP floor**, so the exact-0.5B gameplay number is ~10⁶× below even the nibble-VM
cap. The two substrates are not comparable per-step; only the STEP COUNTS transfer.

## 6. What composed onto the exact-0.5B vs what didn't

**Composed (byte-exact on the exact geometry):**
- The 21 compute/mem/branch op-classes (ALU/logic/compare/DIV/MOD/MUL/mem/IMM/PSH/BNZ),
  ONE forward/step, self-built poisoned-recip divide — 44/44 byte-exact vs `isa`.
- Batching (B up to 256) as a throughput reshaping — byte-exact (each row an independent
  forward), but only 1.6× (compute-bound).

**Did NOT compose onto the exact-0.5B monolith (this run):**
- Doom's control-flow (JSR/ENT/LEV/JMP/ADJ/LEA) + CFM + I/O — not wired onto the
  head-node substrate; the full-ISA datapath is d1024–d2624/16–41h, a different geometry.
- The render-fold (DRAWPATCH/DRAWCOL/DRAWSPANF) + per-step levers (direct-CAM, banded
  attention, fused megablock, block-0 fold, precomputed schedule) — these are byte-exact
  ON THE NIBBLE VM (`nibble_pure_forward`, golden `174ece66`), wired to its frame/CAM
  band convention, not to a stock `Qwen2ForCausalLM.forward`. Porting them to the
  monolith's convention is a large build, not a drop-in.

## 7. Verdict (precise measured bound, per the honest-scope directive)

- The EXACT stock Qwen-0.5B geometry (d896/24L/14q/2KV/hd64) hosts a byte-exact 21-op
  arithmetic VM (the monolith), 44/44 PASS, pure fp32, 0 float64, non-looping.
- Running **Doom** on it additionally needs control-flow/CFM/I/O, which do NOT fit the
  exact geometry (full ISA = d1024–d2624 / 16–41 heads) and are unbuilt on the head-node
  substrate.
- **Per-step wall on exact-0.5B = 15.1 ms (batched floor), MEASURED.** At that wall:
  - **title (4,796 folded steps) = 0.0138 fps 1-GPU — NOT realtime** (needs ~2,540×
    fewer steps, i.e. the whole frame in ~1 forward, to reach 35 fps).
  - **gameplay (5.31M folded steps) = 1.2e-5 fps — NOT realtime** (needs ~2.8-million×
    fewer steps to reach 35 fps).
- The binding wall on the exact-0.5B monolith is the **15.1 ms/step dense-Qwen forward**,
  which is ~35,000× the nibble-VM per-step floor the prior 60-fps title result relied on.
  Realtime Doom on the exact stock-0.5B is not reachable via any step-count fold at this
  per-step cost; it requires either (a) the sparse-gather/megablock per-step kernel stack
  ported byte-exact onto the stock d896/24L forward (large build), or (b) accepting the
  nibble-VM substrate (where title IS realtime today, but that is NOT the exact-0.5B
  geometry).

MEASURED (this run): monolith config + 44/44 verify + per-step 24.9 ms eager / 15.1 ms
batched + full-ISA geometry d2624/41h. Harnesses:
`c4_min/_agent_exact05b_perstep_wall.py`, `c4_min/_agent_exact05b_batched_wall.py`,
`c4_min/_agent_exact05b_wholeisa_wall.py`.
