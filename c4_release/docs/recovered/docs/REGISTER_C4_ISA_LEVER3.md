# Register-augmented c4 ISA + register-allocating optimizer — Lever 3 (measured)

**Bottom line.** Adding a small register file (R0–R7) + register-operand opcodes to
c4 and running a register-allocating optimizer over the Doom hot render loops cuts
the byte-exact step count **2.33× on R_DrawColumn, 1.87× on R_DrawSpan, 1.36× on
R_RenderSegLoop** — extrapolated to the whole render, **1.36× (conservative floor)
to 1.57× (healthy fill-dominated frame)**. Combined with Lever 2's FLOP-floor
per-step, the healthy-frame projection is **41.6 fps 1-GPU / 83.3 fps 2-GPU** →
realtime @35 on one GPU, @60 on two. All byte-exact (identical framebuffer SHA vs
base c4 = gcc). This is a **CPU prototype of the ISA + compiler + reference VM**;
the neural golden `174ece66` is UNTOUCHED (new files only).

Agent a06c27bd showed an optimizer on c4 AS-IS buys only ~0.6% because ~63% of the
render is ISA-mandated `LEA/LI/PSH` reloads — a single-accumulator stack machine
cannot remove them. This work removes them by adding registers, and reaches (and
on the fill loops exceeds) the ~1.8× gcc-`-O2` ceiling on the hot loops.

## 1. The register extension (minimal, orthogonal, additive)

A register file **R0–R7** (8 GP registers) + 8 register-operand opcodes. Values
50–57 sit ABOVE every existing gated Doom-render opcode (DRAWCOL=48, DRAWSPANF=49),
so the base `OP_IS` one-hot band and the golden layout are byte-identical when the
extension is unused. The base `ax` accumulator is unchanged; the extension is
purely additive — every base-ISA program runs untouched.

| op | encoding | semantics | replaces |
|----|----------|-----------|----------|
| `RLI r`   | 50 | `ax ← reg[r]`              | `LEA off; LI` reload of a hoisted local |
| `RSI r`   | 51 | `reg[r] ← ax`             | the one-time hoist / writeback store |
| `RADDI r,k` | 52 | `reg[r] ← reg[r] + k`   | the 8-instr RMW `x = x + IMM` (`dest+=320`) |
| `RADD r`  | 53 | `ax ← reg[r] + ax`        | register-operand add (no PSH/POP) |
| `RLW r`   | 54 | `ax ← mem[reg[r]]`        | pointer-through-register int load |
| `RSW r`   | 55 | `mem[reg[r]] ← ax`        | pointer-through-register int store |
| `RLC r`   | 56 | `ax ← (schar)mem[reg[r]]` | pointer-through-register char load |
| `LEAIDX r`| 57 | `ax ← reg[r] + ax`        | base(reg)+index(ax) effective address |

`RADDI` packs `(reg, add-amount)` into one immediate: low 4 bits = reg, high 28 =
signed amount.

**Why 8 registers.** The hottest loops carry 5–7 simultaneously-live loop values:
R_DrawColumn {dest, frac, fracstep, src, cmap} = 5 (+ counter); R_RenderSegLoop
{rw_x, topfrac, topstep, bottomfrac, bottomstep, ceilingclip, floorclip, out} — its
live set is exactly the case that needs the full 8. 8 covers every hot loop's live
set (with R7 reserved as the loop counter in the `do..while` shape); fewer would
spill R_RenderSegLoop; more would not help (no loop's live set exceeds 8). It also
fits a 3-bit register field.

## 2. The reference VM (`c4_min/reg_c4.py :: RegC4VM`)

A byte-exact, step-counting 32-bit c4 VM extended with R0–R7 and the 8 opcodes.
Value model identical to `c4vm32` / `measure_doom_fixedpoint.MiniVM32`: 4-byte int,
`0xFFFFFFFF` mask, `2^31` sign, byte memory, 8-byte addressing stride, signed-char
LC/RLC. Every instruction — base or register — is **one decoded step**, so the
step-count cut is a faithful transformer-forward-count cut.

## 3. The register-allocating optimizer (`c4_min/reg_c4.py`)

A bytecode→bytecode pipeline (`optimize()`), three passes:

1. **`regalloc_function`** — linear-scan register allocation over each loop's live
   locals, spill-cost-aware (rank by `reads + RMW-fold savings`, spill least-used):
   - **loop-invariant hoisting**: a local read-but-never-written in the loop is
     loaded into a register ONCE before the loop; every in-loop `LEA off; LI` reload
     becomes a 1-step `RLI r`.
   - **RMW-into-register**: `x = x + IMM` (`dest += 320`) folds its 8-instr
     `LEA;PSH;LEA;LI;PSH;IMM;ADD;SI` to **one** `RADDI r,k`; `x = x + y` (frac +=
     fracstep) folds its 9-instr memory RMW to a 3-step `RLI x; RADD y; RSI x`.
   - handles both c4 loop shapes: `do..while(count--)` (`LEA;LI;BNZ` head) and
     `while(cond)` (condition-header + back-JMP). Registers written by a
     non-foldable pattern are left in memory (never mis-registered). A register
     **writeback** after the loop restores memory (correctness for post-loop reads).
   - the stream is **compacted** (folded instrs dropped, not NOP-padded — a NOP
     still costs a step) and every branch/JSR target **re-resolved** through an
     old→new index map.
2. **`peephole_body`** — CSE/strength-reduction on the register-allocated body:
   drops the `PSH; IMM 0; ADD` no-op of `a[0]`, and folds a register-base indexed
   load `RLI r; PSH; <index>; ADD; (LC|LI)` into `<index>; LEAIDX r; (LC|LI)` — the
   `base[index]` addressing the stack ISA lacks.
3. **`canonicalize_loop_control`** — strips the c4-ported `while(__do_once0 ||
   (count--))` idiom (an 18-instr memory guard+post-test: a stack-machine lowering
   of the original `do..while(count--)`) into a **register counter** + a 4-instr
   decrement-and-branch (`RLI R7; BZ exit; RADDI R7,-1; JMP top`) — exactly gcc's
   `dec reg; jnz`. This is the single biggest per-iteration lever.

## 4. Measured step-count reduction (byte-exact)

`python -m c4_min.measure_reg_c4_doom` — compiles a faithful standalone version of
each hot loop with the **real c4 compiler** (`src.compiler`), optimizes it, runs
base + register bytecode on `RegC4VM` over a real-parameter battery, and asserts the
framebuffer SHA is **identical** (the correctness gate).

| loop | byte-exact | base steps/iter | reg steps/iter | factor |
|------|:----------:|----------------:|---------------:|-------:|
| R_DrawColumn    | **yes** | 64.3 | 27.3 | **2.33×** |
| R_DrawSpan      | **yes** | 94.2 | 50.2 | **1.87×** |
| R_RenderSegLoop | **yes** | 118.9 | 87.0 | **1.36×** |

Stress: **600 random cases (200/loop), 0 byte-exact failures.** Framebuffer SHA
identical vs base c4 in every case (= gcc, since base `RegC4VM` == `c4vm32` value
model).

The fill loops (DrawColumn/DrawSpan) hit and exceed the 1.8× gcc ceiling because
they are pure reload+RMW+fill (the ISA tax is nearly all of them). R_RenderSegLoop
is honestly lower (1.36×): it is control-heavy — inner `if` branches and genuine
fixed-point ALU that the register ISA cannot fold — so a real fraction of it is not
reloadable operands, exactly the case the brief said to report honestly.

## 5. Whole-render extrapolation + fps (`c4_min/reg_c4_render_extrapolation.py`)

Weighting the measured per-loop factors by each loop's share of the healthy-frame
render budget, with the non-loop remainder (BSP walk, setup, FixedMul/FixedDiv
leaves, malloc, visplane clears) left at 1.0× (the register loop pass does not touch
it → conservative):

| composition | render factor | folded 5.31M → |
|-------------|:-------------:|---------------:|
| fill-dominated (healthy E1M5) | **1.57×** | 3.38M |
| traversal-heavy (floor) | **1.36×** | 3.90M |

**Whole-render step-count cut: 1.36× (floor) … 1.57× (healthy).** Below the 1.8×
hot-loop ceiling because ~25–35% of the render is non-loop remainder — honest.

**Resulting gameplay fps** (folded render, frame-level 2-GPU ≈ linear):

| model | steps | @0.43µs 1G | @0.43µs 2G | @FLOP-floor 1G | @FLOP-floor 2G |
|-------|------:|-----------:|-----------:|---------------:|---------------:|
| base folded (no reg) | 5.31M | 0.44 | 0.88 | 26.5 | 53.1 |
| reg floor (B) | 3.90M | 0.60 | 1.19 | 36.1 | 72.2 |
| **reg healthy (A)** | **3.38M** | 0.69 | 1.37 | **41.6** | **83.3** |

**Lever-2 + Lever-3 combined:** healthy reg render = 3.38M steps × 0.0071µs/step ≈
**24.0 ms ≈ 41.6 fps 1-GPU / 83.3 fps 2-GPU** → **realtime @35 on 1 GPU, @60 on 2
GPUs.** At the CURRENT 0.43µs/step the register cut alone is 0.69 fps 1-GPU — NOT
realtime; the register cut needs Lever-2's per-step to cross the realtime line. The
two levers are complementary: Lever 2 cuts per-step cost, Lever 3 cuts step count.

## 6. Model-support scope (HONEST — NOT built; changes the golden)

The transformer VM runs the base c4 ISA byte-exact (`174ece66`). Running the new
register opcodes is **NOT byte-neutral** — it changes the golden. Rough effort, per
the `c4_release/CLAUDE.md` declarative pattern (new ops via `FFNRule` /
`DeclarativeAttentionHeadSpec`):

- **New opcodes:** 8 (RLI/RSI/RADDI/RADD/RLW/RSW/RLC/LEAIDX). The `OP_IS` one-hot
  band widens `NUM_OPS 40 → ~58` (the same gated mechanism as F_ADD/DRAWCOL, but
  now *load-bearing* so it can't be flag-off-neutral — the register state must be
  carried).
- **Register file state (the real cost).** The 30-token register frame is
  `PC/AX/SP/BP/MEM/STEP_END` (`blogspec_vocab.build_step_frame`). It has **no room
  for R0–R7**. Two options:
  - **Frame expansion:** add 8 × (1 marker + 4 value bytes) = **~40 extra tokens per
    step** (30 → ~70), i.e. the per-step token budget more than doubles — directly
    increasing forwards/step and KV growth. This is a first-class spec change, not a
    corrective op.
  - **Residual-resident registers:** carry R0–R7 as 8 new residual bands (via
    `register_residual_band`, ~8 × 32-bit = a `REG_FILE` family) that persist across
    steps WITHOUT emitting them as tokens — but then they are NOT re-quantized by the
    emit→re-embed loop (the blog-spec's exactness mechanism), so each register op
    needs its own exact-integer read/write path and a byte-identity carry proof.
    This is the cheaper token-budget path but the harder correctness path.
- **New FFN rules / attention heads (rough):**
  - RLI/RSI: a register↔AX copy — ~2 attention heads (a register-file read head + a
    write demux) + a small FFN mux, per the AX-emission pattern. **~1–2 heads, ~20–40
    FFN rules.**
  - RADDI/RADD: a register-operand adder reusing the L14 ALU band with a
    register-sourced operand — **~30–60 FFN rules** (the add datapath already exists;
    the new work is sourcing the operand from a register band, not STACK0).
  - RLW/RSW/RLC + LEAIDX: register-pointer memory access — reuse the existing LI/SI/LC
    memory heads with a register-sourced address (**~1 head + ~20 rules**), plus
    LEAIDX = a register+ax adder into the address path (**~10 rules**).
  - **Total rough:** **~3–5 new/modified attention heads, ~100–170 new FFN rules, 8
    new residual bands (~256 dims)**, plus the frame/state carry (the dominant item).
- **Retrain/rebuild effort:** the FFN/attention rules are hand-authored declarative
  bakes (no gradient training) — comparable to landing 8 corrective ops, **~1–2
  focused sessions of authoring + byte-identity gating** IF the residual-resident
  path works. The **frame-expansion path is larger** (it touches the re-quantization
  contract, KV sizing, and every downstream layout dim). Either way it is a
  **golden-moving** change (new `state_dict_sha256`), gated by `_isa_golden_hash.py`.

## 7. Live vs projected

- **LIVE (measured, byte-exact, CPU):** the register ISA, `RegC4VM`, the 3-pass
  optimizer, the per-loop step-count cuts (2.33× / 1.87× / 1.36×), 600/600 random
  byte-exact, the framebuffer SHA gate.
- **PROJECTED (arithmetic from measured factors + cited anchors):** the whole-render
  1.36–1.57× (composition-weighted), the fps table (5.31M folded anchor, 0.43µs /
  0.0071µs per-step), the Lever-2+3 combined 41.6/83.3 fps.
- **NOT built (scoped only):** the transformer-side register opcodes (§6). The neural
  golden `174ece66` is untouched — this is an ISA/compiler/CPU-VM prototype.

## 8. Files

- `c4_min/reg_c4.py` — register ISA opcodes, `RegC4VM`, the 3-pass optimizer,
  disassembler. `python -m c4_min.reg_c4` runs the self-check.
- `c4_min/measure_reg_c4_doom.py` — the byte-exact measurement over the three hot
  loops (compiled from the real `src.compiler`).
- `c4_min/reg_c4_render_extrapolation.py` — whole-render factor + fps math.
- `c4_min/_test_reg_c4_drawcol.py` — the detailed R_DrawColumn byte-exact + step
  case-by-case check.

Peak RSS 515 MiB (memory-safe). Golden `174ece66` untouched (git-diff clean on the
neural build path — only new `c4_min/` files). Local only; c4_doom not pushed.
