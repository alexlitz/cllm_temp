# Blog draft — revision notes (what holds / revise / expand)

**As of 2026-08-04.** Companion to the "C compiler that compiles to a transformer" (c4llm) draft.
The draft was written ~March 2026, early in the project. Since then the project grew a full
C90 toolchain, a byte-exact **Doom** port that runs on the transformer, extensive honest perf
work, and — critically — the **compile-and-run-in-one-transformer-run** capability the draft
only sketched is now *built, live, and tested*. These notes annotate the draft section-by-section:

- ✅ **HOLDS** — still accurate, keep as-is (maybe tighten prose).
- ⚠️ **REVISE** — a concrete fact/number/claim has changed or is now wrong.
- ➕ **EXPAND** — now demonstrated / has real data / deserves its own treatment.

Evidence is cited as `file`, task `#NNN`, or golden/SHA where it helps you verify.

---

## Part 0 — The two biggest structural updates (read first)

### 0.1 There are now TWO models; the draft only describes one
The draft describes the **from-scratch minimal hand-built VM** (`PureFFN` / `PureAttention` /
`SoftMoEFFN`, ~800 unique nonzero weights, ~96% sparse). That still exists and is still the
clearest teaching artifact. **But the mainline work is now the same VM baked into *stock
Qwen2.5-0.5B*** — the "c4_min" model (`c4_min/`), whose authoritative weight fingerprint is
**golden `069cc32f`** (the `C4_PF_CFM=1` code-from-memory sibling is `7d19cdc3`; both lean ~1 GB).
This is a genuine strengthening of the "vanillaness" thesis: it's not just a hand-built transformer
*shaped* like a standard one, it's an *actual production LLM's architecture* with the VM baked in.

**Action:** decide the framing. Recommend keeping the minimal VM as the pedagogical spine and
adding a "…and then we baked it into a real 0.5B model" arc. Every weight-count / opcode / width
number in the draft should say *which* model it describes.

### 0.2 "A subset of C" undersells it — it's now ~full C90, and it runs Doom
The draft's "C4 supports a subset of C (int, char, pointers, if/while/return…)" is the *original*
c4. The toolchain now has: a real recursive-descent **C90 front-end** (`#811`/`#818`), a full
**preprocessor** (`##`, `#`, nested macros, `#if` eval — `#812`), a c4-subset **soft-float IEEE-754
library** (`#799`) plus **native float ops**, and a **self-hosting transpiler** (`transpile.c`
compiles itself under the c4 VM — `#835`). The proof-of-completeness is that **id Software's Doom
(62/62 modules, ~555K instructions) transpiles and runs byte-exact** — title frame SHA
`2e883404` == gcc reference, E1M1 fully byte-exact vs gcc. This is the flagship demonstration and
the draft predates all of it.

**Action:** the whole "C4" section needs a "how far C-support went" expansion + a Doom capstone.

---

## Part 1 — Section-by-section

### Introduction / Why / Elephant in the Room
✅ **HOLDS** entirely — philosophy, motivation, the "got scooped by Can-LLMs-be-Computers"
honesty, the selling points. This is the voice of the piece; don't touch it.
➕ One selling point to add: *"a full 1993 video game (Doom) runs on it byte-exact, and it can
compile C to itself in a single run."* Both are stronger than anything in the current bullet list.

### C4 (the compiler description)
⚠️ **REVISE** — "~500 lines… subset of C" is the *original* c4. See §0.2. Keep the 4-function
(`next`/`expr`/`stmt`/`main`) explanation as the *starting point*, then note the front-end grew to
C90. The line **"C4 only supports int and chars"** (repeated later in the Sparse-Tensors and
Self-Hosting sections) is now false in two ways: (a) the front-end handles structs/unions/fn-ptrs/
float; (b) there are native float opcodes.

### C4 Registers table
✅ **HOLDS** conceptually (PC/AX/SP/BP + immediate).
⚠️ **REVISE** width: registers are emitted as **4 bytes / 8 nibbles (32-bit)** — see §Tokenization
below. The table's "32-bit" is right; just make sure it's consistent with the "16 nibbles" claim
elsewhere (which is wrong — should be 8).

### The two opcode tables (the big one)
⚠️ **REVISE — this is the most out-of-date artifact in the draft.** The shipped ISA (`c4_min/isa.py`)
is:
- **40 base opcodes**, `NUM_OPS = 40`, and **`HALT = 38` is an alias for EXIT** (not a separate 38+39+40).
- The base `NAMES` set: `LEA IMM JMP JSR BZ BNZ ENT ADJ LEV LI LC SI SC PSH OR XOR AND EQ NE LT GT
  LE GE SHL SHR ADD SUB MUL DIV MOD OPEN READ CLOS PRTF MALC FREE MSET MCMP NOP HALT`.
- **`F_ADD F_SUB F_MUL F_DIV` occupy 40–43**, gated behind `C4_FLOAT_OPS`; when on, the opcode
  one-hot band widens to `NUM_OPS_FLOAT = 44` (off → stays 40, golden byte-identical). This
  "widen the OP_IS band only when the flag is on" is the general mechanism for adding ops without
  moving the golden.
- **There is no separate `GETCHAR`(64)/`PUTCHAR`(65)/`BLT`(41)/`BGE`(42) in the base ISA.** The
  draft's 64/65/41/42 numbering is from an earlier design. I/O is `PRTF`/`READ` + the neural
  think-tag path (see §Neural I/O); signed branches fold into `BZ/BNZ` + the CMP32 comparator.
- **Doom accel superinstructions are separate gated modules, not base opcodes:** `BLIT`
  (`doom_blit.py`), `NAMEEQ` (`doom_nameeq.py`, WAD name lookup), `DRAWSPAN`=47 (`doom_drawspan.py`,
  V_DrawPatch column-copy — *built this session*), plus fixed-point (`doom_fixedpoint.py`). Each is
  default-OFF; flag-ON widens the OP_IS band and produces a deliberate new fingerprint (e.g.
  DRAWSPAN-ON = `2f69350f`).

**Action:** replace both tables with the current 40-op set + a small "extension opcodes" table
(float, Doom accel) clearly marked as gated. Regenerate L/W (layers/weights) columns against the
current build rather than hand-maintaining them.

### Summary / Redundancy / weight-count tables (5,487 → 1,397 → ~800)
✅ **HOLDS** as a description of the **minimal hand-built VM** — the sharing story (8 nibbles ∥,
8 cascade layers, 6 iterations, KV projections, 96.4% sparse, ~800 unique nonzero) is the good
insight and is real.
⚠️ **REVISE** the framing: say explicitly these counts are for the minimal VM, *not* the
Qwen-0.5B-baked model. Mark "TODO format tables" done by regenerating from the actual state_dict
sparsity rather than the hand-tallied numbers.

### Vanillaness (incl. the PureFFN / PureAttention / SoftMoEFFN code)
✅ **HOLDS** — softmax1 + ALiBi as the only real deviations (both defensible as taste / simulable),
standard SwiGLU MoE FFNs, the forward functions. This is the heart of the honesty pitch and it
survived contact with a 0.5B model and Doom. Keep it.
➕ **EXPAND**: strengthen the claim — "we baked this into unmodified `Qwen2ForCausalLM` and it stays
byte-exact through the *standard* autoregressive loop, real embed + lm_head, no driver overlay"
(the vanilla-discrete-token-registers result). One honest caveat to keep: in that fully-vanilla
variant the per-step register *frame skeleton* was still a template-add (one assist) — mention it
rather than imply zero assists.
➕ "TODO generate function" is answerable: it's the **standard** HF generation loop; point at
`blogspec_run.py`. No custom loop — that's the whole point.

### Tokenization
⚠️ **REVISE** the width inconsistency. The draft says both "32 bit integers" **and** "16 4-bit
nibbles" — those disagree (16 nibbles = 64 bits). The shipped model is **32-bit: 4 bytes /
8 nibbles per value** (`BYTES_PER_REG = 4`, `ADDR_BITS = 32`). Historically c4's `int` is
`long long` (8 bytes, word machine), but the transformer **standardized on 4-byte int**
(`#855`, weights-neutral). Fix to "8 nibbles / 32-bit," and if you want to mention 64-bit,
frame it as "the same construction extends to 16 nibbles / 64-bit at higher cost."
✅ The rest (bytes→nibbles for easy bitwise, writing registers each step, many passes are just
register I/O) HOLDS.

### Memory
✅ **HOLDS** — binary-address keys (+scale/−scale), query=key retrieval, softmax1 ⇒ ZFOD /
zero-default, ALiBi recency ⇒ latest-write-wins without rewriting memory or special masking. The
"kludge: info lives higher than where it's needed so it must round-trip through tokens → looped
transformers could shortcut this" reflection is a genuinely good point; keep it.
➕ **EXPAND** with **direct-CAM O(1) reads** (`#834`, `#871`, `C4_DIRECT_CAM_VEC`): the recency/
ALiBi scheme works but its "recency horizon" becomes a *sizing* wall for very long runs (Doom's
~262k persistent-heap KV/step). Direct-CAM resolves LI/LC/pop/LEV/code reads by the exact address
match in O(1), which both fixes the horizon and is faster. Worth a paragraph — it's the mature form
of "memory = attention."

### How Bytecode is Passed / System-Prompt Format / Registers (30 tokens)
✅ **HOLDS** — the `[op:1][imm:4 LE]` bytecode, SEP=256, DATA, ARGV format; the 30-token/step
register frame (PC/AX/SP/BP each 4 bytes + MEM 8 + markers). Nice and concrete, keep it.
⚠️ Minor: reconcile "30 tokens" with the earlier "31 tok/step" note elsewhere — the frame is 30;
some variants add 1 (e.g. a halt/step token). State the canonical number once.

### The Operations — FFN / Attention / Building Blocks
✅ **HOLDS, and this is the best part of the piece.** All of it survives: SiLU≈ReLU-when-scaled,
step functions `silu(S(x+ε))−silu(S(x−ε))`, point indicators (second difference), range checks,
residual cancellation (`b≈1.27846 ⇒ silu(b)≈1`), magic floor (`(x+MAGIC)−MAGIC`, 2^23), bit-range
extraction, efficient exp via BOS-sink log attention. These are the reusable primitives and they're
all still exactly how it works. Just finish the "TODO cleanup and add graph" items.

### Comparisons / Arithmetic / Shifts / Addition / Multiplication / Division / Mod / Bitwise
✅ **HOLDS** — zero-detector (11 params, +1/−2/+1 second difference), add/sub in 4 weights, gated
multiply in 6 weights, schoolbook multiply (byte-level: 10 partials, 3 carry rounds, skip
i+j≥threshold overflow), base-16 long division by threshold counting, mod = div-subroutine +
mul + sub, bitwise = per-nibble lookup tables. All correct and still shipped.
⚠️ **REVISE the Division section — the log-sink divide SHIPS now (2026-11-16 update).** The
Sep note here ("log-sink designed but does not fit; shipped path is long division") is OBSOLETE.
The compact §653 log-sink divide is the fits-0.5B path: DIVMOD 51,367 → **8,127 nnz** (74% of the
FFN → lean), core U 69,223 → 25,983, 6 → 4 tokens per DIV, and it **FITS stock Qwen2.5-0.5B's
layers: ≤24 layers per token** (d_model 411 ≤ 896, FFN 1124 ≤ 4864) in the literal-0.5B token
pipeline (the 113-layer figure is the single-forward build's depth, not the 0.5B's), byte-exact incl.
full-32-bit. ⚠ CAVEAT: in the 0.5B token pipeline the reciprocal is **host-supplied**
(the runner writes exact 1/b into the activations at runtime — `_token_pipeline_divmod.py:392`);
the in-model softmax1-sink reciprocal runs only in the 113-layer single-forward build. Wiring the
sink head into the 0.5B pipeline is not yet built. State this in the post. The minimal form is
the ~186-nnz `DivModCell` reciprocal core. Proof: ε_r ≤ 2.109e−15 **exhausted over all 2³²−1
divisors** + the ±1 corrector lemma in Z3 and Lean → DIV/MOD byte-exact ∀ pairs.
**Use the diagrams in `c4_release/docs/DIVMOD_LOGSINK_DIAGRAM.md`** (mermaid: the 4-step
algorithm, the 0.5B nibble pipeline, the proof layer) + its before/after table. Long division
becomes the "schoolbook baseline we replaced" (escape hatch `C4_DIVMOD_SCHOOLBOOK=1`).
⚠️ Also note the Qwen-baked path had a real multi-byte MUL/DIV/MOD arch-block history (L15/L20
result corruptors, d_model pressure) that the *clean minimal VM* doesn't have — the minimal-VM
constructions in the draft are the honest, working ones; don't let a reader assume the 0.5B path
was as clean.

### Chars / Memset-Memcmp-Memcpy / Reading Arguments / Exiting
✅ **HOLDS** — chars as top-8-bits (except store/load/cast/shr), mem* as baked-in bytecode loops
(not syscalls), argv via the `__argv_setup` bake read like user input, HALT ⇒ EOS/halt-token.
⚠️ "TODO is this actually how argv is implemented?" — verify `__argv_setup` against the current
build before publishing; the *mechanism* (read like stdin, store to memory) is right, confirm the
exact routine.

### Neural I/O (Printing / Reading / Position Offset / RoPE binary matching)
✅ **HOLDS** — think-tag protocol (compute inside `<think>`, exit to emit a visible byte, re-enter),
input between USER_INPUT markers, BOS-sink multi-slope-ALiBi position signature, nibble-cascade
offset extraction (8 layers base-16 vs 32 layers bitwise), the RoPE-binary-distance alternative.
The position-offset and RoPE sections are strong; just finish "TODO elaborate/edit."
➕ **EXPAND** with a forward pointer: this same "framebuffer lives in memory, host reads it"
insight is what makes Doom's present cheap — see §New/Doom below (host-offloaded present kills the
~128K putchar/frame emit floor). It ties the I/O section to the capstone.

### MoE Routing / Internal Representation / Efficient Floor / Efficient Exp
✅ **HOLDS** — opcode-routed experts (avoid interference + reuse residual dims), 8-nibble values
(⚠ not 16), efficient floor via per-nibble range checks / rescale-subtract, exp via log-sink.
All still exact. ⚠️ (2026-11-16) **No magic floor** (user directive): if the draft's "Efficient
Floor" uses the §555 `((x−0.5)+2⁵²)−2⁵²` trick, replace it — the deployed divide rounds with a
plain `.round()` and the ±1 correctors carry correctness (proven ∀ 2⁶⁴ pairs).

### Memory Allocation and Freeing
✅ **HOLDS** and it's a highlight — bump allocator (+4), free = overwrite-with-zero ⇒ ZFOD ⇒
"eviction of the zero entry is a no-op under softmax1." The "hooking the transformer output to the
eviction policy would be hacky; instead free-is-zero and eviction-of-zero-is-free" argument is
genuinely elegant. Keep verbatim.

### Baking Prompts/Programs into Weights
✅ **HOLDS** and is now **load-bearing / demonstrated**, not hypothetical. The key→value retrieval
as (per-nibble EQ) → (AND) → (MoE-router one-hot → value expert) = **read-only code segment** is
exactly the shipped **CFM (Code-From-Memory)** code-CAM (`_bake_code_cam`). The full-attention-
simulation-via-SwiGLU discussion (needs per-layer real division ⇒ expensive) HOLDS as the honest
limitation.
➕ **EXPAND**: this is where to connect to the compile-in-one-run proof (below) — baking the
*compiler's* bytecode as the read-only code segment is what "compiler in the system prompt" means.

### Model that Directly Runs C Code
➕➕ **BIGGEST UPGRADE — was aspirational, is now DONE, TESTED, and byte-exact.** The draft says
"we simply bake in a c4 bytecode compiler and hand off." That is now real:
`c4_min/nibble_compiler.py` + `demo_model_runs_c.py` — a compiler **baked into the transformer's
weights** takes C source `2+3*4`, **compiles it, EMITs the bytecode into a writable code-memory
band, jumps in, and the universal fetch runs its own freshly-produced bytecode → 14**, correct
precedence, produced bytecode **byte-identical to real c4**. 16/16 tests pass
(`test_nibble_compiler.py`, `test_handoff.py`). The load-bearing unknown — *can a transformer
execute code it generated at runtime?* — is answered **yes**, with the exact mechanism (hybrid
weight/memory instruction fetch + an EMIT store into a writable `CODE_WORD` band).
⚠️ Honest gap to state: that live JIT is a **bespoke small machine** (fixed-width code band capped
by d_model); wiring the same EMIT into the **golden CFM address-CAM** (so runtime-appended code
frames are fetchable with *no* d_model growth = program-length-independent) is in progress this
session, and scaling the baked compiler from the toy expr grammar to full c4 is the remaining lift.
So: *the capability is proven; Doom-scale source→compile→run in one run is feasible and being wired,
not yet demonstrated end-to-end.* Say exactly that — it's the honest, still-impressive claim.

### Adapting to Different Precisions
⚠️/➕ "TODO write" is answerable: the knob is the **ALU chunk size** (`BYTES_PER_REG`, nibble vs
byte vs larger) traded against runtime float precision (fp32 vs fp64) — bigger chunks need more
mantissa; bitwise excepted. Note the real result: fp32 forces small chunks (nibble/byte) for the
ALU; fp64 would let the network be dramatically smaller/simpler but "less vanilla," which is the
deliberate choice. The self-hosting path especially wants native float (see below).

### Tool Use Mode
✅ **HOLDS** — two I/O modes (TOOL_CALL token vs neural think-tag I/O); mem*/malloc/free are
neural bytecode, only true syscalls cross the boundary. Accurate.

### Table of OPcode Neural Implementations
➕ "TODO write" — build this from `c4_min/isa.py` + the per-op modules. It's the natural home for
the corrected opcode/L/W tables.

### Self-Hosting (3 interlocking relationships)
✅ **HOLDS** — the C-runtime-hosts-itself / ONNX-runtime-hosts-itself / transformer-runs-itself
framing via the C ONNX runtime is still exactly right and is a highlight.
➕ **EXPAND** with what actually got built: an **all-C ONNX runtime** (`onnx_runtime_nibble_allc.c`,
static ELF, byte-exact echo/yes/cat/quine), the self-hosting **transpile.c** (compiles itself under
c4, `#835`), and the honest performance ("TODO performance analysis"): emulating fp is expensive on
c4 (int/char only historically), which is exactly why sparse tensors + native float matter. The
self-emulation cost is now measured (~18 min composed, byte-exact — see §Perf).
⚠️ The "c4 only supports int and chars" caveat here is now softened by native float ops.

### Example programs / Bundling / Quine
✅ **HOLDS** — Mandelbrot + Eliza framing, the bundler (yes/cat/echo, ~150–200 KB, C ONNX runtime +
weights + bytecode), the fixed-point bundle variant, the multi-interpretation Quine (C quine ==
ONNX quine == transformer quine). All real.
➕ The **quine is done and byte-exact** (self-outputs), per the c4-interpreter capstone set; mark
"TODO elaborate" resolvable. "TODO cli examples" — the bundles exist; just paste real invocations.

### Speculation
✅ **HOLDS** and is now quantified. The draft's "~1000× faster, perfect speculation, huge blocks"
is right; the honest numbers: the **Rust c4 draft runs ~665M steps/s** raw (byte-identical), and
because the draft is byte-exact **every speculated token is accepted** — so verification is a
*per-query-row independent map with zero cross-row attention* (giant-K single dispatch). Add these;
they make the section concrete.

### KV Cache Pruning
✅ **HOLDS** — the two mechanisms (cosine>0.99 + ALiBi recency ⇒ latest-write-wins; zero-write ⇒
evict-to-nothing), eviction every ~120 tokens, 99.999%+ pruning, log-growth. Accurate and is
what makes million-step runs (Doom!) feasible.

### Sparse Tensors / Computational Efficiency
✅ Sparse-tensor rationale HOLDS (>99% sparse; COO beats dense; smaller ONNX; matters doubly for
self-hosting since c4 has no dense-matmul accel).
➕➕ **"Computational Efficiency — TODO comparison…" is now a whole answerable section.** Real data
to fill it:
- **FLOP floor ≈ 0.0071 µs/step** (≈142M steps/s) at ~196K FLOP/step.
- **Measured single-dispatch dispatch ≈ 3.09 µs/step**; the honest whole-frame wall turned out to
  be the **one-time schedule build** (routing + gather resolution), not the dispatch.
- **Doom frame ≈ 6,889,905 steps** raw → **358,058** with the render superinstruction. Measured
  residual = **357,417 game-sim steps + 640 render (DRAWSPAN)** — i.e. after the render macros,
  **~99.8% of the per-frame verifier load is the game simulation itself** (P_*/thinkers), which is
  irreducible c4 execution; render is essentially free.
- **Host-offloaded present** takes the **128,000 framebuffer tokens/frame OFF the critical path**
  (host reads the framebuffer from VM memory / the store-log; the transformer emits nothing) — a
  *token-path* win (no per-frame emit floor), byte-exact (title `2e883404`, 3-frame `a333a608`
  unchanged). It does **not** reduce the ~358K step count (loopfuse already collapsed the emit to
  one macro-step); don't conflate the two.
- **Self-emulation** (transformer emulating itself) ≈ **18 min** via composed levers, byte-exact.
- The natural "vs old videogames" comparison writes itself: this literally runs **Doom (1993)**,
  byte-exact, on a 0.5B transformer.
- Honest real-time status: **not** real-time yet (~2–4 s/frame best case on one A5000), but the
  FLOP floor makes 35 fps *FLOP-feasible* on one GPU with the render step-count cut — the gap is
  the schedule-build + dispatch overhead, not raw compute.

### Reflections
✅ **HOLDS** — every reflection (division/log/discretization are hard for nets; convolutions/weight-
tying within a token; ALiBi+RoPE together; complex weights; softmax-temperature control; precision-
as-a-tool; thinking-as-kludge; pre-populated KV) is still apt and several were *reinforced* by the
later work. Keep essentially all of it.
➕ Add the ones the last five months taught: (a) direct-CAM O(1) beats the recency-horizon for data
reads; (b) baking a compiler and having the model run its own output *works*; (c) the honest wall
for "fast" is host dispatch / schedule build, not FLOPs; (d) a real, large, unforgiving program
(Doom) is the strongest possible completeness test and it passed.

---

## Part 2 — New sections to ADD

1. **The Doom capstone.** id's Doom → c4 (62/62 modules, ~555K instrs), byte-exact on the
   transformer: title frame SHA `2e883404` == gcc; E1M1 fully byte-exact vs gcc. Framebuffer =
   320×200 hex. This is the headline demonstration — a whole 1993 game, not a toy.
2. **Full C90 toolchain.** Recursive-descent C90 front-end, full preprocessor, soft-float IEEE-754
   library, native float opcodes (F_ADD/F_SUB/F_MUL/F_DIV, bit-exact vs soft-float), fixed-point
   accel (FIXEDMUL/FIXEDDIV), self-hosting transpile.c. Retire "subset of C."
3. **Doom render superinstructions (keeping the vanilla core).** DRAWSPAN (V_DrawPatch collapse,
   built this session, byte-exact vs the compiled loop), BLIT, NAMEEQ (WAD lookup, the 38% init
   step-cut), + host-offloaded present (framebuffer read from memory ⇒ no emit floor). All gated
   default-OFF; ON widens the OP_IS band to a deliberate new fingerprint. Good illustration of
   "stay vanilla by default, opt into accel."
4. **Compile-and-run in one transformer run.** The realization of "Model that Directly Runs C
   Code": proof (nibble_compiler / demo_model_runs_c, byte-exact vs c4), the mechanism (baked
   compiler + EMIT-into-writable-code-band + universal fetch = runtime code execution), and the
   honest roadmap to Doom-scale on the golden CFM VM.
5. **Honest performance chapter.** Fill the "Computational Efficiency" TODO with the numbers in
   §Sparse/Efficiency above, plus the speculation + KV-pruning quantification and the real-time
   ladder (what's achieved, what's feasible, what the true wall is).

---

## Part 3 — The draft's TODOs, resolved

| TODO in draft | Status / where |
|---|---|
| format opcode + weight tables | Regenerate from `c4_min/isa.py` + state_dict sparsity (see opcode REVISE) |
| clean up PureFFN/Attention/MoE code, "generate function" | Forwards hold; generate = standard HF loop (`blogspec_run.py`) |
| range-check / step-function graphs | Just add the plots; math is correct |
| self-hosting performance analysis | ~18 min self-emulation, byte-exact; all-C runtime static ELF |
| "comparison with other models / vs old videogames" | Doom byte-exact + FLOP floor + 3.09 µs/step dispatch |
| is `__argv_setup` current? | Verify routine against build; mechanism is right |
| cli examples | yes/cat/echo bundles exist — paste real invocations |
| adapting to precisions | chunk-size (BYTES_PER_REG) ↔ fp32/fp64 tradeoff |
| table of opcode neural implementations | Build from isa + per-op modules |
| mandelbrot/eliza writeups | Programs exist |
| quine elaboration | Quine done, byte-exact self-output |

---

## Part 4 — Honest-claim audit (keep the piece trustworthy)

**Under-claims to upgrade (now demonstrated):**
- "we *could* bake a compiler and hand off" → **we did; it runs its own compiled output byte-exact.**
- "highly amenable to speculation" → **665M-steps/s byte-identical draft, all-accept map.**
- "arbitrarily long programs feasible" → **Doom: millions of steps/frame, byte-exact.**

**Over-claims / stale to fix:**
- Opcode table numbering (64/65/41/42; separate 38/39/40) → current 40-op set, HALT=38 alias.
- "16 4-bit nibbles" ↔ "32-bit" → **8 nibbles / 32-bit**, BYTES_PER_REG=4.
- "C4 only supports int and chars" → native float + soft-float + full C90 front-end.
- ~~Log-sink division is designed but depth-infeasible~~ → **SUPERSEDED (2026-11-16): log-sink
  (host-seeded reciprocal) IS the shipped 0.5B divide**, proven ∀; see DIVMOD_LOGSINK_DIAGRAM.md.
- Weight counts (5,487/1,397/800) are the **minimal VM**, not the Qwen-0.5B model — say so.
- Fully-vanilla register frame had a **template-add assist** — don't imply zero assists.

**Honest limits worth stating plainly (they make it more credible):**
- Full *general* attention baking needs per-layer real division ⇒ expensive (draft already says
  this — keep it).
- Real-time Doom **not** achieved; FLOP-feasible, overhead-bound (~2–4 s/frame best), not compute-bound.
- The Qwen-baked multi-byte ALU had genuine arch-block history; the clean constructions are the
  minimal-VM ones.

---

## Part 5 — Evidence pointers (for fact-checking while you revise)

- ISA / opcodes / bands: `c4_min/isa.py` (`NUM_OPS=40`, `NUM_OPS_FLOAT=44`, `HALT=38`, `F_ADD..F_DIV`).
- Widths: `c4_min/nibble_pure_forward.py` (`BYTES_PER_REG=4`), `blogspec_memory.py` (`ADDR_BITS=32`).
- Vanilla forwards / registers / bytecode format / neural I/O: `c4_min/blogspec_*.py`, `blogspec_run.py`.
- Compile-and-run-in-one-run: `c4_min/nibble_compiler.py`, `demo_model_runs_c.py`,
  `test_nibble_compiler.py`, `test_handoff.py`. CFM code-CAM: `c4_min/qwen_full_vm.py`
  (`_bake_code_cam`, `_overlay_code_frames`).
- Float / fixed-point: `c4_min/doom_fixedpoint.py`, the F_* ops in `isa.py`, soft-float `#799`/`#800`.
- Doom render ops: `c4_min/doom_blit.py`, `doom_nameeq.py`, `doom_drawspan.py` (DRAWSPAN=47).
- Golden: weight `069cc32f`; CFM sibling `7d19cdc3`; DRAWSPAN-ON `2f69350f`. Doom title `2e883404`.
- Self-hosting / bundler / all-C runtime: `onnx_runtime_nibble_allc.c`, `transpile.c`, `bundler/`.
- Perf reality: `REALTIME_SETUP.md`, the single-dispatch harness `c4_min/_agent_wholeframe_giantk.py`,
  `precomputed_schedule.py`.

> Bottom line: the draft's *architecture and primitives chapters are still gold and mostly need only
> number fixes.* The revisions cluster in (a) the opcode/width tables, (b) upgrading the
> "we could run a compiler" and "subset of C" sections to the now-demonstrated Doom + compile-in-one-run
> reality, and (c) filling the performance chapter with the honest measured numbers.

---

# UPDATE — 2026-09-16 (the Sep 10–16 arc)

Everything above was frozen at 2026-08-04 / 2026-09-10 morning. Since then: the canonical line
consolidated onto one branch, the golden was deleted, attention went to stock RoPE+softmax, full-32-bit
became the rule, self-hosting landed, and two whole new story arcs (the fly connectome, Doom-in-your-
browser) were built and measured. New annotations in the same ✅/⚠️/➕ style.

## Part 0.3 — The weight ledger is now three numbers, one rule
⚠️ Every weight count in the draft and in the notes above predates the reduction arc and the
reporting rule. The canonical ledger (all MEASURED, all byte-exact, all full-32-bit):
- **fp64-whole: 567 U** (core 487 + fp32 RoPE READ head 80) — the reduction arc 2,991 → 1,199
  (I/O-head narrowing) → 743 (RoPE + compact 8-bit band) → 567 (div ±1-round drop + dispatch
  commit-mux collapse 217→72). Fits **Pythia-14M** (d 64≤128, div depth 6 = its 6 layers).
- **fp32-limb: 4,719 U** (unrolled; the fp32-pure datapath, fp64-tripwired).
- **fits-0.5B whole-ISA: 28,265 U** — journey 69,223 (schoolbook divide) → 25,983 (lean §653
  port) → 20,642 (narrow MUL — NOT full-32) → **28,265 with EVERY op exact over the full 32-bit
  range** (the correctness tax, honestly paid).
- **Rule (user directive): quote U only — never distinct/looped — and full-32-bit variants only.**
  The draft's "5,487 → 1,397 → ~800" lineage is the D-ideal story; keep it clearly labeled as such
  or replace with the U ledger. The golden (625,129 U, 91% correctors) is DELETED — recoverable on
  `hf-release-consolidated`; the draft should describe it as the ancestor, not the artifact.

## Part 0.4 — ⚠️ Attention is now STOCK: normal softmax + RoPE (everywhere)
The draft (and BLOG_SPEC) describe softmax1 + ALiBi. All three canonical models now default to
**normal softmax + RoPE** — a real construction, not a flag: BOS 0-logit sink (replaces softmax1's
exact-0 no-match), logit sharpness Δ≈40 (hard select; fp32-safe since e⁻⁴⁰ underflows 1+ε), RoPE
handling (b) with address dims rotated (partial-RoPE REFUTED — matches the "Emulating ALiBi with
RoPE" post's failed in-place path). Bonus: the sharp select unlocked the compact 8-bit READ band
(the old 256-wide one-hot existed only because soft softmax1 blended neighbors). The
"Emulating ALiBi" post becomes supporting material for this section.

## Part 0.5 — ⚠️ FULL-32-BIT is the rule (audit finding!)
The audit found the fits-0.5B ops were NOT full-32: ADD/SUB were 8-bit-only, CMP 8-bit, MUL <2¹⁶,
SHL broken large-n; only DIV/MOD were full-range. All 11 ops + 6 compares are now L∞=0 over the
whole 32-bit range (edge grids + randoms). The whole-value redesign was MEASURED-REFUTED: the
shared RMSNorm envelope forces ~13.5K of per-digit decomposes on any 32-bit result ⇒ **28,265 is
the floor**, not laziness. Draft's arithmetic sections must not quote the old envelopes.

## Part 0.6 — ➕ SELF-HOSTING: done (M5)
The compiler compiles ITS OWN SOURCE on the transformer, byte-exact FOUR ways
(transformer == python == compiler32 == gcc), the FULL run (20.93M verified steps, not a slice),
2.92 s via the spec-verify K-batch (~2,740× over naive). The draft's "3 interlocking
relationships" section upgrades from sketch to demonstration, with measured numbers.

## Part 0.7 — ➕ NEW ARC: the fly connectome (its own chapter or post)
- The fixed-compute controller (356 nodes after Dale E/I-split) embeds into the REAL FlyWire
  adult brain (138,625 neurons): **100% of dataflow edges on genuine synapses** (347 direct + 58
  one-hop inhib relay + 8 multi-hop ≤4; the last 5 "unroutables" were a BFS-truncation bug).
- It RUNS byte-exact: echo/seq/wc == gcc, with the ALU computed through fly-routed edges
  (§593/§591/§574 maps L∞=0). Honest framing: our weights on their TOPOLOGY; an NTM split —
  fixed wiring can't content-address, so the external memory does addressing + holds state.
- **World-as-memory**: RAM/stack as an external world of byte-cells; read = fly moves + senses,
  write = fly moves + deposits (stigmergy). Embodiment IS the address decode. Joined with the
  connectome compute in ONE byte-exact run (rev/sort == gcc).
- **The fly plays Doom**: paints every byte-exact pixel by flying to it; camera aimed by a REAL
  central-complex ring attractor extracted from FlyWire (172 CX neurons, 8,605 synapses; ring
  order recovered from the wiring). Videos exist (incl. 600-tic DEMO1 gameplay, 100% byte-exact
  vs gcc). The fly world-model mapping (viewangle↔EB bump, position↔FB vectors) is the conceptual
  hook: the fly's persistent state lives in recurrent ACTIVITY, the one thing fixed synapses
  can't hold — same reason the VM needs external memory.

## Part 0.8 — ➕ NEW ARC: Doom in the browser + the transformer in your GPU
- Byte-exact Doom playable in a browser: Rust c4 VM → 29KB wasm; E1M1 playable (first-frame SHA
  615cc11b, 4-VM agreement), ~23 fps with the byte-exact render fold (root-caused: a matcher bug
  reading global char* as frame-relative locals — good cautionary tale).
- **The genuine transformer verifies in the browser**: WebGPU compute kernel of min-flop fp32
  cells, ONE GPU THREAD PER DRAFTED STEP; wasm VM drafts. NO FOLDING — the pure architecture.
  E1M1 gate: 485.9M ops verified, 0 mismatches; a live browser session verified 1.43B steps.
  Throughput honesty: GPU verify 549M steps/s (headroom) but the SERIAL DRAFT is the wall
  (~5–6 vm-fps in-page; 0.21–0.38 fps streamed). Longest continuous run: **18.02B steps
  verified, 0 mismatches, 1h49m**.
- ➕ The debugging story is blog-worthy on its own: the game reads PAST its arena at ~7 min —
  every native path silently tolerated it as UB (get_unchecked) while the draft's checked path
  defined it; plus a Deno/Dawn writeBuffer staging leak (175 MB/s → 0.2 MB/s via a MAP_WRITE
  ring). "What does byte-exact even mean when the reference is UB" is a real section.

## Part 0.9 — ➕ RL: the plateau is a one-way ratchet (updated experiments)
Graft the current min-flop into real Qwen2.5-0.5B, fully unprotected RL: decoupled/split wiring
hold **320/320 byte-exact at every lr** (strictly better than #914); PG gradient at the optimum
~1e-11 (saturated plateau — the flat basin that makes it stable also gives ~zero learning
signal); reward trains the ROUTING (→1.0) but not the exact core; a large perturbation knocks
the graft off-basin and **RL cannot recover it**. Protects-but-blocks-repair: the honest
summary of what RL can do here.

## Section-by-section deltas (against the Part-1 headers above)
- *Summary/weight tables*: replace with the U ledger (0.3) + the reporting rule.
- *Vanillaness*: now TRUER — normal softmax + RoPE (0.4); one fp32 READ head everywhere.
- *Memory / Neural I/O / RoPE binary matching*: rewrite around the RoPE sink construction (0.4)
  and note world-as-memory as the embodied reductio (0.7).
- *Comparisons/Arithmetic/...*: full-32 envelopes only (0.5); div depth-6 story; dispatch 72.
- *Adapting to Different Precisions*: the measured datapath story (fp64-whole vs fp32-limb:
  16× CPU, 25× fewer GPU kernels; fp32 wins only FLOP-bound-no-fp64-cores; fits-0.5B nibble
  encoding and why it's the floor).
- *Baking Prompts/Programs into Weights*: all verified live (baked CAMs 42/42 byte-exact;
  compiler-in-weights capstone 10/10; programs-as-data is the default, baked-compiler is the
  minimal-subset capstone).
- *Self-Hosting*: M5 done (0.6).
- *Speculation*: no longer speculative — it's the shipping browser architecture (0.8), with the
  draft-bound honesty and the 549M/s verify headroom.
- NEW sections to write: the fly chapter (0.7), the browser/WebGPU chapter (0.8), the RL
  ratchet (0.9) — each with its own evidence trail in docs/ and analysis/.

## 2026-12-17 — prose patch of the vault draft (AI-written, pending review)

*[draft — AI-written, pending review]*

Edited in place: `Vault_0/personal/blog_posts/drafts/LLMVM - Making a Tiny Transformer That Can Run C Code.md`.
Backup of the pre-edit file: `/tmp/blog_backup_prosepatch_20261217_174836.md`. Every new or materially
changed paragraph ends with the AI-written marker. Sources are docs on `minflop-canonical` (714bdd49)
unless a worktree is named.

| section | what changed | source |
|---|---|---|
| Registers (frame) | + one paragraph: all three models use the 35-token frame; the small machines also exist as frame networks | MINPARAM_35BYTE_FRAMES §1 |
| Adapting to Different Precisions | + paragraph: frame-network builds (1,999/3,521 fp64; 1,898/7,531 fp32), 1,096/1,096, 2,819,436 tokens | MINPARAM_35BYTE_FRAMES §1, table at l.104, l.174 |
| KV Cache Pruning | + two paragraphs: eviction proven exact (0.5B: dropped weight exactly +0.0; frames: dominance + zero-word rules); v2 1.68M vs 15.97M floats; v5 1,298–1,302 rows over 10,079,826 tokens, corpus max 1,510; frames 598–1,050 rows over 10.7M tokens, 12,358,702 + 4,472 drops; 88/88 residuals bit-identical | KV_EVICTION_05B, REBUILD_05B_V5_UNBOUNDED §5–6, FRAMES_UNBOUNDED_EVICTION short answer + long-run table |
| Self-Hosting | 20.93M-step "Update" kept, + note that it is superseded (research verify cell with draft memory reads); + level definitions L1–L5, table per model, host roles, L2 wall times, L5b reason; + ONNX self-hosting not re-established | SELFHOST_LEVELS §1–2, footnotes l2r/l3b32/l4r32/l2f64/l2f32/l3f, 0.5B column; SELFHOST_05B_LEVELS; REBUILD_05B_V5_UNBOUNDED §10.6 |
| Moving Into a Real LLM | division sentence (batteries 464 / 5,200 / 20,402); 88-of-88 / 26-failures paragraphs replaced by: RoPE park fix in one sentence, version list v2/v3/v4/MUL fix/signed/v5/v5h/v5i, speed paragraph (plain 18.6–22.8, lean graph 283–318, spec 515–1,096 B=1, 3,893–7,939 at 64 lanes, v5 runner 712–840 tok/s), caveats (one-ulp basin, COO 37/6,089, fp16/bf16, `chained` gap, Doom not booted on 0.5B: paging, first WAD read ~25.5M positions, ~463k-step cap, rebasing pending ruling); closing sentence of the "older builds" paragraph updated | FEATURE_MATRIX, REBUILD_05B_V3, _V4_DIVIDE §1/§9, _ORDER_GAPS, SIGNED_DIVMOD §4, REBUILD_05B_V5_UNBOUNDED short answer/§5/§10.3/§10.6/§11.3/§12.5–12.6, IO_05B, SPEC_05B_EVERYWHERE, A5_CANONICAL_05B_BASIN, TRAIN_FOLLOWUPS §1 |
| Running Doom | 5.3M steps/frame → 19.2M on the current image (18.85–19.48M); + why (hex output 5.25M, byte memcpy 3.05M, translation padding 5.84M) and the lean image 9.2–9.5M; "Draft, then verify" rewritten so the fast checker is "a ported step function re-checks every step"; folding paragraph notes folds are not in current models; speed table rebuilt into three kinds (network: E1M1 frames 1–3 at 0.00156 fps, 2,003,735,965 tokens, and title chunks 2.62–3.21M tok/s; ported step: 41.02 fps (39.32–45.45) contended / 57.21 (49.65–58.45) quiet window, rule C1′, base ISA; title with DRAWPATCH fold 57.8 fps with the audit caveat); browser 23 fps and d3200 rows moved to a sentence; + latency paragraph; fp64 paragraph replaced by the finished serial run (97,552,051 steps, 390/390 checks, 3 resumes, 205,302 s, shim caveat kept); + frames-Doom paragraph; + port-fidelity paragraph (signed-angle bug, patched image, audit counts) | DOOM_REALTIME_2 §2 (perf/doom-realtime-2), FRAMES_E1M1_MOE §0/§1/§3 (feat/frames-e1m1-moe worktree), DOOM_REAL_VERIFY §0–0.1/§3.1, DOOM_MIRROR_DRAFT §1/§12.1/§13.2/§14/§15 (perf/doom-mirror-draft worktree), DOOM_INDEFINITE_AND_SITE l.379–408, FRAMES_DOOM §0–1, COVERAGE_CHECKLIST l.70–79 + analysis/doom_fp64_continuous/result_2026-12-17.json, FEATURE_MATRIX (model-change folds) |
| The optimizations, one by one | "title screen genuinely real-time" softened to point at the audit caveat; Fast-drafting: "out of the checker", caveat paragraph now says a ported step re-checks every step (not the transformer), mirror wired in (1,130–1,166 M steps/s, 18.3–19.4 ms/frame); batched-verification paragraph labelled step-per-instruction form | DOOM_MIRROR_DRAFT §1, §13.2 |
| Doom in the Browser | "runs the transformer" → ported fp32 step cells, file-syscall steps take the driver's state, not a transformer forward | DOOM_INDEFINITE_AND_SITE l.408, FEATURE_MATRIX [^web] |
| Proving It Correct | + five bullets (small machines, 0.5B CIF + v4/MUL/v5 proofs, eviction, speculation S2 + six fixed holes + C1′ Z3, MoE routing) + errata paragraph (latest-wins log-sum-exp underflow 1,400→7,000; A5 SiLU assumption false on torch; CIF NaN bug) | PROOF_LEDGER_2026_11_24 §1–2, PROOF_COMPLETE_ALL §1/§2.3/§4, PROOF_FASTPATH_SOUNDNESS S2, FIX_SPEC_VERIFIER_SOUNDNESS §1, DOOM_MIRROR_DRAFT §11, FRAMES_E1M1_MOE §4.2, REBUILD_05B_V5_UNBOUNDED §10.7 |
| Reflections | + training follow-ups paragraph (fp32 from random 2 seeds with routing given; 0.5B v4 not an attractor on DIV/MOD; unit-wise 47.7%, 0/62 composed, 55/62 with canonical fallback) | TRAIN_FOLLOWUPS §0 |
| new: What is not done | ONNX-runtime-in-C4 / bundler / quine not re-established; ONNX export fp32 896/1,096 with 200 > 3,000 tokens skipped, fp64 killed for memory; MoE opt-in; 0.5B, frames, realtime, L5b gaps; owner decisions | TESTING_CHECKLIST.md, COVERAGE_CHECKLIST §G, queue verdicts `fonnx-fp32-c1096-{0..3}of4-r2` (228+227+219+222 = 896; 46+47+55+52 = 200 skipped) and `fonnx-fp64-c1096-{0,1}of4` (KILLED_MEMORY) |

Not sourced in a committed doc, so left out or flagged:
- The ONNX 896/1,096 figure is from queue verdicts only; FRAMES_E1M1_MOE §5 still has placeholders.
- "frames L2 in progress": no committed doc says a re-run is running; the blog says it must be re-run.
- The coordinator's "672,263,200 tokens, 646.9 s" for the first gameplay frame is not in any committed
  doc; the blog uses DOOM_REAL_VERIFY §0.1 (frame 1 at 647 s; 2,003,735,965 tokens for frames 1–3).
- Left unchanged: "Speculation" (Rust draft ~665 M vs ~857 steps/s), the nibble-VM "Draft, then verify
  (no model change)" paragraph in the optimizations list, the Bundling/Quine sections (now flagged in
  "What is not done"), and the old 20.93M / 2.92 s self-host paragraph (now marked superseded).
