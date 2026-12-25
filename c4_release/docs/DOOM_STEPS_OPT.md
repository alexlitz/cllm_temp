# Fewer VM steps per Doom frame, in the base ISA

*[draft — AI-written, pending review]*

Branch `wave8-doom-steps-opt` (off `minflop-canonical` `255501276`). Code: `src/c4opt.py` (the optimizer),
`src/compiler.py` / `src/compiler32.py` (`compile_c(..., optimize=0)`, opt-in), `analysis/doom_steps_opt/`
(builder, profiler, hot-loop rewrites, gates). Results: `analysis/doom_steps_opt/results/`.

## 0. Short answer

**Round 3 (§9, branch `wave8-doom-steps-opt3`):** image `ff751b71`, **3.26M steps/frame** scripted compact (4.81M
full, 2.34M walk_7, 2.52M combat_7): 1.08–1.12× fewer than round 2's `e8d9b910`, 3.1–3.4× fewer than the faithful
image, same frames. An increment: what remains is close to the one-register stack machine's per-pixel floor, and §9.5
estimates at most ~1.2× more from this lever (*derived*). Rounds 2 and 1 follow.

**Round 2 (§8, branch `wave8-doom-steps-opt2`):** image `e8d9b910`, **3.64M steps/frame** scripted compact (5.38M
full translation, 2.54M walk_7, 2.73M combat_7): 1.52–1.65× fewer than round 1's `dd7124e4` below, 2.8–3.2×
fewer than the faithful image, same frames (26/26 scripted == native, walk_7 / combat_7 1,100/1,100 each). The
largest part is an opt-in frame-line format (printf `%08x` per framebuffer word, decoded host-side; no model
change, no new instruction). Round 1 follows.

Every image below is plain c4 bytecode from the same compiler, in the base ISA: no new opcode, no macro
instruction, no host help. Every model that runs the faithful image runs these unchanged. The only change
is the number of instructions the VM executes per frame. That is also the number of 35-token frames the
network must emit.

| image | what changed | steps/frame, scripted 1–25 (compact translation) | full translation | walk_7 1–1099 | combat_7 1–1099 |
|---|---|---|---|---|---|
| faithful `b0737433` | — (reference) | 10.33M | 15.03M | 8.03M | 8.41M |
| faithful + c4opt `0ec030bd` | optimizer only, no source change | 9.40M (1.10×) | 13.82M (1.09×) | 7.46M (1.08×) | 7.79M (1.08×) |
| lean `17efb14b` | FRAMES_DOOM_FAITHFUL §4 (out, mem, loop) | 7.85M | 11.62M | 5.70M | 6.06M |
| lean + c4opt `38e05afe` | + optimizer | 7.03M | 10.52M | 5.22M | 5.53M |
| lean + hot `2a84ab8b` | + hot-loop rewrites (§3) | 6.16M | 9.20M | 4.58M | 4.83M |
| **lean + hot + c4opt `dd7124e4`** | both | **5.52M** | **8.36M** | **4.20M** | **4.42M** |

Factors for the best image, all measured on the frame reference (`frref`):
* against the faithful image: **1.87×** scripted with the compact translation (10.33M → 5.52M), **1.80×** with
  the full translation (15.03M → 8.36M), **1.91×** on walk_7 and **1.90×** on combat_7;
* against the lean image, which is the part this branch adds: **1.42×** scripted, 1.36× walk_7, 1.37× combat_7.
  Of that, the optimizer alone gives 1.12× on lean and 1.10× on faithful. The hot-loop rewrites alone give
  1.27× on lean.

Gates, all PASS (§4):
* every image in the table: scripted frames 0–25 26/26 == native linuxdoom (compact and full translation);
* walk_7 and combat_7 frames 0–1099: 1,100/1,100 each == the faithful image's refvm frames;
* the 1,096-program corpus compiled with the optimizer: 1,096/1,096 identical stdout and exit on the
  reference VM;
* default compiler listings unchanged: 1,096/1,096 for both src compilers;
* negative controls are caught (§4.4).

Through the fp64 frame network on the GPU (§5), with the same evaluator, GPU and seeding as the lean run of
FRAMES_DOOM_FAITHFUL §4: **frames 1–10 10/10 == native**, 1,920,849,525
tokens exact (5.48M steps = 192M tokens per frame), **42.4–51.7 s per frame, 0.0216 verified fps**. The lean image
re-run in the same session gave frames 1–5 5/5, 7.78M steps = 272M tokens per frame, 56.0–57.8 s per frame,
0.0176 verified fps. The wall-clock gain (1.23×) is smaller than the token gain (1.42×) (§5).

## 1. Profile (step 1 of the task)

`prof.py` runs a profiling copy of `frref.c` with one counter per instruction. The reference itself is
unchanged. It counts exactly from the fd-0 read that detects frame 1 to the one that detects frame 51: walk_7,
50 frames, compact translation. `analyze.py` turns the counts into per-opcode, per-function and n-gram tables.
An n-gram's weight is the minimum count over its window, i.e. its straight-line executions. Files:
`results/profile_{faithful,lean,lean_hot2_o2}_walk7.json`.

Faithful image, 10.29M steps/frame (walk_7 frames 2–51):

| function | steps/frame | share |
|---|---|---|
| I_FinishUpdate (128,000 putchar of hex digits) | 3.71M | 36.1% |
| R_DrawSpan | 2.53M | 24.6% |
| R_DrawColumn | 1.00M | 9.7% |
| FixedDiv2 (48-step bit-serial division) | 0.64M | 6.2% |
| R_RenderSegLoop | 0.46M | 4.5% |
| c4_memcpy (byte loop) | 0.35M | 3.4% |
| R_DrawPlanes, FixedMul, R_CheckPlane, R_FindPlane | 0.22, 0.20, 0.17, 0.17M | |

By opcode the split is PSH 23%, LEA 17%, LI 15%, IMM 13%, ADD 7%, SI 5%, everything else under 4%. Two thirds
of all steps move values between memory and the one register. The hottest 3-grams are `LEA ; LI ; PSH`
(0.83M/frame) and `PSH ; LEA ; LI` (0.77M): a local loaded and pushed as an operand. The lean image
(7.80M/frame) has the same shape without the putchar loop: R_DrawSpan 2.34M, I_FinishUpdate (word-wise hex
planes) 1.81M, R_DrawColumn 0.90M, FixedDiv2 0.64M.

The waste a stack compiler without an optimizer produces, measured on lean (walk_7):
* **`x = x op e`**: `LEA x ; PSH ; LEA x ; LI` (0.33M/frame). AX already holds `&x` after the PSH.
* **reload of a just-stored value**: `SI ; LEA x ; LI` / `IMM g ; LI` after a store to the same word.
  Also `__brk0 == 0` / `__do_once0` flags whose stored constant is reloaded.
* **constant re-materialisation and folding**: `IMM a ; PSH ; IMM b ; op`. There are 65,458 static sites,
  mostly struct-field offsets like `p + 21 * 8`.
* **identities**: `& 0xFFFFFFFF` (FixedDiv2's loop body has five of them), `+ 0`, `* 1`.
* **loops**: `while` compiles as `L: cond ; BZ E ; body ; JMP L`, one JMP per iteration.
* **bit-serial FixedDiv2**: 48 iterations of about 40 steps for one fixed-point division.
* **the frame line**: a per-pixel hex conversion. In the lean image it is a 4-pixel SWAR loop of 113 steps
  that reloads its operand words.
* **pixel loops**: a counter decrement and test per pixel, `spot` stored and reloaded, and `*dest++` costing
  10 steps.
* **calls to tiny helpers**: FixedMul is 0.20M/frame in total, call overhead about 15 steps per call. Not
  inlined (§6).

## 2. The optimizer (`src/c4opt.py`)

It is a bytecode-to-bytecode pass over the compiler output, in the base ISA. It is opt-in:
* `compile_c(src, optimize=2)` in `src/compiler.py` / `src/compiler32.py`;
* `build.py --opt 2` for Doom.

The compilers have no function pointers and no computed jumps. So the only code addresses are the
immediates of JMP/BZ/BNZ/JSR, and instructions can be deleted with every branch relocated. Rules, all
block-local (a leader = a branch target; nothing that is a leader is removed unless it is a no-op on every
path):

| rule | what it does | static sites (lean image) |
|---|---|---|
| `ax` | symbolic AX (constant / local address / contents of a known word). Drops an IMM or LEA that reloads what AX holds, and a `LEA k ; LI` / `IMM g ; LI` of the word AX already holds | 1,487 |
| `constload` | `LEA k ; LI` of a word known to hold constant c becomes `IMM c`, or is dropped if AX == c | 385 |
| `fold` | `IMM a ; PSH ; IMM b ; op` → `IMM (a op b)`, 32-bit wrap | 65,458 |
| `ident` | `PSH ; IMM 0 ; ADD/SUB/OR/XOR/SHL/SHR`, `PSH ; IMM 1 ; MUL/DIV`, `PSH ; IMM -1 ; AND` dropped | 2,354 |
| `addc` | `PSH ; IMM a ; ADD ; PSH ; IMM b ; ADD` → one add | 254 |
| `branch` | BZ/BNZ on a known AX → JMP or dropped; jump threading; `BZ a ; JMP b ; a:` → `BNZ b`; JMP to next dropped | 578 |
| `rotate` | `L: cond ; BZ E ; body ; JMP L` with a straight-line, store-free cond (≤ 12 instr.) → back edge `cond ; BNZ body` | 304 loops |

Memory model assumed by `ax` / `constload`:
* stack slots (bp-relative) and constant addresses below 0x08000000 are disjoint;
* distinct LEA immediates are distinct slots;
* anything else forgets: a store through an unknown address, a call, a syscall, ENT/LEV/ADJ, or a leader.

The image shrinks from 580,743 to 375,621 instructions, mostly by folding.

## 3. Hot-loop source rewrites (`analysis/doom_steps_opt/hot_patches.py`)

These are plain C in the compiler's subset, applied on top of the lean patches. Each computes the same
values in the same order; only the instruction count changes.

| patch | loop | per-frame steps, lean + c4opt → + patch (walk_7) |
|---|---|---|
| `span2` | R_DrawSpan: end-pointer loop (one compare per pixel instead of decrement + test), `spot` inlined, `*dest = …; dest = dest + 1`, unrolled ×2 (odd first pixel peeled) | 2.06M → 1.64M |
| `fin4` | I_FinishUpdate hex planes: each plane word is one expression whose nibble word is assigned and reused (the `ax` rule drops the reload), the high plane addressed as `hex + (hi − lo)`, unrolled ×4 (64,000 = 4,000 × 16) | 1.71M → 1.30M |
| `col2` | R_DrawColumn: end-pointer loop (dest steps by 320), unrolled ×2 | 0.83M → 0.72M |
| `fdiv` | FixedDiv2: q = A / B with signed DIV on non-negative operands < 2^31, then the 16 fraction bits in 1/2/4/8/16 rounds of 16/8/4/2/1 bits by tier of B (< 2^15 / 2^23 / 2^27 / 2^29 / 2^30); B = 0, A or B = 2^31 and B ≥ 2^30 keep the original loop | 0.50M → 0.04M |

`fdiv` is a different algorithm for the same function. Its checks:
* `fdiv_check.c`: a **battery** of 204,682,880 cases with 0 mismatches. Both functions run under c4vm32
  semantics. The cases are random 32-bit pairs, magnitude-skewed pairs, the FixedDiv caller's domain,
  ±64 around every tier boundary, and special values.
* Its negative control: a wrong tier bound `b < 65536` gives 24,023 mismatches in 8.7M cases.
* `fdiv_z3.py`: a Z3 query that the fast path equals floor(A·2^16/B) mod 2^32 per tier: the first tier did not finish in ~30 min of Z3 (64-bit division; stopped, **INCONCLUSIVE**, no result file). The equality rests on the battery above and the frame gates, not on a proof.
* Plus every frame gate of §4.

## 4. Gates

### 4.1 Frames (`run_gates.sh`; `results/gate_<image>_*.json`)

| image | scripted 0–25 == native (compact) | (full translation) | walk_7 0–1099 == faithful refvm | combat_7 0–1099 |
|---|---|---|---|---|
| faithful (rerun of the reference) | 26/26 | 26/26 | 1,100/1,100 | 1,100/1,100 |
| faithful + c4opt | 26/26 | 26/26 | 1,100/1,100 | 1,100/1,100 |
| lean | 26/26 | 26/26 | 1,100/1,100 | 1,100/1,100 |
| lean + c4opt | 26/26 | 26/26 | 1,100/1,100 | 1,100/1,100 |
| lean + hot | 26/26 | 26/26 | 1,100/1,100 | 1,100/1,100 |
| **lean + hot + c4opt** | **26/26** | **26/26** | **1,100/1,100** | **1,100/1,100** |

What the references are:
* The walk_7 / combat_7 references are `analysis/frames_doom_faithful/lean/trace_faithful_*.json`: the
  faithful image on the frame reference, itself 1,100/1,100 == refvm.
* So these frames equal native linuxdoom except the UB-only frames of DOOM_PORT_FIDELITY §5.2, which are
  equal here too.

### 4.2 Compiler correctness: the 1,096 corpus (`corpus_gate.py`)

The setup:
* each program is compiled by the corpus' compiler (package `compiler32`, unmodified);
* it runs on the reference VM (`c4vm_minflop.abi.ref_trace_compiler_abi`) once as compiled and once after
  `c4opt` level 2;
* the check is stdout, exit code and error status.

Results:
* **1,096/1,096 identical**, and all 1,096 base runs equal the corpus' expected values
  (`results/corpus_gate_l2.json`).
* The optimizer removes 10.5% of the corpus' instructions (19,838 → 17,753). Corpus step counts were not
  recorded: the reference VM does not return them.

### 4.3 Default output unchanged (`default_identity.py`, `results/default_identity.json`)

* The 1,096 listings (code words + data) from this branch's `src/compiler.py` and `src/compiler32.py` with
  the default `optimize=0` equal the listings from `255501276`'s files: **1,096/1,096** each.
* Combined sha256: `aaff5896…` (compiler.py) and `59de3de2…` (compiler32.py). The package compiler, which
  is not modified, gives the same `59de3de2…`.
* With `optimize=2`, 742 of the listings differ.
* For Doom, `build.py` without `--opt` / `--hot` reproduces `b0737433` and `17efb14b` byte for byte.

### 4.4 Negative controls

Two deliberately wrong optimizer rules are switched on with `negctl=`:
* `bad_ident` deletes `PSH ; IMM 1 ; ADD`;
* `alias` keeps remembered memory across a store through an unknown pointer.

| control | 1,096 corpus | targeted suite (`c4opt_torture.py`, 26 programs) | Doom scripted 0–25 |
|---|---|---|---|
| `bad_ident` | **80 programs differ** | **7 differ** | **caught**: no frame at all within 900 s wall (frame 0 normally arrives after ~2 s); killed by the timeout |
| `alias` | 0 differ (**not caught**) | **3 differ** (`alias_local`, `alias_local_reload`, `alias_char_into_int`) | 26/26 equal (**not caught**) |

The corpus and the Doom frames do not exercise a store through a pointer into a remembered local or global
followed by a reload. The targeted suite (`results/torture_gate*.json`) does. It passes 26/26 with the real
optimizer, and it is part of the compiler gate from now on.

## 5. Through the network (GPU)

`e1m1_faithful gpu --kind fp64` (network `cc937c27`, unbounded Doom variant), cuda:1 (RTX A5000; another
agent's evaluator was on cuda:0), seeded once at each image's own frame-0 reference checkpoint, the reference stream
as the draft, every row's argmax == the next reference token, keyboard reads and the frame-line printf through the
tool protocol. GPU lock `~/c4_runs/gpu_bench.lock` held for both runs and removed after. Results:
`results/e1m1_lean_hot2_o2_fp64_gpu.json`, `results/e1m1_lean_baseline_fp64_gpu_rerun.json` (+ `_log.jsonl`).

| | lean `17efb14b` (re-run, same session) | **lean + hot + c4opt `dd7124e4`** |
|---|---|---|
| frames == native (scripted) | 1–5: **5/5** | 1–10: **10/10** |
| tokens verified, all exact | 1,365,395,325 | **1,920,849,525** |
| steps / tokens per frame (mean) | 7.78M / 272M | **5.48M / 192M** (1.42× fewer) |
| seconds per frame | 56.0–57.8 (mean 56.8) | **42.4–51.7 (mean 46.3)** |
| verified fps (*derived*: frames / wall after frame 1) | 0.0176 | **0.0216** (1.23×) |
| per frame: GPU / host / draft s (*derived* from the run totals) | 52.6 / 4.5 / 0.7 | 39.2 / 5.8 / 1.3 |
| stream sha256 | `5b5c5b5e…` | `c86a3753…` |

The earlier lean run of FRAMES_DOOM_FAITHFUL §4 (GPU shared with the L5b run) took 73.6–79.4 s per frame.
Here the token count per frame falls 1.42×; GPU seconds per frame fall 1.34× and wall 1.23×. The host's
per-frame work (token processing, the frame-line tool call) does not shrink with the step count, and two of
the ten optimized frames (4, 5: 51.7, 51.4 s) ran slower than the rest — contention on the shared box is the
likely cause, not measured. Steps through the network per frame (5.48M) equal the reference's for the same
frames (script frames 2–10 compact: 5.43–5.65M, §0).

## 6. What remains, and the next-largest waste

Best image, walk_7 frames 2–51 (`results/profile_lean_hot2_o2_walk7.json`):

| function | steps/frame | share |
|---|---|---|
| R_DrawSpan | 1.64M | 29% |
| I_FinishUpdate | 1.30M | 23% |
| R_DrawColumn | 0.72M | 13% |
| R_RenderSegLoop | 0.43M | 8% |
| FixedMul | 0.19M | 3% |
| R_DrawPlanes, R_CheckPlane, R_FindPlane | 0.19, 0.14, 0.13M | |

* **The frame line is still 23%.** This is output formatting, not game logic: 81 steps per 4 pixels to turn
  bytes into lowercase hex. The host's frame rule fixes the format: 128,000 hex chars, detected by a hex
  prefix. A format the VM can produce with a mask and an OR (one char per nibble, e.g. `0x40 | n`) would cut
  it to about a third. That needs a host-side rule change (E1M1Tool, refvm, the realtime pipeline) and is
  not done.
* **The pixel loops are now dominated by the base ISA itself.** In a stack machine with one register, every
  variable read is 2 steps, every operand push 1, every binary op with a variable operand 4. Of
  R_DrawSpan's ~59 steps per pixel:
  * 31 are the irreducible texel lookup;
  * 16 are the two `frac += step` updates;
  * 3 are the `& 255` after the sign-extending LC (a rotated colormap copy could remove them: ~0.14M/frame,
    *derived*, not built).
  Unrolling further gains little.
* **Not done:**
  * inlining FixedMul (0.19M/frame, ~15 steps of call overhead per call);
  * a general dead-store pass;
  * loop rotation of conditions with `&&`/`||`;
  * hot rewrites in R_RenderSegLoop / R_DrawPlanes / R_MakeSpans;
  * rewrites on the non-lean faithful image (it keeps the per-pixel putchar frame line).
* The **faithful + c4opt** image (1.08–1.10×) is the right comparison for "compiler only, no source change".
* None of these images is canonical. Making the optimized image the E1M1 image is the owner's decision,
  like the faithful image itself.

## 7. Rerun

```
cd c4_release; PY=~/.pyenv/versions/3.12.6/bin/python3; S=~/c4_runs/steps_opt
python3 analysis/doom_fidelity/fidelity_patches.py <port source> $S/doom_fidelity.c
$PY analysis/doom_steps_opt/build.py --src $S/doom_fidelity.c --patches out,mem,loop --hot span2,col2,fin4,fdiv --opt 2 --out $S/lean_hot2_o2.c4img
analysis/doom_steps_opt/run_gates.sh $S/lean_hot2_o2.c4img lean_hot2_o2 --planar
$PY analysis/doom_steps_opt/corpus_gate.py --level 2 --out analysis/doom_steps_opt/results/corpus_gate_l2.json
$PY analysis/doom_steps_opt/corpus_gate.py --suite torture --level 2 --out analysis/doom_steps_opt/results/torture_gate.json
$PY analysis/doom_steps_opt/default_identity.py --out analysis/doom_steps_opt/results/default_identity.json
gcc -O2 -static-libgcc -o /tmp/fdiv_check analysis/doom_steps_opt/fdiv_check.c && /tmp/fdiv_check 50000000
$PY analysis/doom_steps_opt/prof.py --img $S/lean_hot2_o2.c4img --compact --planar --keys walk_7 --from 1 --to 51 --out $S/prof
$PY analysis/doom_steps_opt/analyze.py --prof $S/prof --img $S/lean_hot2_o2.c4img --compact
$PY -m c4_min.minparam_frames.e1m1_faithful ref --frames 1 --img $S/lean_hot2_o2.c4img --expect "" --compact --planar --ckpt-dir D --ckpt-frames 0 --out x.json
$PY -m c4_min.minparam_frames.e1m1_faithful gpu --kind fp64 --ckpt D/frame00_read.pkl --img $S/lean_hot2_o2.c4img --expect "" --planar --compact --frames 10 --dev cuda:1 --out DIR
```

## 8. Round 2 (2026-12-20): the frame line, the rotated colormap, the visplanes

*[draft — AI-written, pending review]* Branch `wave8-doom-steps-opt2` (off `minflop-canonical` `813e823d6`).
Same rules as round 1: plain base-ISA bytecode from the same compiler, no new opcode, no macro-instruction,
no change to any model or package weight; every image below runs unchanged on every machine that runs the
faithful image. Everything new is opt-in. Code: `analysis/doom_steps_opt/hot_patches.py` (patches `finx`,
`cmr` / `cmr4`, `fmul`, `planes`, `segclip`), `fmul_check.c`, `fmul_z3.py`; host-side frame decoders (§8.1).

### 8.0 Short answer

| image | what changed | scripted 1–25, compact | full translation | walk_7 1–1099 | combat_7 1–1099 | tokens/frame, scripted compact (*derived*: 35 × steps) |
|---|---|---|---|---|---|---|
| faithful `b0737433` | — | 10.33M | 15.03M | 8.03M | 8.41M | 362M |
| round 1 best `dd7124e4` | lean + hot + c4opt (§0) | 5.52M | 8.36M | 4.20M | 4.42M | 193M |
| `7838873a` | + word-hex frame line (`finx`) only | 4.34M (1.27×) | 6.44M (1.30×) | 3.01M (1.40×) | 3.23M (1.37×) | 152M |
| `b20df9e1` | + `cmr4`, `fmul`, `planes` | 3.67M | 5.42M | 2.55M | 2.74M | 128M |
| **`e8d9b910`** | **+ `segclip` (all of round 2)** | **3.64M** | **5.38M** | **2.54M** | **2.73M** | **127M** |
| `9248d191` | `e8d9b910`'s source without c4opt | 4.10M | — | — | — | 143M |

(Factors in parentheses are against `dd7124e4`.) `e8d9b910` against round 1's `dd7124e4`: **1.52×** scripted
compact, **1.55×** full translation, **1.65×** walk_7, **1.62×** combat_7; against the faithful image: **2.84× /
2.79× / 3.17× / 3.08×**. All measured on the frame reference. The optimizer still gives 1.13× on the round-2
source (4.10M → 3.64M).

Gates, all PASS (`results/gate_r2_*`):
* `7838873a`, `b20df9e1`, `e8d9b910`: scripted frames 0–25 **26/26 == native**, compact and full translation;
  walk_7 and combat_7 frames 0–1099 **1,100/1,100 each == the faithful image's frames**. `9248d191`: scripted 26/26
  (compact).
* Corpus 1,096 with c4opt level 2: **1,096/1,096** identical stdout / exit on the reference VM
  (`results/corpus_gate_l2_r2.json`). Torture suite **26/26** (`torture_gate_r2.json`). Default compiler listings
  **1,096/1,096 identical** for `src/compiler.py` and `src/compiler32.py` (combined sha256 `aaff5896…` / `59de3de2…`,
  equal to `255501276`'s, `results/default_identity_r2.json`). c4opt itself is unchanged in round 2 (§8.4), so
  round 1's negative controls stand.
* The one arithmetic rewrite (`fmul`): battery 2,083,886,080 cases, 0 mismatches, negative control caught
  (`results/fmul_check.json`); Z3 over all 2^64 pairs: §8.3.

### 8.1 The frame line: one word per 8 hex chars (`finx`)

**What the drivers accept today** (read in the code, then run):

| driver | frame I/O path | printf `%08x` | 1,001 printf arguments | 4,000-char format string |
|---|---|---|---|---|
| frame reference + frame networks (`e1m1_faithful`, `frref`, the GPU evaluators) | `doom_frames.DoomTool`: PRTF is a tool request; the host formats from the memory the network wrote | yes (`printf`: flags / width / precision) | yes (argc from the following ADJ; arguments read at the slot spacing) | yes (no limit) |
| native realtime pipeline (`doom_rt`, `doom_gpu`; Rust) | `io.rs` `format_printf` | yes | yes | yes (default C-string limit 4,096) |
| runtime packages' Doom path (`doom_indefinite/common.py` → `run_machine.DoomIO`) | `run_machine._format` | yes | yes | yes (`read_cstring`, 4,096) |

The packages' generic tool printf (`nibble_filesys._format_printf`) has no width field; it is not on the Doom
path. A raw-byte frame was rejected: there is no write syscall in the I/O set (OPEN READ CLOS PRTF LSEEK FSTAT
GETCHAR PUTCHAR); `%s` stops at the first zero pixel; and raw bytes contain `\n`, which every host uses as the
frame delimiter. `%08x` needs nothing the models or drivers do not already implement, so there is no model change.

**The image change.** I_FinishUpdate (the lean `out` text) keeps its first-call `malloc`s of the two hex-plane
buffers, so the heap layout is unchanged (frames depend on it). It replaces the hex conversion with

```
while (scr < scr0 + 64000) { printf("%08x" x 1000, *(int *) scr, *(int *) (scr + 4), ..., *(int *) (scr + 3996)); scr = scr + 4000; }
putchar(10);
```

That is 16 printf tool requests per frame instead of 1, and 7 steps per word (load + push). I_FinishUpdate falls
from 1.30M to 0.11M steps per frame (walk_7 profile). Requests: +15 per frame (scripted, 26 frames: 1,785 → 2,175
requests; input rows 1,910,403 → 1,915,963).

**The host-side change, exactly.**
* The line is still 128,000 lowercase hex characters + `\n`, so the frame *detection* rule (a line ≥ 100,000
  chars with a hex prefix) is unchanged.
* Only the *decoding* of a frame line into the 64,000 framebuffer bytes changes. The line is 16,000 groups of
  8 chars; group j is the little-endian word of pixels 4j..4j+3 printed by `%08x`, i.e. the hex of pixels 4j+3,
  4j+2, 4j+1, 4j. The decoder is the hex decode followed by a byte reversal within every 4 bytes.
* The frame hash is the sha256 of the same 64,000 bytes as for every other image.
* It is a frame-line *format* change, not an instruction.

Opt-in switches (unset = unchanged behaviour):

| host | switch |
|---|---|
| frame reference / frame networks (`e1m1_faithful ref` / `gpu`, `prof.py`) | `--wordhex` (`doom_e1m1.decode_frame_line(line, "word")`) |
| native realtime pipeline (`doom_rt`, `doom_gpu`) | `LLMVM_DOOM_WORDHEX=1` (`pipeline.rs` `deword`) |
| reference VM `refvm` (Rust) | `REFVM_WORDHEX=1` (`refvm/src/main.rs`; compiled, not run here) |
| runtime packages' Doom host | `C4_DOOM_FRAME_FMT=word` (`doom_indefinite/common.py` `frame_bytes`) |

Unit check of the Python paths (`run_machine._format` → `common.frame_bytes`, and `doom_e1m1.decode_frame_line`)
on a random framebuffer: both decoders return it exactly. The pipeline's Rust decoder is exercised by the native
runs of §8.5. The runtime packages were not run on the new image (their verifier takes 79–581 s per frame; §5.5
of DOOM_PORT_FIDELITY.md).

### 8.2 Rotated colormap (`cmr`, `cmr4`) and the x4 pixel loops

The texel load is LC, which sign-extends, so every pixel was `colormap[LC(src) & 255]`.
* `__cmr` is a copy of the 34 colormap rows, each rotated by 128 (`__cmr[r*256 + j] = colormaps[r*256 + ((j +
  128) & 255)]`), pointed 128 bytes in. Then `colormap[v & 255] == *(__cmr + (colormap - colormaps) + v)` for
  every signed byte v.
* It lives in `finx`'s now-unused `__fb_lo` buffer (no new allocation, heap unchanged). It is filled once, on the
  first draw after frame 0 (colormaps do not change after `R_InitColormaps`).
* Each R_DrawSpan / R_DrawColumn call checks that its colormap is a whole row of the lump (`off = p - __cmb`,
  `(off & -16129) == 0 && off < 8704`; `__cmb = 2^30` until the copy exists, and every VM address is below 2^28).
  Otherwise it runs the round-1 loop unchanged.

`cmr4` also unrolls the fast loops ×4. Pixel k of a group uses `xfrac + k*xstep` (k·step precomputed in locals;
32-bit wrap-around addition, so this equals k successive additions); the coordinates advance once per 4 pixels;
the first `n & 3` pixels run one at a time. Measured on walk_7 (frames 2–51): R_DrawSpan 1.64M → 1.36M,
R_DrawColumn 0.72M → 0.69M (columns are short, ~30 pixels per call).

### 8.3 FixedMul (`fmul`)

`ah*b + bh*al + (((al*bl) >> 16) & 65535)` instead of `((ah*bh) << 16) + ah*bl + bh*al + ...`, with no stores of
partial sums: 84 → 47 steps per call, 0.19M → 0.11M per frame. Inlining was measured, not done: the call
overhead (JSR, ENT, LEV, ADJ) is 4 of the 47 steps, ~9K steps per frame.
* Battery (`fmul_check.c`, c4vm32 semantics): every a in ±2^16 windows around 0, ±2^16, 2^31 and 0x7FFF8000
  against 64 special b, both argument orders, plus 2·10^9 random pairs (half with b shifted to small
  magnitudes): **2,083,886,080 cases, 0 mismatches**. Negative control (the low partial product dropped):
  1,936,857,841 mismatches.
* Z3 (`fmul_z3.py`, 32-bit bit-vectors, all 2^64 (a, b), once with an arithmetic and once with a logical `>>`):
  **PROVEN** (`results/fmul_z3.txt`), by three lemmas:
  * L1: `b == ((b >> 16) << 16) + (b & 65535)` for every b;
  * L3: `(x << 16) == x * 65536` for every x;
  * L2: with ah, al, bh, bl, t free, `(ah*bh)*65536 + ah*bl + bh*al + t == ah*(bh*65536 + bl) + bh*al + t`
    (a ring identity mod 2^32; Z3's sum-of-monomials simplification reduces the negated goal to False; the
    same tactic on a wrong L2 with `ah*bl` dropped does not close it);
  * so new(a, b) = ah·b + bh·al + t = (L1, L3) ah·(bh·65536 + bl) + bh·al + t = (L2, L3) old(a, b), with
    t = `((al*bl) >> 16) & 65535` the same term on both sides.

  The direct single query `old(a, b) != new(a, b)` (multiplier equivalence) did not finish in ~35 min of Z3 and
  was stopped.

### 8.4 Visplanes, seg loop, and what the compiler-level items measured

* `planes`:
  * the two 320-int `0xff` fills of a new visplane become an ×8 pointer loop;
  * the R_FindPlane / R_CheckPlane search loops become plain conditions instead of the port's `__brk` flag
    loops (same visits, same exit values; the flags are not read after);
  * R_DrawPlanes calls R_MakeSpans(x, t1, b1, t2, b2) only when t1 ≠ t2 or b1 ≠ b2. With t1 == t2 and b1 == b2,
    all four of its `while` conditions are false on entry.
  * R_FindPlane + R_CheckPlane + R_DrawPlanes + R_MakeSpans: 0.55M → 0.27M per frame.
* `segclip`: R_RenderSegLoop keeps `ceilingclip[rw_x]` / `floorclip[rw_x]` in locals for the column. Both are read
  unconditionally at the top of every column in the original; every store `Xclip[rw_x] = E` becomes
  `Xclip[rw_x] = (local = E)`; nothing called in the loop writes the clip arrays. 0.43M → 0.40M.
* **Compiler-level rules (c4opt): none added**, because what remains to remove is smaller than a rule plus its
  gates is worth. Measured on `e8d9b910`, walk_7:
  * block-local dead stores (a local stored and then overwritten, or the function left, before any read): **0
    executions per frame** (8 static sites);
  * JMP is 0.13% of steps and BZ/BNZ 1.7%, so branch threading or `&&`-loop rotation can save at most that;
  * loop-invariant hoisting into a local saves nothing in this ISA when the invariant is a single load
    (`IMM g ; LI` and `LEA k ; LI` are both 2 steps), and that is the case for every invariant of the span /
    column loops;
  * two thirds of all steps are still PSH / LI / IMM / LEA, the operand traffic of the one-register stack
    machine: a variable read costs at least 2 steps, an operand push 1.
* Non-renderer per-tic logic: P_RunThinkers + P_MobjThinker are 0.017M per frame (0.5%); not touched.

Walk_7 frames 2–51 profile of `e8d9b910` (3.70M steps/frame; `results/profile_r2_e_o2_walk7.json`):

| function | steps/frame | share |
|---|---|---|
| R_DrawSpan | 1.36M | 37% |
| R_DrawColumn | 0.69M | 19% |
| R_RenderSegLoop | 0.40M | 11% |
| R_DrawPlanes | 0.12M | 3% |
| I_FinishUpdate (the word-hex printf loop) | 0.11M | 3% |
| FixedMul | 0.11M | 3% |
| c4_memcpy, R_GetColumn, V_DrawPatch, R_CheckPlane, R_MapPlane, R_FindPlane | 0.09, 0.07, 0.07, 0.07, 0.06, 0.05M | |

Step progression on the same profile window: `dd7124e4` 5.60M → `finx` 4.41M → + `cmr`, `fmul` 4.24M → `cmr4`
4.02M → `planes` 3.73M → `segclip` 3.70M.

### 8.5 Through the network, and on the native pipeline

**Through the network (fp64 frame network `cc937c27`, evaluator v4 `--ev v4 --pipe`, cuda:1, one GPU).**
Seeded once at `e8d9b910`'s own frame-0 reference checkpoint; the reference stream is the draft; every row's
argmax == the next reference token; the 16 frame-line printfs and the keyboard reads go through the tool
protocol, and the host decodes the frame with `--wordhex`. GPU lock (`flock ~/c4_runs/gpu_bench.lock`, the form
the GPU-owning agent uses) held for the run. Result `results/e1m1_r2_e_o2_fp64_v4_gpu.json` (+ `_log.jsonl`):
* scripted frames 1–10: **10/10 == native**, **1,269,673,545 tokens, all exact** (36,276,387 steps; 127M tokens
  per frame);
* **11.3–12.9 s per frame**; **0.0859 verified fps** (*derived*: 9 frames over the wall from frame 1 to frame 10,
  104.8 s); 10.8M tokens/s; seeding 94 s (of which prefill 38 s); peak 9.7 GiB.
* For comparison, `dd7124e4` through fp64 v4 (FRAMES_DOOM_FAITHFUL.md §3.12): 22.6–23.1 s per frame, 0.0439
  verified fps, but on cuda:0 with a job of the owner's on the card; and fp32 v4: 0.0865. Tokens per frame fall
  1.51× (192M → 127M); the wall-clock factor (1.96×) is not comparable run-to-run (different card and load).

**On the native realtime pipeline (DOOM_MIRROR_DRAFT.md §20). Label: a ported step function re-checks every
step (equal to the package by battery), flat memory; not the network computation.** The binaries were built from
this branch (`build_native.sh`, `CARGO_TARGET_DIR=/tmp/so2_target`), with the word-hex decoder and a `%08x` fast
path in `io.rs` (§8.1). The mirror for `e8d9b910` was generated with `gen_mirror.py --opt --slot 4` and PGO-built
with §20's `pgo.sh`. Round 1's `dd7124e4` used §20's own PGO mirror. Configuration: rule C1′, `--K 4096 --S 32`,
**one GPU (cuda:1) and only 2 CPU verifier workers** (this wave's ≤ 4-thread limit; §20's figures use 2 GPUs + 24
workers), 8M-step GPU batches, the same session (load ~9.5), the GPU lock held. Results `results/native/`:

| image | scripted 0–25 == native | walk_7 0–599 == refvm | walk_7 fps, frames 1–599 | accepted steps, walk_7 | GPU kernel s / wall s |
|---|---|---|---|---|---|
| round 1 `dd7124e4` (planar) | 26/26 | **600/600** (keys log == source) | 39.6 | 2,773,249,962 | 14.3 / 15.7 |
| **`e8d9b910`** (word-hex) | **26/26** | **600/600** (keys log == source) | **61.9** | 1,753,369,167 | 8.9 / 10.2 |

Both runs are GPU-bound in this configuration (the GPU kernel time is ~90% of the wall). The ratio, 1.56×,
follows the step ratio (1.58×). The `e8d9b910` run sent more segments to the host (2,530 vs 435 NEED_HOST): the
16 printf requests per frame. The 26-frame scripted runs last ~1 s, too short for an fps figure (40.8 vs 31.5
reported).
* The mirror fast pass alone (one thread, 26 scripted frames, PGO): 3.63–3.65 ms per frame for `e8d9b910` vs
  3.93–4.07 ms for `dd7124e4`, only 1.1×.
* Before the `%08x` fast path it was 4.2 ms. The 16,000 `%08x` conversions per frame are host work that the
  steps no longer carry: the fast pass's step rate drops from 1.39G to ~1.0G steps/s.

### 8.6 Not done

* A raw-byte frame (one write of 64,000 bytes): it needs a write syscall or a binary-safe frame record that no
  driver or model accepts today (§8.1). Not added, per the brief.
* A constant-address framebuffer for the printf arguments (3 instead of 7 steps per word, ~64K steps/frame,
  *derived*): it needs either a fixed framebuffer address in the source or 16,000-argument straight-line code.
* FixedMul inlining (~9K steps/frame, measured overhead); c4_memcpy unrolling (≤ 0.09M); R_GetColumn /
  V_DrawPatch rewrites.
* fp32 / mixed network runs of `e8d9b910`; walk_7 / combat_7 through the network; the runtime packages on it.
* None of these images is canonical. The word-hex frame line is an owner decision, like the faithful image.

### 8.7 Rerun

```
cd c4_release; PY=~/.pyenv/versions/3.12.6/bin/python3; S=~/c4_runs/steps_opt
$PY analysis/doom_steps_opt/build.py --src $S/doom_fidelity.c --patches out,mem,loop \
    --hot cmr4,finx,fdiv,fmul,planes,segclip --opt 2 --out $S/r2_e_o2.c4img          # e8d9b910
analysis/doom_steps_opt/run_gates.sh $S/r2_e_o2.c4img r2_e_o2 --wordhex
$PY analysis/doom_steps_opt/summarize.py faithful faithful_o2 lean lean_o2 lean_hot2 lean_hot2_o2 r2_finx_o2 r2_d_o2 r2_e_o2
gcc -O2 -static-libgcc -o /tmp/fmul_check analysis/doom_steps_opt/fmul_check.c && /tmp/fmul_check 2000000000
$PY analysis/doom_steps_opt/fmul_z3.py 1800
$PY analysis/doom_steps_opt/prof.py --img $S/r2_e_o2.c4img --compact --wordhex --keys walk_7 --from 1 --to 51 --out $S/prof_r2_e
$PY -m c4_min.minparam_frames.e1m1_faithful ref --frames 1 --img $S/r2_e_o2.c4img --expect "" --compact --wordhex --ckpt-dir D --ckpt-frames 0 --out x.json
$PY -m c4_min.minparam_frames.e1m1_faithful gpu --kind fp64 --ckpt D/frame00_read.pkl --img $S/r2_e_o2.c4img --expect "" --wordhex --compact --frames 10 --dev cuda:1 --ev v4 --pipe --out DIR
# native pipeline: DOOM_MIRROR_DRAFT.md §20.7 with LLMVM_DOOM_COMPACT=1 LLMVM_DOOM_WORDHEX=1 (no CSTR_MAX needed)
```

## 9. Round 3 (2026-12-20): what is left of this lever

*[draft — AI-written, pending review]* Branch `wave8-doom-steps-opt3` (off `minflop-canonical` `8a03d4faa`). Same
rules: plain base-ISA bytecode from the same compiler, no new opcode, no macro-instruction, no model or package
weight touched; every image runs unchanged on every machine that runs the faithful image; everything is opt-in
(new hot patches, c4opt level 3). Code: `hot_patches.py` (round-3 block at the end), `src/c4opt.py` (`kconst`),
`build.py` (`--opt 3`, `finc=auto`), `categorize.py`, `callers.py`, `pixels.py`, `r3_check.c`, `r3_z3.py`.

### 9.0 Short answer

**Image `ff751b71`: 3.26M steps per scripted frame (compact), 4.81M full translation, 2.34M walk_7, 2.52M combat_7 —
1.08–1.12× fewer than round 2's `e8d9b910`, 3.13–3.43× fewer than the faithful image, same frames.** This is an
increment, not a step change, and the profile says why: what is left is mostly the stack machine's per-pixel floor
(§9.5). The remaining factor this lever can give is about **1.2× at most** (*derived*, §9.5); the ~14× gap to
realtime through the network has to come from elsewhere (tokens per step, evaluator speed).

| image | what changed | scripted 1–25, compact | full translation | walk_7 1–1099 | combat_7 1–1099 | tokens/frame, scripted compact (*derived*: 35 × steps) |
|---|---|---|---|---|---|---|
| faithful `b0737433` | — | 10.33M | 15.03M | 8.03M | 8.41M | 362M |
| round 1 `dd7124e4` | §0 | 5.52M | 8.36M | 4.20M | 4.42M | 193M |
| round 2 `e8d9b910` | §8 | 3.64M | 5.38M | 2.54M | 2.73M | 127M |
| **round 3 `ff751b71`** | **§9.1 + c4opt level 3** | **3.26M** (1.12×) | **4.81M** (1.12×) | **2.34M** (1.08×) | **2.52M** (1.08×) | **114M** |

(Factors against `e8d9b910`; against the faithful image 3.17× / 3.13× / 3.43× / 3.34×.) Requests per frame unchanged
(16 printf + reads; 2,175 over the scripted 26 frames); input rows +4,088 (the data segment holds one more
4,000-char format string).

Gates, all PASS (§9.4): scripted frames 0–25 **26/26 == native** in both translations; walk_7 and combat_7 frames
0–1099 **1,100/1,100 each == the faithful image's frames**; corpus 1,096 at c4opt level 3 **1,096/1,096** identical
stdout / exit on the reference VM; torture suite **38/38** (12 new programs), both new negative controls caught;
default compiler listings **1,096/1,096** identical for `src/compiler.py` and `src/compiler32.py` against
`8a03d4faa` (combined sha256 `aaff5896…` / `59de3de2…`); round 2's image `e8d9b910` and the lean image `17efb14b`
rebuild byte-identically with the new code; every arithmetic rewrite: exhaustive or large battery, 0 mismatches,
and Z3 PROVEN, negative controls refuted.

### 9.1 Profile (step 1) and what changed

Fresh profile of `e8d9b910` against the new image (`prof.py`, walk_7 frames 2–51 and scripted frames 2–25;
`categorize.py`, `pixels.py`; `results/cats_*`, `results/pixels_*`, `results/profile_r3_o3_*`):

| term (steps/frame, walk_7 2–51) | `e8d9b910` | **`ff751b71`** | scripted 2–25: before → after |
|---|---|---|---|
| span drawer (R_DrawSpan) | 1.357M (36.7%) | **1.235M** | 1.515 → 1.374M |
| column drawer (R_DrawColumn + call_draw0) | 0.708M | **0.650M** | 0.546 → 0.499M |
| wall seg loop (R_RenderSegLoop + R_GetColumn + __udiv32) | 0.517M | **0.515M** | 0.441 → 0.440M |
| visplanes (find / check / draw / map / make spans) | 0.342M | **0.309M** | 0.318 → 0.289M |
| frame output (I_FinishUpdate) | 0.112M | **0.048M** | 0.112 → 0.048M |
| fixed-point helpers (FixedMul, FixedDiv2, SlopeDiv, abs) | 0.164M | **0.134M** | 0.170 → 0.143M |
| BSP traversal + seg setup | 0.113M | 0.109M | 0.134 → 0.130M |
| sprites + masked | 0.090M | 0.082M | 0.100 → 0.090M |
| status bar / patches / memcpy | 0.165M | **0.139M** | 0.159 → 0.135M |
| zone / WAD access (Z_ChangeTag2, W_CacheLumpNum, …) | 0.077M | **0.039M** | 0.068 → 0.039M |
| per-tic game logic (P_*, thinkers) | 0.034M | 0.033M | 0.036 → 0.034M |
| other | 0.021M | 0.018M | |
| **total** | **3.701M** | **3.311M** | 3.622 → 3.243M |

Steps per pixel (pixels = executed SC per drawer; the drawer's steps include its per-call work):

| | `e8d9b910` walk_7 / scripted | **`ff751b71`** walk_7 / scripted |
|---|---|---|
| whole frame per framebuffer pixel (÷ 64,000) | 57.8 / 56.6 | **51.7 / 50.7** |
| R_DrawSpan (27,559 / 30,987 px per frame) | 49.3 / 48.9 | **44.8 / 44.3** (inner loop **42.1**: 337 steps per 8 px) |
| R_DrawColumn (14,932 / 11,292 px) | 46.3 / 47.1 | **43.0 / 43.5** (inner loop 32.3: 129 per 4 px; 139 steps per call) |
| V_DrawPatch (1,396 / 1,373 px) | 49.9 / 50.1 | 49.9 / 50.0 (not touched) |

The frame-output question of the brief: in `e8d9b910` the 16 printf calls cost 7 steps per framebuffer word
(`LEA scr ; LI ; PSH ; IMM 4k ; ADD ; LI ; PSH`), i.e. 112K steps per frame of argument marshalling for 16,000
words, plus ~10 per call for the 16 calls. Now 3 per word (`IMM a ; LI ; PSH`): 48K.

**Source rewrites** (`hot_patches.py`, on top of round 2's `cmr4,finx,fdiv,fmul,planes,segclip`; build list
`cmr4,cmcache,span8,frot,col5,finx,finc=auto,fdiv,fmul,planes,planes2,segclip,seg3,mcpy4,gcol`):

| patch | what | walk_7 2–51, cumulative (measured) |
|---|---|---|
| `cmcache` + `span8` + `col5` | the per-call colormap-row test of cmr becomes a one-compare cache (the last passing pointer and its translated base; −1 = empty, no VM address); R_DrawSpan unrolled ×8, the n mod 8 leading pixels as straight-line 1/2/4-pixel blocks selected by the bits of n mod 8 (no one-pixel loop); R_DrawColumn the same with 1/2 blocks, cf2..cf4 only when a group of 4 follows | 3.701 → 3.621M |
| `seg3` | R_RenderSegLoop: one byte offset `o = 8·rw_x` for every array access (int stride 8) instead of `rw_x * 8` per access; rw_x / rw_scale / topfrac / bottomfrac in locals, written back after the loop (nothing called in the loop reads them); `FixedMul(finetangent[angle], rw_distance)` inlined as round 2's fmul expression with rw_distance's halves hoisted; `__udiv32(0xffffffff, rw_scale)` inlined for rw_scale ≥ 0 as __udiv32's own branch with a = −1 substituted (rw_scale < 0 still calls it); `call_draw0(colfunc)` → `R_DrawColumn()` when colfunc == 120 | → 3.542M (with the col5 prologue fix) |
| `frot` | **rotated flat copies for the span x term.** With X = x << 10, `(X + k·(xstep << 10)) >> 26` is the signed 6-bit value s with s & 63 == ((x + k·xstep) >> 16) & 63, so the x term is one shift (3 steps) instead of shift + mask (6). A copy C of each flat with every 64-byte row rotated by 32 makes the signed index right: (C + 32)[v·64 + s] = F[v·64 + u]. Copies are keyed by flat lump number (lump contents never change; the cached lump is purgeable, so its address is not a key), made once with aligned word moves into finx's unused hex-plane buffers (heap layout unchanged; 26 slots; a flat that does not fit, or an unaligned lump, keeps the old path). R_DrawPlanes records the lump number it is about to cache (`__flump`, the same expression evaluated once) and `__flsel()` selects / fills the copy; R_DrawSpan uses it only if ds_source is the pointer it was selected for | → 3.467M |
| `planes2` | 0xff visplane fills as one chained assignment per 8 ints (8 addresses, one IMM, 8 SI); R_DrawPlanes' column loop walks the pointer only (x recomputed for the rare call) and tests the bottom pair only when the top pair is equal | → 3.435M |
| `finc=A` | the 16 frame-line printfs take their 16,000 arguments from constant addresses when `screens[0] == A` (A = this image's framebuffer address; `build.py` reads it after frame 0 of a first build without finc — heap base fixed at 0x100000, the same allocations before V_Init); any other screens[0] runs finx's loop. The format literal is stored once in a global (`__ffmt`) and passed as the pointer argument, as before | → 3.371M |
| `mcpy4` | c4_memcpy's word loop ×4 (same words in the same order, so the overlapping forward case is unchanged) | → 3.345M |
| `gcol` | R_GetColumn with W_CacheLumpNum → Z_ChangeTag → Z_ChangeTag2 inlined for the case that occurs on every call after a lump's first use (lump < numlumps, lumpcache[lump] ≠ 0, id 0x1d4a11, user ≥ 0x100): the same tag store and the same pointer; every other case calls W_CacheLumpNum as before. The function moves to the end of the source (numlumps / lumpcache are declared later; only code addresses change) | → 3.325M |
| c4opt level 3 (`kconst`, §9.2) | constants of non-escaping stack slots across blocks and calls | → **3.311M** |

Measured and dropped: a memo of R_GetColumn on (tex, col) in the seg loop (858 of 858 calls missed on walk_7: the
texture column changes every screen column at these distances).

### 9.2 Compiler: `kconst` (c4opt level 3)

The round-1 `ax` / `constload` rules forget every fact at a branch target and at every call. `kconst` is a
per-function forward abstract interpretation (state: slot → constant, AX, operand stack; meet = keep a slot's
constant only if all incoming paths agree) that carries the constants of the function's own stack slots across
blocks and calls, and rewrites `LEA k ; LI` / `LC` of a slot holding c on every path into `IMM c`; the existing fold
and branch rules then fold the tests on it (the lean port's `__brk == 0 && __cont == 0` flags are the main target).

Soundness argument and its guard: a function takes part only if **no slot address escapes** — a LEA value may only be
the address of an LI / LC / SI / SC or be pushed as such an operand. Arithmetic on it, storing it, passing it to a call
or syscall (the top `ADJ / unit` stack entries at a JSR), branching on it, two different addresses meeting at a join,
unequal stack depths at a join, or a branch out of the function excludes the whole function. In such a function no
pointer can name its frame, so stores through unknown pointers and calls (which run in frames below it) cannot change
its slots. The ADJ unit (bytes per argument: `src/compiler.py` 8, `compiler32` 4) is passed explicitly (`adj_unit=`);
without it the rule is off. Level 2's output is unchanged (round 2's image rebuilds byte-identically).

| gate | result |
|---|---|
| 1,096 corpus, level 3, reference VM | **1,096/1,096** identical stdout / exit / error; 19,838 → 17,676 instructions (`results/corpus_gate_l3_r3.json`) |
| torture suite (`c4opt_torture.py`, 26 + **12 new** `kc_*` programs: flag loops, escapes through calls / pointers / neighbouring slots, loop and two-way joins, ternaries with a LEA across branches, char stores into a slot, recursion, argument slots) | level 3 **38/38**, level 2 38/38 |
| negative control `kconst_escape` (ignore escapes: WRONG) | torture **7 differ** (`alias_local`, `alias_local_reload`, `alias_char_into_int`, `alias_through_call`, `kc_escape_call`, `kc_escape_ptr`, `kc_neighbor_ptr`); corpus 0 differ (**not caught by the corpus**, like round 1's alias control) |
| negative control `kconst_meet` (keep the first path's facts: WRONG) | torture **13 differ**; corpus **97 differ** |
| Doom | 1,186 rewrites, 112 functions excluded; walk_7 3.325 → 3.311M (0.4%) |

The other compiler items of the brief, measured on this image as in round 2: dead stores 0 executions per frame;
JMP 0.1% and BZ/BNZ 1.6% of steps (branch threading / loop inversion can only remove part of that); loop-invariant
hoisting gains nothing in this ISA when the invariant is one load (2 steps either way); stack-slot caching within a
block is what `ax` already does. None was added.

### 9.3 Arithmetic rewrites: batteries and Z3

| rewrite | battery (`r3_check.c`, c4vm32 semantics; `results/r3_check.json`) | Z3 (`r3_z3.py`; `results/r3_z3.txt`, negative controls `r3_z3_negctl.txt`) |
|---|---|---|
| seg3 `dc_iscale` = `__udiv32(0xffffffff, b)` for b ≥ 0 | **exhaustive, all 2^31 b: 0 mismatches**; negative control (no +1 correction) 829,560,496 mismatches | PROVEN (negctl REFUTED) |
| frot x term and rotated read | 468,435,456 cases (x mod 2^22 exhaustive × 64 values of d, random high bits, + 2·10^8 random): 0 mismatches; negctl (>> 25) 264,241,152 | `frot_x`, `frot_rng` (s ∈ [−32, 31]), `frot_read`, `frot_step` (k·(sx << 10) == (k·sx) << 10, k = 1..8): all PROVEN over all 2^64 (x, d); negctls REFUTED |
| seg3 inlined FixedMul (b's halves hoisted) | 208,388,672 cases, 0 mismatches against the original FixedMul | `fmseg` == round 2's fmul expression: PROVEN (round 2 proved fmul == FixedMul) |
| planes2 x recomputation | — | PROVEN (8-aligned base < 2^28, 0 ≤ x < 2^20); negctl REFUTED |

The rotated copy's content (`C[r·64 + j] = F[r·64 + ((j + 32) & 63)]` by eight word moves per half row) and the
control-flow rewrites (caches, if-chains, inlined call chains, constant addresses) are checked by the frame gates.

### 9.4 Gates

| gate | `ff751b71` |
|---|---|
| scripted frames 0–25 == native, compact | **26/26** (`results/gate_r3_o3_script26_compact.json`) |
| same, full translation | **26/26** |
| walk_7 frames 0–1099 == the faithful image's frames | **1,100/1,100** |
| combat_7 frames 0–1099 | **1,100/1,100** |
| corpus / torture / negative controls / default listings | §9.0, §9.2 (`results/default_identity_r3.json`, base `8a03d4faa`) |

### 9.5 The floor: what each remaining term needs at minimum in this ISA

*Derived* from the profile and from counting instructions; not measured as images. One register, operands through
the stack: a variable read is 2 steps (`LEA k ; LI` or `IMM g ; LI`), an operand push 1, a binary op with a variable
operand 4, and a store needs its address pushed before the value is computed.

| term (walk_7 2–51) | now | per-unit cost now | minimum I believe, and why | room |
|---|---|---|---|---|
| span drawer | 1.235M | 42.1 steps/px inner (×8); ~460 per span (R_DrawSpan + R_MapPlane + R_MakeSpans, 240 spans) | per pixel: destination address 3–6, colormap base 3, flat base 3, y term 12 (coordinate + step 6, shift + mask 5, push 1), x term 9 (6 + one shift, frot), two adds + two loads + store 5 → **~38–40**. Packing x and y into one word would need 44 bits (22 bits of each decide the carries); table forms of the y term still need its ×64. Packing 4 texels into one SI saves ~0.75/px but needs unaligned word stores | ~0.1–0.15M |
| column drawer | 0.650M | 32.3/px inner, 139 per call | ~29/px (dest 6, colormap 3, source 3, frac 6, shift + mask 6, loads + store 5); the `& 127` stays (a rotated copy of every column would also have to copy the UB bytes past the column end); ~100 per call if merged into the seg loop | ~0.07M |
| wall seg loop | 0.515M | ~455 per screen column incl. R_GetColumn (1,130 columns, 503 of them untextured plane marks) | clip, plane marks, texture column (FixedMul), light, 1/scale and the column pointer are Doom's work; unswitching the 7 loop-invariant flags saves ~25 per column | ~0.05M |
| visplanes | 0.309M | 0xff fills ~7 per int (640 ints per new plane), ~41 per plane column | fills ≥ 7 per int (address + SI; memory must stay byte-identical, so no lazy fill); ~30 per column | ~0.05M |
| frame output | 0.048M | 3 per framebuffer word | 3 per word is the floor of the printf-argument path (`IMM a ; LI ; PSH`); fewer needs a pointer / array printf form, a write syscall or a binary frame record — none exists in the hosts | 0 |
| fixed-point helpers | 0.134M | FixedMul 47 per call; FixedDiv2 | the FixedMul expression itself is ~40; call overhead 4 | ~0.02M |
| BSP, sprites, status bar, zone, game logic | 0.40M | — | general code; perhaps 20% with many more hand rewrites | ~0.08M |
| **total** | **3.31M** | | **≈ 2.8–2.9M** | **≈ 1.15–1.2×** |

So the steps-per-frame lever is nearly used up: about 1.2× more at most, with much more hand work, after 3.2–3.4×
so far. A larger factor needs a change outside "same program, same ISA": fewer tokens per step or a faster
evaluator.

### 9.6 Native realtime pipeline (DOOM_MIRROR_DRAFT.md §20), CPU only

**Label: a ported step function re-checks every step (equal to the package by battery), flat memory; not the network
computation.** Binaries built from this branch (`CARGO_TARGET_DIR=/tmp/so3_target`); mirror `gen_mirror.py --opt
--slot 4` + PGO (§20's pgo.sh with this branch's paths, ≤ 4 parallel gcc). **CPU-only configuration:** `doom_gpu
--gpus none` (new, opt-in: no GPU is opened; every round goes to the CPU verifier threads), rule C1′, `--K 262144 --S 1
--cpu-workers 2` (this wave's ≤ 4-thread limit: draft + orchestrator + 2 verifiers), `LLMVM_DOOM_COMPACT=1
LLMVM_DOOM_WORDHEX=1`, no pinning, load 7–8 from other users. Both images in the same session
(`results/native/{r3_ff751b71,r2_e8d9b910}_cpu_*`):

| image | scripted 0–25 == native | walk_7 0–599 == the faithful refvm frames | walk_7 fps, frames 1–599 | accepted steps | CPU verify busy / wall s |
|---|---|---|---|---|---|
| round 2 `e8d9b910` | 26/26 | **600/600** (committed key log == source prefix) | 67.5 | 1,753,369,167 | 18.6 / 9.37 |
| **`ff751b71`** | **26/26** | **600/600** (same) | **78.6** | 1,613,668,166 | 16.1 / 8.10 |

Bound: the two CPU verifier threads (~100M steps/s each, ~99% busy). The fast pass alone runs 5.5 ms per scripted
frame (PGO training run). The 26-frame runs last ~1 s (60.9 vs 48.3 fps reported; too short for an fps figure).

### 9.7 Host-side changes

None for the frames: the frame line, its format, the requests and their arguments are those of round 2 (`--wordhex`
decoders). `finc` passes the format string through a pointer variable instead of a literal; every host already reads
the format through the pointer argument. New and opt-in, on the native driver only: `doom_gpu --gpus none`.

### 9.8 Not done

* Hand rewrites of R_MapPlane / R_DrawSprite / V_DrawPatch and the seg loop's flag unswitching (each ≤ 1%, §9.5).
* Merging the column drawer into the seg loop (~0.07M, *derived*).
* 4-texel word stores (need unaligned SI on every machine; not checked).
* Through-the-network runs of `ff751b71` (the GPUs were in use by other agents); the runtime packages on it.
* None of these images is canonical.

### 9.9 Rerun

```
cd c4_release; PY=~/.pyenv/versions/3.12.6/bin/python3; S=~/c4_runs/steps_opt
$PY analysis/doom_steps_opt/build.py --src $S/doom_fidelity.c --patches out,mem,loop \
    --hot cmr4,cmcache,span8,frot,col5,finx,finc=auto,fdiv,fmul,planes,planes2,segclip,seg3,mcpy4,gcol --opt 3 --out $S/r3_o3.c4img   # ff751b71
analysis/doom_steps_opt/run_gates.sh $S/r3_o3.c4img r3_o3 --wordhex
$PY analysis/doom_steps_opt/corpus_gate.py --level 3 --out analysis/doom_steps_opt/results/corpus_gate_l3_r3.json
$PY analysis/doom_steps_opt/corpus_gate.py --suite torture --level 3 [--negctl kconst_escape|kconst_meet] --out ...
$PY analysis/doom_steps_opt/default_identity.py --base 8a03d4faa --out analysis/doom_steps_opt/results/default_identity_r3.json
gcc -O2 -fwrapv -static-libgcc -o /tmp/r3_check analysis/doom_steps_opt/r3_check.c && /tmp/r3_check 64 200000000
$PY analysis/doom_steps_opt/r3_z3.py 1800 ; $PY analysis/doom_steps_opt/r3_z3.py 120 --negctl
$PY analysis/doom_steps_opt/prof.py --img $S/r3_o3.c4img --compact --wordhex --keys walk_7 --from 1 --to 51 --out P
$PY analysis/doom_steps_opt/analyze.py --prof P --img $S/r3_o3.c4img --compact --json A.json
$PY analysis/doom_steps_opt/categorize.py --an A.json ; $PY analysis/doom_steps_opt/pixels.py --img $S/r3_o3.c4img --prof P
# native, CPU only (LLMVM_DOOM_COMPACT=1 LLMVM_DOOM_WORDHEX=1):
# doom_gpu --mode e1m1 --rule c1prime --block-aligned --gpus none --K 262144 --S 1 --cpu-workers 2 --cpu-queue 64 \
#   --cpu-K 262144 --cpu-S 1 --img IMG --mirror PGO.so --events file:keys_walk_7.bin --frames 600 --json out.json
```

## 10. Session length: the same images with a 30-minute input budget (2026-12-25)

*[draft — AI-written, pending review]* Branch `wave16-session-length`. Working notes with every run:
`analysis/doom_session_length/NOTES.md`; code `analysis/doom_session_length/` (`sl_patches.py`, `build_sl.py`).

Every tool answer is appended to the machine's input region (2^21 − 1 bytes; the bound is in the fp32 build's
cells and the address map, NOTES §1) and never leaves it. `e8d9b910` and `ff751b71` use 1.91M of it to load the
level and 70 bytes per frame (64 of them the result words of the 16 frame-line printfs), so one machine life ends
near frame 2,500. Two more source patches, plain C in the base ISA, change what the program asks the host for and
nothing else:

* `fin1` / `fin1c`: the frame line in one printf of 16,000 `%08x` (the 64,000-char format is built by the program
  in its own heap): 4 result bytes per frame instead of 64.
* `lres`: the level load reserves its lumps' zone blocks (the same allocations in the same order, so every address
  is where it was) and reads only each lump's first 128 bytes; a lump is read at its first real use. The 128
  bytes keep vanilla's out-of-block texel reads (DOOM_PORT_FIDELITY §5.2) on the bytes they read before.

| image | from | sha256 | input bytes at frame 0 | per frame idle / with a key event | steps per frame, walk_7 1–1099 |
|---|---|---|---|---|---|
| `sl2` | `e8d9b910` | `8d49d0c2…` | 415,389 (was 1,906,013) | 10 / 12 (was 70 / 72) | 2,539,406 (was 2,535,347) |
| `sl3` | `ff751b71` | `38c5c817…` | 415,461 (was 1,910,101) | 10 / 12 | 2,346,332 (was 2,341,429) |

Measured (frame reference unless said; NOTES §5–§7): scripted 26/26 == native in both translations, walk_7 and
combat_7 1,100/1,100 each, for both images (queue `w16sla-framegates-sl{2,3}` PROVEN); 6,001/6,001 frames equal
to `e8d9b910`'s on two long key logs. Through the fp32 frame network (evaluator v14, one GPU, loaded machine, no
speed figure): `sl2`, one machine life from its frame-0 seed, **frames 1–6000 exact, 6,000/6,000 equal,
577,855,363,365 tokens**; one life of **21,000 frames** of a god-mode key log on each image, exact, 21,000/21,000
equal to the reference VM's frames (1.81e12 and 1.70e12 tokens); live keys on `sl2`: the wave-15 gate and its
control PROVEN (`w16sla-keys-cuda0-sl2`, `w16slb-keys-ctl-sl2`). On the reference VM `sl3` ran 70,000 frames of
play in one life (63,000 = 30 minutes at 35 fps, with 754,312 of the 2,097,151 bytes left). What is queued, what
was not run, the quiet-window commands and how this combines with a cursor reset at a seam: NOTES §8–§10.
