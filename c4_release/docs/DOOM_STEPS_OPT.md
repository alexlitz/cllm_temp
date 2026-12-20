# Fewer VM steps per Doom frame, in the base ISA

*[draft — AI-written, pending review]*

Branch `wave8-doom-steps-opt` (off `minflop-canonical` `255501276`). Code: `src/c4opt.py` (the optimizer),
`src/compiler.py` / `src/compiler32.py` (`compile_c(..., optimize=0)`, opt-in), `analysis/doom_steps_opt/`
(builder, profiler, hot-loop rewrites, gates). Results: `analysis/doom_steps_opt/results/`.

## 0. Short answer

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
