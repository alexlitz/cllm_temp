# c4-ABI native MIRROR — ADDRESS-FOLD diagnosis + EMIT state-prop specialization — byte-exact, MEASURED

**Branch:** `addrfold-native` (off `ssa-native`)
**Code:** `c4_min/selfhost/c4_mirror_transpile.py` (`--emit-specialize`),
`c4_min/selfhost/c4_mirror_driver.c` (`--final-regs` state-prop byte-exact probe),
`c4_min/selfhost/build_c4_mirror.sh` (`EMIT_SPECIALIZE=1`).
**Machine:** AMD Ryzen Threadripper PRO 5975WX, CPU-only, PYTHONHASHSEED=0, idle.
Same 8,934,938-c4-op E1M1 render frame; native anchor = optimized gcc linuxdoom
E1M1 render **0.464 ms / 2150 fps**. gcc 16.1.1.
**Golden `174ece66`/`e50521f3`/`1c04c3fd` untouched** — every change is in
`c4_min/selfhost/` + `docs/`, off every neural build path.

---

## PHASE 1 — DIAGNOSIS: is gcc already folding the LEA address computations? YES.

The OPEN QUESTION was whether gcc folds the mirror's `LEA <addr>; LI/SI` idioms
into x86 addressing modes (native's `mov [rbase+off]`), or whether it emits a
multi-instruction `lea/and + mov` sequence that an explicit "address-fold" pass
could collapse below 1 native-instr/c4-op.

**Answer, with disassembly evidence: gcc ALREADY folds everything the proposed
address-fold lever would do. There is NO headroom in the address path.**

### Evidence 1 — the idioms compiled in isolation (gcc -O2 -march=native, guard-page arena)

The exact C the SSA-native mirror emits for the hot Doom access idioms:

```c
/* IDIOM A: read escaping frame local  (LEA bp+off ; LI) */
uint32_t ax = (bp + off) & (uint32_t)M32;   /* the separate LEA materialization */
ax = ld32(mem, ax);                          /* ld32 does addr&=M32; memcpy */
```
→ compiles to (3 instrs, the mem-base load hoists in real loops):
```asm
mov  rdx,[rip+mem]           ; the arena base  (loop-invariant, HOISTED)
lea  eax,[rdi+rsi*1]         ; (bp+off) — the &M32 is FREE (32-bit eax wraps)
mov  eax,[rdx+rax*1]         ; the load FOLDS mem+addr into [base+index]
```

* The separate `ax=(bp+off)&M32;` LEA and the `ax=ld32(mem,ax);` LI are **CSE-fused
  by gcc into ONE `lea` + one folded `mov`** — byte-identical to the fully-inlined
  `ld32(mem,(bp+off)&M32)` (`idiom_ideal_read`).
* **The `&M32` mask is NEVER a real `and`** — the 32-bit destination register
  naturally wraps to 32 bits, which IS `&M32`. Elided everywhere.
* Computed array reads (`LEA base; PSH; <i>; IMM 4; MUL; ADD; LI`) fold the whole
  `base + i*4` address tree into **one** `lea eax,[rdi+rsi*4]` (the ×4 becomes the
  scale-4 addressing-mode factor), then a folded `mov`.

### Evidence 2 — a real Doom render inner loop (copy_loop, the mirror's hot form)

```asm
mov  rdx,[rip+mem]           ; HOISTED out of the loop  (paid once)
.L:
mov  ecx,edi                 ;
inc  eax                     ; loop induction
mov  r8d,[rdx+rcx*1]         ; element LOAD  — 1 folded instr
lea  ecx,[rsi+rdi*1]         ; store address
add  edi,0x4                 ;
mov  [rdx+rcx*1],r8d         ; element STORE — 1 folded instr
cmp  r9d,eax ; jne .L
```
A read+store+2 address-computes+loop-control = 6 instrs — exactly what native
`dst[i]=src[i]` compiles to. The `mem` base is a single hoisted register.

### Evidence 3 — a real Doom render chunk (mirror_chunk_0090, 199 loads / 209 stores)

* **0** `and reg,0xffffffff` mask instructions in the whole chunk.
* Every arena access is `mov [r14+index*1]` — `r14` is the hoisted `mem` base;
  `mem + addr` is folded into the addressing mode, exactly matching native's
  `mov [rbase+off]`.

**Conclusion:** the address computation is NOT the binder cost, there is no separate
mask, and `LEA;LI`/`LEA;…;SI` are already single folded loads/stores. **Building an
MIRROR_ADDRFOLD lever would duplicate work gcc already does** — so it was NOT built
(per the task's explicit instruction to not build a lever the disassembly proves is
already done).

### The TRUE per-op floor (measured)

* Baseline SSA-native = **1.316 native-instr/c4-op**, IPC ~2.83, L1D read-miss
  0.0038/op (cache-resident, NOT DRAM-bound).
* **Even at the theoretical 1-native-instr-per-c4-op floor**, the frame is
  8.93 M instr ≈ **1.35× native** — STILL short of 1.2×. The wall is the c4-OP
  COUNT (~2.3× op-decomposition tax: the mirror's ~11.8 M native instr/frame vs
  native's ~5 M for the same visual frame), not the per-op cost or the address path.

---

## PHASE 2 — the ONE real byte-exact lever with headroom: EMIT state-prop specialization

Since the address path is already optimal, the only residual above the 1-instr
floor that a byte-exact change can touch is the **per-op `if(EMIT){emit_frame(...)}`
frame-write branch**. In state-prop / bench / checkpoint mode the pipeline runs
`run_native(EMIT=0)`, so every one of the ~8.93 M per-op frame-writes is a
never-taken `test EMIT,EMIT; jne`. Because `EMIT` is a runtime `MState` field, gcc
cannot fold it and keeps the dead branch.

`--emit-specialize` (`EMIT_SPECIALIZE=1`) emits the chunk `EMIT` flag under
`#ifdef MIRROR_SP_EMIT0` as a **compile-time constant 0**, so the state-prop TU
build (`-DMIRROR_SP_EMIT0`) lets gcc DELETE every `if(EMIT){emit_frame}` branch.
The split build now produces TWO binaries from ONE transpile:

* **`<OUT>`** — runtime-EMIT (default). Serves `--verify` / `--draft` fill /
  `--verify-leaders`. Byte-exact and UNCHANGED from the SSA-native baseline.
* **`<OUT>.stateprop`** — chunks compiled `-DMIRROR_SP_EMIT0`; the EMIT=1
  frame-writes are folded away. The fastest byte-exact **state-prop headline**.

This is NOT an address-fold and NOT an op-stream reduction (no fusion, no macro-op):
it removes only a never-taken branch from the state-prop measurement path. Chunk
text shrinks ~5–7× (144 KB → ~21 KB for chunk_0090).

### Byte-exactness (the correctness contract — all PASS)

1. **Default binary fb SHA == `5ee3dd86` == gcc.**
2. **`--verify-leaders` L∞=0** at 1992 leader segments (Doom), 167 (stress cs3).
3. **Draft reassembled == oracle, L∞=0** (Doom + stress cs3).
4. **State-prop byte-exact: `<OUT>.stateprop` == `<OUT>` bit-for-bit** — the new
   `--final-regs` probe runs one full EMIT=0 state-prop and prints final regs +
   an FNV-1a of the whole arena. Doom: both `ax=0 sp=268435208 bp=268435336
   pc=160184 arena_fnv1a=d19a2fa89ff5b350`. Stress (cs3, signed DIV/MOD, escaping
   locals, computed-address arrays, nested calls, SI/SC): both `ax=764 sp=2097152
   bp=2097152 pc=16 arena_fnv1a=4ae84010aa5cb157`. The state-prop specialization
   changes ZERO computed bytes.

The whole-run `--verify` full-arena memcmp still reports the ONE documented
below-sp dead SSA transient (byte 268434080) — unobservable at any leader, NOT a
gate failure (same as the SSA-native doc).

---

## Speed — MEASURED (best-of-200 idle fps + deterministic perf HW instr/op)

| runner (Doom render frame = 8.93 M c4-ops) | ms/frame | fps | **native-instr/c4-op** | IPC | ×native (2150) | byte-exact |
|--|--:|--:|--:|--:|--:|:--|
| SSA-native baseline — cs1500, -O2 | 0.816 | 1226 | 1.316 | 2.83 | 1.75× | ✔ `5ee3dd86` |
| **+ EMIT-spec state-prop, cs1500, -O2** | **0.749** | **1336** | **1.195** | 2.97 | **1.61×** | ✔ (== runtime) |
| + EMIT-spec state-prop, cs1500, -O3 | 0.755 | 1324 | 1.185 | 2.86 | 1.62× | ✔ (== runtime) |
| + EMIT-spec state-prop, cs1500, -O2 **+ -flto** | 0.743 | 1347 | 1.195 | 3.07 | 1.60× | ✔ (== runtime) |

**Per-lever isolation (deterministic instr/op — the stable signal):**
* **+ EMIT state-prop specialization:** 1.316 → **1.195** instr/op (−9.2 %), 1226 →
  **1336 fps** (+9 %). Removes the never-taken per-op `if(EMIT)` frame branch.
* **-O3:** ~= -O2 (1.185 vs 1.195; thermal noise dominates the delta).
* **-flto:** instr/op UNCHANGED (1.195) — LTO reorders/reg-allocates cross-chunk
  (IPC 2.97 → 3.07, +1 % fps) but does NOT reduce the op count. RSS stayed well
  under budget; the LTO link succeeded (no OOM at chunk-1500 granularity).

**Best byte-exact state-prop headline: `1.60×` native (1347 fps, 0.743 ms, -flto).**

## Did we hit ≤ 0.557 ms (within 20 % / 1.2× native)? — NO, and the honest floor

**No.** Best byte-exact = **0.743 ms / 1347 fps / 1.60× native** — short of
0.557 ms / 1790 fps / 1.2× by ~1.33×.

**The residual, named with disassembly + perf evidence, is the c4-OP COUNT
(op-decomposition tax), NOT the address path or per-op cost:**

* The address computation is already folded to native quality (Evidence 1–3): one
  hoisted `mem` base + one `lea` (mask-free) + one folded `mov` per access. An
  MIRROR_ADDRFOLD pass would be a no-op.
* instr/op is now **1.195** (EMIT-spec) — the remaining ~0.2 above the 1.0 floor is
  chunk entry/exit state-reload + the `switch(pc>>3)` dispatch + superblock `cyc`
  accounting, all amortized, none address-related.
* **Even at the 1-native-instr-per-c4-op floor the mirror lands at ~1.35× native**
  (8.93 M instr ≈ 1596 fps from the EMIT-spec substrate) — STILL above 1.2×.
* So 1.2× is UNREACHABLE by running the c4 op stream faster. It requires REDUCING
  the stream: (a) c4-op super-instruction fusion (a macro-op — FORBIDDEN here), or
  (b) a decompile pass that re-associates `LEA/PSH/LI/ALU/SI` back into native C
  expressions (`a[i]=b*c`) BEFORE lowering, so the op count itself drops toward
  native's ~5 M. Its ceiling is native itself (1.0×) but it is a re-transpile, not
  a faithful execution of the c4 op stream.

**Verdict: ~1.6–1.75× is the genuine byte-exact floor for FAITHFUL c4 execution.**
The SSA-native + EMIT-spec substrate runs the c4 op stream at native per-op quality
(folded addresses, mask-free, hoisted base, ~1.2 instr/op); the last 1.33× to 1.2×
is the decomposition of one C statement into a stack-machine op stream, which
byte-exactness + the no-macro-op rule forbid removing.

## Reproduce

```
export PYTHONHASHSEED=0
cd c4_release/c4_min/selfhost

# Doom: default (correctness) + state-prop-specialized binaries in one build:
SSA_STACK=1 GUARDPAGE=1 SUPERBLOCK=1 EMIT_SPECIALIZE=1 OPT=O2 \
    ./build_c4_mirror.sh /tmp/nnz_render_c 20023 /tmp/doom 1500
# correctness (default binary):
/tmp/doom /tmp/nnz_render_c /tmp/fb.bin --verify --verify-leaders --leader-segments 2000 \
    --draft --segments 64 --threads 8      # fb 5ee3dd86, leader + draft L-inf=0
# state-prop headline (specialized binary):
/tmp/doom.stateprop /tmp/nnz_render_c /tmp/fb.bin --bench --perf --reps 200
# state-prop byte-exact proof (must be IDENTICAL):
/tmp/doom /tmp/nnz_render_c /tmp/x --final-regs
/tmp/doom.stateprop /tmp/nnz_render_c /tmp/x --final-regs
```
