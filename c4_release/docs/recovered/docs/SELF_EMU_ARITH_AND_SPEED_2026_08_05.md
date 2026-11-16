# Self-emulation arithmetic + definitive speed (2026-08-05)

Investigation of whether the SELF-EMULATED transformer's matmul uses SOFTWARE
float / software fixed-point (which the native `F_*`/FIXED ops could replace for a
big steps/MAC cut), plus the definitive current self-emu speed.

## 1. Which arithmetic does the self-emu matmul use? — ALREADY NATIVE

Self-emulation = the transformer executing the C ONNX runtime that emulates the
inner transformer's forward. c4 has **NO float/double type**, so the float
`onnx_runtime_nibble.c` is a HOST reference only; the runtime that actually runs
under the c4 VM is the **fixed-point / integer-only**
`onnx_runtime_nibble_fixedpoint.c`.

Its matmul is `op_matmul` (`onnx_runtime_nibble_fixedpoint.c:484`), inner MAC loop
(`:534`):

```c
acc = acc + tv[a][aoff + p*K + r] * tv[b][boff + r*N + q];
```

- A **bare `long * long` and `long + long`** → the **native c4 integer `MUL` and
  `ADD` opcodes** (the `nibble_alu32` schoolbook gadget, ONE decoded VM step each).
- **No `fpmul()` call, no soft-float routine inside the K-loop.**
- The 16.16 rescale `>> SCALE_BITS` runs **once per output element**, AFTER the
  whole K accumulation (`:538`), not per MAC.

Docstring authority (`onnx_runtime_nibble_fixedpoint.c:18-20`): *"All ops that the
float build did in `float` are done here in `long`."*

**Steps/MAC of this path** (the multiply/add are already native; the count is
FRAMING around them, not a soft-float subroutine):

| MAC form | steps/MAC | what the steps are |
|---|---|---|
| best-case in-register (`PSH;IMM&a;LI;PSH;IMM&b;LI;MUL;ADD`) | **8** | 2 native ops (MUL,ADD) + 2 mem loads + push |
| full C4 stack machine (frame-rel LEA, stack spill/reload, byte paging) | **76–101** | same native MUL/ADD, more addressing framing |
| **C4_MEM_OPERAND fused MAC** (in-transformer analog of a native op) | **1** | CAM reads ride the op's own forward; 8–101× fewer steps, byte-exact |

Sources: `measure_fused_mac_vs_bytecode.py` (8→1), `native_fp32_vm.py:31` /
`measure_native_fixed_mac.py` (76–101), `_agent_selfemu_arith_audit.py` (this audit).

### Why the native F_*/FIXED ops do NOT apply to this loop

- **`F_ADD/F_SUB/F_MUL/F_DIV`** (#800, `C4_FLOAT_OPS`, `isa.py:56`): IEEE-754
  **float** ops. The self-emu matmul runs the **fixed-point** runtime (no float),
  so F_* targets a different substrate.
- **`FIXEDMUL/FIXEDDIV`** (#801, `doom_fixedpoint.py:60`): fuse a **function-call**
  `FixedMul(a,b)=(a*b)>>16` (measured 214-step call body / 3483-step div body) into
  1 op — a 730× win on a Doom render slice (`measure_doom_fixedpoint.py`). But
  `op_matmul` does **not** call FixedMul; it does a bare `long*long` with the `>>16`
  amortized once per output element, so there is no FixedMul call to intercept.

**Verdict:** the self-emu matmul is already native-arithmetic. The Task-3 premise
(software-arith → native-op swap for ~30–50×) **does not apply** to this loop.

## 2. Definitive current self-emu speed (clean measurement)

Runner: `_run_complete_self_forward_kbatch.py`, GPU 0 (A5000-class, 24 GB), clean
window (0 other GPU-0 tenants during the run).

- **Config**: K=128, bounded-KV window=64, selective-fp64, `C4_POS_SPARSE=1`, eager
  composed KBatchBoundedRunner, KV-backed stack.
- **Ran a complete real matmul sub-forward**: matvec[64×1] 64/64 byte-exact every
  step; dot2/3/4/6/8 + [4×3]@[3] matmul all intermediates byte-exact; 521 VM steps
  / 73 forwards, **OVERALL BYTE-EXACT**, 0 mismatched.
- **Steady-state throughput (MEASURED)**: 13.066 ms/forward → **0.1021 ms/step**
  (S=3964, K=128, kv_rows=133).
- **Peak VRAM**: 14.83 GB on GPU 0.
- **Projection**, full 0.5B self-forward = **23.2M pos-sparse steps**:
  181,250 forwards → 2368 s = **0.66 hr = 39.5 min**.

### Resolving the ~18-min-vs-~22-min question

The honest current number on THIS shared A5000-class card is **~39.5 min** at
0.1021 ms/step, K=128. The older ~18–22 min figures assumed a larger effective K
(the direct-CAM checkpoint lifts eff_K 128→1024 = 8× fewer forwards → ~5 min at the
same per-step) and/or an uncontended/faster card. The pinning quantities are
`ms/step` (contention-sensitive) and `steps/K`; state K and card with every number.

## 3. The self-emu levers that ARE already landed + byte-exact

- **`C4_SELFEMU_DIRECT_CAM`** (default OFF): O(1) direct-CAM memory gather replaces
  the O(n_store) softmax over the growing store set. Byte-exact (battery 17/17,
  nested_deep 60 steps; ON==OFF==seq), measured 5–9× faster per forward at large
  n_store and lifts the eff_K ceiling 8× (K=128→1024). See
  `_agent_selfemu_direct_cam_CHECKPOINT.md`.
- **Bounded-KV + K-batching (K=128) + graphed FFN** — the composed runner above.
- **`C4_MEM_OPERAND`** fused 1-step MAC — the in-transformer analog of a native op
  for the matmul itself (8–101× fewer VM steps, byte-exact).

## Golden / verification

- Golden flags-OFF `_fingerprint_build` = **069cc32fa7cec…** — UNCHANGED (this work
  adds only a `_agent_*` audit tool; no build-path change).
- The end-to-end runner result was OVERALL BYTE-EXACT on the clean GPU-0 run.
- VRAM: 14.83 GB peak on GPU 0 (24 GB card, ~9 GB headroom); direct-CAM verify
  build ~1.5 GB streaming + dense materialize.
