# End-to-end speculative (draft→verify) throughput — the SHIPPED canonical machines (2026-11-20)

**Question (user):** "the throughput with the speculator should be faster than 40 steps/s" —
is it, and where?

**Answer (measured):** yes — on the shipped fp64 machine, checkpoint spec-decode
(Python draft + B batched verify lanes + per-step byte-exact acceptance) reaches
**13,777 accepted VM-steps/s at B=256** (CPU, 1 thread) vs the serial no-speculator
baseline of **489–521 steps/s** — a **~27× speedup, zero divergences**. The answer to
">40 steps/s" is ~340× over the threshold on the canonical machine, without changing
the machine. An earlier caveat ("CPU batching does not scale", 496→81/s at B=1→256)
applied to *lock-step batching of independent VMs*, not to lane-parallel verification
of one draft's segments — the two regimes differ, and both measurements stand.

## The scheme (checkpoint spec-decode)

A pure-Python draft (the `tests/test_selfemu.py` interpreter semantics, LEA word-scaled,
gated final-AX == the package reference on every program before use) runs ahead
recording per-step `(pc, AX, SP, BP)` plus a checkpoint every K steps (registers +
memory ∪ stack, since the machine's stack IS its CAM memory). B lanes of the SHIPPED
`Fp64WholeFullISAVM` are seeded per-lane from B consecutive checkpoints (registers by
lane index; memory by swapping the per-lane CAM dict and flagging the sorted index
dirty) and each runs K steps. **Every lane's (pc, AX, SP, BP) is compared to the draft
at every step** — byte-exactness is the acceptance gate (any mismatch = divergence,
counted, re-verified serially in a real deployment). Accepted = verified steps.

Harness: `analysis/specdecode/e2e_specdecode.py` (this branch). Workload: 4 long
compute-only programs (loop-sum 20K ≈ 480K steps; triple-nested ≈ 300K; memory-shuffle;
mulmod-chain ≈ 800K) + the 88-program corpus sample — every program gated vs
`reference_run_c` before entering the battery.

## Measured results (fp64 shipped machine, CPU 1 thread)

| B | K | accepted steps | divergences | accepted-steps/s | wall split (draft/seed/verify) |
|---|---|---|---|---|---|
| serial (B=1, no speculator) | — | 1,794,966 | 0 | **489–521** | — |
| 8 | 1,000 | 26,325 | 0 | 1,835 | 1.5 / 0.0 / 12.8 s |
| 8 | 4,000 | 98,325 | 0 | 2,586 | 1.9 / 0.0 / 36.1 s |
| 32 | 1,000 | 98,325 | 0 | 4,883 | 1.7 / 0.0 / 18.4 s |
| 32 | 4,000 | 340,944 | 0 | **9,104** | 1.3 / 0.0 / 36.1 s |
| 256 | 1,000 | 596,944 | 0 | **13,777** | 1.1 / 0.0 / 42.2 s |
| 2048 | 1,000 | **1,794,966 (the whole battery)** | 0 | 4,240 | 1.3 / 0.0 / 422.0 s |

## Wall attribution

- **Verify dominates** (36–42 s of ~37–43 s per config): the machine's per-step tensor
  work × K steps per round. Draft is ~1–2 s total (Python at ~2M steps/s); seeding is
  <0.1 s (dict swaps). The acceptance comparison rides the per-step register readback.
- **Scaling and saturation**: throughput grows with B·K up to **B=256 (the measured
  saturation point: 13,777/s)**, then FALLS at B=2048 (4,240/s) — past 256 lanes the
  per-step tensor cost overtakes lane parallelism on 1 CPU thread. The B=2048 run
  verified the ENTIRE battery (1,794,966 steps) with 0 divergences.
- **GPU is WORSE as-is** (B=32: 1,536/s; B=256: 2,373/s on GPU 1): the acceptance
  loop's per-step `.tolist()` readback forces a device sync every step, which dominates
  at small tensor sizes. Deferred/batched state readback (compare after the round, or
  stage comparisons on-device) is the identified fix — not built here; recorded as the
  binding GPU limitation.

## Follow-up measurements (2026-11-20, same session)

- **GPU with deferred readback** (states accumulated on-device, ONE sync per segment —
  ): B=32/K=1000 = 1,883 accepted-steps/s; B=256/K=1000 = 2,539 —
  statistically the same as sync-per-step (1,536/2,373). **Readback was NOT the GPU
  penalty**: the shipped machine's per-step cost is Python-dispatch + small-kernel
  launch overhead (~0.9 ms/step at B=256 regardless of transfers). The GPU fix would
  be a fused/batched step or CUDA-graph capture — identified, not built.
- **K sweep at peak B**: K=4000 → 9,881 accepted-steps/s (1,588,943 steps, 0
  divergences) vs K=1000's 13,777 — at B=256 the shorter checkpoint interval wins;
  K amortization helps only at small B (B=8: 1,835→2,586; B=32: 4,883→9,104).
- **Compact-cell verifier: blocked, concretely.** The compact cell (CleverDoomVM,
  commit 6b6be7ca) speaks the c4vm32 8-slot ABI and ran on doom.c4img + its 300K-step
  trace — neither asset is in the tree today (only the nameeq 4-slot bytecode the
  SHIPPED machines already verified at 500K steps). Adapting the corpus battery to it
  needs a compiler-ABI→c4vm32 translation (the reverse of doom_minparam/translate.py).
  The 0.101–0.123 µs/step figure therefore remains the DISPATCH MICROBENCH on random
  operands, not a full-step e2e — unchanged from the audit's caveat.

**Ceiling attribution (final):** the shipped-machine tier is verify-bound at ~13.8K
accepted-steps/s (CPU B=256/K=1000, ~27×); the next tier requires either the
compact-cell ABI bridge or a fused step kernel — both scoped above.

## Honest scope

- Verified per-step state = (pc, AX, SP, BP) — the same criterion as the Doom runs.
  Memory state is seeded per lane; end-of-segment memory equality is implied by the
  per-step register equality plus deterministic transitions, not separately diffed.
- The battery is compute-only (no mid-program syscalls): the compiler-ABI syscall shim
  services lane 0 only, so segments containing stdio cannot be lane-verified with this
  harness — a harness limitation, stated.
- A Doom-trace slice was not run (the translated-stream draft adapter is the remaining
  work); the corpus + long-program battery is the measured evidence.
- fp32 shipped machine: not run in this harness (43 steps/s class serial; the same
  scheme applies with the limb-split seeding).

## Sources
- `analysis/specdecode/e2e_specdecode.py` + `results_e2e.json`, `results_b2048.json`
- Serial baseline: 1,794,966 steps, 3,667.5 s, measured 2026-11-20 (this branch).
- Earlier one-round measurements (same harness, pre-steady-state loop): B=32/K=2000
  66,336 accepted / 4,496 accepted-steps/s / 0 divergences.

## Tier-2 (2026-11-21, `analysis/specdecode/graph_verify.py`, branch perf/specdecode-tier2)

**Sync-free verify core** — the machine's datapath unchanged (`_step_candidates` +
one-hot commit), driven with static in-place register buffers, a DEVICE-RESIDENT
bounded write-log memory ((K,B) addr/val/act rows + device write-counter; read =
one batched compare + flipped argmax; seeded per-segment base table), on-device
state accumulation, ONE readback per segment, vectorized acceptance compare:

| device | B | K | accepted-steps/s | divergences |
|---|---|---|---|---|
| cpu | 256 | 1000 | 7,703–7,767 | 0 |
| cuda:0 | 256 | 1000 | 30,348–32,854 | 0 |
| cuda:0 | 512 | 500 | **64,816** | 0 |
| cuda:0 | 1024 | 500 | **123,050** | 0 |
| cuda:0 | 2048 | 500 | **170,396** | 0 (5,000,000 steps verified in 29 s) |
| cuda:0 | 4096 | 250 | **196,329** | 0 (5,000,000 steps verified in 25 s) |

**196,329 accepted-steps/s = 14.2× the stock-CPU tier (13,777), ~400× the serial
baseline** — the stock harness's B=2048 FELL to 4,240/s; the sync-free core rises
monotonically. The new binding wall is the harness Python (per-round per-lane
seeding + the draft), not the tensor work.

**CUDA-graph capture: blocked, specifically.** Per-family capture bisect (all
capture_error_modes tried): `_bitwise_candidates` and `_mul_candidate` capture
cleanly; **`_shift_candidates` and `_divmod_candidates` invalidate stream
capture**. The shift family's `torch.pow(torch.tensor(2.0, device=cuda), n)` is a
host-scalar H2D construction (illegal under capture); the divmod family's illegal
op is not yet pinpointed. Fix = hoist those constructions to pre-allocated device
buffers (a small machine-runtime change) — owed, not built here.

**Compact-cell tier: extracted + specified, integration owed.** `CleverDoomVM`
(the 6b6be7ca byte-exact 30K-Doom-step runner) is now vendored at
`c4_min/compact_cell/` with its deps. The compiler-ABI→c4vm32 bridge is NOT the
doom direction's inverse; the precise spec: (1) PC becomes BYTE-encoded
(instruction i ↔ byte-PC i·8, STRIDE=8) and every branch/call immediate retargets
to t·8; (2) LEA/ENT/ADJ immediates halve (4-byte units → 8-byte units) — exact
only for even frame offsets, so odd-local frames need slot splitting; (3) the
stack is one-value-per-slot in both dialects (single PSH stays single); (4) the
compiler's data segment + argv must be preloaded at their absolute compiler
addresses (the cell's `mem.preload_data` path) with its 0x10000000 STACK_TOP
reconciled against the compiler's. Not built; no tier claimed.
