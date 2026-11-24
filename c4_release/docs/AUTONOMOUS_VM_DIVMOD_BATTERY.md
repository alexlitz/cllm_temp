# Operand battery for the canonical 0.5B VM's own DIV/MOD (2026-11-23/24)

Subject: the radix-16 long-division DIV/MOD composed into strict 35-token frames
(`c4_min/autonomous_qwen05b_divmod*.py`, `divide_radix16_divmod.py`), tested on the
END-anchored-park build (`autonomous_qwen05b_divmod_endpark.py`: stock 24 layers,
hidden 896, FFN 4,864, tied embeddings, 494,032,768 parameters, 894 allocated
channels, 12 END parks — asserted in every run header). This is NOT the standalone
Newton unit on `autonomous/divide-05b`; only its pair generators are reused.

## Method

Harness `c4_min/run_vm_divmod_battery.py`. For each pair (a, b) two programs run,
`IMM a; PSH; IMM b; DIV; HALT` and the MOD twin, through
`validate_divmod_integrated.run_batch`: input_ids only, KV cache, no attention mask,
each member feeds its own argmax, forward guard on, 8 programs per batched forward.
Every emitted token of every frame (PC, AX, SP, BP, STK, MEM marker/address/value,
END) is compared with the reference trace, so a pass is the full machine state at
every step, not only the result.

Reference semantics (`ref_steps`, the same as the corpus validator): **unsigned**
32-bit floor division, `x / 0 = 0`, `x % 0 = 0`. Negative C operands are their
32-bit two's-complement patterns divided unsigned — this machine has no signed
divide. Pair sets are `edge_pairs()` and `battery_pairs(200000, 60000)` copied
verbatim from `autonomous_divide05b.py` (seed 20261123).

Both GPUs were shared throughout (other jobs at 99–100% utilisation, 18–24 GB in
use, recorded per shard in the JSONL); wall times are lower bounds on speed.

## Results

| set | pairs | programs | exact | failing |
|---|---|---|---|---|
| **edge set** (complete: 2,551 shards, coverage checked, no gaps) | 10,201 | 20,402 | **20,402** | 0 |
| random battery, uniform 32-bit (pairs 0–2,015 of 200,000) | 2,016 | 4,032 | — | — |
| random battery, log-uniform (pairs 200,000–201,899 of 260,000) | 1,900 | 3,800 | — | — |
| **battery total (as far as wall time allowed)** | 3,916 | 7,832 | **7,368** | 464 (232 pairs, both DIV and MOD) |

Not run: the remaining 197,984 uniform and 58,100 log-uniform pairs (each run was
time-boxed at 4,800 s on a contended GPU; ~0.4 pairs/s per process).

## The one failure class — a memory read-back defect, not the divide

All 464 failures have their first wrong token at **step 2, frame offset 21–22: the STK
field** — the value of `mem[SP]` right after `PSH a`, before `IMM b` finishes and
before the DIV/MOD step exists. The model emits byte 0x00 (the absent-word value)
where the stored byte is expected.

Measured attribution:

- **Deterministic.** 40 failing pairs re-run alone (2 programs per batch) and grouped
  (8 per batch): 80/80 fail both ways, same position.
- **Depends on `a` only.** For 10 failing pairs: `(a, 1)` and `(a, 3)` fail; `(5, b)` and
  `(0x12345678, b)` pass.
- **Value pattern.** Failures concentrate on nibble 6 of `a` (bits 24–27): 145/158
  tested values with nibble 6 = 5 fail, 87/131 with nibble 6 = 0xD fail, and no other
  nibble-6 value fails. Example a's: 0x15255acf, 0xe5fb8ef8, 0x05000000, 0x0D000000.
  The edge set contains no value with nibble 6 ∈ {5, 0xD}, which is why it passed.
- **No divide involved.** `IMM a; PSH; IMM 1; NOP; HALT` reproduces it
  (`c4_min/probe_vm_stk_readback.py`): 0x05000000, 0x0D000000, 0x15255acf, 0xe5fb8ef8
  fail at step 2 STK; 0x04000000, 0x06000000, 0x0C000000, 0x12345678 pass.
- **Not introduced by the END-park fix.** The plain divmod build gives identical
  verdicts on the same 8 values.

So the DIV/MOD datapath itself has no failure in any measured case: all 3,684 battery
pairs that do not hit the read-back defect are exact (q and r and every other field),
and all 10,201 edge pairs are exact. The read-back defect is a general memory/STK
issue: any program that stores a 32-bit value with nibble 6 ∈ {5, 0xD} and reads it
back should be expected to fail on this build. It was not patched in this task.

## Secondary finding — GPU batch shape

On an 8-pair smoke set (16 programs), GPU batches of 4, 6 and 8 programs were 16/16
exact, but batches of 12 and 16 were 11/16 and 7/16 (wrong AX at step 3, the DIV/MOD
step), and the same 16 programs at batch 16 on CPU were 16/16. This is a
float-summation-order sensitivity of the batched GPU forward, consistent with the
known float32-ulp fragility of this build. All results above use batch 8. Files:
`analysis/autonomous_qwen05b/vm_divmod_smoke_*.jsonl`.

## Files

`c4_min/run_vm_divmod_battery.py`, `c4_min/summarize_vm_divmod_battery.py`,
`c4_min/probe_vm_stk_readback.py`; results in `analysis/autonomous_qwen05b/`:
`vm_divmod_edge_*.jsonl` (8 slices), `vm_divmod_battery_{uniform,log}.jsonl`,
`vm_divmod_battery_fail40_isolated_b{2,8}.jsonl`, `vm_divmod_battery_a_vs_b_probe.jsonl`,
`vm_divmod_smoke_*.jsonl`.
