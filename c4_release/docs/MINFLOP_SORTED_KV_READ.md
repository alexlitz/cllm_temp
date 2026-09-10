# MINFLOP_SORTED_KV_READ — the O(log U) address-sorted KV read (task #961)

**One line:** the deployed min-flop's memory `read` was an O(steps) reverse scan of
an append-only write-log, making a single run **~quadratic**; it is replaced with an
**address-sorted `torch.searchsorted` latest-write-wins bisect** (O(log U) over the
live/working-set addresses), **byte-exact**, which makes the single-run wall
**~linear**. Golden `174ece66` / `e50521f3` / `1c04c3fd` byte-identical (this is an
`examples/` change, off every model build path).

Branch `minflop-sorted-kv-read`, worktree `.wt-minflop-sorted-kv`, off
`minflop-lean-alu-fold` (which carries the #960 lean ALU).

---

## 1. The problem (measured)

The deployed min-flop `Fp32LimbFullISAVM` (`examples/clever_minflop_fp32_runtime.py`)
carries every 32-bit quantity as two 16-bit halves (fp32-exact, no fp64). Its memory
was a `HalfLimbCAMMemory` append-only recency-CAM: `write` appends `(addr_hi, addr_lo,
val_hi, val_lo, active)` to a growing log; `read(qhi,qlo)` **scanned the whole log
newest→oldest** returning the first active match. Every op does ~4 reads, so the read
cost grows O(steps) and a single run is **~quadratic**:

```
wall(N_ops) ≈ a·N + b·N²          (N = c4-ops = steps)
```

Fit from the reverse-scan measurements (rev, CPU, B=1, THIS machine):

| input | c4-ops | wall (reverse-scan) | per-op |
|------:|-------:|--------------------:|-------:|
| 16 B  |  1,671 | 103.5 s             | 62.0 ms |
| 32 B  |  3,199 | 302.9 s             | 94.7 ms |

Least-squares fit: **`wall ≈ 26.2ms·N + 0.0214ms·N²`** (the N² term matches the
independently-cited `0.022ms·N²`). Per-op **grows** 62.0 → 94.7 ms — the O(steps) read
term. Projection: **rev 1 KB ≈ 60 h**.

## 2. The fix (proven technique, translated in)

The current value at an address is just the **latest active store** to it, so we keep
exactly ONE value slot per live address (the **bounded-KV** collapse — drop dead
history), held **sorted ascending by 32-bit address**. A read resolves the queried
address with ONE `torch.searchsorted` bisect (**O(log U)**, U = live unique addresses =
the working set) and reads the value directly (the integer-CAM readout). This is the
exact byte-exact technique proven in `c4_min/faithful_single_dispatch._genuine_value_at`
and `c4_min/hash_cam` and recorded in memory
`project_honest_fullfps_kv_strategy_measured` (address-sorted searchsorted + integer-CAM
readout, on-device, byte-exact, *more* faithful than float-softmax because it does not
blend duplicate-address rows).

Per-lane index maintenance (incremental, in `HalfLimbCAMMemory.write`):
- **existing address** → in-place value update (latest-write-wins), O(1);
- **new address**      → sorted insert, O(U) once per first-touch → O(U²) over the run,
  bounded by the working set (vs the reverse scan's O(S²) over the full step count).

The half-keyed compare (no value > 2^17 on the wire) is unchanged, so the datapath
stays **fp32-exact, zero fp64**. It is a **data-structure/algorithm swap, NOT a
semantics change**.

### Byte-exact equivalence (why it is identical)
For every `(address, step)` the sorted read returns the **same** value as the reverse
scan:
- **duplicate active writes** to an address → the newest wins (in-place update by write
  order == "first match from the newest end");
- **inactive writes** (`active ≤ 0.5`) → never folded in → skipped, exactly as the scan
  requires `active[i] > 0.5`;
- **never-actively-written** address → absent → returns 0 (ZFOD), as the scan does.

## 3. Gates — all byte-exact (L-inf = 0)

- **Read-equivalence** (`examples/test_sorted_kv_read_equiv.py`): the sorted read ==
  the original reverse-scan read, **L-inf = 0** across 8 batteries (heavy duplicate
  addresses, inactive writes, B = 1..4 per-lane divergence, wide 32-bit addresses,
  up to 500 writes). WORST read L-inf = **0**.
- **Op battery + 39-op syscall program** (`--verify`): 31-op fullisa reg/mem
  L-inf = 0; 39-op syscall program reg/mem L-inf = 0 vs the fp64 whole-value machine
  AND the semantic reference oracle, stdout exact, toolcalls exact, all lanes
  identical, all fp32, **fp64-tripwire hits = 0**.
- **Coreutils (CPU, stdout == gcc -m32 -std=c90, op64/65 = 0):** rev, tr, od, base64
  all **PASS** — reg_linf = 0, mem_linf = 0, stdout == gcc, zero I/O-bypass opcodes.

## 4. Measured before/after (rev, CPU, B = 1, THIS machine)

| input | c4-ops | BEFORE wall | BEFORE per-op | AFTER wall | AFTER per-op | speedup |
|------:|-------:|------------:|--------------:|-----------:|-------------:|--------:|
| 16 B  |  1,671 | 103.5 s     | 62.0 ms       | 41.3 s     | 24.7 ms      | 2.5×    |
| 32 B  |  3,199 | 302.9 s     | 94.7 ms       | 77.3 s     | 24.2 ms      | 3.9×    |
| 64 B  |  6,255 | 980.3 s     | 156.7 ms      | 161.9 s    | 25.9 ms      | 6.1×    |

(The BEFORE 64 B point matches the independently-cited `rev 64B = 6255 ops / 978 s /
156 ms-op` essentially exactly.)

**The signature:** BEFORE per-op **grows** 62.0 → 94.7 → 156.7 ms — the O(steps) read
term, i.e. the quadratic. AFTER per-op is **flat** 24.7 → 24.2 → 25.9 ms (mean ≈ 24.9
ms) — the read is now O(log U) and no longer scales with step count. Same c4-ops
(semantics identical); the speedup **grows** with size (2.5× → 3.9× → 6.1×) exactly
because the removed term was superlinear. The residual ~24.9 ms/op is the constant
per-step floor (40-op candidate stacking + the bit-serial divmod / mul limb loops), NOT
the read — the read term that made the run quadratic is gone, so the wall is now
**~linear** in c4-ops.

### Projections (per-op flat ≈ 24.9 ms measured; ops/byte measured per util)

The wall is now **linear in c4-ops**: `wall ≈ per_op · ops`, `per_op ≈ 24.9 ms`
(measured flat across rev-16/32/64 and tr-16). Below, "BEFORE 1 KB" uses the fitted
quadratic `26.2ms·N + 0.0214ms·N²` on the same `ops(1KB)`; "AFTER 1 KB" uses the flat
per-op.

| util | ops/byte (measured) | 1 KB c4-ops | BEFORE 1 KB (quadratic) | AFTER 1 KB (linear) |
|------|--------------------:|------------:|------------------------:|--------------------:|
| rev  | ~98                 | ~100 k      | **~60 h**               | **~42 min**         |
| tr   | ~1281 (per-char, distinct input) | ~1.31 M | **~10,200 h** (≈425 days) | **~9.1 h** |
| sort | ~157 @16 B (O(n²) selection, grows) | grows with n² | thousands of h | wall linear IN ops (minutes at ops ≈ rev-1KB) |

`sort`/`tr` **ops/byte** grow with the util's own algorithmic complexity (selection
sort is O(n²) in c4-ops; tr does per-char translate over distinct input) — that is the
util, not the machine. The fix makes the machine's wall **linear in c4-ops** for all of
them, removing the memory-read quadratic that was the dominant wall. For a util whose
own ops are ~linear in bytes (rev), 1 KB drops from **~60 h → ~42 min**.

> The BEFORE points were measured on the real pre-fix `read` (16 B, 32 B directly) and,
> for 64 B, with the pre-fix reverse-scan `read` monkeypatched back onto the same
> harness — an apples-to-apples baseline on this machine. The monkeypatch reproduces
> the real reverse-scan rev-16B point to within noise (104.4 s vs 103.5 s), so it is a
> faithful baseline.

### Bounded-KV, measured
rev-64 B runs **6,255 steps** but the live working set is only **39 unique addresses**
(U = 39 ≪ S = 6,255). Peak RSS = **0.66 GB** (the whole run). The read is O(log 39),
the resident state is bounded to U not S — that is why per-op is flat and RSS stays
small (the raw append-log is no longer retained).

## 5. What changed / what did NOT

- **Changed:** `HalfLimbCAMMemory.__init__` / `write` / `read` in
  `examples/clever_minflop_fp32_runtime.py` — the internal representation is now a
  per-lane sorted (address → latest value) index; the raw append-log is no longer
  retained (nothing external read it), so RSS is bounded to the working set U, not S.
- **Unchanged:** the `write(ahi,alo,vhi,vlo,active)` / `read(qhi,qlo)->(vhi,vlo)`
  interface and their byte-exact semantics; the half-limb datapath; every other op; the
  I/O boundary. No model weight, no `neural_vm/` / `c4_min/` file touched → golden
  `174ece66` / `e50521f3` / `1c04c3fd` byte-identical.

## 6. Repro

```bash
# read-equivalence (fast)
PYTHONHASHSEED=0 python examples/test_sorted_kv_read_equiv.py
# op battery + 39-op syscall byte-exact
PYTHONHASHSEED=0 python examples/clever_minflop_fp32_runtime.py --verify --batch 2
# coreutils byte-exact (stdout==gcc)
PYTHONHASHSEED=0 python examples/coreutils_on_minflop_cpu.py --util rev    --batch 4
PYTHONHASHSEED=0 python examples/coreutils_on_minflop_cpu.py --util tr     --batch 4
PYTHONHASHSEED=0 python examples/coreutils_on_minflop_cpu.py --util od     --batch 4
PYTHONHASHSEED=0 python examples/coreutils_on_minflop_cpu.py --util base64 --batch 4
# scaling (before/after per-op flatness)
PYTHONHASHSEED=0 python examples/measure_minflop_scaling.py --util rev --bytes 32
PYTHONHASHSEED=0 python examples/measure_minflop_scaling.py --util rev --bytes 64
```
