# SOFTMAX + ROPE CONVERSION — min-flop c4-on-transformer VM

> **SUPERSEDED (in part) by [`docs/FP32_ROPE_HEAD_REPORT.md`](FP32_ROPE_HEAD_REPORT.md)
> (branch `fp32-rope-head`).** Section (d)/(e) below said fp32-limb was DEFERRED to
> legacy because "the RoPE head needs fp64 rotary precision". That concern was
> **empirically DISPROVED**: an **fp32-native** RoPE sink head is byte-exact (0
> mismatch on 256/256 bytes + 20K buffers) — the query and its matching key are
> rotated by the SAME host-fp64 scalar factors, so an imprecise `cos/sin` at a huge
> `θ_k·p` angle is IDENTICAL for both and the self-score stays the argmax; the
> normal-softmax BOS sink then makes the non-match mass underflow the `1 + e^-Δ` add
> in fp32. fp32-limb is now converted to normal-softmax+RoPE **BY DEFAULT** (0
> `_Fp64Tripwire` hits), and the fp64-whole runtime shares the SAME fp32 head. See
> the new report for the fp32 head design, the Δ margin, and all byte-exact gates.

**Branch:** `softmax-rope-convert` (off `softmax-rope-probe` @ `9a2b38d6`, whole-model U=1,199 legacy).
**Scope:** switch the canonical min-flop READ / dispatch attention from **softmax1 +
ALiBi + 256-wide one-hot value band** to **normal softmax + RoPE + a compact 8-bit
value band** as the DEFAULT, byte-exact, keeping the legacy path selectable. This
is the CONVERSION (the whole datapath, multi-step runs), not the single-step probe.

All runs `PYTHONHASHSEED=0`, CPU-only, RSS < 20 GB. Golden `174ece66 / e50521f3 /
1c04c3fd` untouched (the min-flop examples are structurally off the golden build
path — `neural_vm.unified_compiler` is not even importable from this code root;
confirmed by `c4_census.py --golden-check`).

## VERDICT: **DONE** — normal-softmax + RoPE is the byte-exact DEFAULT for the fp64-whole runtime.

- **fp64-whole (`Fp64WholeFullISAVM`)**: converted, DEFAULT = normal-softmax+RoPE,
  byte-exact on every gate below.
- **fp32-limb (`Fp32LimbFullISAVM`)**: DEFERRED to the LEGACY softmax1+ALiBi head
  on purpose — its defining contract is "NO fp64 on the datapath" (a `_Fp64Tripwire`
  asserts it), and the RoPE head needs fp64 rotary precision. Pinned to legacy, it
  stays byte-exact and contract-preserving. Honest reason in section (d).

---

## (a) What changed + the default flip / legacy flag

Four files (`git diff` on `softmax-rope-convert`):

1. **`c4_min/nibble_io_position.py`** — added the canonical READ head
   `IOPositionBuffer._read_run_rope_sink`: normal softmax over `[BOS 0-logit sink,
   keys]` (`Attn(sink="bos_sink")`), **RoPE(b)** relative-rotation position match
   (`nibble_rope.rope_encoding`, θ_k = 2^k, identity Q/K on `2·n_freqs` rotary
   lanes), and a **compact 8-bit value band** (8 bit lanes, hard-select → round).
   `n_freqs` is sized to the buffer distance (floor 16, cap 32) and the forward runs
   in **float64** (§595) so the read is byte-exact for long buffers. The legacy
   `_read_run_softmax1_alibi` (softmax1 + multi-slope ALiBi + 256-one-hot, head-0
   value fold) is kept intact. `read_run_neural(..., attn_mode=None)` dispatches on
   `_default_attn_mode()`.
   - **Default flip:** `_default_attn_mode()` returns `ATTN_MODE_ROPE`
     (`"rope_sink"`) unless the env flag `C4_ATTN_LEGACY=1` is set, in which case it
     returns `ATTN_MODE_LEGACY` (`"softmax1_alibi"`). Call sites may also pass
     `attn_mode="softmax1_alibi"` explicitly.
   - (Minor cleanliness fix this session: wrapped the RoPE head forward in
     `torch.no_grad()` — silences a `requires_grad` scalar-conversion warning;
     byte-neutral, verified below.)

2. **`c4_min/nibble_filesys.py`** — `InputKVStream.__init__(..., attn_mode=None)` and
   `read(...)` thread `attn_mode` into `read_run_neural`, so the neural stdin READ(0)
   head follows the selected mode.

3. **`examples/clever_vm_fullisa.py`** — `NeuralIO` and `FullISACleverVM` accept
   `attn_mode=None` (→ runtime default = RoPE) and pass it to `InputKVStream`. The
   census helper `_neural_io_head_nonzero(n_heads, attn_mode=None)` now reports the
   RoPE head U (single head, `2·n_freqs` rotary lanes + 8-bit band) by default and
   the legacy 536-U head under `attn_mode="softmax1_alibi"`.

4. **`examples/clever_minflop_fp32_runtime.py`** — `Fp32LimbFullISAVM` pins its
   `NeuralIO` to `attn_mode=ATTN_MODE_LEGACY` (see (d)).

The legacy softmax1+ALiBi path is NOT deleted — the generic-runtime bounded-KV
oracle relies on softmax1's exact-0 sink.

## (b) fp64-whole: before/after U + every byte-exact check

### Whole-model U (before → after), with commands

Core U (fp64-whole ALU + memory CAM + dispatch sequencer + embed/unembed) is
`663` — unchanged (the READ head is the only thing touched):

```
PYTHONHASHSEED=0 python examples/c4_census.py
  fp64-whole (Fp64WholeFullISAVM)   D=21  R=376  U=663   (core, no READ head)
```

READ head U + whole-model U:

```
PYTHONHASHSEED=0 python - <<'PY'
from examples.clever_vm_fullisa import _neural_io_head_nonzero
from c4_min.nibble_io_position import ATTN_MODE_ROPE, ATTN_MODE_LEGACY
print('legacy head U =', sum(_neural_io_head_nonzero(attn_mode=ATTN_MODE_LEGACY).values()))
print('rope   head U =', sum(_neural_io_head_nonzero(attn_mode=ATTN_MODE_ROPE).values()))
PY
```

| | READ head U | whole-model U (663 core + head) |
|---|---|---|
| **before** (legacy softmax1+ALiBi, 256 one-hot) | 536 (W_q 8, W_k 8, W_v 256, W_o 256, alibi_slopes 8) | **1,199** |
| **after** (DEFAULT: normal-softmax + RoPE(b), 8-bit band) | **80** (W_q 32, W_k 32, W_v 8, W_o 8) | **743** |

**Honest note on 743 vs the probe's ~703:** the probe headlined ~703 using
`n_freqs=8` (head U 40–48), which is byte-exact only for SHORT buffers (distance <
256). The production runtime uses the byte-exact-for-long-buffers floor `n_freqs=16`
(head U 80, W_q/W_k = 2·16 rotary lanes each), and grows `n_freqs` up to 32
dynamically for very long buffers. So the honest whole-model U is **743**
(byte-exact for buffers up to 2^16 distance at the baseline, up to ~2^32 with the
grown ladder), still a large win from 1,199 and within the ~700–800 target band.

### Byte-exact gates (all PASS; commands + numbers)

**1. `verify_syscalls_fp64` (default = RoPE) across stdin patterns** — the ~500-step
39-op syscall program (registers + memory + stdout):
```
PYTHONHASHSEED=0 python - <<'PY'
from examples.clever_fp64_whole_runtime import verify_syscalls_fp64
for p in [b'HELLO', b'\x00\x01\xff', b'\x7f\x80\x81', b'', b'A', bytes(range(16))]:
    r = verify_syscalls_fp64(device='cpu', stdin_bytes=p); print(p, r['byte_exact'], r['register_linf'], r['memory_linf'], r['stdout_exact'])
PY
```
| stdin | steps | register_linf | memory_linf | stdout_exact | byte_exact |
|---|---|---|---|---|---|
| `HELLO` | 506 | 0 | 0 | True | **True** |
| `\x00\x01\xff` | 506 | 0 | 0 | True | **True** |
| `\x7f\x80\x81` | 506 | 0 | 0 | True | **True** |
| `` (empty) | 506 | 0 | 0 | True | **True** |
| `A` | 506 | 0 | 0 | True | **True** |
| `bytes(range(16))` | 506 | 0 | 0 | True | **True** |

**2. DIV/MOD battery (n=20,000), L-inf=0**:
```
PYTHONHASHSEED=0 python examples/clever_fp64_whole_runtime.py --div-battery --n 20000
  n=20,000  DIV L-inf=0  MOD L-inf=0  -> BYTE-EXACT
```

**3. Full-ISA op battery — all 31 dispatch opcodes, L∞=0** (`verify_all_opcodes`):
```
PYTHONHASHSEED=0 python -c "from examples.clever_vm_fullisa import verify_all_opcodes; \
print(verify_all_opcodes(device='cpu'))"
  all_exact=True   n_proven / n_dispatch = 31 / 31   unproven=[]
```
Every op (ADD SUB MUL DIV MOD AND OR XOR SHL SHR EQ NE LT GT LE GE IMM LEA JMP BZ
BNZ SI LC + the ENT/ADJ/LEV/JSR CALL chain) → `reg_linf=0, mem_linf=0`. The
remaining 8 ISA ops (MALC/FREE/MSET/MCMP library + OPEN/READ/CLOS/PRTF I/O) are
exercised byte-exact by `verify_syscalls_fp64` above → the full 39-op ISA is
byte-exact.

**4. coreutils vs `gcc -m32 -std=c90`** (head-to-head; fp64-whole = RoPE default,
fp32-limb = legacy; stdout==gcc AND reg/mem L-inf=0):
```
PYTHONHASHSEED=0 python examples/coreutils_on_minflop_cpu.py --head-to-head --util <U> --batch 1 --no-warm
```
| util | DIV/MOD | steps | fp32-limb byte-exact (==gcc) | fp64-whole byte-exact (==gcc) |
|---|---|---|---|---|
| echo | no | 549 | **True** | **True** |
| wc | yes | 2,676 | **True** | **True** |
| seq | yes | 639 | **True** | **True** |
| sort | yes | 2,839 | **True** | **True** |

**5. Direct READ head byte-exactness vs a Python slice** (both modes; all 256 byte
values, edge bytes, a 2,000-byte random buffer, ZFOD short-reads):
```
PYTHONHASHSEED=0 python - <<'PY'
from c4_min.nibble_io_position import IOPositionBuffer, ATTN_MODE_ROPE, ATTN_MODE_LEGACY
# ... (edge / all256 / long2000, read_run_neural == list slice, incl +3 ZFOD tail)
PY
```
`edge / all256 / long2000` → `exact=True` for BOTH `rope_sink` and `softmax1_alibi`.

### The ~1e-30 sub-ULP dispatch leak does NOT accumulate

The probe's Q4 noted the normal-softmax opcode select carries ~1.18e-30 raw
pre-round dust (the e^-Δ non-match leak). Proof of non-accumulation end-to-end: the
VM reads registers back as `int(round())` every step, and the LONGEST runs above —
`sort` at **2,839 steps** and `wc` at **2,676 steps** vs gcc, plus the 506-step
syscall program on the edge-byte patterns — all report `register_linf=0` and
`memory_linf=0` at the FINAL state, i.e. the dust is absorbed by the round every
step with zero drift. (fp64-whole additionally uses the exact-integer one-hot for
its opcode decode, so the leak is only ever on the memory/IO CAM reads, which the
above gates cover to L∞=0.)

## (c) The compact-band result (256 → 8)

Under the sharp normal-softmax + RoPE hard select, the 256-wide one-hot value band
(load-bearing ONLY under softmax1's soft, ~0.4-peak blend) collapses to an **8-bit
value band** byte-exact. READ head U:

- **before:** 536 (256 one-hot value lanes dominate: W_v 256 + W_o 256).
- **after:** 80 (`W_q 32, W_k 32, W_v 8, W_o 8` — the value band is 8 bit lanes;
  the 32 = 2·n_freqs RoPE rotary lanes replace the multi-slope ALiBi ladder).

Verified through real `blogspec_model.Attn` forwards (RoPE(b), `sink="bos_sink"`) —
mismatch 0/256 on all byte values, and 0 on the 2,000-byte buffer.

## (d) fp32-limb status — DEFERRED to legacy, on purpose (byte-exact)

`Fp32LimbFullISAVM` is **pinned to the LEGACY softmax1+ALiBi head**
(`attn_mode=ATTN_MODE_LEGACY`), NOT converted to RoPE. Honest reason: the fp32-limb
runtime's defining contract is **"no fp64 anywhere on the datapath"**, enforced by
`verify_syscalls_limb`'s `_Fp64Tripwire`. The canonical RoPE READ head needs fp64
for its rotary-distance precision over long buffers (θ_k = 2^k high-frequency angles
lose precision past 2^24 in fp32); running it under fp32-limb would either trip that
contract or lose byte-exactness on long buffers. So fp32-limb keeps the fp32-clean
legacy head — byte-exact and contract-preserving:
```
PYTHONHASHSEED=0 python - <<'PY'
from examples.clever_minflop_fp32_runtime import verify_syscalls_limb
for p in [b'HELLO', b'\x00\x01\xff', b'\x7f\x80\x81']:
    r = verify_syscalls_limb(device='cpu', stdin_bytes=p)
    print(p, r['overall_ok'], r['byte_exact_vs_reference_oracle'],
          r['register_linf_vs_reference'], r['memory_linf_vs_reference'],
          r['stdout_exact'], 'tripwire_hits=', r['no_fp64_tripwire_hits'])
PY
```
All patterns → `overall_ok=True`, `byte_exact_vs_reference_oracle=True`,
`register_linf_vs_reference=0`, `memory_linf_vs_reference=0`, `stdout_exact=True`,
`no_fp64_tripwire_hits=0`, `all_registers_fp32=True`. Plus the coreutils
head-to-head above shows the fp32-limb path byte-exact vs gcc on echo/wc/seq/sort.

**Follow-on (not needed for correctness):** a genuinely fp32-clean RoPE head would
need either an fp32-safe rotary distance code (a lower-frequency / limbed angle
ladder that stays exact under 2^24, at the cost of more rotary lanes / shorter
addressable range) or an explicit "fp64 only inside the READ head" carve-out in the
tripwire contract. Until then fp32-limb stays on legacy, byte-exact.

## (e) Ops left on the legacy path

**None on the fp64-whole runtime** — every one of the 39 ISA ops is byte-exact under
the normal-softmax+RoPE default (dispatch + all reads). The only *runtime* left on
legacy is the **entire fp32-limb machine's READ head**, for the fp64-datapath-contract
reason in (d) — not because any op fails byte-exact under RoPE.

## (f) Commit

See the commit on `softmax-rope-convert` (this file + the 4 converted sources). No
push; local commit only. Golden `174ece66 / e50521f3 / 1c04c3fd` untouched.
