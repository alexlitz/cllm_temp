# IO-HEAD NARROW REPORT (#972) — narrowing the fp64-whole neural stdin READ(0) head

**Branch:** `iohead-narrow` (off `minflop-canonical`).
**Scope:** ONLY the fp64-whole neural stdin `READ(0)` attention head. No fp32-limb
changes; the golden model build path (`neural_vm.unified_compiler`) is untouched
(this work lives in `examples/` + `c4_min/nibble_io_position.py`, both off the
build path). All commands run with `PYTHONHASHSEED=0`, CPU-only, RSS < 20 GB.

## (a) Baseline (before)

**Whole-model U** for the fp64-whole machine (`Fp64WholeFullISAVM`) is the
`c4_census.py` CORE census (ALU / CAM / sequencer / embed) **plus** the neural
stdin `READ(0)` head, which `c4_census.py`/`clever_fp64_machine_census.py` account
for SEPARATELY via `clever_vm_fullisa._neural_io_head_nonzero` / `syscall_param_account`:

| component | U (unrolled non-zero) |
|---|---|
| c4_census fp64 CORE (ALU/CAM/seq/embed, EXCLUDES READ head) | 663 |
| neural stdin READ(0) head (BEFORE) | **2,328** |
| **whole model (BEFORE)** | **2,991** |

READ head breakdown (BEFORE), from `_neural_io_head_nonzero(8)`:
`W_q=8, W_k=8, W_v=2048, W_o=256, alibi_slopes=8` → 2,328 (78% of the whole model).

Byte-exact oracle (baseline):
```
PYTHONHASHSEED=0 python -c "from examples.clever_fp64_whole_runtime import verify_syscalls_fp64; print(verify_syscalls_fp64(device='cpu', B=1))"
# {'steps':506,'register_linf':0,'memory_linf':0,'stdout_exact':True,'byte_exact':True, ...}
```

## (b) What the head does + the byte's real representation

The head is the genuine multi-slope BOS position-signature read (BLOG_SPEC §704-712),
built in `c4_min/nibble_io_position.py::IOPositionBuffer.read_run_neural`:
`n_heads=8`, `d_key=1`, `d_val=256`, `head_dim=257`, `dim=257*8=2056`.
- `W_q`/`W_k` (8+8 nz) + the 8 ALiBi slopes are the GENUINE softmax1+ALiBi
  position read over the input token stream — **kept intact, all 8 heads**.
- The value the read returns is a **256-wide ONE-HOT byte code** (not a scalar,
  not 8 bits). The read row's residual carries a soft, non-normalized softmax1
  weight vector (ZFOD sink; peak ~0.37), and the byte is recovered by **argmax
  over the 256 one-hot lanes**. The 256-wide one-hot is **load-bearing**: a scalar
  8-bit value band blends neighbouring byte VALUES under the soft weights and
  breaks byte-exactness (measured: 48/48 read mismatches with a scalar band).
- Crucially, only **HEAD 0's** value is ever folded back into the residual by
  `W_o` (256 nz on head-0 lanes). Heads 1..7's value-passthrough identity
  (`W_v`, `7*256 = 1792` nz) is **dead weight** — its attention output is
  discarded by `W_o`.

## (c) What was cut + new whole-model U (after)

Restricted `W_v` (and the mirrored census function) to **head 0's 256 one-hot
byte lanes**, dropping heads 1..7's dead 1,792-nz value passthrough. `W_o`, `W_q`,
`W_k`, and all 8 ALiBi slopes are UNCHANGED — the position read stays genuine and
multi-head.

Files changed:
- `c4_min/nibble_io_position.py::IOPositionBuffer.read_run_neural` — the runtime
  READ head build (value passthrough + output fold restricted to head 0).
- `examples/clever_vm_fullisa.py::_neural_io_head_nonzero` — the census mirror,
  kept identical to the runtime.

| component | U (after) |
|---|---|
| c4_census fp64 CORE (unchanged) | 663 |
| neural stdin READ(0) head (AFTER) | **536** |
| **whole model (AFTER)** | **1,199** |

READ head breakdown (AFTER): `W_q=8, W_k=8, W_v=256, W_o=256, alibi_slopes=8` → 536.

**Reductions:** READ head 2,328 → 536 (**4.34×**); whole model 2,991 → 1,199
(**2.49×**).

### Honest note on the ~700-800 target
The ~700-800 (4× whole-model) target is **not reachable byte-exact**. The 256-wide
one-hot value band is genuinely load-bearing (scalar band = 48/48 mismatches), so
the READ head floors at 536 (`256 W_v + 256 W_o + 8 W_q + 8 W_k + 8 ALiBi`), and
the core model is fixed at 663 by the ALU/DIV-log-sink/sequencer. 1,199 is the
honest byte-exact floor for this head narrowing. The 4× applies to the *head*
(2,328 → 536), not the whole model.

## (d) Byte-exact verifications (all PASSED)

1. **Direct A/B of the read region** (full-width vs narrowed head), same buffer
   incl. edge bytes `\xff \x00 \x7f`:
   read-region L-inf = **0.0**, argmax reconstruction == buffer for both. W_v nz
   2048 → 256, W_o nz 256 (unchanged).

2. **fp64-whole syscall oracle** (`READ(0)` on stdin), multiple stdin patterns
   incl. `\x00\x01\xff` and `\x7f\x80\x81`:
   ```
   PYTHONHASHSEED=0 python -c "from examples.clever_fp64_whole_runtime import verify_syscalls_fp64; print(verify_syscalls_fp64(device='cpu', B=1))"
   # byte_exact=True, register_linf=0, memory_linf=0, stdout='sum=42 ok=yes\n'
   ```

3. **neural-stdin battery** (`verify_neural_stdin(8)`): `neural_stdin_exact=True`
   (read_ok / zfod_short_read_ok / nibble_cascade_ok / position_signature_ok).

4. **coreutils vs gcc -m32 -std=c90** (READ(0) stdin end-to-end):
   ```
   C4_VM_CACHE_DIR=/media/data/c4cache_iohead PYTHONHASHSEED=0 python examples/coreutils_on_minflop_cpu.py --util echo --fp64-spotcheck --batch 2
   #   [PASS] echo  reg_linf=0 mem_linf=0 stdout==gcc=True
   C4_VM_CACHE_DIR=/media/data/c4cache_iohead PYTHONHASHSEED=0 python examples/coreutils_on_minflop_cpu.py --util wc --batch 2
   #   [PASS] wc    reg_linf=0 mem_linf=0 stdout==gcc=True   (reads stdin "one two\nthree\n" via READ(0))
   ```

5. **DIV/MOD battery** (unaffected, sanity): `div_linf=0 mod_linf=0 byte_exact=True` (n=20,000).

6. **Core census unchanged:** `python -m examples.clever_fp64_machine_census --check`
   → ALU positions 88, whole unrolled 663 (< 1000). `c4_census.py` fp64 U = 663
   (unchanged). Golden 174ece66 / e50521f3 / 1c04c3fd untouched (off build path).

## (e) Commands (exact)

```
# baseline census
PYTHONHASHSEED=0 python examples/c4_census.py --dump-fp64
# IO head U before/after
PYTHONHASHSEED=0 python -c "from examples.clever_vm_fullisa import _neural_io_head_nonzero; print(sum(_neural_io_head_nonzero(8).values()))"
# byte-exact oracle
PYTHONHASHSEED=0 python examples/clever_fp64_whole_runtime.py --verify --div-battery
# gcc byte-exact
C4_VM_CACHE_DIR=/media/data/c4cache_iohead PYTHONHASHSEED=0 python examples/coreutils_on_minflop_cpu.py --util echo --fp64-spotcheck --batch 2
C4_VM_CACHE_DIR=/media/data/c4cache_iohead PYTHONHASHSEED=0 python examples/coreutils_on_minflop_cpu.py --util wc --batch 2
```
