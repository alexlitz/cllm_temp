# llmvm-qwen2.5-0.5b: step-2 STK zero-read (seed-frame sink inflation) and an opt-in fix

*[draft — AI-written, pending review]*

Branch `fix/05b-step2-stk-byte` (off `minflop-canonical` 2e8030c3). The canonical
builder and the package weights are unchanged; the fix is a separate opt-in module.

## 1. The defect

The divide operand battery (worktree `vm-div-battery`, driver `c4_min/run_vm_divmod_battery.py`,
END-park build, genuine batched token-only loop) failed 464 of 7,832 programs
(416/4,032 uniform, 48/3,800 log-uniform). Program shape: `IMM a; PSH; IMM b; DIV|MOD; HALT`.

* Frame layout: STK = offsets 20 (marker) and 21..24 (bytes 0..3). Offset 21 is STK
  byte 0; offset 22 (6 cases) is byte 1, hit only when a's byte 0 is itself 0. The
  model emits 0 for the WHOLE stack word.
* Step 2 is the frame of the second `IMM` (b). Its STK is a memory LOAD of `*SP` (= a,
  pushed at step 1). DIV/MOD has not executed yet, which is why DIV and MOD fail
  identically. b plays no role.

## 2. Exact trigger

The failure is a function of a's top byte only (`imm0 >> 24`, instruction 0's
immediate byte 3). Exhaustive sweep over all 256 top-byte values (2 random
(a low 24 bits, b) samples each, DIV and MOD, teacher-forced full-trace comparison of every
token; `analysis/autonomous_qwen05b/mnpsink/topbyte_teacher_forced_canonical.json`):
**25 of 256 values fail, every sample of each:**

    0x?5 for ? in 0..e   : 05 15 25 35 45 55 65 75 85 95 a5 b5 c5 d5 e5   (f5 passes)
    0x?d for ? in {0,1,2,4,5,6,8,9,a,c} : 0d 1d 2d 4d 5d 6d 8d 9d ad cd

The battery agrees exactly: all 232 failing (a, b) pairs have a top byte in this set,
and every tested pair with a top byte in the set failed (3,902 pairs; 0 exceptions).
25/256 = 9.8 % matches the uniform rate (10.3 %); log-uniform a mostly has top byte 0.

## 3. Root cause (layer by layer)

1. **Seed frame reads the program as its "previous frame".** The L1 `pcb0` head (q-head 0)
   copies the previous frame's PC byte 0 at distance 34 + offset. For the 35 rows of the
   seed frame (in the prompt) that distance lands on prompt position 8, the immediate
   byte 3 of instruction 0. (`pcb1` lands on instruction 1's marker and reads nothing.)
   The base already documents this hazard for the seed END row ("an ordinary END would
   fetch its previous PC from program data", AUTONOMOUS_QWEN05B_RESUME.md); the
   memory flags were not covered.
2. **Fetch returns a tie.** L2 `fetch_op` (CAM of PCB vs instruction index bytes) is asked
   for PC = imm0>>24. For values 0..4 it hits an instruction exactly; for 0x05 it ties
   between index 4 (HALT, 1 bit away) and 1 (PSH, 1 bit away): OPB = 0.49 PSH + 0.51 HALT.
   Failing values give PSH weight 0.392..0.492.
3. **SiLU negative lobe.** The L2 FFN store flag `LST = unit(op_dim(store ops), thr 0.5, A=40)`
   with input 0.49 is silu(-0.4)/silu(20) = -0.0068 (not 0).
4. **Unbounded sink flag.** The L3 FFN `G_MNPE = unit(msel33 - LST, thr 0.5)` is linear above
   threshold, so -LST becomes +2|LST|: G_MNPE = 1.0137 (0x05), 1.020 (0x0d) at seed row 33.
5. **Memcam margin collapses.** L22 head 7 (memcam) ranks exact match 8 G^2 > emitted-zero
   sink 7.96 G^2 > one-nibble mismatch (7 + cos(pi/8)) G^2, i.e. the sink's gain is allowed
   +0.50 % / -0.45 %. At the step-2 STK query (a = 0x05000000), scores (pre-softmax, /8):
   seed sink 4,962,686 > real store key 4,919,976 (normal sink 4,895,594). The query reads
   the sink's value 0. Measured threshold: max G_MNPE among passes 1.00457, min among
   failures 1.00573.

Not the same mechanism as the "STACK0 OUTPUT crush" or "L16 PSH 0xE0 sentinel" notes
(those are the 27-layer nibble VM). It is the base's own sink-margin design meeting a
FFN flag that is only valid for one-hot inputs.

## 4. Blast radius

* Required: instruction 0's `imm >> 24` = v such that the seed fetch at PC = v is not an
  exact hit (v >= program length) AND the mix puts store-op weight in SiLU's negative lobe
  (~0.39..0.5). Then the seed sink outranks real stores; every memory load is exposed
  (STK refresh after any non-PSH/JSR step, LI/LC, LEV's PC/BP loads); the first load
  fails. Which v trigger depends on the program's opcode table.
* 88-program corpus and 1,096 corpus: **not exposed.** All 1,184 compiled programs have
  imm0>>24 < length (exact fetch): instruction 0 is JSR (602 + 48) or IMM (494 + 40).
  So the 603 recorded plain 1,096 passes cannot have been affected by this path.
* Latent sibling (harmless so far): in JSR-first programs the seed fetch is exactly JSR,
  so seed rows 30..33 carry G_MEME = 1 (fake store keys at addresses 0..3, value 0) and
  no seed sink. A first fix attempt that only bounded G_MNPE made seed row 33 both
  store key and sink (recency lane 3R instead of R, +0.26 G^2 above an exact match) and
  broke all 4 JSR-first corpus programs tried
  (`mnpsink/corpus88_v1_sinkonly_jsr4.json`) - hence part (b) of the fix.

## 5. Fix (opt-in): `c4_min/autonomous_qwen05b_divmod_endpark_mnpsink.py`

Take both memory-row flags from the frame's emitted MEM marker (MST on store frames,
MNP otherwise; the seed frame's marker is MNP), which the L0 heads mval5..mval8
(q-heads 7..10, Delta 5..8, byte-row queries, MEM-marker keys) already copy as a MID
one-hot:

* (a) `G_MNPE :=` the MNP lane of mval8 (one L0 o_proj entry); the L3 unit is removed.
  Margin argument: G_MNPE = sum_i p_i [token_i = MNP] <= 1 by softmax convexity (MID
  lane exactly 1.0, v/o weights 1.0), so the sink can never exceed its designed
  7.96 G^2, whatever the fetch produced. Measured on real frames: exactly 1.0 / 0.0 in fp32.
* (b) New channel 894 `NMNP :=` MNP lanes of mval5..8 (rows 30..33 of a non-store
  frame); the 17 G_MEME units for MVAL rows 30..33 get gate weight -2A (A = 40): with
  NMNP = 1 the gate is 40(2 - 1.5 - 2) = -60, silu(-60) ~ 1e-25, so no non-store frame
  can carry a store key; on store frames NMNP = 0 and the units are unchanged.
* Untouched residual hazard: the SI/SC early AX-row keys (offsets 6..9) are still gated
  by the fetched op; no marker is visible at those rows. A seed fetch that yields SI/SC
  would make seed rows 6..9 fake keys (oldest in the window, so newer stores win).

`build(mnp_sink_fix=False)` is byte-identical to canonical; `tests/test_mnpsink_fix.py`
checks: canonical build = package manifest hash `5bccf8bb…`, wrapper-off = same hash,
wrapper-on changes exactly L0 o_proj (+5) and L3 FFN (-5, +17), every other tensor
byte-identical.

**Weights if adopted:** state-dict sha256 `5bccf8bb…ee09` → `6b320d01…3e07`; non-zeros
881,546 → 881,563; residual channels used 894 → 895 of 896; no new heads/units, frame
format unchanged.

## 6. Gate (genuine batched token-only AR loop, every token vs reference)

All through `validate_divmod_integrated.run_batch` (input_ids + KV cache only, forward
guard, each member feeds its own argmax), every emitted token compared with the reference
trace after generation; corpus88 through `validate_autonomous_corpus88.py --phase execute`.

| set | build | device | programs | exact | tokens checked |
|---|---|---|---|---|---|
| 464 battery failures (232 pairs x DIV/MOD) | fixed `6b320d01` | CPU | 464 | **464** | 81,664 |
| same | fixed | GPU b64 (twice, cuda:0 and cuda:1) | 464 | 455 | 81,664 |
| fresh battery, seed 20261124: 800 uniform + 200 log-uniform + 256 top bytes x 2 | fixed | GPU b64 | 3,024 | **3,024** | 532,224 |
| same fresh battery | canonical `5bccf8bb` | GPU b64 | 3,024 | 2,776 (248 fail, all step 2 STK) | 532,224 |
| teacher-forced sweep, all 256 top bytes x 2 | fixed / canonical | CPU | 512 | 512 / 462 | full trace |
| 88-program corpus (ctx 16,384) | fixed | GPU b4 | 88 | **88/88** | 130,218 |
| 3 hand programs (step-2 trigger, JSR-first + SI/LI, PSH/SI/LI) | fixed | CPU teacher-forced | 3 | 3 | full trace |

The 9 GPU misses on the failing set are a **separate, pre-existing GPU-only DIV/MOD
fragility**, not caused by the fix: all are at step 3 (the DIV/MOD frame, AX bytes),
they reproduce identically on both GPUs, the same programs pass on CPU (AR and
teacher-forced, logit gaps ~1.6e7), and the canonical build shows the same kind of miss on
the non-trigger twins of these pairs (top byte replaced by 0x2c: canonical and fixed both
fail the identical 3 programs, `twin2c_*_gpu.jsonl`). The canonical build can't show
it on the original pairs because step 2 fails first. Not investigated further here
(e.g. `0x2c00b630 / 0xf04d`: DIV AX byte 0 gives 0xe2 where 0xe0 is right on GPU b64).

## Files

* `c4_min/autonomous_qwen05b_divmod_endpark_mnpsink.py` - the opt-in wrapper
* `c4_min/run_mnpsink_gate.py` - AR gate (`--set failing|fresh`, `--model`)
* `tests/test_mnpsink_fix.py` - byte-identity / weight-delta test
* `analysis/autonomous_qwen05b/mnpsink_failing_pairs.json` - the 232 failing pairs
* `analysis/autonomous_qwen05b/mnpsink/` - sweeps, flag values, gate logs, corpus88 reports,
  probe scripts (`probe.py`, `char.py`, `margin.py`)
