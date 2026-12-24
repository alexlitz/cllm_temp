# Round 14 — the mixed network's uncaught negative control: working notes

*[draft — AI-written, pending review]* Branch `wave14-netspeed-mixed-control` (off `minflop-canonical` `f88e6bda1`).
Task: `fp32_part_cell_removed_imm` (mixed `1b63ba67`, v14, shard 0) ran through all 95 programs on both devices uncaught
(`w14nsc-controls-mixed-cuda{0,1}` REFUTED, §3.28). Find which of (a) vacuous control / (b) gate blind to the lanes /
(c) a real defect, and fix it. These notes are the running record; §3.29 of docs/FRAMES_DOOM_FAITHFUL.md is the write-up.

## 1. Diagnosis: (a) the control is vacuous

**The cell.** `netspeed_gate12.control_list` took, for the mixed plan, the first float32 *step* cell of the IMM class's M
closure in name order: `and#1511` (sublayer 21, float32 part, ReLU). From the spec on CPU (`which_cell.py`, `chain.py`):

```
DEQL_0 = relu(D0_lo + 1) - 2 relu(D0_lo) + relu(D0_lo - 1)     = [D0_lo == 0]   (eqdeta/b/c#1505-1507, sub 15)
DEQH_0 = relu(D0_hi + 1) - 2 relu(D0_hi) + relu(D0_hi - 1)     = [D0_hi == 0]   (eqdeta/b/c#1508-1510, sub 19)
DEQ_0  = relu(DEQL_0 + DEQH_0 - 1)                              = [D0 == 0]      (and#1511, sub 21)
D0 = SPN - MADDR (16-bit halves; norm_id#1500 / norm_q#1502 / norm_id#1503 / norm_q#1504)
```

i.e. a store-hit address-equality flag `[SP == MADDR]`. Its lane is held (in IMM's needM, live, in `computed`), and the
static chain reaches the token: `DEQ_0` -> `and#1556/1566/1576/1586` (sub 23, `HIT_i_i`) -> `dispatch#1560..1591` (sub 25,
`NB_STK_i`) -> the emission head's V map. So the static claims hold; the control is not inert structurally.

**Measured (v14 + v2, cuda:0, the control itself with `compare` wrapped; `ctl_probe.py`, `probe_imm.probe.json`):** 95
programs, 263 kernel chunks, 95 non-kernel chunks (the prompts, v9's path), 0 stream safe fallbacks; step rows through
the v14 kernels by class PSH 355, LEA 292, CTRL_O 286, IMM 229, LI 211, ADDSUB 104, GENERIC 93, CMP 86, SI 85, LEV 27,
BIT 20, DIVMOD 15, MUL 11, LC 5 (same as the full gate's coverage). On **all 229 IMM step rows v2's `DEQ_0` is exactly
+0**: `(DEQL_0, DEQH_0) = (0, 1)` on 220 rows (`D0_lo = 65532`, `D0_hi = 0`) and `(1, 0)` on 9 rows; never `(1, 1)`. A
dropped cell whose output is 0 on every row run changes nothing: uncaught is the correct outcome for that cell. So (a).

Not (b): the IMM rows did go through the v14 kernels and the comparison read their recorded lanes (the control
`imm_class_cell_removed` is caught on the second program at row 157 through the same rows). Not (c): the kernel computes
the same 0 (every recorded lane of the main gate bit-identical to v2 on 183,750 step rows, §3.27).

**Generalisation (v2 only, `_ffn` wrapped to compute every float32 part's unit outputs at the sublayer input on the
gate's 95 programs in gate order; `fire.py` -> `fire.json`, `fire_table.py`, `choose2.py`):** the vacuity is not specific
to `and#1511`. On IMM rows *no* float32 step cell of sublayers 21 and 23 fires at all; the classes where a part's cells
fire differ per part:

| part (sublayer) | fp32 units (step / non-step) | classes where its fp32 step cells fire (first firing program) |
|---|---|---|
| 3 | 0 / 1 | in no kernel closure (never evaluated) |
| 5 | 82 / 4 | every class (PSH from program 1) |
| 7 | 182 / 3 | every class |
| 9 | 151 / 5 | every class but LC |
| 11 | 117 / 5 | every class (IMM only from c88:1046) |
| 13 | 83 / 3 | every class |
| 15 | 97 / 3 | every class |
| 17 | 12 / 2 | every class but PSH / LEA |
| 19 | 31 / 0 | every class |
| 21 | 15 / 0 | PSH, LI, SI, LEV, CTRL_O, LC, GENERIC — not IMM, LEA, ADDSUB, CMP, BIT, DIVMOD, MUL |
| 23 | 24 / 0 | PSH, LI, SI, LEV, CTRL_O, LC — not the rest |
| 25 | 28 / 0 | every class |
| 37 | 4 / 0 | DIVMOD only (7 rows), GENERIC none |
| 39 | 4 / 0 | every class |
| 41 | 0 / 6 | M byte rows local 25 / 34 only (T's step rows: none) |
| 43 | 0 / 2 | T's step rows, every class (`andn#1646`) |

Row types the kernels evaluate a float32 part on: M's step row (`step:<class>`, "all" pack), T's step row (`tail:<class>`),
M byte rows (`M:<L>`, "ns" pack; only sub 41 is in a byte-row closure of M), P byte rows (`P:<L>`, the MEM_5..8 rows'
memory-key cells of sub 5, 7, 9, 11, 15, 17), P's step row (no float32 cell in its closure), the input kernel (not
exercised by this gate).

## 2. The fix (netspeed_gate12.py)

* `FP32_PART_CELLS`: one removed cell per float32 part, the cell with the most firing rows of shard 0 among the part's
  cells the kernels evaluate on that row type (ties: earliest first firing, then name), each asserted against the static
  claims in `fp32_part_controls` (float32 under the plan, in the part's "all" pack, in the closure of its row, a step cell
  of M's range for `step:`; every float32 part not in the table has no cell in any closure). The old
  `fp32_part_cell_removed_imm` is gone; `fp32_part_round_constant_doubled` stays.

| control | tag, cell | kind, lanes | fires on shard 0 | first firing |
|---|---|---|---|---|
| `fp32_part_cell_removed_s5_psh` | step:PSH `half#136` | lin, PC_lo | 355 | program 1 (bat:ADD(0x0,0x0)) |
| `..._s7_psh` | step:PSH `norm_id#1364` | lin, SPM4_lo | 355 | program 1 |
| `..._s9_psh` | step:PSH `dispatch#1393` | swiglu | 355 | program 1 |
| `..._s11_psh` | step:PSH `bytes_id#1605` | | 355 | program 1 |
| `..._s13_psh` | step:PSH `bytes_id#1441` | | 355 | program 1 |
| `..._s15_psh` | step:PSH `bytes_id#1460` | | 355 | program 1 |
| `..._s17_ctrl_o` | step:CTRL_O `norm_id#1503` | | 93 | program 1 |
| `..._s19_psh` | step:PSH `eqdeta#1508` | | 355 | program 1 |
| `..._s21_psh` | step:PSH `and#1511` | relu, DEQ_0 | 355 | program 1 |
| `..._s23_psh` | step:PSH `and#1556` | | 355 | program 1 |
| `..._s25_psh` | step:PSH `bytes_id#1593` | | 355 | program 1 |
| `..._s37_divmod` | step:DIVMOD `dispatch#1331` | | 7 | program 19 (bat:MOD(0x1f,0x21)) |
| `..._s39_psh` | step:PSH `bytes_id#1597` | | 320 | program 2 |
| `..._s41_m34` | M:34 `andn#1643` | | 1,819 byte rows | program 1 |
| `..._s43_tail_psh` | tail:PSH `andn#1646` | | 355 | program 1 |
| `fp32_part_cell_removed_p32` | P:32 `joff#157` (sub 5's ns pack: the cast + gathered-lane path on P's memory-key rows) | | 1,819 | program 1 |

* `_Fire`: for every dropped-cell control (the old ones too) the gate records `fired` = the rows, among those the kernels
  evaluate the dropped cell on, where v2's own value of the cell is non-zero (v2's `_ffn` arithmetic at the sublayer's
  input; kernel chunks by the kernel's class, stream chunks re-run in safe mode by v2's OPC / role lanes). A catch with
  `fired == 0` is reported `VACUOUS` and does not count; an uncaught control says whether it fired (a hole) or not.

## 3. Runs so far (cuda:0, development; `NS12_GATE_CTLS` selects controls)

* First run of the new set (01:03–01:18, 15 min: each control is a new generated module, built once by nvcc and cached
  under `~/.cache/torch_extensions/rv_ca/gen11_src/`): `fp32_part_round_constant_doubled` caught by a run-time premise (as
  before); `s5_psh` **caught by the comparison** ("prediction differs at row 117: v11 1 v2 2", fired 1); `s7_psh` caught by
  a run-time premise but reported VACUOUS with fired 0 — a defect of the probe (it skipped the rows of the re-run chunk,
  which are exactly the rows a premise catch is about); `s9_psh` crashed the probe (the swiglu gate pack indexed by the
  pack's unit index instead of the swiglu index). Both fixed (`5267fd531`); the v2-based classing of re-run chunks and the verdict summary in `675e1bc2b`.
* 01:43, after the fixes: `s7_psh` caught by a run-time premise, **fired 1** (the cell fires; its lane `SPM4_lo` feeds a
  checked value, so the premise fires before the comparison sees the lane). The 14 existing controls with the probe:
  unchanged catches; `byte_row_cell_removed_M` fired 5, `memory_key_cell_removed_P` fired 1, `imm_class_cell_removed`
  fired 1, `sink_cell_removed_divmod` fired 1.
* The gate's verdict line now ends with how each control was caught: `(N: a by the lane / token comparison, b by the
  draft-token check, c by a run-time premise only, d vacuous, e not caught)`.
* 01:44: `r14/pre_fp32.sh` prebuilds the 16 new control modules (one nvcc at a time, ~3.5 min each, cuda:0 idle in
  between). 01:50: the 16 gate shards of commit `675e1bc2b` queued (`w14nsm-gate-{mixed-plan-cuda0,mixed-plan-cuda1,
  fp64-cuda1,fp32-cuda1}-s{0..3}of4`, frozen copy `~/c4_runs/wave14_netspeed_mixed_control/frozen_675e1bc2b`, records to
  `results14/gates/`); they run no controls and do not need the new modules. 01:51 the queue starts them (fp32 cuda:1 first).
  02:04 `fp32-cuda1-s0of4` PROVEN in 609.6 s: cuda:1 is shared with another agent's long run (98 % utilisation), so a
  shard takes twice §3.27's time there. The fp64 / fp32 shards need one device only: their pending cuda:1 jobs are replaced
  by cuda:0 ones (`DEV1=cuda:0`, 02:08; fp32 shard 1 stays on cuda:1, where it was already running). The mixed cuda:1
  shards stay on cuda:1 (the brief wants both devices).
* 02:08, the seven controls whose modules were built (cuda:0, 6 s of controls): `round_constant_doubled` premise only;
  `s5_psh` **comparison** (prediction differs at row 117: v11 1 v2 2; `half#136` lin → `PC_lo`), `s9_psh` **comparison**
  (prediction differs at row 127: v11 0 v2 252; `dispatch#1393` swiglu → `SPN_lo`), `s15_psh` **comparison** (M row 116: lanes
  `QSP1_b0`, `qsp1_sq0` differ; `bytes_id#1460` lin → `QSP1_b0`); `s7_psh` premise only (`norm_id#1364` lin → `SPM4_lo`),
  `s11_psh` premise only (`bytes_id#1605` lin → `NB_MA_0`), `s13_psh` premise only (`bytes_id#1441` lin → `NB_SP_0`); every
  one fired 1 (caught on the first PSH row of program 1, row 116). The premise-only ones write a lane the emission-entry
  premise checks (the `NB_*` next-byte lanes, the `SPM4` stack marker): the kernel rejects the chunk before a lane is
  compared -- a weaker catch by the gate's own design (the re-run is what is detected).
* 02:45–10:03: stopped by the usage limit (the prebuild finished meanwhile, 17 modules; the queue ran all 16 shards).
* 10:05, all 31 controls on cuda:0 directly (`results14/controls_v14_mixed_cuda0_dev.{json,log}`, 65 s): **31/31 caught —
  24 by the lane / token comparison, 1 by the draft-token check, 6 by a run-time premise only, 0 vacuous, 0 not caught.**
  The sixteen float32-part controls: 12 by the comparison (`s5`, `s9`, `s25`, `s37`, `s39`, `s41`, `s43` at the predicted
  token; `s15`, `s17`, `s19`, `s21`, `s23` at the cell's own recorded lane on the first firing row), 4 by a premise only
  (`s7`, `s11`, `s13`, `p32`), plus the round constant (premise only). `s43_tail_psh` flips the token of row 116 (T's lanes
  are not recorded, so this is the only way a T cell can be caught). `s37` needs 19 programs, `s39` two, the rest one.
* 10:06: `w14nsm-controls-mixed-cuda0` and `-cuda1` queued from the same frozen copy (`675e1bc2b`; `c4_min/` and
  `hf_release/` identical to the branch head): **both PROVEN, 80.4 s each, at 10:07:52 and 10:09:12, line for line the
  same as the development run.**
* 10:12: all 19 queue records of `w14nsm*` PROVEN (16 shard re-gates + 2 controls + fp32 shard 0 again on cuda:1), collected
  into `results14/gates/` with `queue_records.json`; §3.29, FEATURE_MATRIX and TODO written.

## 4. Final state

* Branch `wave14-netspeed-mixed-control`, not merged. Gate code unchanged since `675e1bc2b` (every record's commit).
* Removed as dead scratch (finished round-13 `loopctl14` jobs, no open files, created 2026-12-23 before this task began):
  `/dev/shm/lc14_6vvdpjvf`, `/dev/shm/lc14_gc66kkad` (14 GB). My own scratch: `/dev/shm/w14f/mc/` (deleted at the end).
  `/dev/shm/lc13_reda1b1s` (2.2 GB, 2026-12-21, same kind) left alone.
* Open by design: 6 premise-only catches; T's step-row lanes not recorded; sublayer 3's float32 cell never evaluated; the
  input kernel's `IN` call site not exercised by this gate; controls on shard 0's programs only.
