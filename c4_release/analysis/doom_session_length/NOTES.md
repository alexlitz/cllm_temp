# Session length of the fewer-steps Doom images (wave 16)

*[draft — AI-written, pending review]* Branch `wave16-session-length` (off `wave15-live-input` `61fb6034a`).
Every figure says where it comes from: **ref** = run on the frame reference VM (`frref`), **net** = through the
fp32 frame network (evaluator v14, every token checked), **derived** = arithmetic on measured figures.
Nothing here is a speed result: the machine was loaded (load average 30–280) for every run.

## 1. The limit, and where the 2^21 comes from (read in the code)

A tool answer (4-byte result word, then the READ bytes / the FSTAT word) is appended to the machine's input
section: row i of it is memory byte `0xC00000 + i`. The bound i < 2^21 − 1 = 2,097,151 is in three places, and
two of them are the weights:

* **Address map** (`codec.py`): `STDIN_BASE = 0xC00000`, `FLAG_BASE = 0xE00000 = STDIN_BASE + 2^21`. Row 2^21
  would be the first flag byte.
* **The fp32 build's cells** (`fp32.py`, `io` block): the row's memory key is `norm(IAL = INIDX, IAH = base / 2^16)`;
  `norm` is exact for integer inputs below 2^21 (its docstring; float32 carries 24 bits and the cell adds a
  16-bit carry on top). `frame.py`: `INIDX = (P − PIN − 1) mod POS_MOD`, `POS_MOD = 2^22`.
* **The prompt** (`doom_frames.prompt_layout`, `GAP_ROWS_FP32`): the input rows are *positions* reserved between
  the program and the seed. The network derives i from the row's position, so a position holds one input byte
  for the whole life of the context. The evaluators' `input reservation exhausted` assertion
  (`fast_verify4.py` 1097 / 1197 and the older loops) is this count running out.

Consequences:

* **A larger region** needs new weights (the `norm` bound and the flag base) and a new address map — a new build
  with all its gates. Not done; not needed for the goal.
* **Recycling inside one life is not possible** with these weights: an address is a function of the position, and a
  position cannot be given a second byte without contradicting what the context already holds. KV eviction does
  not help either: it frees cache rows, not positions.
* **A cursor reset is possible only at a context seam** (a new context seeded with the machine's state, as the
  segments of `fast_segments.py` are): the stubs' cursor is a machine word, so the *program* can reset it, and
  after any stub returns no input byte is live (the stubs copy the answer out; `Ref.guard` checks that Doom's own
  code never touches the region). §9 evaluates the host-side version another branch ran and sketches a checked one. Not built: with the image change below one life is long enough,
  and a seam costs a re-seed of about a second or more.

## 2. The budget of the existing images (ref, `budget.py`; `results/budget_e8d9b910_*`, `budget_ff751b71_*`)

`e8d9b910`, walk_7 (the same for `ff751b71` except 4,088 more data rows):

| source | bytes |
|---|---|
| data segment (prompt rows, not tool answers) | 39,192 |
| level load, WAD reads: 835 READs, one per lump, none repeated | 1,863,175 |
| — sprites (483 lumps: `R_InitSpriteLumps` caches every sprite to read 8 header bytes) | 827,508 |
| — wall patches (163 lumps: `R_GenerateLookup` caches every patch to read its width and column offsets) | 755,192 |
| — flats of the level (22, `R_PrecacheLevel`) | 90,200 |
| — the map's lumps (10) | 55,754 |
| — 150 small lumps, WAD directory, D_E1M1, STBAR, PLAYPAL, TEXTURE1, COLORMAP | 134,521 |
| level load, other requests: 834 LSEEK, 66 PRTF, 8 OPEN, 1 CLOS, 1 fd-0 READ (4 bytes each, the READ 6) | 3,642 |
| **used at frame 0** | **1,906,013** |
| **left** | **191,138** |
| per frame, idle: 16 PRTF result words (64) + one fd-0 READ (4 + the batch `ff 00`) | 70 |
| per frame with a key event | 72 |

So 191,138 / 70 = 2,730 frames idle (derived); the soak's key log ended at frame 2,491 (net, r15live §11).

## 3. What was changed: two source patches (`sl_patches.py`), plain C, base ISA, no host or model change

**`fin1` / `fin1c=A` — the frame line in one printf.** `finx` printed the 16,000 framebuffer words in 16 printfs
of 1,000 `%08x` (the 4,000-char format was sized for the ported pipeline's 4,096-byte C-string limit). Now one
printf with 16,000 arguments; its 64,000-char format is built once by the program in its own heap (a `malloc`
after the two hex-plane buffers, so no existing address moves; 16,000 word stores of `"%08x"`). The line is the
same 128,000 characters + newline. Per frame: **4 result bytes instead of 64**; with the READ, **10 bytes idle,
12 with a key event** (ref). `fin1c` is `finc`'s constant-address form for the round-3 image. Host limits read in
the code: `frref.cstr` and `fd_printf_pg` take a 65,536-byte format and 65,536 arguments; the ported Rust pipeline
and the runtime packages' Doom host have a 4,096-byte C-string default and would need it raised (not on the
network path, not run here).

**`lres` — the level load reserves its lumps instead of reading them.** The three places that cache lumps ahead
of use (`R_InitSpriteLumps`: every sprite, for 8 header bytes; `R_GenerateLookup`: every wall patch, for its width
and column offsets; `R_PrecacheLevel`: the level's flats, patches and sprites, for nothing) call `__W_Reserve`:
the same `Z_Malloc` (size, tag, owner slot) or `Z_ChangeTag` as `W_CacheLumpNum`, but only the lump's first 128
bytes are read (plus a patch's column offsets where they reach further), into the block itself. "Unfilled" is a
word per lump in a table of the program's own (`__lfl`, stdlib `malloc` at the first reserve); `W_CacheLumpNum` —
every real use goes through it, and round 3's inlined copy in `R_GetColumn` gets the same test — reads the lump
when it meets an unfilled block. A lump is therefore read **at most once more, at its first real use**, and a
lump the session never draws costs 136 bytes instead of its length.

*Why the allocations and the 128 bytes are kept: three versions.* Vanilla's `R_DrawColumn` reads
`dc_source[(frac>>16)&127]`, at a column's edge up to 127 bytes past a pointer into a lump, i.e. into whatever
lies behind the lump (DOOM_PORT_FIDELITY §5.2). The zone is a bump allocator: an address is fixed by the sizes
allocated before it.

| version | what it did | frames against the references (ref unless said) |
|---|---|---|
| 1 (`lhdr` + `noprecache`, removed) | headers into a scratch buffer, no precache: the zone's blocks move | scripted 26/26; **walk_7 1,098/1,100, combat_7 1,091/1,100**, single pixels (combat_7 frame 74: one pixel, 169 → 0). `results/gate_lhdr*` |
| 2 (images `4c8a1b64`, `603f0b17`) | same allocations; only the header bytes read; the unfilled mark in block-header word 5 | all four gates equal (`results/gate_v2hdrword_*`); soak log 20,518/20,518; **but** mix7 trace frame 5,486 (net: 5,999/6,000) and god trace frame 57 differ in one pixel (127 → 0): a texel read from the first bytes of the *next* sprite lump, not yet read |
| **3 (the images of §4)** | same allocations; the first 128 bytes of every reserved lump read; marks outside the zone | §5 |

Version 3's argument: an out-of-block texel read is at most 127 bytes past a lump's end, so it sees block headers
(48 bytes each, byte-identical: same sizes, tags, owners, order) and the first < 80 bytes of the blocks that
follow, which are either not lumps (identical) or lumps whose first 128 bytes are read. So those reads return
what they returned in `e8d9b910` / `ff751b71`. It covers this one class of undefined read; that there is no
other is measured (§5), not proven.

## 4. The images

| image | recipe | sha256 | from |
|---|---|---|---|
| **sl2** | `e8d9b910`'s hot list with `fin1` after `finx`, + `lres`; c4opt 2 | `8d49d0c2d810a97bed9f58492f03ea1bb0ea54c625cd238d64ac108d45e83380` | `e8d9b910` |
| **sl3** | `ff751b71`'s hot list with `fin1c=auto` in place of `finc=auto`, + `lres`; c4opt 3 | `38c5c817bf2a74dd54e6237b6abb20a34b52f9a3c06b8b1aef19c6207bd6ee50` | `ff751b71` |

Files: `images/sl{2,3}.c4img` (+ sidecars; working copies in `~/c4_runs/wave16_session_length/img/`, the two
superseded versions beside them). The builder reproduces `e8d9b910` byte for byte without the new patches
(checked). `src/` (compilers, c4opt) is untouched, so the compiler gates of DOOM_STEPS_OPT stand. Rebuild:

    PY=~/.pyenv/versions/3.12.6/bin/python3; cd analysis/doom_session_length
    $PY build_sl.py --src ../doom_steps_opt/images/doom_fidelity.c --hot cmr4,finx,fin1,fdiv,fmul,planes,segclip,lres --opt 2 --out sl2.c4img
    $PY build_sl.py --src ../doom_steps_opt/images/doom_fidelity.c --opt 3 --out sl3.c4img \
        --hot cmr4,cmcache,span8,frot,col5,finx,fin1c=auto,fdiv,fmul,planes,planes2,segclip,seg3,mcpy4,gcol,lres

Budget of `sl2` (ref, `results/budget_sl2_walk7_120.json`; `sl3` + 72 data rows):

| source | `e8d9b910` | `sl2` |
|---|---|---|
| data segment | 39,192 | 35,280 |
| level load, WAD reads | 1,863,175 (835 READs) | 375,967 (974 READs): sprites 69,800, patches 88,388, flats 27,504, the rest as before |
| level load, other requests | 3,642 | 4,138 |
| **used at frame 0 / left** | 1,906,013 / 191,138 | **415,389 / 1,681,762** |
| per frame, idle / with a key event | 70 / 72 | **10 / 12** |
| a lump at its first use | — (all read at load) | its length + 8 (LSEEK + READ result words); largest burst in one frame 35,098 (frame 1) |

Steps per frame (ref, the gates' per-frame means; the on-demand reads and the two unfilled tests are in them):

| | scripted 1–25 compact | full translation | walk_7 1–1099 | combat_7 1–1099 | steps to frame 0 |
|---|---|---|---|---|---|
| `e8d9b910` → `sl2` | 3,639,052 → 3,643,488 | 5,381,149 → 5,387,040 | 2,535,347 → 2,539,406 (+0.16 %) | 2,729,597 → 2,734,244 | 110.4M → 104.5M |
| `ff751b71` → `sl3` | 3,260,963 → 3,266,250 | 4,806,610 → 4,814,134 | 2,341,429 → 2,346,332 (+0.21 %) | 2,520,341 → 2,525,910 | 109.9M → 104.0M |

## 5. Frame gates of the two images (ref; the gates the fewer-steps images passed, DOOM_STEPS_OPT §4.1 / §9.4)

| gate | `sl2` `8d49d0c2` | `sl3` `38c5c817` |
|---|---|---|
| scripted frames 0–25 == native, compact translation | **26/26** | **26/26** |
| same, full translation | **26/26** | **26/26** |
| walk_7 frames 0–1099 == the faithful image's frames | **1,100/1,100** | **1,100/1,100** |
| combat_7 frames 0–1099 | **1,100/1,100** | **1,100/1,100** |
| mix7 key log (walk_7 / combat_7 batches cyclically, `make_keys.py`), frames 0–6000 == `e8d9b910`'s frames on the frame reference (4,818 distinct frames) | **6,001/6,001** | **6,001/6,001** |
| god key log (`make_keys.py … god`: iddqd, idkfa, then walk_7 / combat_7 / turns_7 cyclically; the mix7 log's player dies near frame 10,000 and the screen is static from there, this one's cannot), frames 0–6000 == `e8d9b910`'s (5,006 distinct) | **6,001/6,001** | **6,001/6,001** |

Files `results/gate_sl{2,3}_*.json`, `results/ref_sl{2,3}_mix7_6001.json`, the reference lists
`results/want_{mix7,god}_e8d9b910_6001.json` (made by `e8d9b910` on the frame reference; its input rows pass the
bound near frame 2,600 there, so they are frame references, not machine lives). Run by hand; the same four gates are
queued as `w16sla-framegates-sl{2,3}` (§8).

## 6. Through the network (net: fp32 `8b5d4fe1`, evaluator v14, native C drafter, ONE GPU worker, one machine life from the image's own frame-0 reference checkpoint; `net.sh`)

All on a loaded machine (load average 60–280, the GPU shared with queue jobs): correctness only. cuda:1, under
`gpu1_long.lock`.

| run | image | frames in one life | accepted (every token) | frames == reference | tokens checked | input rows at the end |
|---|---|---|---|---|---|---|
| control of the recipe | `e8d9b910` | walk_7 1–20 | yes | 20/20 | 2,521,324,540 | 1,907,415 |
| smoke | version 2 `4c8a1b64` | mix7 1–20 | yes | 20/20 | 2,524,953,235 | 353,859 |
| **past the old end** | version 2 `4c8a1b64` | **mix7 1–6000** | **yes** | **5,999/6,000** (frame 5,486: the out-of-block pixel that version 3 removes, §3) | 578,028,229,695 | 628,455 |
| smoke | **`sl2` `8d49d0c2`** | mix7 1–20 | yes | 20/20 | 2,524,428,585 | 417,635 |
| **past the old end** | **`sl2` `8d49d0c2`** | **mix7 1–6000** | **yes** | **6,000/6,000** == `e8d9b910`'s frames | **577,855,363,365** | 692,231 (the reference VM's count) |
| the same as a queue job, cuda:0 | `sl2` `8d49d0c2` | mix7 1–6000 | yes | 6,000/6,000, the same stream `90a2ef4d…` | 577,855,363,365 | 692,231 |
| queue job, cuda:1 | **`sl3` `38c5c817`** | **mix7 1–6000** | **yes** | **6,000/6,000** == `e8d9b910`'s frames | 535,467,508,695 | 692,303 |
| **the longest** | **`sl2` `8d49d0c2`** | **god 1–21000** (10 minutes of play at 35 fps) | **yes** | **21,000/21,000** == the reference VM's frames of the same log (its first 6,001 == `e8d9b910`'s) | **1,814,992,841,410** | 865,527 |
| **the longest** | **`sl3` `38c5c817`** | **god 1–21000** | **yes** | **21,000/21,000** == the reference VM's frames (its first 6,001 == `e8d9b910`'s) | **1,695,394,825,915** | 865,609 |

`results/net_*.json`. The old images' life ends at frame 2,491–2,730; `e8d9b910`'s rows on the mix7 log pass
2,097,151 near frame 2,600 (ref).

What a new image needs before its first run (CPU, once, `net.sh mirror`): the drafter's compiled fast pass for the
program (gcc on ~250 generated files: 15–40 minutes on this box under load; without it the first worker builds it
silently inside the run, which looks like a hang — that is what the first smoke run did) and the program-prefix
cache (1.5 minutes).

## 7. Session length now

Budget per life: 2,097,151 − 415,389 = **1,681,762 bytes** at frame 0 (`sl2`; `sl3` 72 fewer). Spent on: 10 bytes
per idle frame, 12 with a key event, and each lump's length + 8 at its first real use — once per lump per life
(the zone never purged in any run here; a purge would make a lump cost its length again).

| | frames in one life | at 35 fps | source |
|---|---|---|---|
| `e8d9b910`, idle | 2,730 | 78 s | derived from ref (191,138 / 70) |
| `e8d9b910`, the soak's log / mix7 | 2,491 / ~2,600 | 71–74 s | net (r15live §11) / ref |
| version 2, the ported soak's key log (static screen after frame 243), 20,518 frames | 20,518 of 20,518 == the soak's frames; 745,341 rows used, 1,351,810 left | 9.8 min replayed | ref (`results/soakref_v2hdrword_sl2_20518.json`) |
| **`sl3`, god key log (play throughout: 593–1,000 distinct frames per 1,000)** | **70,000 (the whole log), not ended by the budget**: 1,342,839 rows used at frame 63,000 (754,312 left), 1,414,475 at frame 70,000 (682,676 left); 58,180 distinct frames | 33.3 min of play; the 30-minute mark (63,000) passed with 36 % of the region left | **ref** (`results/ref_sl3_god.json`) |
| `sl2` / `sl3`, idle from frame 0 | 168,176 | 80 min | derived (1,681,762 / 10) |
| `sl2` / `sl3`, in play, after the level's lumps are in | about 124,000 to the 131,072-byte margin, 137,000 to the last row | 59–65 min | derived: the ref run above continued at its last 10,000 frames' rate, 10.24 rows per frame |
| `sl2` and `sl3`, god key log through the network | **21,000 each** (stopped by the run's length, not the budget: 1.23M rows left) | 10 min of play replayed | **net** (§6) |

Live keys cost what replayed keys cost: a READ is 4 + the batch (2 idle, + 2 per key event), so 10–14 bytes per
frame against 81–89 measured on `e8d9b910` in live play (r15live §16.2). The live tools of r15live take the new
images through `LLMVM_IMG` / `LLMVM_PREFIX` / `LLMVM_CKPT`, with `LLMVM_INPUT_MARGIN=131072` (a session ends
cleanly when fewer bytes than that are left: one frame took 35,098 bytes of lumps in the gates). Run live on `sl2`:
only the wave-15 live-keys gate and its control (20–30 s sessions, §8; net). A live session of minutes on the new
images was not run; its length is *derived* from the budget above.

## 8. Gates: run, queued, not run

* **Run by hand (ref):** §5, both images, all equal.
* **Run by hand (net):** §6.
* **Unchanged code:** nothing under `src/` or `c4_min/minparam_frames/` that computes (evaluator, kernels, drafter,
  loop, tool, reference) is touched. Changed outside this folder: `live_play.py` (`INPUT_MARGIN` reads
  `LLMVM_INPUT_MARGIN`, default 12,288 as before) and three r15live scripts + the live gate (`LLMVM_IMG` /
  `LLMVM_PREFIX` / `LLMVM_CKPT`, default the old paths). `test_live_play.py`: PROVEN after the change (by hand).
* **Queued** (`submit16.py`, frozen copy `~/c4_runs/wave16_session_length/frozen_<commit>`; verdicts in
  `~/c4_runs/proof_queue/done/w16sl*.json`):
  * `w16sla-framegates-sl2`, `w16sla-framegates-sl3`: **PROVEN** (26/26, 26/26, 1,100/1,100, 1,100/1,100 each);
  * `w16sla-keys-cuda0-sl2` (wave 15's live-keys gate on `sl2`: a 20 s live session, its committed log replayed on the
    reference VM and through the non-live pipeline): **PROVEN** (39 frames, 79 key events; 39/39; 39/39);
  * `w16sla-keys-ctl-sl2` (its negative control, the drafter's batch 60 altered): **REFUTED as submitted — the control
    never fired**: under the load the session verified 42 frames in its 20 s, so batch 60 was never delivered and the
    session was (correctly) accepted. The gate reports "not caught" for a control that did not run; resubmitted as
    `w16slb-keys-ctl-sl2` with batch 12: **PROVEN** (the run refused at the tampered READ, the 12 frames before it equal);
  * `w16sla-net-sl2-mix6000` (cuda:0), `w16sla-net-sl3-mix6000` (cuda:1) — one life of 6,000 frames each through the
    network as queue jobs: the first submission (`w16sla-net-*`) ended **INCONCLUSIVE, "no result"**: its frozen copy had no key log
    (`*.bin` is git-ignored; the logs are now tracked). Resubmitted (frozen copy `frozen_48135a9fa`):
    **`w16slc-net-sl2-mix6000` PROVEN** (cuda:0: exact, 6,000/6,000, 577,855,363,365 tokens, stream `90a2ef4d630c734f` — the
    stream of the run by hand on cuda:1) and **`w16slc-net-sl3-mix6000` PROVEN** (cuda:1: exact, 6,000/6,000 ==
    `e8d9b910`'s frames, 535,467,508,695 tokens, stream `1fe34404b516df2f`). `results/net_sl{2,3}q_6000.json`.
* **Not run:** the netspeed gate set, loop controls and source-identity jobs — they gate evaluator / loop / kernel
  code and none changed; two GPUs on the new images; a live session longer than the gate's 20–30 s; the images on the fp64 /
  mixed networks; the ported Rust pipeline and the runtime packages on the new images (their 4,096-byte C-string
  limit is below the 64,000-char format).

## 9. Recycling: the ROCm branch's compaction, and what would make it network-checked

**Prior art (coordinator, 2026-12-25): branch `experiment/rocm-frame-verification` `818f96725`,
`analysis/doom_netspeed/long_reference.py --seeds`, `long_segment.py`, `long_report.py`;
`~/amd-netspeed-results/3821c706/LONG50.md`.** Read, not run, and not changed. It verified 50,000 frames of walk_7
on `ff751b71` in three lives (0–1,999, 2,000–25,999, 26,000–49,999). At each boundary the *host* takes the CPU
reference's state at the fd-0 READ, zeroes the input region, moves the outstanding READ answer to its start, stores
0 to the stubs' cursor word and sets the row count to data + pending; the GPU then verifies the next segment from
that seed. Its report requires every segment exact and every frame's hash and step offset equal to an uninterrupted
CPU replay; the two reloads took 34.8 s and 13.4 s.

*Is every dropped byte dead?* Yes for the runs it made, and here is what carries that:

* Only the stubs read the input region, and they read at `BASE + cursor` and upward: that is the stubs' code
  (`doom_frames.stubs`: RES, RD, FST address every read through the cursor word and only add to it) — static.
* Doom's own code never touches `[cursor word, 0xE00000)`: that is **not** a property of the program text (Doom
  computes addresses); it is the reference VM's guard (`frref.c guard_hit`: an LI / LC / SI / SC below the stubs with
  its address in the region is an error), evaluated on every step of the run. Its uninterrupted replay ran with the
  guard on and did not stop, so for those 50,000 frames no dropped byte was read. For another key trace it has to be
  run again; nothing proves it for all inputs.
* What in the machine state says *which* bytes are consumed: the cursor word alone. At the seed point one answer is
  delivered and not yet consumed (the READ's), which is why the tail is moved rather than dropped.

*What the result does and does not establish.* Each segment is a network-verified life of the machine it was seeded
with. The transitions are not: (a) the cursor reset and the moved bytes are host-written machine state — no
instruction made them and no token of any stream shows them; (b) the seeds come from the CPU reference, not from the
previous segment's network-derived end state (`fast_segments.py` compares `seam_out` with the next `seam_in`;
`long_report.py` compares frame hashes and step offsets, which the reset leaves unchanged, but not the memory); (c)
the three streams are not one stream — after a reset the stubs' address tokens differ from the uninterrupted run's,
so there is no digest of the whole. Its own write-up says the same in one line. With this campaign's rule ("no
host-computed values entering the machine other than genuine tool answers") the seeds are outside the rule.

*Can the transition be in-stream, with no reload?* Not with these weights. An input row's address is a function of
its position (`INIDX = (P − PIN − 1) mod 2^22`, §1); the rows live in the positions the prompt reserves, one byte
per position for the life of the context. A reset cursor makes the stubs read rows whose positions already hold the
old bytes. (Not examined beyond the code: whether an input-row token placed *in the stream* at a position congruent
to a reserved one mod 2^22 would act as a later store to the same address. The frame grammar, the role proofs and
every evaluator assume 35-token frames with input rows only in the prompt section, so that would be a new protocol
with its own proofs.)

*Can it be network-checked at a seam?* Yes, with a change of the translation and none of the weights:

1. **The program resets the cursor.** The stubs are base-ISA code of the translation, not weights. A rebase point is
   one more stub path: when the cursor passes a threshold at a request boundary, the stub stores 0 to the cursor word
   and makes one request that tells the host so. Both are ordinary steps: the network checks the store and the
   request frame like any token, and after the request nothing is outstanding (no tail to move).
2. **The host only omits.** The next context is seeded with the machine's memory *without* the input region's old
   rows, and the row count starts at the data length. No value is written that the machine did not write.
3. **The seam is checked as segment seams are:** the previous life's `seam_out` (network-derived memory words,
   registers, tool state) must equal the next life's `seam_in` on every word outside the dropped region.
4. **Deadness is a predicate on verified tokens.** The guard's condition (no non-stub memory access in the region)
   is a function of the token stream the network verified (each LI / LC / SI / SC address is the previous frame's
   AX or SP); the host evaluates it on the verified stream instead of trusting the reference's run of it.

Cost: new image hashes and reference streams (the stubs change), the loop's request handling and its gate set, and a
re-seed per rebase. The persistent pair's segment start is 2–3 s on this box (r15live §13); in a replay the drafter
is far ahead, so the next life can be seeded on the second GPU while the first finishes and the seam checked
afterwards (no visible gap); in live play the lead is 1–2 frames, so a rebase is a pause of about that re-seed.

**How the two combine.** They multiply. The compaction drops the level load as well, so after one a life starts
with only the data rows used: on `ff751b71` (70 bytes per frame) that is ~29,000 frames per life — its 24,000-frame
segments, a reload every 11–14 minutes; on `sl2` / `sl3` (10.24 bytes per frame in play) it would be
(2,097,151 − 35,344) / 10.24 ≈ **201,000 frames, 96 minutes per life** (derived, not run), and the first life
is 59–65 minutes without any reset (§7). So with these images the open problem shrinks from "a transition every
minute" (old images, no compaction) or "every 12 minutes" (old images, compaction) to "one per hour or more", and a
30-minute session needs none. `long_reference.py` hard-codes image `f`; pointed at `sl3` it would give the seeds for
such a test as it stands, with the caveats above. A larger region instead needs new weights (§1).

## 10. Quiet-window commands (no speed was measured here)

Preconditions: the proof queue frozen, no other GPU user; `net.sh mirror` done for both images (done for `sl2`;
done for `sl3` too — its first build failed in gcc under memory pressure and passed unchanged on the retry); branch `wave16-session-length`. Each run starts its own worker and stops it.

    cd analysis/doom_session_length; W=~/c4_runs/wave16_session_length; PY=~/.pyenv/versions/3.12.6/bin/python3
    export KEYS=$PWD/keys_god_70000.bin WANT=$PWD/results/ref_sl3_god.json PREFIX=$W/prefix_sl3_fp32.pkl PIN=1
    # one GPU, one life, replay: 6,000 frames (about 4 min at 25 fps), then 63,000 frames = 30 min at 35 fps
    CKDIR=$W/refck_sl3_god DEV=cuda:0 ./net.sh run $W/img/sl3.c4img sl3 6000
    CKDIR=$W/refck_sl3_god DEV=cuda:0 ./net.sh run $W/img/sl3.c4img sl3 63000
    # live keys, ONE 30-minute session in one life (r15live/chain.py; two GPUs, then one)
    cd ../doom_netspeed/r15live
    export LLMVM_IMG=$W/img/sl3.c4img LLMVM_PREFIX=$W/prefix_sl3_fp32.pkl LLMVM_CKPT=$W/refck_sl3_idle/frame00_read.pkl LLMVM_INPUT_MARGIN=131072
    $PY chain.py QW_two --minutes 30 --session-seconds 1800 --mode two --peer poisson:250:1
    $PY chain.py QW_one --minutes 30 --session-seconds 1800 --mode one --dev cuda:0 --peer poisson:250:1
    $PY chain_report.py ~/c4_runs/wave15_live_input/chains/QW_two; $PY chain_report.py ~/c4_runs/wave15_live_input/chains/QW_one

`fps` of a `net.sh` run: `verified_fps_frames_after_first` and `wall_s` in `results/net_<name>_<frames>.json`; the
two-GPU persistent pair on a long replay (`r14tw/runs15.sh soak`) takes the new images with `IMGDIR` pointing at a
folder where `sl2.c4img` / `sl3.c4img` are named `r2_e_o2.c4img` / `r3_o3.c4img` and `S` holding their prefix
caches and checkpoints under the old names — not tried here.

## 11. What is left

* Everything in "not run" of §8; the quiet-window numbers of §10.
* The worker's memory growth per job (r15live §16.2) was per job, not per frame; a 30-minute single life is one job.
  Not observed either way here: the 6,000-frame runs peaked at 2.0 GiB of GPU memory.
* A session that draws every sprite and texture of the WAD would spend up to 1.5M bytes on lumps and end early;
  E1M1 play here spent 299,014 bytes beyond 10 per frame in 70,000 frames of god-mode play (ref). Other levels: not measured (a level change loads its own lumps; the zone's
  purge at a level change would make re-used lumps cost again).
* Unbounded sessions: §9 (the checked rebase is a design; the host-side compaction of the ROCm branch is not rerun here).
* The 63,000-frame single life through the network (the reference VM has it, §7; the network has 21,000 per image): it is the
  second command of §10 — about 1.5–2 hours on the loaded box, so not started.
* Docs: a short draft section each in `DOOM_STEPS_OPT.md` (§10) and `FRAMES_DOOM_FAITHFUL.md` (§3.3); the feature matrix and TODO are not touched.
