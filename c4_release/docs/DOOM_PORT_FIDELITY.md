# E1M1 Doom port fidelity: a faithful image, checked against native linuxdoom

*[draft — AI-written, pending review]*

Branch `fix/doom-port-fidelity`. Files: `c4_release/analysis/doom_fidelity/`.

## 1. Answer

The E1M1 port behind the committed image `doom_interactive_level32.c4img` was far from original
Doom, and not only through the signedness class audited in DOOM_MIRROR_DRAFT.md §15.3.

On the committed image's first frame, 26,424 pixels differ from a native gcc build of
linuxdoom-1.10 given the same input. The visible differences:
- floors and ceilings drawn as horizontal stripes;
- wall textures with no vertical step;
- no world sprites at all;
- a status bar without % signs or ARMS digits;
- all three key cards shown;
- French messages.

A new program image, **`doom_fidelity.c4img`**, fixes this:
- sha256 `b0737433e832fcfd469412374dfcc4fb2c6e27d6105cd75b2e941fc85560b43a`;
- 580,533 instructions;
- built from the committed port source by 38 exact-anchor patches (§3).

The committed image and its hashes are untouched and remain the reference configuration.

On the reference VM, the new image produces the **same frames as native Doom**:
- 26/26 scripted frames;
- every frame of every key trace (3,000 frames each), except frames whose only differing pixels
  are reads of memory outside a cached lump. Those are undefined behaviour in vanilla, and their
  value depends on the allocator (§5.2).
- No frame differs for any other reason (§5).

All 26 committed scripted frames change. Native frame 0 is `e956fd00…`. The committed frame 0
was `615cc11b…`.

**Proposal (not applied):** make `doom_fidelity.c4img` the canonical E1M1 image. That means:
- regenerating the reference hashes from `results/fidelity_script26_ref.json`;
- rerunning the realtime agent's gates on it.

The interface is the same as the committed image's: same syscalls, same frame output, same host
input rule. That proposal is the owner's decision.

## 2. The native reference

`native/build_native.sh` builds id Software's linuxdoom-1.10 with gcc:
- source: the copy in c4_doom byod-build, `id_port/linuxdoom-1.10`;
- flags: `-m32 -O1 -fwrapv -fno-strict-aliasing -msse2 -mfpmath=sse`.

Only the harness differs from vanilla (`native/patch_vanilla.py`; each patch asserted to apply
once). These are the same choices the port's `assemble_interactive.py` makes:
- `singletics = true`;
- no title→level melt wipe;
- boot straight into E1M1 with `G_InitNew(startskill,1,1)`;
- `I_GetTime` returns 0. The port's fake clock reads 0 tics for the whole run. With singletics
  this only keeps NetUpdate a no-op, which the port's NetUpdate stub also is.
- `sprnames[NUMSPRITES+1]`: vanilla's initializer has a NULL past the declared size.

The headless `native/i_video.c` shim does two things:
- It prints `screens[0]` as a hex line per frame, the port's format.
- It runs the port's `I_PumpInput` on an emulated fd-0 read that follows doom_rt's keys-mode
  host rule, exactly:
  - batch 0 is pending at boot;
  - each completed frame k owes batch k;
  - a read takes up to 512 pending bytes, then appends the owed batches;
  - missing batches are `ff 00`.

Sound and net are no-op shims (from the byod gcc reference).

Checks:
- **Determinism:** with ASLR off, two runs give identical hashes (scripted; combat and bot_g1 at
  3,000 frames, §5).
- **Consistency:** the native frame 0 equals the earlier gcc E1M1 frame in
  `c4_doom/.wt-byod/id_port/run_ref/e1m1_ref_frame_hex.txt` (`e956fd00…`).

Inputs, in `results/keys_*.bin`:
- the 26-frame scripted input (`batch_for_frame`);
- the realtime agent's committed input logs: walk:7, combat:7, turns:7, idle, combat:11 (soak);
- the reactive-bot trace bot_g1 (§5.4);
- a cheat-entry test ("iddqd", "idkfa", walk, fire).

## 3. What was wrong, and the patches

`fidelity_patches.py` is applied to `interactive_full/doom_interactive.c`. That is the source
which `build_interactive_image.py` turns into the committed image byte for byte: we rebuilt it
and it reproduces sha256 `34e412e3…`.

Every patch is an exact-text replacement with an asserted occurrence count, or a small
transform. Each names the vanilla code it restores. `--list` prints them.

| class | patches | effect on the committed image |
|---|---|---|
| static-init order | `init_order` | `finecosine = &finesine[2048]` ran before `finesine` was allocated, so every cosine read was garbage (flats as stripes) |
| `&g` of a struct global lowered to `malloc` | `addr_of_struct_global` (25 globals, found mechanically) | sorted-sprite list head: **no sprite drawn**; status-bar widgets overlapped; `trace`/`strace` divlines (shooting, sight) |
| unsigned arithmetic, pointer differences (§4) | `rsegs_iscale`, `angle_shift_mask`, `ucmp_*` (9), `sprite_rot`, `slopediv`, `ptrdiff_struct`, `sight_sector_index`, `pmap_unsigned`, `helpers` | `0xffffffff/x` = 0 (no wall texture step); signed ANG compares; rot −4..−1; out-of-arena angle reads |
| hand-written stand-ins | `pmap_vanilla` (transpiled vanilla p_map.c from the byod link), `hulib` (hand port of hu_lib.c), `no_inline_fire`, `no_dbg_emit` | see below |
| transpiler defects | `st_facestride`, `drawsprite_clip`, `sprclip_copy`, `rvalue_struct_assign`, `for_under_if`, `spawnplayer_cards`, `st_arms_row`, `cheats`, `ierror_varargs` | see below |
| function-local `static` dropped | `static_display`, `static_stface`, `static_largeammo`, `fs_init` | D_Display refilled the border every frame; face state reset every tic; `&largeammo` pointed into a dead stack frame |
| strings | `english`, `strings`, `backspace_escape` | see below |
| heap | `heap_once` | see below |

**Hand-written stand-ins** (replaced by `pmap_vanilla`, `hulib`, `no_inline_fire`, `no_dbg_emit`):
- p_map.c had a simplified collision engine:
  - no pickups;
  - no missile impact or skull slam;
  - no dropoff check;
  - no walk-over line specials;
  - `P_UseLines`, `P_ChangeSector`, `P_RadiusAttack` and `P_TeleportMove` stubbed.
- hu_lib.c was 13 `return 0` stubs, so no message was ever shown.
- A second pistol shot was fired 4 tics early on every fire press.
- A debug line was printed every tic.

**Transpiler defects:**
- `#define ST_FACESTRIDE \` expanded to `(\)`, which the compiler reads as 0. So `faces[]` was
  `malloc(0)` and the pain and dead faces were wrong.
- R_DrawSprite stored clip-array ADDRESSES, not values.
- Only ¼ of the clip arrays was copied (`2*n` bytes into 8-byte ints).
- `(p+k) = (q+k)` struct copies left the stack unbalanced: the caller's bp was overwritten, giving
  a wild pc on the first item pickup.
- Three `if (c) for (...)` lowered with the loop unconditional. This is the key-card bug.
- `arms[i]` of a 2-D array was read as a single element.
- Cheat sequences were read with an int-typed deref and stepped by 1 byte.
- `I_Error` with extra arguments used its last argument as the format.
- c4 scales a pointer difference only when both operands are pointer-typed; `int - int*` is a
  byte count. Four transpiler-written or assemble-patched differences divided a byte count by a
  word count. One of them is P_CheckSight's sector index: assemble_interactive 5h.26 wrote it, so
  every reject-matrix lookup read a wrong bit. The bot_g1 trace found it at frame 634: a barrel
  blast that damages the player in native did nothing in the port. A scan of every
  `(x - array) / N` in the port found no other case.

**Strings:**
- The French `dstrings` branch was compiled. 169 literals are replaced, by macro, from `gcc -E` of
  the vanilla headers.
- The transpiler's macro pass ran inside string literals: "Setting up heads up display" became
  "Setting 0 heads 0 display". 29 literals are restored, each checked against the enumerator
  value.
- The compiler has no `\x` escape.

**Heap:**
- Local arrays and statics were lowered to `malloc` on every call, with a no-op `free`.
- Vanilla's own memory still goes through the zone, which the port kept.

The P_SpawnPlayer question (`fix0`): vanilla gives the cards only in deathmatch, and native shows
no keys. `fix0` (i = 0, all keys) is therefore not kept. `spawnplayer_cards` restores vanilla.

## 4. The audit (mechanical)

`audit/unsigned_audit.py` preprocesses every vanilla game/renderer module (all `*.c` except the
`i_*` platform files) with `gcc -E` (-m32 sizes) and parses it with pycparser. A small C type
checker covers:
- typedefs, struct fields, scopes;
- integer promotions and the usual arithmetic conversions;
- C90 literal types (hex ≥ 2³¹ is `unsigned`).

It records every operation whose result depends on an operand being unsigned:
- `>>`, `>>=`;
- `/ %`;
- `< > <= >=`;
- array index;
- casts;
- reads of `byte`/`unsigned short` lvalues (the port's char load sign-extends);
- struct-pointer differences. C divides these by the struct size; the port's `int*` difference
  counts words.

Each site is mapped to the port by function and token overlap. The table is in
`audit/sites.tsv` / `sites.json`, with vanilla line, committed-port line and fidelity-port line.
`audit/classify_sites.py` gives every site a status. 420 sites in total:

| status | sites | meaning |
|---|---|---|
| fixed:<patch> | 94 | changed by the named patch (16 patches) |
| idiom | 77 | the port line already used the mask / sign-flip / scaled difference |
| range:<reason> | 99 | signed and unsigned agree on every value the operands can take; the reason is recorded per site |
| word-storage | 83 | a u8 value held in a word slot in the port (struct field or variable): no char load |
| unreached | 66 | the function never ran in any validation run (§5); listed, not patched |
| replaced | 1 | the port's wad_reader returns the index directly |
| open | **0** | |

**Reachability** comes from instruction coverage of the fidelity image over all validation runs
(`results/reached_functions.json`). It is not a proof that these paths are dead in other play.

The **other defect classes** found here were each searched for mechanically over the whole port:
- `&` of malloc-lowered globals: 25 sites, all fixed.
- Cross-module static-init dependencies: 1.
- Mis-expanded `\` macros: 5 sites.
- Assignments to an rvalue: 3.
- Braceless `for` under `if`: 3 in reached code, plus unreached am_map/wi_stuff/f_wipe nests.
- Escaping `&local`: 1 (`largeammo`).
- `memcpy` sizes assuming 2-byte shorts: 2.
- Altered string literals: all.
- Per-call mallocs in reached functions: all.

## 5. Validation

All runs use the reference VM: a copy of the realtime agent's refvm (`refvm_dump/`, c4draft plus
the keys host rule). The copy adds raw-frame dumps and log-only debug probes: an
uninitialised-stack-read detector, a crash ring buffer, coverage and a malloc call-site trace.

`tools/classify.py` compares the image with native frame by frame. For every differing frame it
checks whether all differing pixels are UB pixels (§5.2).

### 5.1 Frames vs native (fidelity image `b0737433…`)

Log: `results/validation_log.txt`; per-trace JSON: `results/classify_*.json`. Native runs with
ASLR off (`setarch -R`). Vanilla's out-of-block reads (§5.2) otherwise read different bytes from
run to run.

| input | frames | equal | UB-only | other |
|---|---|---|---|---|
| scripted (26 committed-input frames) | 26 | **26** | 0 | 0 |
| walk:7 | 3,000 | 2,948 | 52 | **0** |
| combat:7 | 3,000 | 2,991 | 9 | **0** |
| turns:7 | 3,000 | **3,000** | 0 | 0 |
| idle | 3,000 | **3,000** | 0 | 0 |
| combat:11 (soak log) | 3,000 | 2,990 | 10 | **0** |
| bot_g1 (reactive bot) | 3,000 | 2,984 | 16 | **0** |
| cheat test (iddqd, idkfa) | 60 | 58 | 2 | 0 |

The key logs cover batches 0–1,099. Later frames get the idle batch.

| gate | result |
|---|---|
| heap shift +512 B / +64 KiB (combat:7, combat:11, bot_g1, walk:7; 3,000 frames each) | 8/8 runs: all 3,000 frames identical to the unshifted image |
| rebuild of the image (shift 0) | byte-identical |
| native determinism, two runs (combat:7, bot_g1) | 3,000/3,000 equal each |
| uninitialised stack reads (refvm `FID_UNINIT`, 1,100 frames, combat:7 and bot_g1) | 0 |
| I_Error during any run | none |

### 5.2 The remaining differing frames: vanilla undefined behaviour

`R_DrawColumn` reads `dc_source[(frac>>16)&127]`. At a sprite's or texture column's edge the
index wraps (for example frac = −24 reads byte 127). The byte read then lies past the end of the
cached patch lump or composite texture block.

Its value is whatever the zone allocator placed there. The port's allocator and lump cache differ
from vanilla's, so no port can reproduce these pixels without reproducing vanilla's heap layout.

`native/build_ubcheck.sh` builds a log-only probe of the native build. For every texel read
outside its block, it records the frame and pixel. A frame counts as "UB-only" when every
differing pixel is such a pixel; otherwise it is "other".

The isolated 1-pixel differences (walk, combat, soak, cheat test, bot_g1) are all UB-only. They
do not propagate: they are pixels, not game state.

### 5.3 Heap: growth and layout invariance

- **Growth.** A malloc call-site trace (refvm `FID_JSRTRACE`) on combat:11 between frames 100 and
  1,100:
  - 993 B/frame before `heap_once`; 60% of it was P_CrossSubsector's divline;
  - **0 B/frame after.**
  - The committed image grew about 2.47 KB/frame on the same input (realtime agent,
    DOOM_MIRROR_DRAFT §16). Most of that is the per-tic debug line, removed by `no_dbg_emit`.
- **Heap-shift invariance.** `tools/build_variant.py` rebuilds the image with the heap base moved
  by 512 B and by 64 KiB. Frames are identical to the unshifted image on combat:7, combat:11,
  bot_g1 and walk:7 at 3,000 frames (table above). The committed image was not invariant
  (realtime agent: frames 598/633 move under a 512-byte shift). Likely causes, inferred and not
  bisected: the clip-address and quarter-copy bugs, and the wild angle reads.
- **Uninitialised stack reads.** On the fidelity image the refvm detector (`FID_UNINIT`, --no-fuse)
  reports none over 1,100 frames each of combat:7 and bot_g1. On the committed image it reports 3
  in the first 3 frames, including P_SpawnPlayer's `i`.

### 5.4 The reactive-bot trace (bot_g1)

On the angle-patched committed image this input ends in `I_Error` after frame 87, called from
R_DrawColumn's RANGECHECK. The message is garbage because of the I_Error varargs defect. On the
committed image the same input reads outside the arena.

On the fidelity image it runs 3,000 frames with no I_Error, and its frames equal native apart from
16 UB-only frames. The trace also found `sight_sector_index` (§3): the build before that patch
diverged at frame 634. The varargs defect is fixed by `ierror_varargs`: 49 calls are routed
to arity-matched `I_Error1/2/3`.

### 5.5 The faithful image on the three runtime packages, under each package's own sound verifier (wave 8, 2026-12-18/19)

*[draft — AI-written, pending review]* Branch `wave8-runtime-mixed-selfhost-l5b-doom`. Driver
`analysis/runtime_w8/faithful_doom.py`; results in `analysis/runtime_w8/results/faithful_e1m1_*.json`.

**What runs.** `analysis/speculation_all/doom/e1m1_verify.py`, from boot. This is the package verifier, not the
ported realtime pipeline. Its lanes call the package's own `step()` on the signed-divide-translated stream,
under checks C0–C6 with full-memory seams. I/O runs per lane through the serial boundary code. The host
input rule is part of the checked seam state. The draft is the plain-bytes reference and is untrusted.

The only changes are opt-in environment overrides in `c4_min/doom_indefinite/common.py`:
* `C4_DOOM_IMG` / `C4_DOOM_REF_JSON` select this image and its reference;
* `C4_DOOM_KEYS` selects a recorded key file.

With them unset, the committed image and its reference are used, as before. Every verified frame's sha256
is compared with `results/fidelity_script26_ref.json` (scripted input), or with the walk_7 reference
`analysis/runtime_w8/results/walk7_ref121.json`. That file comes from `e1m1_faithful ref --keys walk_7
--frames 121`; its frames 1–80 equal the fp32 frame network's walk_7 run. The first UB-only walk_7 frame
is 1,049, so these frames equal native. The combat_7 reference is the frame-network agent's
`reference_combat7_201.json` (`e1m1_faithful ref`, the refvm-equal reference). It equals native linuxdoom on frames 0–200
except frame 74, which is UB-only: one pixel reads memory outside a cached lump (§5.2, `classify_combat_7.json`). On
that frame the package equals the refvm reference, not native. The wave-8b runs are resumable (`--ckpt-dir`,
quiescent verified checkpoints every 30 min, `analysis/runtime_w8/ckpt.py`). None needed a resume; the checkpoint
drains show up as single slower frames.

| package (lanes) | input | steps, all accepted | frames == reference | wall | accepted steps/s | s per frame after frame 0 | verified fps *(derived: 1 / mean s per frame)* | queue (TEST) |
|---|---|---|---|---|---|---|---|---|
| llmvm-fp64 `c4-vm-minflop` (`Fp64WholeFullISAVM`) | scripted | 602,521,600 | **26/26** (frames 0–25) | 3,131 s | 192,423 | 76.1–84.6 (mean 79.0) | 0.0127 | `w8rt-faithful-e1m1-fp64` PASS |
| llmvm-fp64 | walk_7 key trace | 1,946,675,200 | **121/121** (frames 0–120) | 9,899 s | 196,653 | 63.4–80.5 (mean 73.2) | 0.0137 | `w8rt-faithful-walk7-fp64` PASS |
| llmvm-mixed `c4-vm-minflop-mixed` (`MixedFullISAVM`) | scripted | 602,521,600 | **26/26** | 14,164 s | 42,539 | 343.2–366.5 (mean 353.5) | 0.00283 | `w8rt-faithful-e1m1-mixed` PASS |
| llmvm-fp32 `c4-vm-minflop-fp32` (`Fp32LimbFullISAVM`) | scripted | 602,521,600 | **26/26** | 23,260 s | 25,904 | 563.6–618.4 (mean 580.8) | 0.00172 | `w8rt-faithful-e1m1-fp32` PASS |
| llmvm-fp64 | combat_7 key trace (wave 8b) | 2,934,988,800 | **201/201** (frames 0–200) == `analysis/frames_doom_faithful/reference_combat7_201.json` | 15,595 s | 188,198 | 63.5–88.9 (mean 72.0) | 0.0139 | `w8rt-faithful-combat7-fp64` PASS |
| llmvm-mixed | walk_7 key trace (wave 8b) | 1,946,675,200 | **121/121** (frames 0–120) | 46,249 s | 42,091 | 286–418, one 697 s frame with a checkpoint drain (mean 339.8) | 0.00294 | `w8rt-faithful-walk7-mixed` PASS |
| llmvm-fp32 | walk_7 key trace (wave 8b) | 1,946,675,200 | **121/121** (frames 0–120) | 75,439 s | 25,805 | 479–975, the slow ones with checkpoint drains (mean 554.3) | 0.00180 | `w8rt-faithful-walk7-fp32` PASS |

Setup: 3 verifier workers + the draft process, CPU, B = 256, K = 200, on a shared box. Frame 0 is verified
at 226,099,200 steps (translated stream).

**What verifies what.** These rows verify the **runtime packages' step code**: state-vector cells, CAM
write log, host I/O boundary. They are not "verified by the network". That phrase is reserved for the token
computation of TESTING_CHECKLIST.md: the frame networks, `FRAMES_DOOM_FAITHFUL.md`, faithful frames 1–25 at
0.0067 (fp64 F) and 0.0092 (fp32 F) verified fps. They are also not the ported realtime pipeline
(DOOM_MIRROR_DRAFT §19, 63.92 fps). That pipeline is a Rust/CUDA port of the fp64 step, equal to the package
by battery.

### 5.6 Fewer steps per frame, same frames (wave 8, 2026-12-19)

*[draft — AI-written, pending review]* Branch `wave8-doom-steps-opt`, `DOOM_STEPS_OPT.md`.

Images built from this section's fidelity source:
* through the opt-in base-ISA bytecode optimizer (`src/c4opt.py`);
* and/or with plain-C rewrites of the hottest loops, on top of the lean patches.

None of these images is canonical. Frame gates on the frame reference, results in
`analysis/doom_steps_opt/results/`:
* scripted frames 0–25 == native: 26/26;
* walk_7 and combat_7 frames 0–1099 == the faithful image's: 1,100/1,100 each.

| image | steps/frame, scripted (compact / full translation) |
|---|---|
| faithful `b0737433` | 10.33M / 15.03M |
| faithful + optimizer `0ec030bd` (no source change) | 9.40M / 13.82M |
| lean + rewrites + optimizer `dd7124e4` (round 1) | 5.52M / 8.36M |
| round 2 `e8d9b910` (word-hex frame line, rotated colormap, FixedMul, visplanes, seg loop; branch `wave8-doom-steps-opt2`, DOOM_STEPS_OPT.md §8) | 3.64M / 5.38M |
| **round 3 `ff751b71`** (×8 spans with rotated flat copies, column / seg-loop / visplane / memcpy / R_GetColumn rewrites, constant-address frame-line arguments, c4opt level 3; branch `wave8-doom-steps-opt3`, DOOM_STEPS_OPT.md §9) | **3.26M / 4.81M** (walk_7 2.34M, combat_7 2.52M) |

Round 2's frame line is a different *format* (printf `%08x` per framebuffer word instead of hex planes): the line is
still 128,000 hex chars, but the host decodes it with an opt-in word-hex decoder (`--wordhex`,
`LLMVM_DOOM_WORDHEX=1`, `REFVM_WORDHEX=1`, `C4_DOOM_FRAME_FMT=word`). The frame bytes and their hashes are the
same; the same gates pass (26/26 scripted == native in both translations, walk_7 / combat_7 1,100/1,100).
Round 3 keeps that frame line and passes the same gates; it also writes into finx's unused hex-plane buffers
(rotated flat copies) without changing the heap layout. *[draft — AI-written, pending review]*

## 6. What remains, and why

- **UB pixels** (§5.2). This is vanilla behaviour that depends on vanilla's heap layout. It is
  classified, not fixed.
- **Not exercised and still not vanilla:**
  - the intermission: wi_stuff.c is excluded, and `WI_Drawer/WI_Start/WI_Ticker` are
    `return 0` stubs;
  - automap line clipping: the `DOOUTCODE`/`PUTDOT` macros became `return 0` stubs;
  - `G_DoVictory` (Doom II);
  - netgame (`NetUpdate`/`GetPackets` stubs, the chat paths);
  - demos and savegames: the port's stdio is inert.
  None of these runs in E1M1 play before the exit switch. Reaching the intermission would need a
  port of wi_stuff.c.
- **Audit statuses** `range:` and `word-storage` rest on the stated reasons; they were not proved
  per site. 66 sites sit in unreached functions.
- **Sound** has no audio device in either build. Its fixes (`ucmp_sound`, the S_AdjustSoundParams
  shift) are invisible in frames.

## 7. Rerun

```
cd c4_release/analysis/doom_fidelity
native/build_native.sh && native/build_ubcheck.sh          # /tmp/doom_fid_native/
GCCLIB=$(dirname "$(ls /usr/lib/gcc/*/*/libgcc_s.so | tail -1)")
(cd refvm_dump && CARGO_TARGET_DIR=/tmp/fid_refvm_target RUSTFLAGS="-L $GCCLIB" cargo build --release)
./build_fidelity_image.sh                                    # -> doom_fidelity.c4img (sha above)
tools/validate_all.sh doom_fidelity.c4img                    # -> results/validation_log.txt
python3 audit/unsigned_audit.py <linuxdoom-1.10> /tmp/doom_fidelity.c /tmp/a.json
python3 audit/classify_sites.py /tmp/a.json results/reached_functions.json audit/sites.json
```
