# Session length of the fewer-steps Doom images (wave 16)

*[draft — AI-written, pending review]* Branch `wave16-session-length` (off `wave15-live-input` `61fb6034a`).
Every figure says where it comes from: **ref** = run on the frame reference VM (`frref`), **net** = through the
fp32 frame network (evaluator v14, every token checked), **derived** = arithmetic on measured figures.
Nothing here is a speed result: the machine was loaded (load average 30–60) for every run.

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
  code never touches the region). §9 sketches it. Not built: with the image change below one life is long enough,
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
of use (`R_InitSpriteLumps`, `R_GenerateLookup`, `R_PrecacheLevel`) call `__W_Reserve`: the same `Z_Malloc`
(size, tag, owner slot) or `Z_ChangeTag` as `W_CacheLumpNum`, but only the header bytes the caller uses are read
(8 of a sprite; 8 + 4·width of a patch, once per patch; nothing for the precache), into the block itself. The
block is marked unfilled in header word 5 (written 0 by `Z_Malloc`, read by nothing else); `W_CacheLumpNum` —
every real use goes through it, and round 3's inlined copy in `R_GetColumn` gets the same test — reads the lump
when it meets an unfilled block. A lump is therefore read **at most once, at its first real use**, and a lump
the session never draws is never read.

*Why the allocations are kept.* The first version (`lhdr` + `noprecache`: headers into a scratch buffer, no
precache) had the same budget but moved the zone's blocks (the zone is a bump allocator: an address is fixed by
the sizes allocated before it). Result (ref, `results/gate_lhdr*`): scripted 26/26, but **walk_7 1,098/1,100 and
combat_7 1,091/1,100**, each differing frame in single pixels (combat_7 frame 74: one pixel, 169 → 0) — vanilla's
out-of-block texel reads (DOOM_PORT_FIDELITY §5.2), whose value is whatever lies behind the lump. With `lres`
every block is where it was and those frames are equal again (§5). What can still differ from `e8d9b910` in
principle: an out-of-block read that lands in the *data* of a neighbouring lump that is reserved but not yet
read. None occurs in the gates.

## 4. The images

| image | recipe | sha256 | from |
|---|---|---|---|
| **sl2** | `e8d9b910`'s hot list with `fin1` after `finx`, + `lres`; c4opt 2 | `4c8a1b644c2246b12b887f860daf66466a80553ce7604aa7a6939b74dc17b819` | `e8d9b910` |
| **sl3** | `ff751b71`'s hot list with `fin1c=auto` in place of `finc=auto`, + `lres`; c4opt 3 | `603f0b1729b144e09818e15ce6754fcc2ed12af2fe2582e52650d0935b3e04f2` | `ff751b71` |

Files: `~/c4_runs/wave16_session_length/img/sl{2,3}.c4img` (+ sidecars); committed copies in `images/`. The
builder reproduces `e8d9b910` byte for byte without the new patches (checked). Rebuild:

    PY=~/.pyenv/versions/3.12.6/bin/python3; cd analysis/doom_session_length
    $PY build_sl.py --src ../doom_steps_opt/images/doom_fidelity.c --hot cmr4,finx,fin1,fdiv,fmul,planes,segclip,lres --opt 2 --out sl2.c4img
    $PY build_sl.py --src ../doom_steps_opt/images/doom_fidelity.c --opt 3 --out sl3.c4img \
        --hot cmr4,cmcache,span8,frot,col5,finx,fin1c=auto,fdiv,fmul,planes,planes2,segclip,seg3,mcpy4,gcol,lres

RESULTS_PLACEHOLDER
