# Doom on the frame networks, on the GPU, with the faithful E1M1 image

*[draft — AI-written, pending review]*

Branch `feat/frames-doom-faithful` (worktree `/home/alexlitz/c4_wt/frames-doom-faithful`, off
`minflop-canonical` `b2b252bc9`, with `minflop-canonical` merged at `412b01e49` for the GPU
evaluator's int64 key fix). Code: `c4_min/minparam_frames/{frref.c, frref.py, doom_gpu.py,
e1m1_faithful.py}`, `analysis/frames_e1m1/lean/build_lean.py --src`. Results:
`analysis/frames_doom_faithful/`.

Networks: the Doom variants of docs/FRAMES_DOOM.md (`build(io="tool", signed_divmod=True,
unbounded=True, fetch24=True, ext_io=True)`): fp64 `cc937c27`, fp32 `8b5d4fe1`, both with
**unbounded** positions and (D)+(Z) eviction (SELFSIM_L5B.md §5.2: the bounded fp64 build loses
memory words older than 2^34 − 24 rows; nothing here uses a bounded build). That variant is still
not approved by the owner (9-token entries, four opcode tokens, reserved input positions).

Evaluator: `gpu_frames2.GpuFrameRunner2` with the unbounded cache rules (as
`frames_selfhost_gpu.py`), one long causal chunk of ≤ 2.1M rows per pass, the reference stream as
the draft. Every row's argmax must equal the next reference token and the token after each chunk
is the network's own; a mismatch stops the run. The host answers tool requests from its own copy
of the memory the network's tokens wrote and the delivered bytes must equal the reference's; it
feeds them as input rows at the reserved positions. The fixed GPU (`cuda:1`, an RTX A5000) was
shared with another long run (L5b self-emulation) during every run below.

## 0. Short answer

| | result |
|---|---|
| native frame reference `frref` (C step loop; the Python tools answer requests) | == `doom_frames.Ref` on the **whole** title stream: 3,568,231,241 tokens, stream sha256 `1f0f57b5…`, memory digest `97df136f…` equal; ~1G tokens/s vs 7.0M tokens/s |
| title boot → HALT, fp64 `cc937c27`, GPU | **exact**: 3,568,231,241 tokens, 101,949,464 steps, HALT; stdout `f2a03561…`, title line `2e883404…`; stream hash `78623616…` == the reference's; decode 1,153 s (3.10M tok/s) + 200 s CPU prefill |
| title boot → HALT, fp32 `8b5d4fe1`, GPU | **exact**: same 3,568,231,241 tokens, HALT, stdout, title line and stream hash; decode 1,161 s (3.07M tok/s) + 149 s CPU prefill |
| faithful E1M1 frame reference (`doom_fidelity.c4img` `b0737433…`, frame translation) | **26/26 == fidelity_script26_ref.json**; frame 0 at step 233,531,774; frames 1–25: 14.78M–15.63M steps (mean 15.03M ≈ 526M tokens) |
| faithful E1M1 through the network on the GPU | (§3) |
| lean faithful image (out + mem + loop, compact translation; no `fix0`) | 26/26 scripted == faithful reference; walk_7 and combat_7 **1,100/1,100** each == refvm on the faithful image; **7.85M steps ≈ 275M tokens per frame** (scripted mean) |
| keyboard read through the network | (§5) |

## 1. Native frame reference (`frref.c`, `frref.py`)

The Python reference `doom_frames.Ref` runs at ~7M tokens/s; the GPU verifies at ~3M tokens/s, so
the earlier E1M1 GPU run spent ~30% of its wall time producing the draft. `frref.c` is the same
reference in C: the frames' ISA (signed DIV/MOD, PUTCHAR as an output frame), the same frame
tokens (`frame_local`), the same guards (Doom code never touches the reserved I/O region; shift
counts < 32). Requests are not executed in C: the loop stops before a request instruction and the
**same Python tool object** (`DoomTool`, `E1M1Tool`) runs it on a `Mem`-compatible view of the C
memory; the delivered bytes are written, then C emits the request frame. PUTCHAR bytes are drained
into the tool's stdout before every request, so stdout order is the reference's. Memory is a
2^32-byte `MAP_NORESERVE` mapping with a bitmap of written 64 KiB pages (= `Mem.pages`); `state()`
and `load()` use `Ref.state()`'s format, so checkpoints are interchangeable.

Gate (`python -m c4_min.minparam_frames.frref --gate --steps 101949464`,
`analysis/frames_doom_faithful/frref_gate_title_full.json`): the Python reference and `frref` over
the whole title stream, 3,568,231,241 tokens: equal stream sha256 (`1f0f57b5…`), equal registers,
equal memory digest at the end, HALT at step 101,949,464, stdout `f2a03561…`, title line
`2e883404…`. Python 533 s, C 15 s.

This is a test of the reference against the reference, not part of the network's verdict: the
network's tokens are compared with `frref`'s stream, which is gated equal to `doom_frames.Ref`.

## 2. Title boot → HALT on the GPU (`doom_gpu.py title`)

`python -m c4_min.minparam_frames.doom_gpu title --kind {fp64,fp32} --out DIR` (re-run resumes
from `DIR/ckpt.pkl`: the GPU caches, positions, reference and host state, the hash chain; written
every 20 min). Prefill of the 7,800,356-row prompt on the CPU `EvictBatchRunner` (as `doom_run`),
then the caches are loaded into the GPU runner. Stream hash: sha256 chain over 2^20-token blocks of
u16 local ids; `doom_gpu title-refhash` computes the same hash from the reference alone.

| | fp64 `cc937c27` | fp32 `8b5d4fe1` |
|---|---|---|
| tokens verified, every one == reference | **3,568,231,241** (101,949,464 steps), HALT | **3,568,231,241** (101,949,464 steps), HALT |
| stdout sha256 / title line | `f2a03561…` / `2e883404…` (== c4vm32) | `f2a03561…` / `2e883404…` |
| stream hash | `78623616…` == reference stream hash | `78623616…` |
| requests / mid-run input rows | 1,456 / 1,015,546 | 1,456 / 1,015,546 |
| decode wall / rate | 1,153 s / **3.10M tokens/s** (88.5K steps/s) | 1,161 s / **3.07M tokens/s** (87.8K steps/s) |
| time split | GPU 899 s, host token processing 190 s, draft (frref) 61 s | GPU 852 s, host 225 s, draft 81 s |
| CPU prefill | 200 s | 149 s |
| live cache rows at HALT | 2,909,342 | 2,909,342 |
| peak GPU memory | 14.5 GiB (chunk 2.1M rows) | 12.6 GiB |

The CPU runs of the same builds (`~/c4_runs/frames_doom/{fp64,fp32}`, docs/FRAMES_DOOM.md §7)
are left running as the independent check; at the time of writing they were at ~1.0–1.1G tokens
after 14 h.

Results: `analysis/frames_doom_faithful/title_{fp64,fp32}_gpu.json` (+ `_log.jsonl`).

## 3. Faithful E1M1 on the frame network

### 3.1 Wiring (`e1m1_faithful.py`)

Same wiring as the old image (FRAMES_E1M1_MOE.md §1): `doom_frames.prepare` (ABI translation +
result stubs, stubs' cursor word at 0xBFFFFC), `E1M1Tool` (the keys-mode host rule: batch 0
pending at boot; each completed frame line owes the next batch; an fd-0 READ takes up to n pending
bytes, then appends the owed batches; frames hashed from the host's own stdout). The batches come
from the fidelity agent's key files (`analysis/doom_fidelity/results/keys_*.bin`; a missing batch
is `ff 00`, as refvm's `KeyHost`); `keys_script.bin` equals `doom_e1m1.batch_for_frame` for every
batch it holds (0–63). Image `doom_fidelity.c4img` (sha256 `b0737433…`, 580,533 instructions):
same data base and stack top as the old image; translation 903,094 frame instructions, sha256
`1a1d9b0a…`.

### 3.2 Frame reference

`python -m c4_min.minparam_frames.e1m1_faithful ref --frames 26 --keys script --out
analysis/frames_doom_faithful/reference_script26.json` (17 s):

* **26/26 frames == `fidelity_script26_ref.json`** (the reference VM's hashes, which equal native
  linuxdoom-1.10; frame 0 `e956fd00…`).
* frame 0 detected at step 233,531,774 (8.17G tokens); frames 1–25 take 14.78M–15.63M steps,
  mean 15.03M ≈ **526M tokens per frame** (old image: 19.1M steps ≈ 668M tokens).
* requests 1,759; input rows 1,910,299 by frame 25.

### 3.3 Reserved input positions

The faithful image uses 1,901,925 input rows by frame 0 (35,168 data rows + the level load's WAD
reads) and 1,910,299 by frame 25, of 2^21 − 1 = 2,097,151 reserved. After the level load a frame
costs 6 rows (the fd-0 read: 4-byte result + the 2-byte batch `ff 00`), 8 with a key event, and
4,110 when Doom caches a lump on demand (frames 9 and 16 of the script). On the two 1,100-frame
traces the run is at 1,916,789 (walk_7) and 1,917,161 (combat_7) rows after 1,100 frames: ~14
rows per frame on average after frame 25. *Derived*: the remaining ~180K rows last on the order of
10^4 frames of such play; a burst of on-demand lump loads (new textures, sprites, sounds — e.g. a
new area of the map) costs ~4K rows each and is what would end it first. The limit is the fp32
build's 2^21 input-row index; consumed input rows are not evicted.

### 3.4 Through the network on the GPU

(§ to be filled.)

## 4. Lean faithful image

`analysis/frames_e1m1/lean/build_lean.py` gained `--src`: the lean patches applied to the
fidelity-patched source (`fidelity_patches.py` on the committed port source; the build with no
patches reproduces `b0737433…` byte for byte). Patches as in FRAMES_E1M1_MOE.md §3 — `out`
(word-wise planar hex line, one printf per frame), `mem` (word-wise memcpy/memmove/memset), `loop`
(pixel loops of R_DrawColumn / R_DrawSpan) and the compact translation — **without `fix0`** (the
faithful image keeps vanilla's deathmatch-only key cards, `spawnplayer_cards`). All anchors applied
once to the faithful source.

| variant | image sha256 | frame instr. | frame 0 at step | steps / frame (scripted 1–25: mean, min–max) | tokens / frame (mean) |
|---|---|---|---|---|---|
| faithful | `b0737433` | 903,094 | 233,531,774 | 15.03M (14.78–15.63M) | 526M |
| faithful, compact translation | `b0737433` | 580,869 | 164,462,692 | 10.33M (10.16–10.77M) | 362M |
| out | `4b6d5dc9` | 903,251 | 230,987,989 | 12.48M (12.24–13.09M) | 437M |
| mem | `9e8efb21` | 903,262 | 192,768,489 | 14.62M (14.44–14.90M) | 512M |
| loop | `4fd89d7c` | 903,084 | 233,077,058 | 14.57M (14.33–15.18M) | 510M |
| out + mem + loop | `17efb14b` | 903,409 | 189,769,988 | 11.62M (11.44–11.89M) | 407M |
| **out + mem + loop, compact** | `17efb14b` | 581,080 | 133,262,942 | **7.85M (7.72–8.03M)** | **275M** |

Every row: 26/26 scripted frames == `fidelity_script26_ref.json` (`analysis/frames_doom_faithful/lean/ref_*.json`).

Long traces (`trace_*.json`): the fidelity agent's key logs walk_7 and combat_7, 1,100 frames
each (the logs cover batches 0–1,099), compared with refvm (the fidelity agent's reference VM,
c4vm32 semantics) on the faithful image:

| trace | faithful frame translation | lean (out+mem+loop, compact) | steps/frame mean faithful → lean |
|---|---|---|---|
| walk_7 | **1,100/1,100** | **1,100/1,100** | 11.59M → 5.70M |
| combat_7 | **1,100/1,100** | **1,100/1,100** | 12.14M → 6.06M |

So the lean image's frames equal the faithful image's (which equal native linuxdoom on these traces
apart from the UB-only frames classified in DOOM_PORT_FIDELITY.md §5.2; the fidelity agent showed
those pixels are heap-shift invariant, and they are equal here too). Through the network: §3.4.

## 5. A keyboard read through the network

In the faithful run of §3.4 every frame is detected at an fd-0 READ: the network emits the request
frame (`TOOL_CALL`), the host reads the call's arguments from the memory the network's tokens
wrote, takes the bytes by the keys-mode rule, and feeds `result word + bytes` as input rows at
the next reserved positions; the result stub (`RD`) then copies them into Doom's buffer through
the network's own LI/SI frames. The reads at frames 1–7 deliver the idle batch
`02000000 ff00`. The read that detects frame 8 (token 4,209,093,455 after the seed, step
353,791,588) delivers **`04000000 00ae ff00`** — 4 bytes, a key-down of RIGHT (0xae) and the end
marker, the script's batch 8 — and frame 9, the first frame rendered after it, equals native
linuxdoom (`fidelity_script26_ref.json`). The delivered bytes are also checked equal to the
reference's at every request. Later reads deliver the other scripted events (key-up RIGHT at
batch 12, UP, LEFT, FIRE); their frames are in §3.4.

## 6. What remains

(§ to be filled.)
