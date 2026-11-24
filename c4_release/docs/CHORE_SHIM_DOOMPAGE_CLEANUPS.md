# Chore: shim wrap fix, honest Doom page, census import, memory wording (2026-11-24)

*[draft — AI-written, pending review]*

Branch `chore/shim-doompage-cleanups` (off `minflop-canonical` at `cb88034c`). Nothing was
pushed to GitHub or Hugging Face. The in-flight continuous fp64 Doom run
(`.claude/worktrees/doom-minparam`, `run_machine_bc`, `~/c4_runs/doom_fp64_continuous/`) was not
touched; its checkpoint file was only *copied* to seed the regression window below.

## 1. Byte-memory shim: 2^32 wrap fix installed

- `c4_min/doom_minparam/bytecam.py`: `ByteCells._refresh(lo, hi)` now refreshes cells
  `(lo + i) mod 2^32` for i = 0..hi−lo (was an integer range clipped at 0 — defect D1). Both
  `bulk_load_pages` (fp64 `ByteCoherentCAM`, fp32 `HalfLimbByteCoherentCAM`) build the wrapped
  windows (was clipped at 0 — defect D2). `check_invariant` checks the wrapped window too.
  This is the modular range proven by `bytemem-z3-logic` (Z3, full domain) and
  `bytemem-shim-wrapfix` (exhaustive, ≤ 3 stores at 2^32−4..3).
- `bytecam_wrapfix.py` is now an alias (`ByteCellsWrapFix = ByteCells`) so the proof job keeps
  running against the installed class.
- Regression tests in `test_bytecam.py` (4 new): D1 `write_word(0xFFFFFFFD, 0x14131211)` →
  `read(0) == 0x14`; stores at 0 refresh cells 2^32−3..2^32−1 (byte / word / bulk);
  random sequences straddling 2^32; D2 `bulk_load_pages` with byte 0 = 0x7E →
  `read(0xFFFFFFFF) == 0x7E00` on both torch CAM objects. On the old `bytecam.py` the three
  pure-python tests fail and the D2 read returns 0; on the new one all 7 tests pass.

Gates re-run on the installed code:

| gate | result |
|---|---|
| `pytest c4_min/doom_minparam/test_bytecam.py` | 7 passed |
| `proof_byte_memory.py --part shim-wrapfix` (installed class) | PROVEN: 65,641 sequences, 1,312,820 reads, 0 wrong (`results/wrapfix_installed_proof_shim-wrapfix.json`) |
| `gate_bytecam.py` fp64 | GATE PASS: 2,891 lockstep steps, 5/5 memory checks, stdout + exit = oracle, cell invariant holds, negative control discriminates; cell refreshes 8,032 = the pre-fix run (`results/bytecam_gate_wrapfix_installed.json`) |
| `gate_bytecam.py --machine fp32` | GATE PASS, same counts as the committed `bytecam_gate_fp32.json` |
| Doom window, fp64 + shim, 1M translated steps from a saved checkpoint | **OK**: 1,000,000 translated steps (706,545 doom; translated 41,250,000 → 42,250,000), 0 divergences, 169/169 memory+stdout checks equal, cell invariant holds, 466 steps/s, peak RSS 895 MiB; all 4 checkpoint digests (`b5b7dc83…`, `c3328b8f…`, `d35415bf…`, `89feb6fb…`) equal the in-flight old-code run's digests at the same steps (`results/bytecam_window_1m_wrapfix_installed.json`) |

Doom window method: the continuous run's own checkpoint at translated step 41,250,000 (doom
28,686,641, digest `7e804295…`) was copied to `~/c4_runs/chore_shim_wrapfix/` and resumed with
the new `bytecam.py` (`run_machine_bc.py --resume`, 1 thread); the reference re-ran to the step and
its full-state digest matched. PC/AX/SP/BP/halt compared every step against the independent
plain-bytes reference; memory + stdout every 250,000 steps. Checkpoint digests written by the new
code were compared with the digests the in-flight (old-code) run logged at the same steps.

## 2. Doom web page

What `/doom/` serves: `~/personal_server/src/website/doom/` on host `linode`
(`alexlitz-linode-webserver`), bind-mounted into the `personal-server-nginx-1` container as
`/var/www/html/doom/`; nginx `location /doom/ { satisfy any; allow 100.64.0.0/10, 127.0.0.1, ::1,
172.16.0.0/12; deny all; auth_request /_doom_auth; alias /var/www/html/doom/; }`
(`~/personal_server/src/nginx/conf.d/default.conf`). Before this change the directory had
`webgpu.html` and `draft.html` but **no `index.html`**.

Repo changes:

- `analysis/browser_doom/web/index.html` (plain page, cap removed, plain path default — from
  `doom/indefinite-and-site`): caption now "c4 Doom — a plain C4 VM in WebAssembly"; says it runs
  indefinitely, no transformer runs on the page, and the llmvm fp64/fp32 transformer machines run
  the same program step-for-step identically to a reference over the measured windows at ~340
  steps/s on CPU (~16 h per frame). Instruction count corrected to 574,721 (the looping image).
- `analysis/browser_webgpu/web/webgpu.html`: "Doom on the TRANSFORMER" removed from title, h1 and
  the `?fly=1` variants; the subtitle says the WASM VM runs the game and owns memory, the WebGPU
  kernel of fp32 ALU cells recomputes register transitions (PC/AX/SP/BP) only, memory reads/stores
  and file-syscall steps are not checked, and it is not a transformer forward pass. Status line
  "M steps verified" → "M register steps checked".
- Both caption texts carry an HTML comment `[draft — AI-written, pending review]`. No public
  doc/blog section exists to link (the site has no llmvm page), so none is linked.
- `analysis/browser_webgpu/web/{c4vm.js,browser_doom.wasm}` replaced by the fixed
  `browser_doom/web` copies (no 4e9 cap; `drainConsumed` / `bd_stdout_drain` /
  `bd_stdin_compact`). The old WebGPU copies were byte-identical to the pre-fix browser_doom
  files, and the new wasm's exports are a superset (incl. `bd_draft_span`).
- Render-fold path stays opt-in (`?fold=1`), not default.

Local verification: `browser_webgpu/doom_verify.mjs 200000000 --sha` with the new files — 200M
steps, 0 mismatches, frame-0 sha `615cc11b…` (CPU mirror of the kernel; the WGSL kernel itself
still needs a WebGPU browser). `node_soak.mjs` on the WebGPU copy, plain path, keys, 180 s: 1,777
frames, wasm memory constant 283.44 MiB, stdout buffer ≤ 350 B
(`analysis/doom_site_check/results/node_soak_webgpu_copy_fixed_plain_keys.json`).

### Server changes (exactly)

1. Backup: `cp -a ~/personal_server/src/website/doom ~/doom_backups/doom_20261124T154520Z`
   (183 MB, `diff -r` identical; outside the web root).
2. Copied into `~/personal_server/src/website/doom/`: `index.html` (new file, md5 `39ede241…`),
   `c4vm.js` (`27efdeb7…`, was `05fcf32d…`), `browser_doom.wasm` (`e7e48a28…`, was
   `12d6dc69…`), `webgpu.html` (`2fae2567…`, was `51a08370…`); `chmod 644` on the three text
   files. Nothing else changed: no nginx config edit, no reload, no container or service restart
   (static files under an `alias`; the doc lists no required restart). `doom-run.service`
   (workstation) was not started.

### Server verification

- Public: `/doom/`, `index.html`, `c4vm.js`, `browser_doom.wasm`, `webgpu.html` → **401** (auth
  unchanged).
- Through nginx on an allow-listed source (curl from the linode host to the nginx container's
  bridge IP 172.18.0.22, source 172.18.0.1 ∈ 172.16.0.0/12, `--resolve alexlitzenberger.com`):
  all 8 page files 200 with md5s equal to the repo files.
- Headless Chromium, same allow-listed path (ssh `-L` tunnel to 172.18.0.22:443, real TLS
  hostname): `https://alexlitzenberger.com/doom/` → 200, new title; status "running — plain path";
  frames advanced 38 → 1,397 in 155 s (past the old 657 cap), 6.6–11.4 fps, no console or page
  errors (`analysis/doom_site_check/results/remote_page_deployed_20261124.json`,
  script `remote_page_check.py`). No portal login/credentials were used; this relied on the
  existing nginx IP allow-list. `webgpu.html` was not loaded in a browser (no WebGPU adapter
  headless).

### Rollback

```
ssh linode 'cd ~/personal_server/src/website && rm doom/index.html && \
  cp -a ~/doom_backups/doom_20261124T154520Z/{c4vm.js,browser_doom.wasm,webgpu.html} doom/'
```
(or replace the whole directory with the backup). No service action needed.

## 3. fp64 census script

`examples/clever_fp64_machine_census.py` failed with `ModuleNotFoundError:
examples.clever_fp64_blogspec_alu` — the module exists; run as a script, `examples` resolved to an
unrelated namespace package (site-packages / another checkout). Fix: put the code root on
`sys.path` first (the bootstrap `fp64_vs_fp32_census_and_pythia_fit.py` already has). Now it
prints 21 distinct / 217 looped / 444 unrolled / 217 positions, self-check OK (ALU positions 74,
ALU distinct 12, whole unrolled 444) — the `FEATURE_MATRIX.md` census numbers;
`fp64_vs_fp32_census_and_pythia_fit.py` prints the same.

## 4. Memory wording (llmvm-fp64 / llmvm-fp32)

Edited: `docs/FEATURE_MATRIX.md` (fp64/fp32 "Acceleration: memory reads" cells, the "How the
min-param runtimes execute" paragraph, new footnote `[^mem]`), `docs/CANONICAL_MODELS.md` (one
paragraph under the model table), the `bytecam.py` docstring. The 0.5B's description is
unchanged (its memory is attention in the weights).

Other places that describe fp64/fp32 memory as attention / softmax in the weights (**not edited**):

| file | text |
|---|---|
| `hf_release/c4-vm-minflop/c4vm_minflop/cells.py:304` and `c4_release/examples/clever_realtime_cells.py:304` (`MemoryCAMCell` docstring) | "A real attention CAM … by a softmax(match) … a large temperature makes the softmax a hard exact-address match" |
| `hf_release/c4-vm-minflop/c4vm_minflop/vm_runtime.py:51,121`, `c4_release/examples/clever_vm_runtime.py:51,121` | "softmax1+ALiBi latest-write-wins CAM (`softmax_cam_read`)" |
| `c4_release/examples/CLEVER_MINFLOP_HEAP_SCALE.md:26,33` | "softmax1+ALiBi latest-write-wins CAM (the softmax winner IS the latest exact-address row …)" |
| `hf_release/space/app.py:139` | "softmax1-CAM memory" |
| `c4_release/docs/STATUS_MAP_2026_11_23.md:125` (F20) | "exact sorted/dict lookup == softmax CAM" |
| `hf_release/c4-vm-minparam-runtime/*` | "softmax1-CAM write-log" — the 8-bit runtime, not one of the two models; listed for completeness |
| blog draft (below) | lines 161, 209, 410–414, 751 |

Blog draft `…/drafts/LLMVM - Making a Tiny Transformer That Can Run C Code.md` (read-only; not
edited). The Memory section (≈ lines 410–414) and the ZFOD paragraph (≈ 751) describe the
token-stream design, which is accurate for llmvm-qwen2.5-0.5b, but they sit next to the fp64
census table and nothing says the min-param machines work differently. Proposed sentences:

- Line 209 (fp64 census table row) — *[draft — AI-written, pending review]*:
  `| LI, LC, SI, SC | memory cell: exact address match; the last matching write wins, 0 if none (a hard select in the cell's code) | 10 | 10 |`
- After the first Memory paragraph (≈ line 412) — *[draft — AI-written, pending review]*:
  "That is how the token-stream model (llmvm-qwen2.5-0.5b) keeps memory: attention over the MEM
  rows it has emitted. The min-param fp64 and fp32 machines keep the same rule — latest write
  wins, unwritten addresses read 0 — but in their memory cell's selection code: an exact address
  match and a hard argmax that takes the last matching row. A literal softmax over that cell's
  ten weights would not do it: two writes of 5 and then 7 to one address read back 6, and a
  missing address reads some other row's value instead of 0."
- ZFOD paragraph (≈ line 751), append — *[draft — AI-written, pending review]*:
  "(In the fp64/fp32 machines the zero comes from the memory cell's code returning 0 when no row
  matches, not from the softmax1 sink.)"
- Opcode table line 161 `AX = *AX (KV attention)` — *[draft — AI-written, pending review]*:
  `AX = *AX (memory read: KV attention in the 0.5B, CAM cell in fp64/fp32)`.

## Commits

See `git log minflop-canonical..chore/shim-doompage-cleanups`.
