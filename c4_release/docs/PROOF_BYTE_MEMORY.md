# Byte-addressed memory on the min-param machines: what is proven

*[draft — AI-written, pending review]*

Branch `proof/bytecell-and-shim` (worktree `.claude/worktrees/proof-bytecell-and-shim`).
Targets: (a) the designed byte-memory cell `c4_min/bytecell/bytecell.py`
(`ByteMemoryCAMCell`, `ByteRowMemory`; design in `docs/BYTECELL_MEMORY.md`);
(b) the driver-side byte-coherent shim `c4_min/doom_minparam/bytecam.py`
(`ByteCells`, `ByteCoherentCAM`, `HalfLimbByteCoherentCAM`). Neither file was
changed; the one proposed fix is a separate file in a separate commit.

Verdicts below come from the proof queue (`~/c4_runs/proof_queue/done/<id>.json`).
A queue id marked **queued** had not finished when this was written; its claim is
not counted as proven here.

## Coverage

| item | EXH | Z3 | LEAN | status |
|---|---|---|---|---|
| A: byte cell refines flat byte memory, any run of LI/SI/LC/SC (+PSH/JSR/ENT/I/O), any 32-bit address incl. overlap/unaligned/wrap, fp64 built constants | ✅ L1/L2/L7 all 2^32 (16 shards); L3-L5 full local domains; bounded whole-cell runs at the wrap and page windows | ✅ ZA, ZG, ZI step+base, ZD, ZO, ZC exactness; BMC ≤5 stores (ZS); compose-order lemmas and BMC ≤6 queued | ✅ refinement for every finite run | **PROVEN** by composition (L1-L7), assumptions below |
| A at float32 | ❌ REFUTED (0x01000001) | ❌ REFUTED (Z3 models) | ➖ | **REFUTED** |
| latest-wins margin, ordinal-key softmax (design, not built) | ➖ | ✅ M1 margin for all N; M2/M3 exact-rational bounds | ❌ | **PROVEN (design lemma)**; built T=40 supports N ≤ 3 rows |
| B: bytecam shim refines flat memory, no-wrap domain | 🟡 bounded: ByteCells ≤4 stores × 4 windows; fp64 object ≤3; fp32 object ≤3; bulk seeding | ✅ invariant step on a transcription (every address, every n) | ❌ | **PROVEN for the transcription; bounded on the code** |
| B on the full domain (2^32 wrap) | ❌ REFUTED (D1, D2) | ❌ REFUTED as written; ✅ modular-refresh fix | ❌ | **REFUTED**; fix proposed |

## Queue verdicts (snapshot at time of writing)

| queue id | method | verdict | wall s | claim (as submitted) |
|---|---|---|---|---|
| `bytemem-cellseq-page` | EXH | **PROVEN** | 130 | same as bytemem-cellseq-wrap at the 64K page boundary 0xFFFD..0x10002, every sequence of <=3 stores (24 choices per op) |
| `bytemem-cellseq-wrap-f0of4` | EXH | **PROVEN** | 129 | real ByteMemoryCAMCell on the real row log (_Lane audit: cell read_word vs shortcut, both vs independent dict memory): every sequence of <=4 stores (word tagged/zero, byte tagged/zero; 16 choices per store) at addresses 2^32-2..1 (wrap) whose FIRST store has c |
| `bytemem-cellseq-wrap-f1of4` | EXH | **PROVEN** | 118 | real ByteMemoryCAMCell on the real row log (_Lane audit: cell read_word vs shortcut, both vs independent dict memory): every sequence of <=4 stores (word tagged/zero, byte tagged/zero; 16 choices per store) at addresses 2^32-2..1 (wrap) whose FIRST store has c |
| `bytemem-cellseq-wrap-f2of4` | EXH | **PROVEN** | 118 | real ByteMemoryCAMCell on the real row log (_Lane audit: cell read_word vs shortcut, both vs independent dict memory): every sequence of <=4 stores (word tagged/zero, byte tagged/zero; 16 choices per store) at addresses 2^32-2..1 (wrap) whose FIRST store has c |
| `bytemem-cellseq-wrap-f3of4` | EXH | **PROVEN** | 123 | real ByteMemoryCAMCell on the real row log (_Lane audit: cell read_word vs shortcut, both vs independent dict memory): every sequence of <=4 stores (word tagged/zero, byte tagged/zero; 16 choices per store) at addresses 2^32-2..1 (wrap) whose FIRST store has c |
| `bytemem-fp32` | other | **REFUTED** | 21 | the byte cell evaluated at float32 refines flat byte memory (expected REFUTED: decompose(0x01000001), row_addresses(0x01000001), read_word, address aliasing at 0x01000001) |
| `bytemem-lean` | LEAN | **PROVEN** | 21 | Lean4 (core): for every finite sequence of word/byte stores over any address type with any offset map, last-match-over-append-only-row-log byte read == flat zero-filled byte memory, and the 4-read LE compose == flat LE word; plus compose_decompose (v<2^32), wo |
| `bytemem-local` | EXH | **PROVEN** | 129 | built fp64 ByteMemoryCAMCell: E4 width gate on all 4 (wact,SC) pairs; E5 each nibble lane all 16x16 pairs scores 7+[eq] and keys are one-hot; E6 MemoryCAMCell.read returns the last equal-address row value or 0 for EVERY row list of length<=5 over 9 score class |
| `bytemem-margin` | Z3 | **PROVEN** | 21 | DESIGN lemma (not the built select): ordinal-key softmax logit T*score+lam*j with sink 7T+lam(N+1) has winner margin >= lam for every N when T>=lam(N+1) (Z3, symbolic N); read error <1/2 for lam=lam_min(N) at the stated row counts; logit fp64/fp32 exactness ra |
| `bytemem-shim-fp32` | EXH | **PROVEN** | 172 | fp32 package HalfLimbByteCoherentCAM (parent HalfLimbCAMMemory.read verbatim): read (two 16-bit halves) == flat LE word, every sequence <=3 stores (30 choices/op) in windows 0x1000..5 and 0xFFFD..0x10002 |
| `bytemem-shim-objects` | EXH | **PROVEN** | 99 | fp64 ByteCoherentCAM (parent SortedWholeCAMMemory.read verbatim): read == flat LE word, every sequence <=3 stores (30 choices/op) in windows 0x1000..5 and 0xFFFD..0x10002; write() lane selection; bulk_load_pages: every placement of <=3 nonzero bytes in 0x1FFFA |
| `bytemem-shim-w0-f0of8` | EXH | **PROVEN** | 55 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0x1000..0x1007 whose FIRST store has choice index %8==0; reads at c<=2^32-4 within -4..+8 of the window; |
| `bytemem-shim-w0-f1of8` | EXH | **PROVEN** | 60 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0x1000..0x1007 whose FIRST store has choice index %8==1; reads at c<=2^32-4 within -4..+8 of the window; |
| `bytemem-shim-w0-f2of8` | EXH | **PROVEN** | 55 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0x1000..0x1007 whose FIRST store has choice index %8==2; reads at c<=2^32-4 within -4..+8 of the window; |
| `bytemem-shim-w0-f3of8` | EXH | **PROVEN** | 60 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0x1000..0x1007 whose FIRST store has choice index %8==3; reads at c<=2^32-4 within -4..+8 of the window; |
| `bytemem-shim-w0-f4of8` | EXH | **PROVEN** | 49 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0x1000..0x1007 whose FIRST store has choice index %8==4; reads at c<=2^32-4 within -4..+8 of the window; |
| `bytemem-shim-w0-f5of8` | EXH | **PROVEN** | 50 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0x1000..0x1007 whose FIRST store has choice index %8==5; reads at c<=2^32-4 within -4..+8 of the window; |
| `bytemem-shim-w0-f6of8` | EXH | **PROVEN** | 50 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0x1000..0x1007 whose FIRST store has choice index %8==6; reads at c<=2^32-4 within -4..+8 of the window; |
| `bytemem-shim-w0-f7of8` | EXH | **PROVEN** | 49 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0x1000..0x1007 whose FIRST store has choice index %8==7; reads at c<=2^32-4 within -4..+8 of the window; |
| `bytemem-shim-w1-f0of8` | EXH | **PROVEN** | 50 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 64K page boundary 0xFFFB..0x10002 whose FIRST store has choice index %8==0; reads at c<=2^32-4 within -4 |
| `bytemem-shim-w1-f1of8` | EXH | **PROVEN** | 49 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 64K page boundary 0xFFFB..0x10002 whose FIRST store has choice index %8==1; reads at c<=2^32-4 within -4 |
| `bytemem-shim-w1-f2of8` | EXH | **PROVEN** | 50 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 64K page boundary 0xFFFB..0x10002 whose FIRST store has choice index %8==2; reads at c<=2^32-4 within -4 |
| `bytemem-shim-w1-f3of8` | EXH | **PROVEN** | 49 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 64K page boundary 0xFFFB..0x10002 whose FIRST store has choice index %8==3; reads at c<=2^32-4 within -4 |
| `bytemem-shim-w1-f4of8` | EXH | **PROVEN** | 44 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 64K page boundary 0xFFFB..0x10002 whose FIRST store has choice index %8==4; reads at c<=2^32-4 within -4 |
| `bytemem-shim-w1-f5of8` | EXH | **PROVEN** | 44 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 64K page boundary 0xFFFB..0x10002 whose FIRST store has choice index %8==5; reads at c<=2^32-4 within -4 |
| `bytemem-shim-w1-f6of8` | EXH | **PROVEN** | 50 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 64K page boundary 0xFFFB..0x10002 whose FIRST store has choice index %8==6; reads at c<=2^32-4 within -4 |
| `bytemem-shim-w1-f7of8` | EXH | **PROVEN** | 49 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 64K page boundary 0xFFFB..0x10002 whose FIRST store has choice index %8==7; reads at c<=2^32-4 within -4 |
| `bytemem-shim-w2-f0of8` | EXH | **PROVEN** | 38 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0..7 (reads at c<=2^32-4) whose FIRST store has choice index %8==0; reads at c<=2^32-4 within -4..+8 of  |
| `bytemem-shim-w2-f1of8` | EXH | **PROVEN** | 39 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0..7 (reads at c<=2^32-4) whose FIRST store has choice index %8==1; reads at c<=2^32-4 within -4..+8 of  |
| `bytemem-shim-w2-f2of8` | EXH | **PROVEN** | 38 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0..7 (reads at c<=2^32-4) whose FIRST store has choice index %8==2; reads at c<=2^32-4 within -4..+8 of  |
| `bytemem-shim-w2-f3of8` | EXH | **PROVEN** | 38 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0..7 (reads at c<=2^32-4) whose FIRST store has choice index %8==3; reads at c<=2^32-4 within -4..+8 of  |
| `bytemem-shim-w2-f4of8` | EXH | **PROVEN** | 39 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0..7 (reads at c<=2^32-4) whose FIRST store has choice index %8==4; reads at c<=2^32-4 within -4..+8 of  |
| `bytemem-shim-w2-f5of8` | EXH | **PROVEN** | 39 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0..7 (reads at c<=2^32-4) whose FIRST store has choice index %8==5; reads at c<=2^32-4 within -4..+8 of  |
| `bytemem-shim-w2-f6of8` | EXH | **PROVEN** | 39 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0..7 (reads at c<=2^32-4) whose FIRST store has choice index %8==6; reads at c<=2^32-4 within -4..+8 of  |
| `bytemem-shim-w2-f7of8` | EXH | **PROVEN** | 38 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0..7 (reads at c<=2^32-4) whose FIRST store has choice index %8==7; reads at c<=2^32-4 within -4..+8 of  |
| `bytemem-shim-w3-f0of8` | EXH | **PROVEN** | 27 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window top 2^32-8..2^32-1, non-wrapping stores (reads at c<=2^32-4) whose FIRST store has choice index %8==0; r |
| `bytemem-shim-w3-f1of8` | EXH | **PROVEN** | 22 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window top 2^32-8..2^32-1, non-wrapping stores (reads at c<=2^32-4) whose FIRST store has choice index %8==1; r |
| `bytemem-shim-w3-f2of8` | EXH | **PROVEN** | 17 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window top 2^32-8..2^32-1, non-wrapping stores (reads at c<=2^32-4) whose FIRST store has choice index %8==2; r |
| `bytemem-shim-w3-f3of8` | EXH | **PROVEN** | 22 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window top 2^32-8..2^32-1, non-wrapping stores (reads at c<=2^32-4) whose FIRST store has choice index %8==3; r |
| `bytemem-shim-w3-f4of8` | EXH | **PROVEN** | 22 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window top 2^32-8..2^32-1, non-wrapping stores (reads at c<=2^32-4) whose FIRST store has choice index %8==4; r |
| `bytemem-shim-w3-f5of8` | EXH | **PROVEN** | 28 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window top 2^32-8..2^32-1, non-wrapping stores (reads at c<=2^32-4) whose FIRST store has choice index %8==5; r |
| `bytemem-shim-w3-f6of8` | EXH | **PROVEN** | 22 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window top 2^32-8..2^32-1, non-wrapping stores (reads at c<=2^32-4) whose FIRST store has choice index %8==6; r |
| `bytemem-shim-w3-f7of8` | EXH | **PROVEN** | 16 | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window top 2^32-8..2^32-1, non-wrapping stores (reads at c<=2^32-4) whose FIRST store has choice index %8==7; r |
| `bytemem-shim-wrap` | EXH | **REFUTED** | 16 | bytecam.ByteCells refines flat bytes on the full 32-bit domain incl. wrap (expected REFUTED: word store at 0xFFFFFFFD leaves cell 0 stale) |
| `bytemem-shim-wrapfix` | EXH | **PROVEN** | 21 | PROPOSED bytecam_wrapfix.ByteCellsWrapFix read == flat LE word, every sequence of <=3 stores (40 choices/op) at 2^32-4..3 incl. wrap, reads at every address within -4..+8 |
| `bytemem-sweep-00of16` | EXH | **PROVEN** | 341 | built fp64 cell constants: decompose (3 floor rounds, every intermediate exact) == LE bytes, compose (torch sum, l-to-r, r-to-l) == word, row/query address (a+k) mod 2^32 for k=0..3, for every v in shard 0/16 of [0,2^32) (2^22-chunks c with c%16==0); the 16 sh |
| `bytemem-sweep-01of16` | EXH | **PROVEN** | 346 | built fp64 cell constants: decompose (3 floor rounds, every intermediate exact) == LE bytes, compose (torch sum, l-to-r, r-to-l) == word, row/query address (a+k) mod 2^32 for k=0..3, for every v in shard 1/16 of [0,2^32) (2^22-chunks c with c%16==1); the 16 sh |
| `bytemem-sweep-02of16` | EXH | **PROVEN** | 346 | built fp64 cell constants: decompose (3 floor rounds, every intermediate exact) == LE bytes, compose (torch sum, l-to-r, r-to-l) == word, row/query address (a+k) mod 2^32 for k=0..3, for every v in shard 2/16 of [0,2^32) (2^22-chunks c with c%16==2); the 16 sh |
| `bytemem-sweep-03of16` | EXH | **PROVEN** | 346 | built fp64 cell constants: decompose (3 floor rounds, every intermediate exact) == LE bytes, compose (torch sum, l-to-r, r-to-l) == word, row/query address (a+k) mod 2^32 for k=0..3, for every v in shard 3/16 of [0,2^32) (2^22-chunks c with c%16==3); the 16 sh |
| `bytemem-sweep-04of16` | EXH | **PROVEN** | 346 | built fp64 cell constants: decompose (3 floor rounds, every intermediate exact) == LE bytes, compose (torch sum, l-to-r, r-to-l) == word, row/query address (a+k) mod 2^32 for k=0..3, for every v in shard 4/16 of [0,2^32) (2^22-chunks c with c%16==4); the 16 sh |
| `bytemem-sweep-05of16` | EXH | **PROVEN** | 341 | built fp64 cell constants: decompose (3 floor rounds, every intermediate exact) == LE bytes, compose (torch sum, l-to-r, r-to-l) == word, row/query address (a+k) mod 2^32 for k=0..3, for every v in shard 5/16 of [0,2^32) (2^22-chunks c with c%16==5); the 16 sh |
| `bytemem-sweep-06of16` | EXH | **PROVEN** | 362 | built fp64 cell constants: decompose (3 floor rounds, every intermediate exact) == LE bytes, compose (torch sum, l-to-r, r-to-l) == word, row/query address (a+k) mod 2^32 for k=0..3, for every v in shard 6/16 of [0,2^32) (2^22-chunks c with c%16==6); the 16 sh |
| `bytemem-sweep-07of16` | EXH | **PROVEN** | 367 | built fp64 cell constants: decompose (3 floor rounds, every intermediate exact) == LE bytes, compose (torch sum, l-to-r, r-to-l) == word, row/query address (a+k) mod 2^32 for k=0..3, for every v in shard 7/16 of [0,2^32) (2^22-chunks c with c%16==7); the 16 sh |
| `bytemem-sweep-08of16` | EXH | **PROVEN** | 367 | built fp64 cell constants: decompose (3 floor rounds, every intermediate exact) == LE bytes, compose (torch sum, l-to-r, r-to-l) == word, row/query address (a+k) mod 2^32 for k=0..3, for every v in shard 8/16 of [0,2^32) (2^22-chunks c with c%16==8); the 16 sh |
| `bytemem-sweep-09of16` | EXH | **PROVEN** | 367 | built fp64 cell constants: decompose (3 floor rounds, every intermediate exact) == LE bytes, compose (torch sum, l-to-r, r-to-l) == word, row/query address (a+k) mod 2^32 for k=0..3, for every v in shard 9/16 of [0,2^32) (2^22-chunks c with c%16==9); the 16 sh |
| `bytemem-sweep-10of16` | EXH | **PROVEN** | 362 | built fp64 cell constants: decompose (3 floor rounds, every intermediate exact) == LE bytes, compose (torch sum, l-to-r, r-to-l) == word, row/query address (a+k) mod 2^32 for k=0..3, for every v in shard 10/16 of [0,2^32) (2^22-chunks c with c%16==10); the 16  |
| `bytemem-sweep-11of16` | EXH | **PROVEN** | 367 | built fp64 cell constants: decompose (3 floor rounds, every intermediate exact) == LE bytes, compose (torch sum, l-to-r, r-to-l) == word, row/query address (a+k) mod 2^32 for k=0..3, for every v in shard 11/16 of [0,2^32) (2^22-chunks c with c%16==11); the 16  |
| `bytemem-sweep-12of16` | EXH | **PROVEN** | 362 | built fp64 cell constants: decompose (3 floor rounds, every intermediate exact) == LE bytes, compose (torch sum, l-to-r, r-to-l) == word, row/query address (a+k) mod 2^32 for k=0..3, for every v in shard 12/16 of [0,2^32) (2^22-chunks c with c%16==12); the 16  |
| `bytemem-sweep-13of16` | EXH | **PROVEN** | 357 | built fp64 cell constants: decompose (3 floor rounds, every intermediate exact) == LE bytes, compose (torch sum, l-to-r, r-to-l) == word, row/query address (a+k) mod 2^32 for k=0..3, for every v in shard 13/16 of [0,2^32) (2^22-chunks c with c%16==13); the 16  |
| `bytemem-sweep-14of16` | EXH | **PROVEN** | 362 | built fp64 cell constants: decompose (3 floor rounds, every intermediate exact) == LE bytes, compose (torch sum, l-to-r, r-to-l) == word, row/query address (a+k) mod 2^32 for k=0..3, for every v in shard 14/16 of [0,2^32) (2^22-chunks c with c%16==14); the 16  |
| `bytemem-sweep-15of16` | EXH | **PROVEN** | 362 | built fp64 cell constants: decompose (3 floor rounds, every intermediate exact) == LE bytes, compose (torch sum, l-to-r, r-to-l) == word, row/query address (a+k) mod 2^32 for k=0..3, for every v in shard 15/16 of [0,2^32) (2^22-chunks c with c%16==15); the 16  |
| `bytemem-z3-fp32` | Z3 | **REFUTED** | 26 | the byte cell's decompose / compose / row-address ops are exact in IEEE binary32 (expected REFUTED: Z3 models for each) |
| `bytemem-z3-fp64-zc-exact` | Z3 | **PROVEN** | 11 | ZC for every byte 4-tuple: the 4 products place[k]*b_k and the left-to-right partial sums are exact in binary64 (built place values) |
| `bytemem-z3-fp64-zc-lr` | Z3 | **queued** |  | ZC for every byte 4-tuple: binary64 left-to-right sum of place[k]*b_k == LE word |
| `bytemem-z3-fp64-zc-pw` | Z3 | **queued** |  | ZC for every byte 4-tuple: binary64 pairwise sum (t0+t1)+(t2+t3) == LE word |
| `bytemem-z3-fp64-zc-rl` | Z3 | **queued** |  | ZC for every byte 4-tuple: binary64 right-to-left sum of place[k]*b_k == LE word |
| `bytemem-z3-fp64-zd` | Z3 | **PROVEN** | 17 | ZD one decompose round in IEEE binary64 (RNE, floor=RTN) for every 32-bit x: load, x*inv256, floor, -256*nx, x+(-256*nx) all exact; byte == x&255 and carry-down == x>>8 (built constants) |
| `bytemem-z3-fp64-zo` | Z3 | **PROVEN** | 44 | ZO for every 32-bit a and k=0..3: (a+k) - 2^32*floor((a+k)/2^32) has every intermediate exact in binary64 and equals (a+k) mod 2^32 (built offsets) |
| `bytemem-z3-logic` | Z3 | **PROVEN** | 37 | Z3 unsat: ZA nibble-score==8 <=> a==q (BV32, all a,q); ZG gate; ZI one store preserves forall x cellread(x)==flat[x] (any address/value/width, wrap incl.) + base; ZH shim invariant step on the no-wrap domain (store a+n<=2^32, read c<=2^32-4) and with a modular |
| `bytemem-z3-seq5` | BMC | **PROVEN** | 138 | Z3 unsat: for every sequence of 1..5 symbolic word/byte stores at any 32-bit addresses (overlap, unaligned, wrap) and values, last-match 4-byte compose == flat LE word at every q |
| `bytemem-z3-seq6` | BMC | **queued** |  | Z3 unsat: for every sequence of 1..6 symbolic word/byte stores at any 32-bit addresses (overlap, unaligned, wrap) and values, last-match 4-byte compose == flat LE word at every q |
| `bytemem-z3-shim-wrap` | Z3 | **REFUTED** | 16 | ByteCells as written preserves the view invariant on the full 32-bit domain (expected REFUTED by Z3 models for word and byte stores) |



## Artifacts

| file | what |
|---|---|
| `analysis/proof_byte_memory.py --part P` | exhaustive checks against the built objects (parts: `local`, `sweep --shard i/16`, `fp32`, `cellseq-wrap`, `cellseq-page`, `shim`, `shim-wrap`, `shim-wrapfix`, `shim-objects`, `shim-fp32`) |
| `analysis/proof_byte_memory_z3.py --group G` | Z3 lemmas (`logic`, `seq`, `fp64`, `fp32`, `shim-wrap`); constants read from the built cell |
| `analysis/proof_byte_memory.lean` + `analysis/proof_byte_memory_lean_check.sh` | Lean 4 core refinement theorem (no Mathlib) |
| `analysis/proof_byte_memory_margin.py` | latest-wins margin for a softmax select with write-ordinal keys (design lemma) |
| `c4_min/doom_minparam/bytecam_wrapfix.py` | fix for defects D1/D2 — **installed in `bytecam.py` 2026-11-24** (`chore/shim-doompage-cleanups`); this file is now an alias |

Each script ends with one `PROOF_RESULT:` line and exits 0 only for PROVEN.
`--smoke` runs reduced bounds and always prints INCONCLUSIVE. Rerun any item with
the `cmd` in its queue JSON, from `c4_release/` of the worktree, e.g.
`python3 analysis/proof_byte_memory.py --part sweep --shard 3/16 --procs 2`.

## (a) The byte cell

### Statement A

Let a run be any finite sequence of stores — word stores (SI, PSH, JSR, ENT,
word-valued I/O) and byte stores (SC, file READ) — at arbitrary 32-bit addresses,
including overlapping, unaligned and wrapping (a+k taken mod 2^32), interleaved with
word reads (LI, pop, LEV frame reads) and byte reads (LC). Then every word read the
cell returns, `read_word(rows, q)`, equals the little-endian word of bytes
q, q+1, q+2, q+3 (mod 2^32) of a zero-filled flat byte array to which the same
stores were applied in order. LC = low byte of that word.

Domain: all 2^32 addresses, all 2^32 values, any run length. Dtype: float64, the
built constants (place 1, 2^8, 2^16, 2^24; offsets 0..3; 1/256; −256; gate (+1, −1);
8 match lanes of 1; temperature 40).

### The composition

The cell's operations are (i) store: `decompose(v)` → 4 bytes,
`row_addresses(a)` → 4 addresses, `row_active(wact, SC)` → which of the 4 rows are
appended; (ii) byte read: `MemoryCAMCell.read` (nibble-match score, select the last
row with the maximum score, return its value if the score is 8 else 0); (iii) word
read: `read_word` = Σ place[k] · byte read at `(q + offset[k]) mod 2^32`.

| lemma | statement | method / artifact | queue id |
|---|---|---|---|
| L1 decompose | for every v in [0, 2^32): the 3 floor rounds give the LE bytes of v; every intermediate is exact | EXH over all 2^32 v (16 shards) + Z3 binary64 one-round lemma for every 32-bit x | `bytemem-sweep-{00..15}of16`, `bytemem-z3-fp64` |
| L2 offsets | for every a in [0, 2^32), k = 0..3: the fp64 expression `(a+k) − 2^32·floor((a+k)/2^32)` equals (a+k) mod 2^32, every intermediate exact | EXH (same shards) + Z3 binary64 | same |
| L3 width gate | rows 1..3 active ⇔ wact = 1 and SC = 0; row 0 active ⇔ wact = 1 | EXH (4 cases) + Z3 | `bytemem-local`, `bytemem-z3-logic` |
| L4 match score | the score of query q against row address a is the number of equal nibbles; = 8 ⇔ a = q | EXH per lane (8×16×16, keys one-hot) + Z3 over all (a, q) in 2^32 × 2^32 | `bytemem-local`, `bytemem-z3-logic` |
| L5 select | `MemoryCAMCell.read` returns the value of the last row whose address equals q, else 0 | EXH: every row list of length ≤ 5 over the 9 score classes; general length by the argument below | `bytemem-local` |
| L6 refinement | last-match over the append-only row log = flat byte memory, for every finite sequence (byte and word level) | Lean 4 (`cell_byte_refines_flat`, `cell_refines_flat`); Z3 inductive step + base (`ZI`) | `bytemem-lean`, `bytemem-z3-logic` |
| L7 compose | for every byte 4-tuple, Σ place[k]·b_k is exact in binary64 and equals the LE word, in left-to-right, right-to-left, pairwise and torch-`sum` order | EXH (all 2^32 tuples) + Z3 binary64 | `bytemem-sweep-*`, `bytemem-z3-fp64` |

Composition step (written out; it is finite and uses only the lemmas): a store of
v at a appends the rows (row_addresses(a)[k], decompose(v)[k]) for the k with
row_active = 1, i.e. by L1–L3 exactly the rows ((a+k) mod 2^32, byte k of v) for
k < 4 (word) or k = 0 (byte), which is `Op.rows` of the Lean model with
`off k a = (a+k) mod 2^32`. A byte read at x returns, by L4 and L5, `readLast rows x`.
By L6, `readLast rows x` = flat[x] for every x after every finite run. A word read
at q is Σ place[k] · flat[(q+k) mod 2^32], which by L7 is exactly the LE word. ∎

L5 for any number of rows: the scores are integers 0..8 computed exactly (each is a
dot product of 0/1 one-hot vectors with 8 nonzero products, L4).
`sel = (S−1) − argmax(flip(score))`; with `torch.argmax` returning the first index
of the maximum (documented torch behaviour; this is an assumption about the
library, exercised by E6 and E8), `sel` is the last index of the maximum score;
`matched` holds iff that maximum is 8, iff some row address equals q (L4); and then
the last index of the maximum is the last row with address q. The exhaustive E6
covers every pattern of score classes for up to 5 rows.

Direct cross-checks of the whole statement (not needed by the composition):

- `bytemem-cellseq-wrap-f{0..3}of4` (4 shards by first store), `bytemem-cellseq-page` (EXH, real code): the real cell on
  the real row log (`_Lane(audit=True)`: every word read evaluated through
  `read_word`, compared to the runtime shortcut and to an independent dict memory),
  every sequence of ≤ 4 stores (16 choices per store) at 2^32−2..1 (wrap) and of
  ≤ 3 stores (24 choices) at the 64 KiB page boundary 0xFFFD..0x10002, word reads
  at every address within 3 of the window. Bounded: this is a bounded exhaustion,
  not the general theorem.
- `bytemem-z3-seq5` / `bytemem-z3-seq6` (bounded model check): every sequence of 1..5 / 1..6 symbolic word/byte
  stores at any 32-bit addresses and values; the 4-read compose equals the flat LE
  word at every q.

Assumptions of Statement A: float64 with round-to-nearest-even (torch CPU);
`torch.argmax` first-index semantics; the addresses and values reach the memory as
integers in [0, 2^32) (the machine's own datapath that produces them — `addr.round()
& MASK` — is outside this target); the SC lane of the decode one-hot is the store
width (that it is set correctly for every opcode is the decode proof's job, not
this one).

What the runtime does: `ByteRowMemory` without `audit` does not run the cell; it
keeps a sparse byte array (`_Lane.pages`) that is by inspection a flat byte memory
(`_wb`, `_rw_shortcut`). Statement A says the cell equals that array. With
`audit=True` every read is evaluated through the cell as well (gates 1 and 2 in
`docs/BYTECELL_MEMORY.md`; those are BATTERY evidence of the same fact on real runs).

### The softmax and the latest-wins margin

The built read does not use its softmax: the select is the hard argmax above. The
softmax it computes (temperature 40, no recency term) is not latest-wins:
two stores of 1 then 2 at one address give a soft read of **1.5** (`bytemem-local`,
note line); a row one nibble off gets weight 4.2e-18.

If the select were realised as a softmax with a write-ordinal key — logit
T·score_j + λ·j for row j = 1..N, plus a value-0 sink row with logit 7T + λ(N+1) —
then (`bytemem-margin`, design lemma, not the built cell):

- M1 (Z3, N symbolic): if T ≥ λ(N+1) and λ ≥ 1, the intended winner (last
  score-8 row, else the sink) beats every other row by at least λ, for every N.
- M2 (exact rationals, e^−λ ≤ 2^−⌊1.4426λ⌋): read error < 1/2 with
  λ = 19 (N = 119,076, gate-2 corpus rows), 20 (N = 293,199, gate-3 Doom window
  rows), 21 (N = 2^20), 27 (N = 390,200,000, an upper bound of 4 rows × 97.55M
  title-run steps). Assumes exp correct to 1 ulp and bounds the fp64 summation
  error by γ_{N+8}.
- M3: all logits are integers; they stay binary64-exact up to N = 4.41×10^12 rows
  and binary32-exact only up to N = 98,111 rows.
- M4: with the built temperature T = 40, the conditions hold only for N ≤ 3 rows.

So: an ordinal-key softmax CAM is latest-wins exact over every step range above
in fp64 if T is raised to λ(N+1) (≈5.9×10^6 for the Doom window); at the built
T = 40 it is not.

### fp32: the same cell is not valid

`bytemem-fp32` (REFUTED, concrete) and `bytemem-z3-fp32` (Z3 models):
2^24 + 1 = 0x01000001 is not a binary32 number. At dtype float32 the built cell gives
`decompose(0x01000001) = [0, 0, 0, 1]` (want [1, 0, 0, 1]);
`row_addresses(0x01000001) = [2^24, 2^24, 2^24+2, 2^24+4]`; reading bytes 01 00 00 01
composes 0x01000000; and a byte stored at 0x01000000 is returned by a read at the
never-written 0x01000001 (address aliasing). The failure starts at 2^24 + 1, the
smallest integer binary32 cannot hold; any address or value above 2^24 can be hit.
A 16-bit-half variant (as the fp32 package does for its registers) would need its
own decompose/compose/offset-with-carry lemmas; a float32 check of those limb-local
lemmas passes (`E7b` note in the `bytemem-fp32` log) but the variant is not built,
so this is not claimed as a proof.

## (b) The driver-side shim

### What the machine does and what the driver does

| | machine (unchanged weights / package code) | driver (`bytecam.py`) |
|---|---|---|
| store address, value, active flag | computed by the machine's step | — |
| store width | the SC lane of the machine's own decode one-hot | copied to `mem.byte_lane` by a `step` override |
| memory state | — | byte pages (ground truth) + composed word cells `cells[c]` = LE word of bytes c..c+3 |
| store | — | `write_word` / `write_byte` / `write_bytes`: write the bytes, then recompute the cells a−3..a+n−1 (7 for a word, 4 for a byte) |
| read | the package's `read`, unchanged (`SortedWholeCAMMemory.read`: bisect on the sorted keys, ZFOD 0; fp32: `HalfLimbCAMMemory.read`, two 16-bit halves) | — (the read sees the cells the driver keeps) |
| I/O stores | the I/O boundary of the package | `io_write_bytes` / `io_write_word` with explicit width |
| checkpoint start | — | `bulk_load_pages` builds every cell whose window holds a nonzero byte |

The fan-out and the byte pages have no counterpart in the weights.

### Statement B

Invariant: for every address c, `read(c)` (= `cells.get(c, 0)`) equals the LE word
of bytes c..c+3. Every store preserves it and the empty state satisfies it, so
every read after any run of stores equals the flat byte memory's word — **in the
no-wrap domain**: every store has a + n ≤ 2^32 and every read has c ≤ 2^32 − 4.

| item | method / artifact | queue id |
|---|---|---|
| B1 invariant step + base, no-wrap domain, every store size n | Z3 over a transcription of `ByteCells` (64-bit range arithmetic so the as-written integer loop bounds are modelled) | `bytemem-z3-logic` |
| B2 the real `ByteCells` | EXH: every sequence of ≤ 4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in 4 windows (0x1000..7, 64 KiB page boundary 0xFFFB..0x10002, 0..7, top 2^32−8..−1 with non-wrapping stores), reads at c ≤ 2^32−4 within −4..+8 | `bytemem-shim-w{0..3}-f{0..7}of8` (32 shards: window × first store) |
| B3 the fp64 torch object the machine holds (`ByteCoherentCAM`, parent read verbatim) | EXH ≤ 3 stores, 2 windows; write-lane selection; `bulk_load_pages` with every placement of ≤ 3 nonzero bytes in a 12-byte page-crossing window, then a word store | `bytemem-shim-objects` |
| B4 the fp32 package object (`HalfLimbByteCoherentCAM`) | EXH ≤ 3 stores, 2 windows | `bytemem-shim-fp32` |

B1 is a proof for every address and every store size, but about a transcription of
the code, not the code. B2–B4 run the code but are bounded (window, length). The
code is translation-invariant except at 64 KiB page boundaries and at 2^32, and both
are among the windows; that argument is not machine-checked, so B2–B4 count as
bounded exhaustion.

### Defects found

**D1 — address wrap in `ByteCells` (REFUTED on the full domain).** `_refresh` walks
integer addresses a−3..a+n−1 and clips at 0; it does not wrap. Counterexample
(`bytemem-shim-wrap`, real code): `write_word(0xFFFFFFFD, 0x14131211)` writes byte
0x14 at address 0 but leaves cell 0 absent: `read(0)` = 0, flat memory 0x14.
Z3 gives the same for word and for byte stores at a = 0 (cell 2^32−1, whose window holds byte 0, is not refreshed)
(`bytemem-z3-shim-wrap`). Z3 also proves the as-written refresh misses a cell only
when the store or the read window wraps (`bytemem-z3-logic`). Proposed fix
(`bytecam_wrapfix.ByteCellsWrapFix`, separate commit, not installed): refresh the
n+3 cells (a−3+i) mod 2^32. Z3 proves the invariant step with that modular range on
the full domain (`bytemem-z3-logic`); the real fixed class passes every sequence of
≤ 3 stores at 2^32−4..3 with reads everywhere nearby (`bytemem-shim-wrapfix`).
Reach: the Doom runs keep the stack at 0x10000000 and the data low, so no recorded
run stores within 3 bytes of 2^32; the gates never exercised it (`BYTECELL_MEMORY.md`
says the same for the byte cell).

**D2 — `bulk_load_pages` wrap.** Seeding with byte 0 nonzero does not build cells
2^32−3..2^32−1 (`max(..., 0)`): `read(0xFFFFFFFF)` = 0, flat 0x7E00 (`S4b` line in
the `bytemem-shim-objects` log). Same reach as D1. Fix: the same modular range.

*Update 2026-11-24 \[draft — AI-written, pending review\]:* both fixes are now installed in
`bytecam.py` (`ByteCells._refresh` uses the modular range; both `bulk_load_pages` build the
wrapped windows); the counterexamples are regression tests in `test_bytecam.py`. Re-run gates:
`docs/CHORE_SHIM_DOOMPAGE_CLEANUPS.md`.

The byte cell (a) has neither defect: its addresses are reduced mod 2^32 by L2, and
the wrap window is in `bytemem-cellseq-wrap-f*` and in the symbolic `ZS`/`ZI` lemmas.

## What stays battery-only, and why

- The machine-level runs (gate 1 small-C, gate 2 corpus 1096/1096, gate 3 Doom
  window, and the shimmed 97.55M-step title run): they check that the machine's
  datapath feeds the memory the right addresses, values and widths. This target
  proves the memory given those inputs; the datapath and decode are other targets.
- E6b: one 20,000-row select table (sampled). Not needed: L5 covers any length by
  the argmax argument.
- B2–B4 beyond their windows and lengths (see above). A full proof of the code
  would need a mechanised translation-invariance argument or a verified
  transcription.
- Runs seeded from a checkpoint on the byte cell (`bulk_load_pages` writes pages
  without a row log, so Statement A does not cover the seeded prefix; it covers
  every store after the seed if the seed is taken as an initial flat memory, which
  the Lean model can express only for the empty start).

## Proposed rows for `docs/INTERP_PROOF_COVERAGE.md` (not applied)

```
### B-mem. Byte-addressed memory — `docs/PROOF_BYTE_MEMORY.md`
| item | EXH | HYP | SUP | Z3 | LEAN |
|---|---|---|---|---|---|
| byte cell decompose / compose / offsets (fp64, built constants) | ✅ all 2^32 (`bytemem-sweep-*of16`) | ➖ | ➖ | ✅ ZD/ZO/ZC-exact (`bytemem-z3-fp64-*`); ZC per-order queued | ➖ (integer lemma compose_decompose ✅) |
| byte cell width gate, nibble match, last-match select | ✅ (`bytemem-local`) | ➖ | ➖ | ✅ (`bytemem-z3-logic`) | ➖ |
| byte cell refines flat memory (any run, overlap/unaligned/wrap) | ✅ (`bytemem-cellseq-*`) bounded | ➖ | ➖ | ✅ (`bytemem-z3-logic`) inductive step; ✅ BMC ≤5 (`bytemem-z3-seq5`; ≤6 queued) | ✅ (`bytemem-lean`) any run |
| byte cell at fp32 | ❌ REFUTED (0x01000001) | ➖ | ➖ | ❌ REFUTED (models) | ➖ |
| ordinal-key softmax latest-wins margin (design) | ➖ | ➖ | ➖ | ✅ design (`bytemem-margin`) | ❌ |
| bytecam shim refines flat memory, no-wrap domain | ✅ (`bytemem-shim-w*-f*`, `-objects`, `-fp32`) bounded | ➖ | ➖ | ✅ (`bytemem-z3-logic`) (transcription) | ❌ |
| bytecam shim full domain | ❌ REFUTED (wrap, D1/D2); fix ✅ (`bytemem-shim-wrapfix`) bounded | ➖ | ➖ | ❌ REFUTED as written; ✅ modular fix | ❌ |
```

## Proposed text for the "Proofs" row of `docs/FEATURE_MATRIX.md` (not applied)

fp64 column, append: "Byte memory (`docs/PROOF_BYTE_MEMORY.md`): the designed
byte cell (variant, not shipped) refines flat byte memory for any run of
LI/SI/LC/SC at any 32-bit address — every 2^32 value exhausted for its fp64
arithmetic, Lean refinement for unbounded runs, Z3 for the match and the step;
the driver-side Doom shim is proven only away from the 2^32 wrap (wrap defect
found, fix proposed)." fp32 column, append: "The byte cell is not valid at
float32 (0x01000001 counterexample); the driver shim's fp32 object passes bounded
exhaustion."
