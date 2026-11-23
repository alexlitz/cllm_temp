# Byte-memory implementation and measured gate

[draft — pending review]

Base: `d554f005` plus the inherited BYTEPOS-gated, marker-permitting L6 wacopy
repair. The repaired source is frozen at `726dee73`. `byte_memory_oracle.py` is an
independent CPU byte map, with per-byte modulo-2^32 addressing and zero fill.
The serialized step remains 35 tokens. SC writes one byte; its MEM value is
zero-extended. LC sign-extends the selected byte.

The model retains stock 24 layers, hidden 896, FFN 4864, 14 query/2 KV
heads, tied embeddings, and the zero-valued MNP row. The phase address CAM
continues to have a finite history horizon; this work does not certify an
unbounded context or memory capacity.

| Resource | Use |
|---|---|
| ADRB16 / MQB16 | Eight nibble phases for full 32-bit byte addresses |
| Old VALB32 | Raw key base address gathered from emitted MADDR or previous STK |
| Old LMV32 | LMV8 result, emitted key byte8, seven key carries; remaining lanes spare |
| QAXB16 + QSPB16 | One raw32 query buffer, used on disjoint AX/STK rows |
| MQB4 eight lanes | Query carries for +0..7, replacing the special bp+4 path |
| L5 heads10..13 | Four raw address bytes for each MVAL/early AX key |
| L22 head7 | One queried byte per output-byte row |
| L6 heads0..3 | Released former full-word value gathering |
| G_MNPE = MSEL35 | Existing emitted-zero sink; never gains address phases |
| TB8..31, OPB2first32 | Reserved for the concurrent MUL/shift work |

Each store's emitted MVAL byte at row30+k becomes a key for base+k. SC enables
only k=0. SI/SC also form the same keys from their already emitted AX bytes at
rows6+k, using the previous STK address. This forwards the store to the later
STK section before MEM is emitted and handles partial overlaps without a host
patch or a separate full-word equality mux. All values are emitted-token-derived.

Each LI/STK/LEV output byte queries its own address. LC uses the same single-byte
query for all output rows, copying byte0 and sign-filling bytes1..3. Independent
hits and missing-byte sinks permit mixed present/absent words. Query and key
base+offset computation must wrap across every nibble, including 0xffffffff.

CPU fixtures cover unaligned reads, overlap, byte-preserving SC, signed LC,
wraparound, independent zero fill, and same-step SI/SC stack forwarding.
The repaired gate passes **20/20 programs, 153 complete frames and 5,375 emitted
tokens**, including markers, all eight MEM fields and clean halt. These are
per-sequence token counts; equal-length cases share batched model forwards.
It used 74.835 seconds including model build and 3,285.69 MiB peak CPU RSS.
The actual stock model has 494,032,768 parameters, 889 used residual lanes and
at most 3,472 FFN units in a layer. The longest tested prompt plus output is
511 tokens. No integrated throughput, unbounded-history or full-ISA result is
claimed here. All20 fixtures and36 fast CPU tests pass.

The independent oracle also supports the canonical MUL/SHL/SHR semantics for
the later coupled gate: low32 product, unmasked shift count, SHL>=32 zero, and
arithmetic SHR>=32 sign fill. The local compiled checkpoint precedes the
separate arithmetic and16-bit fetch integrations; those require a combined
rerun. The original instruction-fetch limit remains8 bits in this local gate.

Evidence:
- `analysis/autonomous_qwen05b/byte_memory_gate_repaired.json` records every
  case, first-failure machinery, fixed config and hashes of builder, oracle,
  codec and validators. Model calls use only input_ids and the causal cache.
- `byte_memory_gate_first.json` freezes the initial15/16 result at `b94d76e2`:
  overlapping SI words first differ at step9, offset9 (AX high byte0x11 vs0xcc).
- `byte_overlap_diagnostic.json` records the teacher-forced attention diagnosis,
  separately from validation: old same-address key score4,916,884 exceeds the
  newer key score4,916,832.5 because phase/residual amplitudes vary slightly.
- `byte_memory_gate_saturated.json` freezes the unsuccessful phase-only attempt
  at `b1ec897a`; it also passes15/16. That change was reverted at `980d861f`.
- The successful repair, first measured independently at `e2bf21ad` and
  incorporated as `726dee73`, adds a small negative-sine quadrature to the
  existing recency key: cos(delta)-0.25*sin(delta). It gives nearby duplicate
  addresses a useful recency slope. It changes finite-history margins, so
  aged/live/missing tests and the coupled gate remain separate evidence.

Same-step SI/SC forwarding passes both exact and partial stack overlap.
SC→LI, word→LC, independently missing bytes, modulo32 address wrap, signed LC,
ENT imm0x40000000, whole-word0xffffffff↔0 overwrites, and byte overwrites within
words are all covered by literal fixture answers and full emitted-token checks.

## Canonical coupled gate

After integration with MUL/shifts, comparisons, bitwise operations, LEA and
16-bit fetch, the combined build passes **128/128 programs**, covering 1,495
frames and 52,453 sequence tokens with 23,302 physical forwards. The full
byte-memory fixtures and eight history cases all pass, including both 71-frame
aged live/missing reads. Peak RSS is 3,323.79 MiB, band usage 889 and maximum
FFN occupancy 3,688. All measured source hashes, including the independent byte
oracle, match the finished artifact:
`analysis/autonomous_qwen05b/integrated_byte_isa_history.json`.
