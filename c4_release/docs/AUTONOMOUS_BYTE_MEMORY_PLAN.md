# Byte-memory implementation plan

[draft — pending review]

Base: `d554f005` plus the inherited BYTEPOS-gated, marker-permitting L6 wacopy
repair. This plan is not a measured model result. `byte_memory_oracle.py` is an
independent CPU byte map, with per-byte modulo-2^32 addressing and zero fill.
The serialized step remains 35 tokens. SC writes one byte; its MEM value is
zero-extended. LC sign-extends the selected byte.

The planned model retains stock 24 layers, hidden 896, FFN 4864, 14 query/2 KV
heads, tied embeddings, and the zero-valued MNP row. The phase address CAM
continues to have a finite history horizon; this work does not certify an
unbounded context or memory capacity.

| Resource | Planned use |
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
Weight construction and genuine autoregressive gates remain to be completed.
