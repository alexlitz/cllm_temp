# `c4_min/_archive/` — retired scratch (#929)

Standalone measurement runners **subsumed** by the anti-artifact infra
(`construction_analyzer` + the `c4_min/constructions/` namespace) and **not imported**
by any live module or test. Archived (not deleted) so their extra real-block builders
stay available as reference. Each still runs as `python -m c4_min._archive.<name>`.

## Retired here

| file | subsumed by | why archived (not deleted) |
|------|-------------|----------------------------|
| `_settle_decode_927.py` | `constructions.radix16_serial_decode` (analyzer-verified serial decode = 24 byte-exact) + `test_construction_analyzer_locks` decode-artifact guard | not imported anywhere; keeps the extra `build_radix4096_serial` / `build_radix4096_parallel` real-block builders as reference |

## KEPT in `c4_min/` (still imported — NOT retired)

These `_921` / `_926` / `_927` scripts are the **primitives / dependency layer** the
analyzer and the constructions build on (real imports, verified by grep):

- `_asap_schedule_921.py` — ASAP DAG longest-path depth; imported by
  `construction_analyzer`, `_decode_reconcile_926`, `_settle_divmod_927`,
  `constructions.token_pipeline`, `constructions.logsink_divmod`, the locks test.
- `_measure_critpath_921.py` — `_block_rw` + greedy critical-path UB; imported by
  `construction_analyzer`, `_decode_reconcile_926`, `_settle_divmod_927`,
  `_asap_schedule_921`, `constructions.logsink_divmod`.
- `_decode_reconcile_926.py` — the radix-16 decode emitters + `_DecL`; imported by
  `construction_analyzer`, `constructions.radix16_serial_decode`, the locks test.
- `_settle_divmod_927.py` — the byte-exact logsink divmod block-list +
  `_build_byte_exact_divmod`; imported by `constructions.logsink_divmod`, the locks
  test.

The per-op primitives (`nibble_logsink_blocks`, `nibble_muldivmod`, `mul_lookahead`,
`nibble_bitwise`, `div_radix16_*` / `div_kb_lookahead`, `attn_radix_div`'s GE-CAM
head, the `#916` compressed-base `microcode_div`) also stay in their home modules —
the constructions **assemble** them, they are not scratch.
