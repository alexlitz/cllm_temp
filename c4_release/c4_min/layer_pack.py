"""Pack a sequential list of FFN blocks into as few layers as their data dependencies allow.

The qwen_full_vm builders emit one block per layer, so independent per-op chains (CMP,
bitwise, SHL, SHR, ...) are stacked end to end. Every block's FFN output is ADDED to the
residual, so blocks with no data dependency between them can share a layer: the merged
FFN is the concatenation of their hidden units.

Dependencies (from each block's read set = nonzero W_up/W_gate input columns, and write set
= nonzero W_down output rows):
  * read-after-write: a block reading dim d goes strictly after every earlier writer of d;
  * write-after-read: a block writing d goes at or after every earlier reader of d (same
    layer is fine: within a layer every unit reads the layer input before any add);
  * attention anchors (blocks whose layer also carries an attention head) keep their
    relative order, one anchor per layer, and are treated as reading every dim written
    by any earlier block (conservative: the head's reads are not modelled per dim).

RMSNorm caveat: a moved block normalizes a different residual (fewer scratch dims set).
The builds use a dominant RMSNorm compensator lane, so this should be invisible, but every
packed build must be re-gated byte-exact.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch


def _rw(spec) -> Tuple[set, set]:
    up, gate, down = spec["W_up"], spec["W_gate"], spec["W_down"]
    reads = set(torch.nonzero((up != 0).any(0) | (gate != 0).any(0)).flatten().tolist())
    writes = set(torch.nonzero((down != 0).any(1)).flatten().tolist())
    bd = spec.get("b_down")
    if bd is not None:
        writes |= set(torch.nonzero(bd != 0).flatten().tolist())
    return reads, writes


def _pad_cols(t, n):
    return t if t.shape[1] == n else torch.cat([t, t.new_zeros(t.shape[0], n - t.shape[1])], 1)


def _pad_rows(t, n):
    return t if t.shape[0] == n else torch.cat([t, t.new_zeros(n - t.shape[0], *t.shape[1:])], 0)


def merge_ffn(specs: Sequence[dict]) -> dict:
    D = max(s["W_up"].shape[1] for s in specs)          # residual width (specs may be truncated)
    specs = [dict(s, W_up=_pad_cols(s["W_up"], D), W_gate=_pad_cols(s["W_gate"], D),
                  W_down=_pad_rows(s["W_down"], D),
                  b_down=None if s.get("b_down") is None else _pad_rows(s["b_down"], D))
             for s in specs]
    out = {"W_up": torch.cat([s["W_up"] for s in specs], 0),
           "b_up": torch.cat([s["b_up"] for s in specs], 0),
           "W_gate": torch.cat([s["W_gate"] for s in specs], 0),
           "b_gate": torch.cat([s["b_gate"] for s in specs], 0),
           "W_down": torch.cat([s["W_down"] for s in specs], 1)}
    bds = [s.get("b_down") for s in specs if s.get("b_down") is not None]
    out["b_down"] = sum(bds) if bds else None
    return out


def pack(block_specs: List[Tuple[str, dict]], anchors: Sequence[str]) -> Tuple[List[Tuple[str, dict]], Dict[str, int]]:
    """Return (packed [(name, merged_spec)], {block_name: layer}). ``anchors`` = names of
    blocks whose layer carries an attention head."""
    rw = [_rw(s) for _, s in block_specs]
    anchor_set = set(anchors)
    layer: List[int] = []
    last_anchor = -1
    for i, (name, _) in enumerate(block_specs):
        r, w = rw[i]
        lo = 0
        for j in range(i):
            rj, wj = rw[j]
            if (r & wj) or (name in anchor_set and wj):
                lo = max(lo, layer[j] + 1)          # read-after-write (anchors read all)
            if w & rj:
                lo = max(lo, layer[j])              # write-after-read
            if w & wj and (r & wj):
                lo = max(lo, layer[j] + 1)
        if name in anchor_set:
            lo = max(lo, last_anchor + 1)
            # an anchor's layer may not already hold another anchor
            while any(layer[k] == lo and block_specs[k][0] in anchor_set for k in range(i)):
                lo += 1
            last_anchor = lo
        layer.append(lo)
    n = max(layer) + 1
    groups: List[List[int]] = [[] for _ in range(n)]
    for i, l in enumerate(layer):
        groups[l].append(i)
    packed = []
    for g in groups:
        names = "+".join(block_specs[i][0] for i in g)
        packed.append((names, merge_ffn([block_specs[i][1] for i in g]) if len(g) > 1
                       else block_specs[g[0]][1]))
    return packed, {block_specs[i][0]: layer[i] for i in range(len(block_specs))}
