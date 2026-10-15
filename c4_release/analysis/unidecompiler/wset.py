#!/usr/bin/env python3
"""wset.py — the CANONICAL weight-set dump format for the universal decompiler.

A weight set is stored as a single ``.npz`` (zip of npz members, no pickle):

  ``meta``      json  {"format": "unidecomp-wset-1", "label": str|None,
                        "notes": str}
  ``t:<name>``  for every tensor: flat float64 NONZERO values, COO by value
                (indices are recoverable from the DSL listing; the raw dump
                stores only values + shape + row-wise index counts so the
                structure is fully reconstructible):
                actually simpler and lossless: we store the DENSE tensor when
                small (<= 2**20 nnz) as ``d:<name>`` float64 + ``s:<name>``
                shape; for the BIG sparse layers (fits-0.5B) we store COO:
                ``i:<name>`` int64 flat indices, ``v:<name>`` float64 values,
                ``s:<name>`` int64 shape.

Dense-vs-COO is chosen automatically at dump time (nnz * 3 <= numel -> COO).
The loader returns ``dict[name] = torch dense float64 tensor``; the blob is
fully reconstructed from either form bit-for-bit (float64 canonical).
"""
from __future__ import annotations

import io
import json
import os
from typing import Dict

import numpy as np

FORMAT = "unidecomp-wset-1"


def dump_weight_set(path: str, tensors: Dict[str, np.ndarray], label=None,
                    notes=""):
    """Serialize a dict of float arrays to the canonical .npz weight-set."""
    out: Dict[str, np.ndarray] = {}
    names = sorted(tensors.keys())
    for name in names:
        t = np.ascontiguousarray(np.asarray(tensors[name], dtype=np.float64))
        nnz = int(np.count_nonzero(t))
        if nnz * 3 <= t.size and t.size > 64:
            idx = np.flatnonzero(t.reshape(-1) != 0.0).astype(np.int64)
            vals = t.reshape(-1)[idx]
            out[f"i:{name}"] = idx
            out[f"v:{name}"] = vals
        else:
            out[f"d:{name}"] = t.reshape(-1)
        out[f"s:{name}"] = np.asarray(t.shape, dtype=np.int64)
    out["meta"] = np.frombuffer(
        json.dumps({"format": FORMAT, "label": label, "names": names,
                    "notes": notes}).encode("utf-8"), dtype=np.uint8)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    np.savez_compressed(path, **out)


def load_weight_set(path: str) -> Dict[str, np.ndarray]:
    """Load a .npz weight set back to dense float64 arrays (dict by name)."""
    z = np.load(path, allow_pickle=False)
    meta = json.loads(z["meta"].tobytes().decode("utf-8"))
    tensors: Dict[str, np.ndarray] = {}
    for name in meta["names"]:
        shape = tuple(int(x) for x in z[f"s:{name}"])
        if f"d:{name}" in z.files:
            tensors[name] = z[f"d:{name}"].reshape(shape)
        else:
            t = np.zeros(int(np.prod(shape)) if shape else 1, dtype=np.float64)
            t[z[f"i:{name}"]] = z[f"v:{name}"]
            tensors[name] = t.reshape(shape)
    return tensors


def load_meta(path: str):
    z = np.load(path, allow_pickle=False)
    return json.loads(z["meta"].tobytes().decode("utf-8"))
