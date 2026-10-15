#!/usr/bin/env python3
"""corruptions.py — the perturbed / corrupted / unknown probe set.

  perturb(path, n, eps, seed)  change n random nonzero weights by ±eps
  delete_block(path, seed)     structurally corrupt: ZERO one whole tensor
                               (the 'delete a block' corruption)
  random_sparse_like(path,seed)  a random sparse tensor set of similar shape
  shuffle(path, seed)          shuffle all nonzero values across positions
"""
from __future__ import annotations

import os

import numpy as np

from . import wset


def _mutate(src: str, dst: str, fn) -> str:
    t = wset.load_weight_set(src)
    t = fn(t)
    wset.dump_weight_set(dst, t, label=None, notes=os.path.basename(dst))
    return dst


def perturb(src: str, out_dir: str, n: int, eps: float, seed: int) -> str:
    rng = np.random.default_rng(seed)

    def fn(t):
        names = sorted(t.keys())
        for _ in range(n):
            k = names[int(rng.integers(len(names)))]
            arr = t[k]
            nz = np.flatnonzero(arr.reshape(-1) != 0.0)
            if len(nz) == 0:
                continue
            i = int(nz[int(rng.integers(len(nz)))])
            delta = eps * (1.0 if rng.integers(2) else -1.0)
            flat = arr.reshape(-1)
            flat[i] = flat[i] + delta
        return t
    base = os.path.basename(src)[:-4]
    dst = os.path.join(out_dir, f"{base}__perturb{n}_eps{eps:g}_s{seed}.npz")
    return _mutate(src, dst, fn)


def delete_block(src: str, out_dir: str, seed: int) -> str:
    rng = np.random.default_rng(seed)

    def fn(t):
        names = [k for k in sorted(t.keys()) if np.count_nonzero(t[k]) > 0]
        k = names[int(rng.integers(len(names)))]
        t[k] = np.zeros_like(t[k])
        return t
    base = os.path.basename(src)[:-4]
    dst = os.path.join(out_dir, f"{base}__delblock_s{seed}.npz")
    return _mutate(src, dst, fn)


def random_sparse_like(src: str, out_dir: str, seed: int) -> str:
    """A random sparse tensor set with the SAME shapes and nnz counts."""
    rng = np.random.default_rng(seed)
    t = wset.load_weight_set(src)
    out = {}
    for k in sorted(t.keys()):
        arr = t[k]
        flat = arr.reshape(-1)
        nz = np.flatnonzero(flat != 0.0)
        new = np.zeros_like(flat)
        # normal weights, similar magnitude scale to real nets
        scale = np.abs(flat[nz]).mean() if len(nz) else 1.0
        new[nz] = rng.standard_normal(len(nz)) * scale
        out[k] = new.reshape(arr.shape)
    base = os.path.basename(src)[:-4]
    dst = os.path.join(out_dir, f"{base}__random_s{seed}.npz")
    wset.dump_weight_set(dst, out, label=None, notes="random sparse unknown")
    return dst


def shuffle(src: str, out_dir: str, seed: int) -> str:
    rng = np.random.default_rng(seed)
    t = wset.load_weight_set(src)
    vals, pos = [], []
    for k in sorted(t.keys()):
        flat = t[k].reshape(-1)
        nz = np.flatnonzero(flat != 0.0)
        pos += [(k, int(i)) for i in nz.tolist()]
        vals += flat[nz].tolist()
    order = rng.permutation(len(vals))
    for k in sorted(t.keys()):
        t[k] = np.zeros_like(t[k])
    for (k, i), v in zip(pos, [vals[j] for j in order.tolist()]):
        t[k].reshape(-1)[i] = v
    base = os.path.basename(src)[:-4]
    dst = os.path.join(out_dir, f"{base}__shuffled_s{seed}.npz")
    wset.dump_weight_set(dst, t, label=None, notes="shuffled weights unknown")
    return dst
