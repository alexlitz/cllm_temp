#!/usr/bin/env python3
"""corruptions.py — the perturbed / corrupted / unknown probe set.

  perturb(path, n, eps, seed)  change n random nonzero weights by ±eps
  delete_block(path, seed)     structurally corrupt: ZERO one whole tensor
                               (the 'delete a block' corruption)
  random_sparse_like(path,seed)  a random sparse tensor set of similar shape
  shuffle(path, seed)          shuffle all nonzero values across positions

W-Dec ADVERSARIAL LOOKALIKES (signature-soundness probes; each is a
deliberate near-miss of one structural signature — see soundness.py):

  shuffle_within(path, seed)   permute nonzero values WITHIN each tensor:
                               shape census, global value histogram AND
                               per-tensor value histograms all preserved;
                               only positions move (kills the positional
                               diff / shuffle tier's multiset-equal test).
  row_shuffle(path, seed)      permute ROWS of every >=2-D tensor: every
                               signature above PLUS the per-row motif census
                               is EXACTLY preserved (each row keeps its own
                               values); the machine is different only in
                               which row sits where.
  swap_tensor_values(p, seed)  swap the value sets of two same-nnz tensors:
                               shape census and GLOBAL value histogram
                               preserved, per-tensor histograms moved.
  rescale(path, factor)        multiply every value by a non-power-of-two
                               factor: every value family shifts decades
                               (kills the value-histogram signature) while
                               shapes are untouched.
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


# --------------------------------------------------------------------------- #
# W-Dec adversarial lookalikes (signature-soundness probes; soundness.py)
# --------------------------------------------------------------------------- #
def shuffle_within(src: str, out_dir: str, seed: int) -> str:
    """Permute the nonzero values WITHIN each tensor.  The shape census, the
    global value histogram AND every per-tensor value histogram are exactly
    preserved — only positions move."""
    rng = np.random.default_rng(seed)
    t = wset.load_weight_set(src)
    for k in sorted(t.keys()):
        flat = t[k].reshape(-1).copy()
        nz = np.flatnonzero(flat != 0.0)
        if len(nz) > 1:
            flat[nz] = flat[rng.permutation(nz)]
        t[k] = flat.reshape(t[k].shape)
    base = os.path.basename(src)[:-4]
    dst = os.path.join(out_dir, f"{base}__shufwithin_s{seed}.npz")
    wset.dump_weight_set(dst, t, label=None, notes="within-tensor shuffle")
    return dst


def row_shuffle(src: str, out_dir: str, seed: int) -> str:
    """Permute the ROWS of every >=2-D tensor (axis 0).  Every signature is
    exactly preserved — shapes, global + per-tensor value histograms, and
    the per-row motif census (each row keeps its own values) — the machine
    differs only in which row sits where."""
    rng = np.random.default_rng(seed)
    t = wset.load_weight_set(src)
    for k in sorted(t.keys()):
        a = t[k]
        if a.ndim >= 2 and a.shape[0] > 1:
            t[k] = a[rng.permutation(a.shape[0])]
    base = os.path.basename(src)[:-4]
    dst = os.path.join(out_dir, f"{base}__rowshuf_s{seed}.npz")
    wset.dump_weight_set(dst, t, label=None, notes="row permutation")
    return dst


def swap_tensor_values(src: str, out_dir: str, seed: int) -> str:
    """Swap the complete value sets of two tensors with equal nnz counts:
    the shape census and the GLOBAL value histogram are preserved while the
    per-tensor histograms move (the cross-tensor distribution changes)."""
    rng = np.random.default_rng(seed)
    t = wset.load_weight_set(src)
    by_nnz = {}
    for k in sorted(t.keys()):
        c = int(np.count_nonzero(t[k]))
        if c > 0:
            by_nnz.setdefault(c, []).append(k)
    pairs = [ks for c, ks in sorted(by_nnz.items()) if len(ks) >= 2]
    if not pairs:
        return shuffle_within(src, out_dir, seed)
    ks = pairs[int(rng.integers(len(pairs)))]
    k1, k2 = ks[0], ks[1]
    a1 = t[k1].reshape(-1).copy()
    a2 = t[k2].reshape(-1).copy()
    t[k1] = a2.reshape(t[k1].shape)
    t[k2] = a1.reshape(t[k2].shape)
    base = os.path.basename(src)[:-4]
    dst = os.path.join(out_dir, f"{base}__tswap_s{seed}.npz")
    wset.dump_weight_set(dst, t, label=None,
                         notes=f"tensor value swap {k1}<->{k2}")
    return dst


def rescale(src: str, out_dir: str, factor: float) -> str:
    """Multiply every value by a non-power-of-two factor: every value family
    shifts (the value-histogram signatures die) while the shape census is
    untouched and the motif grammar — deliberately scale-invariant at the
    CLASS level — shifts only at the unit/digit boundaries."""
    t = wset.load_weight_set(src)
    for k in sorted(t.keys()):
        t[k] = t[k] * factor
    base = os.path.basename(src)[:-4]
    dst = os.path.join(out_dir, f"{base}__rescale_{factor:g}.npz")
    wset.dump_weight_set(dst, t, label=None, notes=f"rescaled x{factor:g}")
    return dst
