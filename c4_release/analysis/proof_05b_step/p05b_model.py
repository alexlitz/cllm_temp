"""Sparse evaluator for the canonical llmvm-qwen2.5-0.5b weights (never densified).

Loads ``hf_release/llmvm-qwen2.5-0.5b/weights/llmvm_qwen05b.sparse.npz`` (881,546
non-zeros, state-dict sha 5bccf8bb...) and evaluates the stock Qwen2 forward with
every ``nn.Linear`` applied as a CSR sparse product -- the "CSR order": each output
is accumulated sequentially over its row's non-zeros in increasing column index.
``order='csr'`` uses scipy's CSR kernel (fast, single-threaded); ``order='csr_torch'``
uses ``torch.sparse_csr @ x``, the execution the A5 basin study gates
(``c4_min/_agent_a5_canonical_basin.py``); p05b_orders.py checks the two are
bit-identical.
``order='coo'`` applies the same matrices through ``torch.sparse.mm`` on a COO
tensor (a different summation order); ``dtype=float64`` evaluates the same float32
weights in double precision (reference for rounding-order analysis).

Vocabulary reduction (exact): every token outside VBASE..VBASE+307 has the same
embedding row (ONE + the three norm anchors), so all of them produce the same
logit; the head is evaluated on the 308 VM rows plus ONE representative "other"
row (token id 0).  ``check_other_rows_identical`` verifies that claim on the npz.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve()
REPO = HERE.parents[3]
# LLMVM_05B_PKG_DIR: prove/measure another package directory (e.g. a staged v3 package)
NPZ = Path(os.environ.get("LLMVM_05B_PKG_DIR", REPO / "hf_release" / "llmvm-qwen2.5-0.5b")) / "weights" / "llmvm_qwen05b.sparse.npz"
# The weights under proof are the package's: hash and non-zero count from its build
# manifest (v1 = 5bccf8bb...ee09 / 881,546; v2 = docs/REBUILD_05B_V2.md).
_MANIFEST = json.loads((NPZ.parents[1] / "build_manifest.json").read_text())
SHA = _MANIFEST["state_dict_sha256"]
NONZERO = _MANIFEST["nonzero"]

VBASE = 100_000
NVM = 308                      # VM token ids VBASE .. VBASE+307
OTHER = NVM                    # reduced index of the representative non-VM token
HID, NL, NH, NKV, HD, FF = 896, 24, 14, 2, 64, 4864
THETA = 1e6
EPS = 1e-6


def _raw():
    z = np.load(NPZ)
    info = json.loads(bytes(z["meta"]).decode())
    assert info["state_dict_sha256"] == SHA and info["nonzero"] == NONZERO
    out = {}
    for key, m in info["tensors"].items():
        out[key] = (z[f"i{m['slot']}"], z[f"v{m['slot']}"], tuple(m["shape"]))
    return out


def check_other_rows_identical(raw=None):
    """Every non-VM embedding row equals row 0 (so one representative suffices)."""
    raw = raw or _raw()
    idx, val, (V, D) = raw["model.embed_tokens.weight"]
    rows, cols = idx // D, idx % D
    ref = {int(c): float(v) for r, c, v in zip(rows, cols, val) if r == 0}
    outside = (rows < VBASE) | (rows >= VBASE + NVM)
    cnt = np.bincount(rows[outside], minlength=V)
    n_out = V - NVM
    assert (cnt[np.r_[0:VBASE, VBASE + NVM:V]] == len(ref)).all()
    for c, v in ref.items():
        sel = outside & (cols == c)
        assert sel.sum() == n_out and (val[sel] == np.float32(v)).all()
    return dict(other_rows=n_out, channels=sorted(ref), values=ref)


class Sparse05B:
    def __init__(self, order="csr", dtype=torch.float32, threads=None):
        if threads:
            torch.set_num_threads(threads)
        self.order, self.dtype = order, dtype
        self.raw = raw = _raw()
        idx, val, (V, D) = raw["model.embed_tokens.weight"]
        rows, cols = idx // D, idx % D
        E = np.zeros((NVM + 1, D), np.float32)
        sel = (rows >= VBASE) & (rows < VBASE + NVM)
        E[rows[sel] - VBASE, cols[sel]] = val[sel]
        sel0 = rows == 0
        E[OTHER, cols[sel0]] = val[sel0]
        self.E32 = torch.from_numpy(E)
        self.E = self.E32.to(dtype)
        self.head = self._mat_from_dense(E)
        self.layers = []
        for L in range(NL):
            p = f"model.layers.{L}."
            d = {}
            for nm in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                       "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
                d[nm.split(".")[1]] = self._mat(*raw[p + nm + ".weight"])
            for b in ("q_proj", "k_proj", "v_proj"):
                assert len(raw[p + f"self_attn.{b}.bias"][0]) == 0
            d["n1"] = self._vec(*raw[p + "input_layernorm.weight"])
            d["n2"] = self._vec(*raw[p + "post_attention_layernorm.weight"])
            self.layers.append(d)
        self.nf = self._vec(*raw["model.norm.weight"])
        inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.int64).float() / HD))
        self.inv_freq = inv

    # -- matrices -----------------------------------------------------------
    def _vec(self, idx, val, shape):
        v = torch.zeros(shape[0], dtype=torch.float32)
        v[torch.from_numpy(idx)] = torch.from_numpy(val)
        return v.to(self.dtype)

    def _mat(self, idx, val, shape):
        out_f, in_f = shape
        idx_t = torch.from_numpy(idx)
        rows, cols = idx_t // in_f, idx_t % in_f
        vals = torch.from_numpy(val).to(self.dtype)
        return self._build(rows, cols, vals, out_f, in_f)

    def _mat_from_dense(self, M):
        r, c = np.nonzero(M)
        return self._build(torch.from_numpy(r), torch.from_numpy(c),
                           torch.from_numpy(M[r, c]).to(self.dtype), M.shape[0], M.shape[1])

    def _build(self, rows, cols, vals, out_f, in_f):
        if self.order == "coo":
            return ("coo", torch.sparse_coo_tensor(torch.stack([rows, cols]), vals,
                                                   (out_f, in_f)))
        if self.order == "coo_rev":          # reversed entry order, still COO
            return ("coo", torch.sparse_coo_tensor(
                torch.stack([rows.flip(0), cols.flip(0)]), vals.flip(0), (out_f, in_f)))
        if self.order == "csr":              # scipy CSR: same per-row sequential order
            import scipy.sparse as sp      # as torch CSR (bit-equality: p05b_orders.py)
            M = sp.csr_matrix((vals.numpy(), (rows.numpy(), cols.numpy())), shape=(out_f, in_f))
            M.sort_indices()
            return ("scipy", M)
        counts = torch.bincount(rows, minlength=out_f)
        crow = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
        return ("csr", torch.sparse_csr_tensor(crow, cols, vals, size=(out_f, in_f)))

    @staticmethod
    def _apply(m, x):
        kind, S = m
        sh = x.shape
        x2 = x.reshape(-1, sh[-1])
        if kind == "scipy":
            y = torch.from_numpy(S @ np.ascontiguousarray(x2.numpy().T)).T
        else:
            y = torch.sparse.mm(S, x2.T).T if kind == "coo" else (S @ x2.T).T
        return y.reshape(*sh[:-1], S.shape[0])

    # -- forward ------------------------------------------------------------
    @staticmethod
    def _norm(x, w):
        var = x.pow(2).mean(-1, keepdim=True)
        return w * (x * torch.rsqrt(var + EPS))

    def _rope(self, T, pos0=0):
        pos = torch.arange(pos0, pos0 + T, dtype=torch.float32)
        freqs = (self.inv_freq[None, :, None].float() @ pos[None, None, :]).transpose(1, 2)
        emb = torch.cat((freqs, freqs), -1)
        return emb.cos().to(self.dtype)[:, None], emb.sin().to(self.dtype)[:, None]

    @staticmethod
    def _rot(x):
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
        return torch.cat((-x2, x1), -1)

    def _embed(self, ids):
        red = ids - VBASE
        red = torch.where((red >= 0) & (red < NVM), red, torch.full_like(red, OTHER))
        return self.E[red]

    @torch.inference_mode()
    def forward(self, ids, keep=None, taps=None, cache=None, want_cache=False):
        """ids: LongTensor [B, T] of ORIGINAL token ids.  Returns logits over the
        reduced vocabulary [B, T', 309] (T' = positions in ``keep`` or all).
        ``cache``: per-layer (k, v) of a shared prefix (from ``want_cache=True`` on
        a [1, P] call); the suffix then starts at position P -- the KV-cache
        execution of the literal generate loop.
        ``taps``: optional dict; keys ('pre',L) / ('mid',L) / ('gate',L) / 'resid'
        / 'final' present in it are filled with snapshots."""
        B, T = ids.shape
        P = 0 if cache is None else cache[0][0].shape[2]
        x = self._embed(ids)
        cos, sin = self._rope(T, P)
        mask = None
        if cache is not None:
            mask = torch.ones(T, P + T, dtype=torch.bool).tril(diagonal=P)
        new_cache = []
        for L, d in enumerate(self.layers):
            if taps is not None and ("pre", L) in taps:
                taps[("pre", L)] = x.clone()
            h = self._norm(x, d["n1"])
            q = self._apply(d["q_proj"], h).view(B, T, NH, HD).transpose(1, 2)
            k = self._apply(d["k_proj"], h).view(B, T, NKV, HD).transpose(1, 2)
            v = self._apply(d["v_proj"], h).view(B, T, NKV, HD).transpose(1, 2)
            q = q * cos + self._rot(q) * sin
            k = k * cos + self._rot(k) * sin
            if want_cache:
                new_cache.append((k.clone(), v.clone()))
            if cache is not None:
                pk, pv = cache[L]
                k = torch.cat((pk.expand(B, -1, -1, -1), k), 2)
                v = torch.cat((pv.expand(B, -1, -1, -1), v), 2)
            k = k.repeat_interleave(NH // NKV, dim=1)
            v = v.repeat_interleave(NH // NKV, dim=1)
            if taps is not None and ("score", L) in taps:
                taps[("score", L)] = (q @ k.transpose(-1, -2)) / math.sqrt(HD)
            if mask is None:
                a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            a = a.transpose(1, 2).reshape(B, T, NH * HD)
            x = x + self._apply(d["o_proj"], a)
            if taps is not None and ("mid", L) in taps:
                taps[("mid", L)] = x.clone()
            h = self._norm(x, d["n2"])
            g = self._apply(d["gate_proj"], h)
            u = self._apply(d["up_proj"], h)
            if taps is not None and ("gate", L) in taps:
                taps[("gate", L)] = g.clone()
            x = x + self._apply(d["down_proj"], F.silu(g) * u)
        if taps is not None and "resid" in taps:
            taps["resid"] = x.clone()
        if keep is not None:
            x = x[:, keep]
        h = self._norm(x, self.nf)
        if taps is not None and "final" in taps:
            taps["final"] = h.clone()
        out = self._apply(self.head, h)
        return (out, new_cache) if want_cache else out


def to_reduced(tok):
    r = tok - VBASE
    return r if 0 <= r < NVM else OTHER


if __name__ == "__main__":
    print(check_other_rows_identical())
    m = Sparse05B()
    print("layers", len(m.layers), "nnz ok")
