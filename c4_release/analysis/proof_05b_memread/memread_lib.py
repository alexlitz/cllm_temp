"""Shared helpers for the 0.5B memory/register read-path proofs.

Everything is read from the sparse weight dump produced by extract_weights.py
(the real built weights) -- no builder constant is trusted.
"""
import json, os
import numpy as np

D_HEAD, HALF, NPOS = 64, 32, 32768
F32 = np.float32
U32 = float(np.finfo(np.float32).eps) / 2      # unit roundoff 2^-24


class W:
    def __init__(self, d="/tmp/p2"):
        self.z = np.load(os.path.join(d, "weights.npz"))
        self.meta = json.load(open(os.path.join(d, "meta.json")))
        self.bands = self.meta["bands"]
        self.MID = self.meta["MID"]
        self.inv_freq = self.z["inv_freq"].astype(np.float64)      # exact f32 values
        self.cos = self.z["cos"][:, :HALF]                         # [pos, pair] f32
        self.sin = self.z["sin"][:, :HALF]
        assert np.array_equal(self.z["cos"][:, :HALF], self.z["cos"][:, HALF:])
        assert np.array_equal(self.z["sin"][:, :HALF], self.z["sin"][:, HALF:])
        self._dense = {}

    def band(self, name, i=0):
        return self.bands[name][0] + i

    def mid(self, name):
        return self.bands["MID"][0] + self.MID.index(name)

    def sparse(self, L, nm):
        return self.z[f"L{L}_{nm}_idx"], self.z[f"L{L}_{nm}_val"]

    def rows(self, L, nm, r0, r1):
        """dense float64 [r1-r0, 896] slice of a weight matrix"""
        idx, val = self.sparse(L, nm)
        m = np.zeros((r1 - r0, 896))
        s = (idx[:, 0] >= r0) & (idx[:, 0] < r1)
        m[idx[s, 0] - r0, idx[s, 1]] = val[s]
        return m

    def colnames(self):
        names = {}
        skip = ("VBIT", "QSPB", "CMP_STK", "ARITH_BITS", "ARITH_BYTE", "DIV_SMALL",
                "MOD_BIG", "MOD_SMALL", "MOD_BYTE2", "CMP_LT", "CMP_GT")
        for k, (s, n) in self.bands.items():
            if k in skip:
                continue
            for i in range(n):
                d = s + i
                if d not in names or n < names[d][1]:
                    names[d] = (f"MID.{self.MID[i]}" if k == "MID" else f"{k}{i}" if n > 1 else k, n)
        return {d: v[0] for d, v in names.items()}


def table_error(w):
    """max |table - exact| per pair over all 32768 positions (exact = float64
    cos/sin of position * float64(inv_freq_f32); float64 evaluation error
    < 1e-11 for arguments < 2^15, absorbed in the returned slack)."""
    p = np.arange(NPOS, dtype=np.float64)[:, None]
    ang = p * w.inv_freq[None, :]
    ec = np.abs(w.cos.astype(np.float64) - np.cos(ang)).max(0)
    es = np.abs(w.sin.astype(np.float64) - np.sin(ang)).max(0)
    return np.maximum(ec, es) + 1e-11


def pair_coeffs(q, k):
    """q, k: [..., 64].  score(delta) = sum_j A_j cos(theta_j delta) - B_j sin(theta_j delta)
    for the stock rotation q' = q*cos + rotate_half(q)*sin (complex q e^{i theta p})."""
    qr, qi, kr, ki = q[..., :HALF], q[..., HALF:], k[..., :HALF], k[..., HALF:]
    return qr * kr + qi * ki, qi * kr - qr * ki


def rot_f32(v, cos, sin):
    """the stock apply_rotary_pos_emb in float32: v*cos + rotate_half(v)*sin"""
    v = v.astype(F32)
    r, i = v[..., :HALF], v[..., HALF:]
    return np.concatenate([r * cos - i * sin, i * cos + r * sin], -1).astype(F32)


def silu(z):
    return z / (1.0 + np.exp(-z))
