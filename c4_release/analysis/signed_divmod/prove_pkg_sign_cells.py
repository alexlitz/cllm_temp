"""Exhaustive proof of the signed DIV/MOD sign cells of the min-param packages
(llmvm-fp64 version 3 = hf_release/c4-vm-minflop-v3, llmvm-fp32 version 2 =
hf_release/c4-vm-minflop-fp32-v2), on the shipped code, nothing sampled.

The signed DIV/MOD of both packages is three cells around the UNCHANGED unsigned divider:

    s_v, |v| = MAG(v);  s_d, |d| = MAG(d)          (sign read + magnitude)
    q_u, r_u = U(|v|, |d|)                        (the version-2 / version-1 unsigned cell)
    q = RESTORE(q_u, s_v XOR s_d),  r = RESTORE(r_u, s_v)
    (fp64 additionally: d == 0 -> (0, 0) by an explicit select)

Parts checked here (choose with --part, shard the 2^32 domains with --shard i/n):

  mag      for EVERY word x in [0, 2^32): MAG(x) == ([x >= 2^31], x if x < 2^31 else 2^32 - x),
           evaluated by the shipped cell function, compared as exact integers.
  restore  for EVERY word y in [0, 2^32) and n in {0, 1}: RESTORE(y, n) == (n ? -y : y) mod 2^32
           (fp64: the cell followed by its mod-2^32 floor fold, as shipped).
  xor      fp64: sign_xor_cell on the 4 sign pairs.  fp32: Python bool XOR (no cell).
  structure  the shipped composition function's source hash equals the one this proof was
           written against (signed_divmod_cells / _sdivmod_halves), and the unsigned divider's
           source hash equals the one DIV64 was proven on (fp64; minparam-div64-s0..7) — so
           U's lemma applies.  The fp32 U is _divmod_halves (U-DIV32, minparam-units).

With U(a, b) = (a div b, a mod b) for all a, b in [0, 2^32) (b = 0 -> q = 0; fp64 then
selects 0 for both), the composition equals c4.c's signed truncating division (the
reference isa.sdiv32 / isa.smod32; INT_MIN / -1 -> INT_MIN, b = 0 -> 0): |v|, |d| <= 2^31 are
valid U operands, and RESTORE negates mod 2^32.  That last step is the case split of the
SMT-LIB definition of bvsdiv / bvsrem (which is exactly this composition).

    python3 prove_pkg_sign_cells.py --pkg fp64 --part mag --shard 0/4
"""
import argparse
import hashlib
import inspect
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PKG = {"fp64": (os.path.join(ROOT, "hf_release", "c4-vm-minflop-v3"), "c4vm_minflop"),
       "fp32": (os.path.join(ROOT, "hf_release", "c4-vm-minflop-fp32-v2"), "c4vm_minflop_fp32")}
HASHES = os.path.join(HERE, "results", "pkg_sign_cells_src_hash.json")
DIV64_HASH = os.path.join(ROOT, "c4_release", "analysis", "proof_minparam_step", "results",
                          "div64_src_hash.json")
W = 1 << 32
CHUNK = 1 << 24


def sh(f):
    return hashlib.sha256(inspect.getsource(f).encode()).hexdigest()[:16]


def load(kind):
    path, mod = PKG[kind]
    sys.path.insert(0, path)
    m = __import__(mod + (".fp64_whole" if kind == "fp64" else ".fp32_limb"), fromlist=["x"])
    return m


def words(lo, hi):
    return torch.arange(lo, hi, dtype=torch.int64)


def check_mag(kind, m, lo, hi):
    for a in range(lo, hi, CHUNK):
        x = words(a, min(a + CHUNK, hi))
        s_ref = x >= (1 << 31)
        mag_ref = torch.where(s_ref, W - x, x)
        if kind == "fp64":
            s, mg = m.sign_magnitude_cell(x.to(torch.float64))
            s_ok = torch.equal(s, s_ref.to(torch.float64))
            mg_i = mg.to(torch.int64)
            ok = s_ok and torch.equal(mg, mg_i.to(torch.float64)) and torch.equal(mg_i, mag_ref)
        else:
            xh = (x >> 16).to(torch.float32); xl = (x & 0xFFFF).to(torch.float32)
            s, mh, ml = m.sign_magnitude_halves(xh, xl)
            ok = torch.equal(s, s_ref)
            mhi, mli = mh.to(torch.int64), ml.to(torch.int64)
            ok = ok and torch.equal(mh, mhi.to(torch.float32)) and torch.equal(ml, mli.to(torch.float32))
            ok = ok and bool(((mli >= 0) & (mli < 65536) & (mhi >= 0) & (mhi < 65536)).all())
            ok = ok and torch.equal(mhi * 65536 + mli, mag_ref)
        if not ok:
            return f"first failing chunk starts at {a:#x}"
    return None


def check_restore(kind, m, lo, hi):
    for a in range(lo, hi, CHUNK):
        y = words(a, min(a + CHUNK, hi))
        for n in (0, 1):
            ref = (W - y) % W if n else y
            if kind == "fp64":
                out = m.sign_restore_cell(y.to(torch.float64),
                                          torch.full(y.shape, float(n), dtype=torch.float64),
                                          0xFFFFFFFF)
                oi = out.to(torch.int64)
                ok = torch.equal(out, oi.to(torch.float64)) and torch.equal(oi, ref)
            else:
                yh = (y >> 16).to(torch.float32); yl = (y & 0xFFFF).to(torch.float32)
                nh, nl = m.sign_restore_halves(yh, yl, torch.full(y.shape, bool(n)))
                hi_, lo_ = nh.to(torch.int64), nl.to(torch.int64)
                ok = torch.equal(nh, hi_.to(torch.float32)) and torch.equal(nl, lo_.to(torch.float32))
                ok = ok and bool(((lo_ >= 0) & (lo_ < 65536) & (hi_ >= 0) & (hi_ < 65536)).all())
                ok = ok and torch.equal(hi_ * 65536 + lo_, ref)
            if not ok:
                return f"first failing chunk starts at {a:#x}, n={n}"
    return None


def structure(kind, m):
    got = {}
    if kind == "fp64":
        got["signed_divmod_cells"] = sh(m.signed_divmod_cells)
        got["_divmod_candidates"] = sh(m.Fp64WholeFullISAVM._divmod_candidates)
        got["divmod_logsink_batched"] = sh(m.divmod_logsink_batched)
        div64 = json.load(open(DIV64_HASH))["divmod_logsink_batched"]
        if got["divmod_logsink_batched"] != div64:
            return got, f"unsigned divider source differs from DIV64's ({div64})"
        xs = [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)]
        for a, b in xs:
            r = m.sign_xor_cell(torch.tensor([a], dtype=torch.float64),
                                torch.tensor([b], dtype=torch.float64))
            if float(r[0]) != float(int(a) ^ int(b)):
                return got, f"xor({a},{b})"
    else:
        got["_sdivmod_halves"] = sh(m.Fp32LimbFullISAVM._sdivmod_halves)
        got["_divmod_halves"] = sh(m.Fp32LimbFullISAVM._divmod_halves)
    rec = json.load(open(HASHES)) if os.path.exists(HASHES) else {}
    if kind not in rec:
        rec[kind] = got
        os.makedirs(os.path.dirname(HASHES), exist_ok=True)
        json.dump(rec, open(HASHES, "w"), indent=1)
    if rec[kind] != got:
        return got, f"source hashes {got} differ from the recorded {rec[kind]}"
    return got, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", choices=["fp64", "fp32"], required=True)
    ap.add_argument("--part", choices=["mag", "restore", "structure"], required=True)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    m = load(a.pkg)
    i, n = (int(x) for x in a.shard.split("/"))
    lo, hi = (W * i) // n, (W * (i + 1)) // n
    t0 = time.time()
    if a.part == "structure":
        got, err = structure(a.pkg, m)
        dom = "source hashes + xor table"
    else:
        err = (check_mag if a.part == "mag" else check_restore)(a.pkg, m, lo, hi)
        dom = f"every word in [{lo:#x}, {hi:#x})" + (" x n in {0,1}" if a.part == "restore" else "")
        got = None
    wall = time.time() - t0
    if err:
        print(f"PROOF_RESULT: REFUTED {a.pkg} {a.part} shard {a.shard}: {err}")
        return 1
    print(f"PROOF_RESULT: PROVEN {a.pkg} signed-divmod {a.part} cell exact on {dom} "
          f"(shipped code{'; ' + json.dumps(got) if got else ''}); {wall:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
