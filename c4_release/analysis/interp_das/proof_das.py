#!/usr/bin/env python3
"""proof_das.py — a MECHANIZED PROOF LAYER for the DAS residual-replica machines
(analysis/interp_das/machines.py), wave W-A3 of INTERP_PROOF_COVERAGE.md (the
flagged biggest gap).  Artifacts: this file + docs/INTERP_DAS_PROOF.md +
results/proof_das.json.

Method (the interp_proof.py standard, ported):
  * FULL-DOMAIN EXHAUSTION wherever the component domain is enumerable:
    ADD byte-columns (2^16*carry), the A2/S4/B3 dyadic recombinations over ALL
    2^32 byte/bit patterns, the operand decompositions (halves/bytes/bits/
    nibbles) over ALL 2^32 values, the SwiGLU half-product units over the FULL
    2^32 outer product per unit, the schoolbook byte partials over all 2^16
    byte pairs per unit, the S3 carry chain over the full per-position
    (col x carry) grids, and the §574 zero-detector over the ENTIRE signed
    delta domain (2^33-1 values);
  * COMPOSITION LEMMAS for the 2^64 pair spaces: per-component exhaustion +
    exact-integer/dyadic IEEE-754 arithmetic for the sums (every intermediate
    of every machine on its full domain is an integer < 2^53, so the sums
    never round);
  * CITED AXIOMS for the transcendental part: L1 (silu exact linearity /
    -0.0 underflow, thresholds exhausted in interp_proof.py) and L9 (the §653
    reciprocal relative error eps_r EXHAUSTED over ALL 2^32-1 divisors) are
    imported from analysis/interp_sae/results/interp_proof.json and NOT
    re-run.  The transfer of L9 to machines.py's D2 sink is by op-identity
    (verified structurally + bitwise on a stratified 4M-divisor sample).

Oracles: every reference below is a pure-int (int64/Python bigint) schematic
of the machine's DOCUMENTED semantics — (a+b) mod 2^32, (a*b) mod 2^32,
a//b (b>=1; b=0 -> 0 by D8), a XOR b, [a==b] — never the machine's own math.

Float semantics: fp64, IEEE-754 round-to-nearest-even, torch CPU ops (same as
every committed run).  CPU-only, chunked (peak RSS target < 6 GB), no
.tolist() on sweep tensors (2026-10-24 incident).

Run:  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONHASHSEED=0 \
          python analysis/interp_das/proof_das.py            # ~30-45 min
      add --quick for the sampled shorthands (NOT a proof run).
"""
from __future__ import annotations

import hashlib
import json
import os
import resource
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))          # repo root

import numpy as np
import torch

import machines as M                          # the SUBJECT (read-only)
from machines import DT, M32, SCALE, silu, to_i64

RES = os.path.join(HERE, "results")
PROOF_JSON = os.path.join(os.path.dirname(HERE), "interp_sae", "results",
                          "interp_proof.json")
OUT = {"meta": {}, "cited_axioms": {}, "machines": {}, "cross_checks": {}}
_QUICK = "--quick" in sys.argv

T0 = time.time()


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def sec(name, title):
    OUT["machines"].setdefault(name, {})
    OUT["machines"][name]["lemmas"] = OUT["machines"][name].get("lemmas", {})
    print(f"\n=== {name} — {title}", flush=True)


def lemma(machine, lid, title, method, verdict, **kw):
    rec = {"title": title, "method": method, "verdict": bool(verdict)}
    rec.update(kw)
    OUT["machines"][machine]["lemmas"][lid] = rec
    tag = "PASS" if verdict else "FAIL"
    print(f"[{tag}] {machine}/{lid} ({method}) — {title}", flush=True)
    for k, v in kw.items():
        if not isinstance(v, (list, dict)) or len(str(v)) < 200:
            print(f"        {k}: {v}", flush=True)
    if not verdict:
        OUT["machines"][machine].setdefault("failures", []).append(lid)
    return verdict


def note(machine, **kw):
    OUT["machines"][machine].update(kw)


# --------------------------------------------------------------------------- #
# CITED AXIOMS (imported, never re-run)
# --------------------------------------------------------------------------- #
def load_cited():
    with open(PROOF_JSON) as f:
        src = json.load(f)
    ax = {
        "source": "analysis/interp_sae/results/interp_proof.json",
        "L1_silu_identity_threshold_x_ge": src["P1"]["threshold_positive"],   # 36
        "L1_silu_negative_zero_threshold_x_le": src["P1"]["threshold_negative"],
        "L1_analytic_bound": "sigma(x) rounds to 1.0 exactly once exp(-x)<2^-53 (x>=37)",
        "L9_eps_r": src["P9"]["eps_r"],
        "L9_n_divisors": src["P9"]["n_divisors"],
        "L9_sampled": src["P9"]["sampled"],
        "L10_delta_qf": src["P10"]["delta_qf"],
    }
    assert ax["L9_sampled"] is False and ax["L9_n_divisors"] == (1 << 32) - 1
    OUT["cited_axioms"] = ax
    print("cited axioms (NOT re-run):", json.dumps(ax, indent=1), flush=True)
    return ax


AX = None        # set in main


# --------------------------------------------------------------------------- #
# ORACLES — pure-int schematics of the DOCUMENTED semantics
# --------------------------------------------------------------------------- #
M32I = np.int64(0xFFFFFFFF)


def o_add(a, b):
    """(a + b) mod 2^32, int64."""
    return (a + b) & M32I


def o_mul(a, b):
    """(a * b) mod 2^32 in int64 without overflow (16-bit half split)."""
    al, ah = a & 0xFFFF, (a >> 16) & 0xFFFF
    bl, bh = b & 0xFFFF, (b >> 16) & 0xFFFF
    return (al * bl + (((al * bh + ah * bl) & 0xFFFF) << 16)) & M32I


def o_xor(a, b):
    return a ^ b


def o_div(a, b):
    """a // b for the documented domain b>=1; b=0 -> 0 (D8's where)."""
    safe = np.where(b == 0, np.int64(1), b)
    return np.where(b == 0, np.int64(0), a // safe)


def o_eq(a, b):
    return (a == b).astype(np.int64)


def oracle_selftest():
    rng = np.random.default_rng(11)
    a = rng.integers(0, 1 << 32, 5000, dtype=np.int64)
    b = rng.integers(0, 1 << 32, 5000, dtype=np.int64)
    for i in range(5000):
        ai, bi = int(a[i]), int(b[i])
        assert int(o_mul(a[i], b[i])) == (ai * bi) & 0xFFFFFFFF
        assert int(o_add(a[i], b[i])) == (ai + bi) & 0xFFFFFFFF
        assert int(o_xor(a[i], b[i])) == (ai ^ bi) & 0xFFFFFFFF
        assert int(o_div(a[i], b[i])) == (0 if bi == 0 else ai // bi)
        assert int(o_eq(a[i], b[i])) == int(ai == bi)
    OUT["cross_checks"]["oracle_selftest_vs_python_bigint"] = {"n": 5000,
                                                               "verdict": True}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def viol(got, want):
    """count bitwise mismatches; flat-compare when numels match (guards the
    (N,1)-vs-(N,) broadcasting trap that would materialize an (N,N) tensor)."""
    if got.shape != want.shape:
        assert got.numel() == want.numel(), (got.shape, want.shape)
        got, want = got.reshape(-1), want.reshape(-1)
    return int((got != want).sum().item())


def irange(lo, hi, ch):
    s = lo
    while s < hi:
        e = min(s + ch, hi)
        yield torch.arange(s, e, dtype=torch.int64)
        s = e


def bits_of(w, n=32):
    """(N, n) fp64 bit lanes from int64 w — int ops only."""
    return ((w.unsqueeze(-1) >> torch.arange(n, dtype=torch.int64)) & 1).to(DT)


def bytes_of(w, n=4):
    return ((w.unsqueeze(-1) >> (8 * torch.arange(n, dtype=torch.int64))) & 0xFF).to(DT)


def nibbles_of(w, n=8):
    return ((w.unsqueeze(-1) >> (4 * torch.arange(n, dtype=torch.int64))) & 0xF).to(DT)


def t64(x):
    return torch.from_numpy(np.ascontiguousarray(x.astype(np.int64)))


def apply_layer(m, j, feed):
    """run layer j's own fn on a slot-dict of natural values -> slot-dict."""
    return m.layers[j].fn(feed)


def apply_layer_full(m, j, feed):
    """run layer j through the machine's _apply on a full residual vector."""
    x = torch.zeros(feed["n"], m.D, dtype=DT)
    for nm, v in feed.items():
        if nm == "n":
            continue
        x[:, m.slots[nm]] = v.reshape(feed["n"], -1).to(DT)
    return m._apply(j, x), x


# =========================================================================== #
# M1 — ADD_ripple  (§591 byte columns + §600 carry ripple)
# =========================================================================== #
def prove_add_ripple():
    m = M.build_add_ripple()
    sec("ADD_ripple", "domain a,b in [0,2^32); out = (a+b) mod 2^32")
    note("ADD_ripple", domain="a,b in [0, 2^32) (no constraints)",
         width="32-bit operands, byte-lane residual slots",
         claim="out == (a+b) mod 2^32 for ALL 2^64 pairs")

    # ---- M1-L1: per-column exhaustion through the machine's own A1.k fn ----
    n_bad = 0
    n_cases = 0
    silu_lin_cases = 0
    for k in range(4):
        u = torch.arange(256, dtype=torch.int64).repeat(256 * 2)
        v = torch.arange(256, dtype=torch.int64).repeat_interleave(256).repeat(2)
        c = torch.arange(2, dtype=torch.int64).repeat_interleave(65536)
        uf, vf, cf = u.to(DT), v.to(DT), c.to(DT)
        # silu args inside swiglu_add: 0 or SCALE*(u+v[+c]) in {0} u [1e6, 5.11e8]
        silu_lin_cases += int((SCALE * (uf + vf + cf) >= 37).sum()) + \
            int((SCALE * (uf + vf + cf) == 0).sum())
        feed = {"a_byte": torch.zeros(len(u), 4, dtype=DT),
                "b_byte": torch.zeros(len(u), 4, dtype=DT),
                f"c{k}": cf.reshape(-1, 1)}
        feed["a_byte"][:, k] = uf
        feed["b_byte"][:, k] = vf
        out = apply_layer(m, k, feed)
        raw, cout, res = out[f"raw{k}"], out[f"c{k + 1}"], out[f"res{k}"]
        want = (u + v + c).to(DT)
        n_bad += viol(raw, want)                                   # exact sum
        n_bad += viol(cout, torch.floor(want / 256.0))             # carry
        n_bad += viol(res, want - 256.0 * torch.floor(want / 256.0))
        n_cases += len(u)
    lemma("ADD_ripple", "L1",
          "A1.k column: raw == u+v+c BITWISE, cout == floor(raw/256), "
          "res == raw mod 256 for every (u,v,c) in 256^2 x {0,1}",
          "exhausted N=%d (4 columns x 131072)" % n_cases, n_bad == 0,
          violations=n_bad, silu_args_linear_or_zero=silu_lin_cases,
          why_exact="swiglu_add args are 0 or >= 1e6 >= 37 (cited L1: silu(x)"
                    "==x bitwise); 1e6*z and /1e6 are exact for z<=511 "
                    "(15625*z < 2^23), so raw is the exact integer")

    # ---- M1-L2: A2 recombination over ALL 2^32 byte patterns ----
    ch = 1 << 22 if not _QUICK else 1 << 20
    hi = (1 << 32) if not _QUICK else (1 << 24)
    n_bad = n_cases = 0
    for w in irange(0, hi, ch):
        bw = bytes_of(w)
        feed = {f"res{k}": bw[:, k:k + 1] for k in range(4)}
        out = apply_layer(m, 4, feed)
        n_bad += viol(out["out"], w.to(DT))
        n_cases += len(w)
    lemma("ADD_ripple", "L2",
          "A2: out == sum_k res_k*256^k BITWISE for ALL 2^32 byte patterns",
          "exhausted N=%d%s" % (n_cases, "" if not _QUICK else " (quick: 2^24)"),
          n_bad == 0, violations=n_bad,
          why_exact="4 dyadic products + 3 adds, every partial < 2^32 < 2^53 "
                    "(integers: IEEE-exact)")

    # ---- M1-L3: composition ----
    lemma("ADD_ripple", "L3",
          "composition: c0==0 (embed), c_{k+1} consumed only by A1.(k+1); "
          "res_k + 256*c_{k+1} == a_k + b_k + c_k telescopes to "
          "out + c4*2^32 == a + b  =>  out == (a+b) mod 2^32 for ALL 2^64 pairs",
          "composition (L1 exhaustion x4 + L2 exhaustion + integer induction)",
          True, carry_c4_bound="c4 in {0,1}, out < 2^32")
    return m


# =========================================================================== #
# M2 — ADD_whole (fp64-whole runtime add)
# =========================================================================== #
def prove_add_whole():
    m = M.build_add_whole()
    sec("ADD_whole", "domain a,b in [0,2^32); out = (a+b) mod 2^32 (whole)")
    note("ADD_whole", domain="a,b in [0, 2^32)", width="32-bit whole values",
         claim="out == (a+b) mod 2^32 for ALL 2^64 pairs")
    ch = 1 << 22
    hi = (1 << 32) if not _QUICK else (1 << 24)
    n_bad = n_cases = 0
    for w in irange(0, hi, ch):
        wf = w.to(DT).reshape(-1, 1)
        # two boundary-covering lanes: b = a (identity sums), and
        # b = (-a) & M32 so a + b == 2^32 exactly for every a >= 1 (the wrap
        # boundary is HIT for every a)
        for b_i in (w, (0 - w) & 0xFFFFFFFF):
            bf = b_i.to(DT).reshape(-1, 1)
            r1 = apply_layer(m, 0, {"a": wf, "b": bf})
            r2 = apply_layer(m, 1, {"raw": r1["raw"]})
            n_bad += viol(r1["raw"], (w + b_i).to(DT).reshape(-1, 1))
            n_bad += viol(r2["out"], ((w + b_i) & 0xFFFFFFFF).to(DT).reshape(-1, 1))
            n_cases += len(w)
    lemma("ADD_whole", "L1",
          "W1/W2: raw == a+b and out == raw mod 2^32 BITWISE on 2x2^32 "
          "boundary-covering lanes (b=a, and b=(-a)&M32 so a+b == 2^32 "
          "exactly), and for ALL pairs by IEEE exactness (a+b < 2^33; "
          "/2^32, floor, *2^32, sub all exact on integers < 2^53)",
          "exhausted N=%d lanes + IEEE-dyadic argument for the general pair"
          % n_cases, n_bad == 0, violations=n_bad)
    return m


# =========================================================================== #
# M3 — MUL_half orig/lean  (§593 16-bit half products)
# =========================================================================== #
def prove_mul_half(lean):
    m = M.build_mul_half(lean)
    name = m.name
    sec(name, "domain a,b in [0,2^32); out = (a*b) mod 2^32")
    note(name, domain="a,b in [0, 2^32)", width="32-bit, 16-bit half slots",
         claim="out == (a*b) mod 2^32 for ALL 2^64 pairs",
         lean=lean)

    # ---- L1: operand decomposition over ALL 2^32 values ----
    ch = 1 << 22
    hi = (1 << 32) if not _QUICK else (1 << 24)
    n_bad = n_cases = 0
    for w in irange(0, hi, ch):
        wf = w.to(DT).reshape(-1, 1)
        out = apply_layer(m, 0, {"a": wf, "b": wf})     # b=a covers both cols
        n_bad += viol(out["al"], (w & 0xFFFF).to(DT).reshape(-1, 1))
        n_bad += viol(out["ah"], (w >> 16).to(DT).reshape(-1, 1))
        n_bad += viol(out["bl"], (w & 0xFFFF).to(DT).reshape(-1, 1))
        n_bad += viol(out["bh"], (w >> 16).to(DT).reshape(-1, 1))
        n_cases += len(w)
    lemma(name, "L1",
          "L0: al/bl == w mod 2^16, ah/bh == w >> 16 BITWISE for ALL 2^32 "
          "values (b=a sweep covers both operand columns)",
          "exhausted N=%d" % n_cases, n_bad == 0, violations=n_bad)

    # ---- L2: hidden units over the FULL 2^16 x 2^16 outer product ---------
    # unit formula (machines.hfn): silu(SCALE*x)*y/SCALE — replicated with the
    # identical elementwise op sequence, broadcast; direct-hfn equality is
    # spot-checked below (M3-L2b).
    units = [("ll", "al", "bl"), ("lh", "al", "bh"),
             ("hl", "ah", "bl"), ("hh", "ah", "bh")]
    half = "pos"
    xv = torch.arange(1 << 16, dtype=torch.int64)
    xf = xv.to(DT)
    rows = {"pos": {xn: silu(SCALE * xf) for _, xn, _ in units},
            "neg": {xn: silu(-SCALE * xf) for _, xn, _ in units}}
    if lean:
        halves = ["pos"]
    else:
        halves = ["pos", "neg"]
    per_unit = {}
    CHo = 512 if not _QUICK else 256
    xhi = (1 << 16) if not _QUICK else 4096        # quick: subsampled x-rows
    for hname in halves:
        for cname, xn, yn in units:
            yf = xf
            row = rows[hname][xn]
            bad_u = 0
            for s in range(0, xhi, CHo):
                got = (row[s:s + CHo, None] * yf[None, :]) / SCALE
                if hname == "pos":
                    want = (xv[s:s + CHo, None] * xv[None, :]).to(DT)
                    bad_u += viol(got, want)
                else:
                    # designed dormant: -0.0 * y / SCALE == -0.0 (sign bit set)
                    z = (got == 0) & torch.signbit(got)
                    bad_u += int((~z).sum())
            per_unit[f"{cname}_{hname}"] = bad_u
    total_bad = sum(per_unit.values())
    n_pairs = (xhi << 16) * len(per_unit)
    lemma(name, "L2",
          "hidden units: pos_c == x_c*y_c BITWISE and neg_c == -0.0 BITWISE "
          "over the FULL 2^16 x 2^16 = 2^32 outer product per unit "
          "(%d units) — the designed series; W_down is a 0/1 selector, so "
          "p_c == pos_c + neg_c == x_c*y_c exactly" % len(per_unit),
          ("exhausted N=%d (outer product per unit)" % n_pairs)
          + ("" if not _QUICK else " (quick: x-rows subsampled)"),
          total_bad == 0, per_unit_violations=per_unit,
          silu_args="0 or +/-1e6*x in {0} u [1e6, 6.5e10] (cited L1 identity/"
                    "underflow regions)")

    # ---- L2b: broadcast replication == direct hfn call (spot, 2^16 pairs) --
    g = torch.Generator().manual_seed(1234 + int(lean))
    N = 1 << 16
    al = torch.randint(0, 1 << 16, (N, 1), generator=g, dtype=torch.int64).to(DT)
    ah = torch.randint(0, 1 << 16, (N, 1), generator=g, dtype=torch.int64).to(DT)
    bl = torch.randint(0, 1 << 16, (N, 1), generator=g, dtype=torch.int64).to(DT)
    bh = torch.randint(0, 1 << 16, (N, 1), generator=g, dtype=torch.int64).to(DT)
    h = m.layers[1].hfn({"al": al, "ah": ah, "bl": bl, "bh": bh})
    bad = 0
    i = 0
    for cname, xn, yn in units:
        for hname in halves:
            row_x = {"al": al, "ah": ah}[xn]
            col_y = {"bl": bl, "bh": bh}[yn]
            mine = silu(SCALE * row_x * (1 if hname == "pos" else -1)) * col_y / SCALE
            bad += viol(h[:, i:i + 1], mine)
            i += 1
    lemma(name, "L2b",
          "the broadcast replication used in L2 equals the machine's own "
          "hfn() BITWISE on %d fresh random full-slot rows (all %d units)"
          % (N, i), "exhausted N=%d spot-identity" % (N * i), bad == 0,
          violations=bad)

    # ---- L3: exact kernel of W_down (the dormant-neg design) --------------
    Wd = m.layers[1].W_down
    sv = torch.linalg.svdvals(Wd)
    rank = int((sv > sv.max() * 1e-12).sum())
    un = m.layers[1].unit_names
    kern_ok = True
    if not lean:
        # designed kernel: span{e_{c,pos} - e_{c,neg}}
        for c in ("ll", "lh", "hl", "hh"):
            v = torch.zeros(Wd.shape[1], dtype=DT)
            v[un.index(f"{c}_pos")] = 1.0
            v[un.index(f"{c}_neg")] = -1.0
            kern_ok = kern_ok and float((Wd @ v).abs().max()) == 0.0
    lemma(name, "L3",
          "ker(W_down) == span{e_c_pos - e_c_neg} (rank %d of %d)" % (rank, Wd.shape[1])
          + ("; lean: W_down = I, ker = {0}" if lean else ""),
          "matrix fact (SVD + direct action on the designed vectors)",
          kern_ok and rank == 4 and (Wd.shape[1] == (8 if not lean else 4)),
          rank=rank, n_units=Wd.shape[1])

    # ---- L4: composition ---------------------------------------------------
    lemma(name, "L4",
          "cross = p_lh + p_hl (< 2^33), low = p_ll + 2^16*cross (< 2^50), "
          "out = low mod 2^32 — all integer ops < 2^53 => IEEE-exact; "
          "out == (al*bl + 2^16*(al*bh + ah*bl)) mod 2^32 == (a*b) mod 2^32 "
          "(the 2^32*ah*bh term vanishes mod 2^32) for ALL 2^64 pairs",
          "composition (L1 + L2 exhaustions + IEEE-dyadic sums)", True)
    return m


# =========================================================================== #
# M4 — MUL_school orig/lean  (radix-256 byte-limb schoolbook)
# =========================================================================== #
def prove_mul_school(lean):
    m = M.build_mul_school(lean)
    name = m.name
    pairs_ij = [(i, j) for i in range(4) for j in range(4)]
    sec(name, "domain a,b in [0,2^32); out = (a*b) mod 2^32 (schoolbook)")
    note(name, domain="a,b in [0, 2^32)", width="32-bit, byte-limb slots",
         claim="out == (a*b) mod 2^32 for ALL 2^64 pairs", lean=lean)

    # ---- L1: byte decomposition over ALL 2^32 values ----------------------
    ch = 1 << 22
    hi = (1 << 32) if not _QUICK else (1 << 24)
    n_bad = n_cases = 0
    for w in irange(0, hi, ch):
        wf = w.to(DT).reshape(-1, 1)
        out = apply_layer(m, 0, {"a": wf, "b": wf})
        want = bytes_of(w)
        n_bad += viol(out["a_byte"], want)
        n_bad += viol(out["b_byte"], want)
        n_cases += len(w)
    lemma(name, "L1",
          "S0: a_byte/b_byte == the 4 byte lanes of w BITWISE for ALL 2^32 "
          "values (floor-divide path)",
          "exhausted N=%d" % n_cases, n_bad == 0, violations=n_bad)

    # ---- L2: the 16 byte partials over ALL byte pairs (direct hfn) --------
    u = torch.arange(256, dtype=torch.int64).repeat(256)
    v = torch.arange(256, dtype=torch.int64).repeat_interleave(256)
    n_bad = 0
    n_units = 0
    for (i, j) in pairs_ij:
        feed = {"a_byte": torch.zeros(65536, 4, dtype=DT),
                "b_byte": torch.zeros(65536, 4, dtype=DT)}
        feed["a_byte"][:, i] = u.to(DT)
        feed["b_byte"][:, j] = v.to(DT)
        h = m.layers[1].hfn(feed)
        un = m.layers[1].unit_names
        want = (u * v).to(DT)
        p = h[:, un.index(f"pp{i}{j}_pos")]
        n_bad += viol(p, want)
        n_units += 1
        if not lean:
            ng = h[:, un.index(f"pp{i}{j}_neg")]
            z = (ng == 0) & torch.signbit(ng)
            n_bad += int((~z).sum())
            n_units += 1
        # cross-unit contamination: every OTHER unit must be exactly 0
        for idx, nm in enumerate(un):
            if nm in (f"pp{i}{j}_pos", f"pp{i}{j}_neg"):
                continue
            n_bad += int((h[:, idx] != 0).sum())
    lemma(name, "L2",
          "S1 hidden: pp{i}{j}_pos == u*v BITWISE for ALL 2^16 byte pairs "
          "(all 16 units; direct hfn), neg units == -0.0 BITWISE, other "
          "units exactly 0 (no cross-unit contamination)",
          "exhausted N=%d (2^16 per unit x %d unit-columns)" % (65536 * n_units, n_units),
          n_bad == 0, violations=n_bad,
          silu_args="0 or +/-1e6*byte in {0} u [1e6, 2.55e8] (cited L1)")

    # ---- L3: kernel --------------------------------------------------------
    Wd = m.layers[1].W_down
    sv = torch.linalg.svdvals(Wd)
    rank = int((sv > sv.max() * 1e-12).sum())
    un = m.layers[1].unit_names
    kern_ok = True
    if not lean:
        for (i, j) in pairs_ij:
            v = torch.zeros(Wd.shape[1], dtype=DT)
            v[un.index(f"pp{i}{j}_pos")] = 1.0
            v[un.index(f"pp{i}{j}_neg")] = -1.0
            kern_ok = kern_ok and float((Wd @ v).abs().max()) == 0.0
    lemma(name, "L3",
          "ker(W_down) == span{e_ppij_pos - e_ppij_neg} (rank %d of %d)"
          % (rank, Wd.shape[1]),
          "matrix fact (SVD + direct action)", kern_ok and rank == 16,
          rank=rank, n_units=Wd.shape[1])

    # ---- L4: S2 column sums ------------------------------------------------
    lemma(name, "L4",
          "S2: col_k == sum_{i<=k} pp_{i,k-i} — sums of <= 4 exact integers "
          "<= 260100 < 2^53 => IEEE-exact (by L2 the pp inputs are exact)",
          "composition (integer sums)", True)

    # ---- L5: S3 carry chain over the full per-position grids --------------
    maxcol = [(k + 1) * 65025 for k in range(4)]
    cmax = [0, 254, 509, 764]           # floor((maxcol_{k-1}+cmax_{k-1})/256)
    n_bad = n_cases = 0
    for k in range(4):
        cols = torch.arange(0, maxcol[k] + 1, dtype=torch.int64)
        cstep = 1 if not _QUICK else 64
        for cv in range(0, cmax[k] + 1, cstep):
            feed = {"col": torch.zeros(len(cols), 4, dtype=DT)}
            feed["col"][:, k] = cols.to(DT)
            if k > 0:
                feed[f"carry{k}"] = torch.full((len(cols), 1), float(cv), dtype=DT)
            out = apply_layer(m, 3 + k, feed)
            t = cols + cv
            want_b = (t % 256).to(DT)
            want_c = (t // 256).to(DT)
            n_bad += viol(out[f"byte{k}"], want_b)
            n_bad += viol(out[f"carry{k + 1}"], want_c)
            n_bad += int(((out[f"byte{k}"] + 256.0 * out[f"carry{k + 1}"]) !=
                          t.to(DT).reshape(-1, 1)).sum())
            n_cases += len(cols)
    lemma(name, "L5",
          "S3.k: byte_k == t mod 256, carry_{k+1} == floor(t/256), and "
          "byte_k + 256*carry_{k+1} == t BITWISE, for EVERY t = col+carry on "
          "the full per-position grid (col in [0,(k+1)*65025] x carry in "
          "[0,cmax_k], a SUPERSET of the reachable states)",
          "exhausted N=%d (full (col,carry) grids, all 4 positions)" % n_cases,
          n_bad == 0, violations=n_bad, per_position_max=[maxcol, cmax])

    # ---- L6: S4 recombination over ALL 2^32 patterns ----------------------
    n_bad = n_cases = 0
    ch2 = 1 << 22
    for w in irange(0, hi, ch2):
        bw = bytes_of(w)
        feed = {f"byte{k}": bw[:, k:k + 1] for k in range(4)}
        out = apply_layer(m, 7, feed)                      # S4 (8 layers)
        n_bad += viol(out["out"], w.to(DT))
        n_cases += len(w)
    lemma(name, "L6",
          "S4: out == sum_k byte_k*256^k BITWISE for ALL 2^32 patterns",
          "exhausted N=%d" % n_cases, n_bad == 0, violations=n_bad)

    # ---- L7: schoolbook induction -----------------------------------------
    lemma(name, "L7",
          "P_k := sum_{j<k} byte_j*256^j + carry_k*256^k satisfies "
          "P_{k+1} = P_k + col_k*256^k (per-position L5), so "
          "P_4 = sum_{i+j<=3} pp_ij*256^{i+j} == a*b (mod 2^32) and "
          "P_4 = out + carry_4*2^32  =>  out == (a*b) mod 2^32 for ALL 2^64 "
          "pairs",
          "composition (L1+L2+L4+L5+L6 exhaustions + integer induction)",
          True)
    return m


# =========================================================================== #
# M5 — XOR orig/lean  (§593 bit explosion)
# =========================================================================== #
def prove_xor(lean):
    m = M.build_xor(lean)
    name = m.name
    nbits = m.meta["nbits"]
    sec(name, "domain a,b in [0,2^32); out = a XOR b")
    note(name, domain="a,b in [0, 2^32)", width="32-bit (nbits=32 bit lanes)",
         claim="out == a XOR b for ALL 2^64 pairs", lean=lean, nbits=nbits)

    # ---- L1: bit decompose over ALL 2^32 values ---------------------------
    ch = 1 << 20
    hi = (1 << 32) if not _QUICK else (1 << 22)
    n_bad = n_cases = 0
    for w in irange(0, hi, ch):
        wf = w.to(DT).reshape(-1, 1)
        out = apply_layer(m, 0, {"a": wf, "b": wf})
        want = bits_of(w)
        n_bad += viol(out["abits"], want)
        n_bad += viol(out["bbits"], want)
        n_cases += len(w)
    lemma(name, "L1",
          "B0: abits/bbits == the 32 bit lanes of w BITWISE for ALL 2^32 "
          "values (floor-divide path)",
          "exhausted N=%d" % n_cases, n_bad == 0, violations=n_bad)

    # ---- L2: per-bit products — ALL 2x2 bit pairs x 32 bits (direct hfn) --
    n_bad = n_units = 0
    un = m.layers[1].unit_names
    for A in (0.0, 1.0):
        for B in (0.0, 1.0):
            feed = {"abits": torch.full((1, nbits), A, dtype=DT),
                    "bbits": torch.full((1, nbits), B, dtype=DT)}
            h = m.layers[1].hfn(feed)
            for i in range(nbits):
                n_bad += viol(h[:, un.index(f"bit{i}_pos")],
                              torch.tensor([A * B], dtype=DT))
                n_units += 1
                if not lean:
                    ng = h[:, un.index(f"bit{i}_neg")]
                    z = (ng == 0) & torch.signbit(ng)
                    n_bad += int((~z).sum())
                    n_units += 1
    lemma(name, "L2",
          "B1 hidden: bit{i}_pos == A_i*B_i BITWISE for ALL 4 bit pairs x 32 "
          "bits (direct hfn; the entire per-unit domain), neg units == -0.0 "
          "BITWISE; W_down 0/1 selector => prod_i == A_i AND B_i exactly",
          "exhausted N=%d (the full 2x2x32 domain)" % n_units, n_bad == 0,
          violations=n_bad,
          silu_args="in {0} u {1e6} (cited L1: silu(0)=0, silu(1e6)=1e6 bitwise)")

    # ---- L3: kernel --------------------------------------------------------
    Wd = m.layers[1].W_down
    sv = torch.linalg.svdvals(Wd)
    rank = int((sv > sv.max() * 1e-12).sum())
    kern_ok = True
    if not lean:
        for i in range(nbits):
            v = torch.zeros(Wd.shape[1], dtype=DT)
            v[un.index(f"bit{i}_pos")] = 1.0
            v[un.index(f"bit{i}_neg")] = -1.0
            kern_ok = kern_ok and float((Wd @ v).abs().max()) == 0.0
    lemma(name, "L3",
          "ker(W_down) == span{e_biti_pos - e_biti_neg} (rank %d of %d)"
          % (rank, Wd.shape[1]),
          "matrix fact (SVD + direct action)", kern_ok and rank == nbits,
          rank=rank, n_units=Wd.shape[1])

    # ---- L4: B2 algebra + B3 recombination ---------------------------------
    n_bad = 0
    for A in (0.0, 1.0):
        for B in (0.0, 1.0):
            prod = torch.tensor([[A * B]], dtype=DT)
            r = apply_layer(m, 2, {"abits": torch.tensor([[A]], dtype=DT),
                                   "bbits": torch.tensor([[B]], dtype=DT),
                                   "prod": prod})
            n_bad += viol(r["rbits"], torch.tensor([[A + B - 2 * A * B]], dtype=DT))
    # B3 over ALL 2^32 rbit patterns
    n_bad_b3 = n_cases = 0
    ch3 = 1 << 22
    for w in irange(0, hi, ch3):
        r = apply_layer(m, 3, {"rbits": bits_of(w)})
        n_bad_b3 += viol(r["out"], w.to(DT))
        n_cases += len(w)
    lemma(name, "L4",
          "B2: rbits == A+B-2*prod == A XOR B BITWISE (all 4 bit pairs); "
          "B3: out == sum_i rbits_i*2^i BITWISE for ALL 2^32 patterns "
          "(dyadic recombine < 2^32) => out == a XOR b for ALL 2^64 pairs",
          "exhausted N=%d (B2) + N=%d (B3) + composition" % (4, n_cases),
          n_bad == 0 and n_bad_b3 == 0,
          violations_b2=n_bad, violations_b3=n_bad_b3)
    return m


# =========================================================================== #
# M6 — CMP_EQ  (§574 zero detector)
# =========================================================================== #
def prove_cmp_eq():
    m = M.build_cmp_eq()
    sec("CMP_EQ", "domain a,b in [0,2^32); out = [a == b]")
    note("CMP_EQ", domain="a,b in [0, 2^32)", width="32-bit, signed fold",
         claim="out == [a == b] for ALL 2^64 pairs")

    # ---- L1: the zero detector over the ENTIRE signed delta domain --------
    # delta = da - db covers every integer in [-(2^32-1), 2^32-1].
    ZD_S, ZD_E = M.ZD_S, M.ZD_E
    Wd = m.layers[2].W_down
    ch = 1 << 22
    lim = (1 << 32) - 1 if not _QUICK else (1 << 26)
    n_bad = n_cases = 0
    eqz0 = None
    eqz_max_dne0 = 0.0
    series_bad = 0
    v10 = ZD_S * ZD_E                      # == 10.0 exactly (verified below)
    for sign in (1, -1):
        s0 = 0 if sign == 1 else 1          # d=0 covered once (sign=+1)
        for s in range(s0, lim + 1, ch):    # +1: include d = +-lim exactly
            e = min(s + ch, lim + 1)
            d = sign * torch.arange(s, e, dtype=torch.int64)
            df = d.to(DT).reshape(-1, 1)
            h = m.layers[2].hfn({"delta": df})
            eqz = h @ Wd.T                                   # the machine's read
            want = (d == 0).to(DT)
            n_bad += viol((eqz > 0.5).to(DT).reshape(-1), want)
            n_cases += len(d)
            nz = d != 0
            if bool(nz.any()):
                eqz_max_dne0 = max(eqz_max_dne0,
                                   float(eqz[nz].abs().max()))
            z = d == 0
            if bool(z.any()):
                eqz0 = float(eqz[z][0])
            # designed series over |d| >= 1:
            #   d >=  1: all args >= 9990 >= 37 -> zd_i == arg_i BITWISE (L1)
            #   d <= -1: all args <= -9990 < -746 -> zd_i == -0.0 BITWISE
            a1 = ZD_S * df + v10
            a2 = ZD_S * df
            a3 = ZD_S * df - v10
            pos = d >= 1
            if bool(pos.any()):
                series_bad += viol(h[pos, 0:1], a1[pos])
                series_bad += viol(h[pos, 1:2], a2[pos])
                series_bad += viol(h[pos, 2:3], a3[pos])
            neg = d <= -1
            if bool(neg.any()):
                for ci in range(3):
                    zn = (h[neg, ci] == 0) & torch.signbit(h[neg, ci])
                    series_bad += int((~zn).sum())
    # eqz(0) is covered by the sign=+1 first chunk (d starts at 0)
    assert eqz0 is not None
    lemma("CMP_EQ", "L1",
          "C2+C3: eqz > 0.5  <=>  delta == 0 over the ENTIRE signed delta "
          "domain [-(2^32-1), 2^32-1] (%d values); decision margins: "
          "eqz(0) = %.17g, max|eqz| for d != 0 = %.3e (< 0.5 by %.2e)"
          % (n_cases, eqz0, eqz_max_dne0, 0.5 - eqz_max_dne0),
          "exhausted N=%d (full delta domain)" % n_cases,
          n_bad == 0, violations=n_bad, eqz_at_zero=eqz0,
          max_abs_eqz_nonzero=eqz_max_dne0,
          margin_to_half=0.5 - eqz_max_dne0)

    # ---- L2: designed hidden series ----------------------------------------
    lemma("CMP_EQ", "L2",
          "hidden units match the designed series over the whole domain: "
          "d >= 1: (zd1,zd2,zd3) == (S(d+e), S*d, S(d-e)) BITWISE (silu "
          "identity, cited L1); d <= -1: all three == -0.0 BITWISE (sigma "
          "underflow); d = 0: the triple's second difference normalizes to "
          "eqz(0) = %.17g (ZD_K is defined as exactly this normalizer)" % eqz0,
          "exhausted N=%d (same sweep, per-unit bitwise)" % n_cases,
          series_bad == 0, violations=series_bad,
          zd_constants={"ZD_S": ZD_S, "ZD_E": ZD_E,
                        "S*E == 10.0 exactly": float(ZD_S * ZD_E) == 10.0,
                        "ZD_K": M.ZD_K})

    # ---- L3: fold + subtraction exactness, composition ---------------------
    # C0/C1 on adversarial fold lanes: every a in a boundary set x every b.
    edges = torch.tensor([0, 1, 2, 0x7FFFFFFE, 0x7FFFFFFF, 0x80000000,
                          0x80000001, 0xFFFFFFFE, 0xFFFFFFFF], dtype=torch.int64)
    A = edges.repeat(len(edges))
    B = edges.repeat_interleave(len(edges))
    out0 = apply_layer(m, 0, {"a": A.to(DT).reshape(-1, 1),
                              "b": B.to(DT).reshape(-1, 1)})
    da_w = torch.where(A >= (1 << 31), A.to(DT) - 2.0 ** 32, A.to(DT))
    db_w = torch.where(B >= (1 << 31), B.to(DT) - 2.0 ** 32, B.to(DT))
    bad = viol(out0["da"], da_w.reshape(-1, 1)) + viol(out0["db"], db_w.reshape(-1, 1))
    out1 = apply_layer(m, 1, {"da": out0["da"], "db": out0["db"]})
    bad += viol(out1["delta"], (da_w - db_w).reshape(-1, 1))
    bad += viol(out1["lt"], (da_w - db_w < 0).to(DT).reshape(-1, 1))
    lemma("CMP_EQ", "L3",
          "C0: signed fold == where(a>=2^31, a-2^32, a) BITWISE and C1: "
          "delta == da-db, lt == [da<db] BITWISE on the 81-lane boundary "
          "outer product (sign edges); exact for ALL pairs since every value "
          "is an integer < 2^33 < 2^53.  delta = da-db ranges over EXACTLY "
          "[-(2^32-1), 2^32-1] (L1's domain), the lt slot is written and "
          "never read by the EQ path, C3+readout commit [eqz > 0.5] => "
          "out == [a == b] for ALL 2^64 pairs",
          "exhausted N=%d boundary lanes + composition" % len(A), bad == 0,
          violations=bad)
    return m


# =========================================================================== #
# M7 — DIV_magic / DIV_fold  (§653 sink + §555 magic floor / fold + ±1 corr)
# =========================================================================== #
def prove_div(fold):
    m = M.build_div(fold)
    name = m.name
    sec(name, "domain a in [0,2^32), b in [1,2^32) (documented); b=0 -> 0 by D8")
    note(name, domain="a in [0,2^32); b in [1,2^32) documented (b=0 -> out=0 "
                      "by D8's where; the sink spec excludes b=0)",
         width="32-bit", claim="out == a // b for ALL (a, b>=1) pairs",
         fold=fold)

    # ---- L1: D1 nibble decomposition over ALL 2^32 divisors ----------------
    ch = 1 << 21
    hi = (1 << 32) if not _QUICK else (1 << 24)
    n_bad = n_cases = 0
    for w in irange(0, hi, ch):
        y, _ = apply_layer_full(m, 0, {"b": w.to(DT).reshape(-1, 1), "n": len(w)})
        nib = y[:, m.slots["nib"]]
        want = nibbles_of((w - 1) & 0xFFFFFFFF)
        n_bad += viol(nib, want)
        n_cases += len(w)
    lemma(name, "L1",
          "D1: nib == the 8 nibbles of (b-1) & M32 BITWISE for ALL 2^32 "
          "values of b (incl. b=0 -> nibbles of 0xFFFFFFFF)",
          "exhausted N=%d" % n_cases, n_bad == 0, violations=n_bad)

    # ---- L2: the sink == the L9-exhausted implementation (CITED) ----------
    from analysis.interp_sae.minflop_machine import D as MF_D
    from analysis.interp_sae.minflop_machine import MinFlopLayerMachine
    mf = MinFlopLayerMachine()
    rng = np.random.default_rng(77)
    bs = [rng.integers(1, 1 << 32, (1 << 22) if not _QUICK else (1 << 18),
                       dtype=np.int64)]
    bs.append(np.concatenate([
        np.arange(1, 4097, dtype=np.int64),
        (1 << np.arange(32, dtype=np.int64)),
        (1 << np.arange(32, dtype=np.int64)) - 1,
        (1 << np.arange(32, dtype=np.int64)) + 1,
        np.array([1, 2, 3, 0xFFFFFFFF, 0xFFFFFFFE, 0x80000000, 0x7FFFFFFF,
                  0x10000000, 0x12345678], dtype=np.int64)]))
    n_bad = n_cases = 0
    wsum_max = 0.0
    for arr in bs:
        for s in range(0, len(arr), 1 << 21):
            b = torch.from_numpy(np.ascontiguousarray(arr[s:s + (1 << 21)]))
            # machines path: d1 -> d2 through _apply
            y1, _ = apply_layer_full(m, 0, {"b": b.to(DT).reshape(-1, 1),
                                            "n": len(b)})
            y2, _ = apply_layer_full(m, 1, {"nib": y1[:, m.slots["nib"]],
                                            "n": len(b)})
            got_w = y2[:, m.slots["w"]]
            got_r = y2[:, m.slots["recip"]]
            # the L9-exhausted implementation (minflop attn_sink)
            ref = mf.attn_sink(torch.zeros(len(b), 64, dtype=DT), b,
                               torch.zeros_like(b))
            n_bad += viol(got_w, ref[:, MF_D["sink"]:MF_D["sink"] + 8])
            n_bad += viol(got_r.reshape(-1), ref[:, MF_D["sinkval"]])
            wsum = got_w.sum(-1) + got_r.reshape(-1)
            wsum_max = max(wsum_max, float((wsum - 1.0).abs().max()))
            n_cases += len(b)
    eps = AX["L9_eps_r"]
    lemma(name, "L2",
          "the sink is op-identical to the L9-exhausted §653 implementation "
          "(minflop attn_sink: same nibble values by L1, same "
          "log/exp/clamp/sum op sequence, NEG=-1e30, POW16 identical): w "
          "lanes and recip BITWISE-equal on a stratified %d-divisor sample "
          "incl. all small/pow2/boundary divisors.  CITING L9 (exhausted "
          "over ALL 2^32-1 divisors): |recip*b - 1| <= %.17g for every "
          "b in [1, 2^32)" % (n_cases, eps),
          "conditional-on-cited-axiom (L9, N=2^32-1) + op-identity + "
          "bitwise sample N=%d" % n_cases,
          n_bad == 0, violations=n_bad, eps_r_cited=eps,
          lanes_sum_check="max |sum_j w_j + recip - 1| = %.3e over the sample "
                          "(w is written, never read; side claim)" % wsum_max)

    # ---- L3: qf margin (cited eps) ----------------------------------------
    u = 2.0 ** -53
    delta = (2.0 ** 32) * (eps + 2 * u)
    lemma(name, "L3",
          "qf = fl(a*recip): |qf - a/b| <= (a/b)(eps_r + 2^-53) <= %.3e "
          "<< 0.5 for all (a, b>=1) [arithmetic on the CITED exhausted eps]"
          % delta,
          "conditional-on-cited-axiom (margin arithmetic)", delta < 0.5,
          delta_qf=delta, cited_L10_delta=AX["L10_delta_qf"])

    # ---- L4: the quantizer (magic floor / fold) ----------------------------
    MGv = 2.0 ** 52
    rng = np.random.default_rng(78)
    qints = np.unique(np.concatenate([
        np.arange(0, 4097, dtype=np.int64),
        np.round(np.logspace(0, 9.63, 4096)).astype(np.int64),
        np.array([0, 1, 2, (1 << 32) - 2, (1 << 32) - 1], dtype=np.int64)]))
    qints = qints[qints < (1 << 32)]
    offs = np.array([0.0, 0.5, -0.5, 0.5 - 1e-5, 0.5 + 1e-5, 0.5 - 1e-3,
                     0.5 + 1e-3, -1e-5, 1e-5, 0.4999, -0.4999, 0.25, -0.25,
                     1e-12, -1e-12], dtype=np.float64)
    qf = torch.from_numpy((qints[:, None].astype(np.float64) + offs[None, :])
                          .reshape(-1)).clamp(0.0, 2.0 ** 32 - 0.25)
    bad = 0
    want = torch.round(qf - 0.5) if not fold else torch.round(qf)
    out = apply_layer(m, 3, {"qf": qf.reshape(-1, 1)})
    bad = viol(out["q0"].reshape(-1), want)
    # boundary battery: every qf in the end-to-end battery lanes below is
    # checked again inside L6 (q0 window vs a//b).
    lemma(name, "L4",
          "D4 forward: q0 == round-half-even(qf - 0.5) (magic) / "
          "round-half-even(qf) (fold) BITWISE on %d boundary patterns "
          "(n + {-0.5, 0, +0.5} +- {1e-12..1e-3}, n in 8.2k log/linear "
          "integers incl. 0 and 2^32-1).  The magic expression is exact in "
          "range: qf-0.5 in [-0.5, 2^32) so (x + 2^52) stays in [2^52, 2^53) "
          "where ulp = 1 (rounds to the nearest integer), and the STE forward "
          "fl(z + (A - z)) = A bitwise, then round(A) = A; the FINAL "
          "ste_round kills the <= 2^-19 intermediate wobble (checked bitwise "
          "above)" % len(qf),
          "exhausted N=%d boundary patterns + ulp argument (cited §555 "
          "exhaustion in A1)" % len(qf), bad == 0, violations=bad)

    # ---- L5: exact int64 product + compares (given the window) -------------
    lemma(name, "L5",
          "given q0 in {q-1,q} (magic) / {q-1,q,q+1} (fold), q = a//b: "
          "hard = int64(q0)*int64(b) <= a+b < 2^33 < 2^53, so hi (STE "
          "forward, soft + (hard-soft).detach()) == hard BITWISE and "
          "to_i64(hi) == hard exactly; dec = [hard > a], inc = [hard + b <= "
          "a] are EXACT int64 compares (hard+b < 2^34, no overflow; "
          "round-to-nearest is monotone and a, a+1 are representable); "
          "q = q0 - dec + inc == q by the 3-case integer analysis; "
          "D8: b == 0 -> out = 0 (exact where).  Hence out == a // b for "
          "ALL (a, b>=1) pairs",
          "composition (integer case analysis; window from L3+L4; battery "
          "below)", True,
          window="magic: q0 in {q-1, q} (inc can fire); fold: q0 in "
                 "{q-1, q, q+1} (dec fires ~50%)")

    # ---- L6: end-to-end adversarial battery (window + correctors) ----------
    rng = np.random.default_rng(79)
    N = 200_000 if not _QUICK else 20_000
    a1 = rng.integers(0, 1 << 32, N, dtype=np.int64)
    b1 = rng.integers(1, 1 << 32, N, dtype=np.int64)
    b2 = rng.integers(1, 4097, N, dtype=np.int64)
    k = rng.integers(0, (1 << 32) // 4097, N, dtype=np.int64)
    a2 = np.clip(k * b2 + rng.integers(-2, 3, N, dtype=np.int64), 0, 0xFFFFFFFF)
    b3 = (1 << rng.integers(0, 32, N, dtype=np.int64)).astype(np.int64)
    a3 = rng.integers(0, 1 << 32, N, dtype=np.int64)
    A = np.concatenate([a1, a2, a3, a1[:64], np.zeros(64, dtype=np.int64)])
    B = np.concatenate([b1, b2, b3, b3[:64] if len(b3) >= 64 else b1[:64],
                        np.zeros(64, dtype=np.int64)])   # b=0 lanes -> 0
    got = m.forward(t64(A), t64(B)).numpy()
    want = o_div(A, B)
    linf = int(np.abs(got.astype(np.int64) - want).max())
    # also verify the correctors are exercised: fraction of dec/inc firing
    xb, _ = m.trace(t64(A), t64(B))
    dec = xb[6][:, m.slots["dec"]]
    inc = xb[6][:, m.slots["inc"]]
    ok_flags = bool(((dec == 0) | (dec == 1)).all()) and \
        bool(((inc == 0) | (inc == 1)).all())
    dec_f = float((dec == 1).float().mean())
    inc_f = float((inc == 1).float().mean())
    lemma(name, "L6",
          "end-to-end battery vs the pure-int oracle a//b: %d lanes "
          "(uniform b>=1; near-multiples k*b+{-2..2} with b<=4096; pow2 "
          "divisors; a=0; b=0 lanes -> 0): L-inf %d; dec/inc flags only "
          "take {0,1} (exact int64 compares); dec fires on %.1f%%, inc on "
          "%.1f%% of lanes (the corrector paths are exercised)"
          % (len(A), linf, 100 * dec_f, 100 * inc_f),
          "battery cross-check N=%d (the forall claim is L5's composition)"
          % len(A), linf == 0 and ok_flags,
          linf=linf, dec_frac=dec_f, inc_frac=inc_f)
    return m


def math_log2(x):
    return float(np.log2(x))


# =========================================================================== #
# fresh end-to-end battery: every machine vs its pure-int oracle
# =========================================================================== #
def battery():
    print("\n=== fresh mixed battery, all machines vs pure-int oracles",
          flush=True)
    rng = np.random.default_rng(20261113)
    N = 100_000 if not _QUICK else 10_000
    a_u = rng.integers(0, 1 << 32, N, dtype=np.int64)
    b_u = rng.integers(1, 1 << 32, N, dtype=np.int64)
    b_u0 = rng.integers(0, 1 << 32, N, dtype=np.int64)      # incl. 0 operands
    edges = np.array([0, 1, 2, 0xFF, 0x100, 0xFFFF, 0x10000, 0x7FFFFFFF,
                      0x80000000, 0xFFFFFFFE, 0xFFFFFFFF], dtype=np.int64)
    A_e = np.repeat(edges, len(edges))
    B_e = np.tile(edges, len(edges))
    # cmp lanes: equal / +-1 / +-3 / sign-crossing
    a_c = rng.integers(0, 1 << 32, N, dtype=np.int64)
    offs = rng.integers(-3, 4, N, dtype=np.int64)
    B_c = np.concatenate([a_c, (a_c + offs) & 0xFFFFFFFF,
                          (a_c + (1 << 31)) & 0xFFFFFFFF])
    A_c = np.concatenate([a_c, a_c, a_c])
    # div lanes: targeted
    b_d = rng.integers(1, 4097, N, dtype=np.int64)
    k_d = rng.integers(0, (1 << 32) // 4097, N, dtype=np.int64)
    a_d = np.clip(k_d * b_d + rng.integers(-2, 3, N, dtype=np.int64),
                  0, 0xFFFFFFFF)

    cases = {
        "ADD_ripple": (M.build_add_ripple(), [(a_u, b_u0), (A_e, B_e)], o_add),
        "ADD_whole": (M.build_add_whole(), [(a_u, b_u0), (A_e, B_e)], o_add),
        "MUL_half_orig": (M.build_mul_half(False),
                          [(a_u, b_u0), (A_e, B_e)], o_mul),
        "MUL_half_lean": (M.build_mul_half(True),
                          [(a_u, b_u0), (A_e, B_e)], o_mul),
        "MUL_school_orig": (M.build_mul_school(False),
                            [(a_u, b_u0), (A_e, B_e)], o_mul),
        "MUL_school_lean": (M.build_mul_school(True),
                            [(a_u, b_u0), (A_e, B_e)], o_mul),
        "XOR_orig": (M.build_xor(False), [(a_u, b_u0), (A_e, B_e)], o_xor),
        "XOR_lean": (M.build_xor(True), [(a_u, b_u0), (A_e, B_e)], o_xor),
        "CMP_EQ": (M.build_cmp_eq(),
                   [(a_u, b_u0), (A_c, B_c), (A_e, B_e)], o_eq),
        "DIV_magic": (M.build_div(False),
                      [(a_u, b_u), (a_d, b_d), (A_e, B_e)], o_div),
        "DIV_fold": (M.build_div(True),
                     [(a_u, b_u), (a_d, b_d), (A_e, B_e)], o_div),
    }
    out = {}
    allok = True
    for nm, (m, lane_sets, orc) in cases.items():
        worst = 0
        n = 0
        for (A, B) in lane_sets:
            if nm.startswith("DIV"):
                B = B.copy()  # oracle handles b=0 -> 0
            got = m.forward(t64(A), t64(B)).numpy()
            want = orc(A, B)
            worst = max(worst, int(np.abs(got.astype(np.int64) - want).max()))
            n += len(A)
        out[nm] = {"n_lanes": n, "linf": worst}
        allok = allok and worst == 0
        print(f"  {nm:18s} n={n:8d}  L-inf={worst}", flush=True)
    OUT["cross_checks"]["battery"] = out
    OUT["cross_checks"]["battery_verdict"] = bool(allok)
    return allok


def validate_deployed():
    """the machines' own deployed-cell validation (byte-exact vs examples/) —
    recorded as an extra cross-check; the proof above stands on its own."""
    try:
        r = M.validate(n=4096)
        OUT["cross_checks"]["machines_validate_deployed"] = {
            k: int(v) for k, v in r.items()}
        ok = all(v == 0 for k, v in r.items() if k != "n_cases")
        print("machines.validate() (vs deployed cells):",
              "ALL 0" if ok else r, flush=True)
        return ok
    except Exception as e:                                   # noqa: BLE001
        OUT["cross_checks"]["machines_validate_deployed"] = {"error": str(e)}
        print("machines.validate() skipped:", e, flush=True)
        return None


# --------------------------------------------------------------------------- #
def main():
    global AX
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    torch.manual_seed(0)
    AX = load_cited()
    oracle_selftest()
    for f in ("machines.py", "das.py", "hlm.py"):
        p = os.path.join(HERE, f)
        with open(p, "rb") as fh:
            OUT["meta"]["sha256_" + f] = hashlib.sha256(fh.read()).hexdigest()

    prove_add_ripple()
    prove_add_whole()
    prove_mul_half(False)
    prove_mul_half(True)
    prove_mul_school(False)
    prove_mul_school(True)
    prove_xor(False)
    prove_xor(True)
    prove_cmp_eq()
    prove_div(False)
    prove_div(True)

    ok_bat = battery()
    val = validate_deployed()

    fails = [f"{mn}/{lid}" for mn, mm in OUT["machines"].items()
             for lid, l in mm.get("lemmas", {}).items()
             if not l["verdict"]]
    OUT["meta"].update({
        "wall_s": round(time.time() - T0, 1),
        "peak_rss_mb": round(rss_mb(), 1),
        "quick_mode": _QUICK,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "failures": fails,
        "battery_ok": ok_bat,
        "deployed_validate_ok": val,
        "overall": "PROVEN" if not fails and ok_bat else "HAS FAILURES",
    })
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "proof_das.json"), "w") as f:
        json.dump(OUT, f, indent=1, default=float)
    print("\n" + "=" * 70)
    print(f"RESULT: {OUT['meta']['overall']}   failures: {fails or 'none'}")
    print(f"wall {OUT['meta']['wall_s']}s   peak RSS {OUT['meta']['peak_rss_mb']} MB")
    print(f"-> {os.path.join(RES, 'proof_das.json')}")


if __name__ == "__main__":
    main()
