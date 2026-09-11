#!/usr/bin/env python3
r"""load_connectome.py — Phase 2 of the connectome-embedding STUDY.

Load the FlyWire full adult-brain connectome (783 release) as a SPARSE, SIGNED,
DIRECTED graph and characterize it + measure MOTIF AVAILABILITY.  NEVER densify
(~140K^2 is ~20e9 entries = OOM) — scipy.sparse CSR + a per-neuron sign vector only.

Data (cached to /media/data/connectome/, no-auth public sources):
  * edges:  flywire_proofread_connections_783.feather   (Zenodo 10676866)
            16.85M rows: pre_pt_root_id, post_pt_root_id, neuropil, syn_count, +NT avgs
  * signs:  flywire_neuron_annotations.tsv               (flyconnectome/flywire_annotations)
            139,255 neurons: root_id, top_nt (predicted neurotransmitter)

SIGN CONVENTION (stated + standard):
  Excitatory: acetylcholine (ACh).  Inhibitory: GABA, glutamate (Glu).
  This is the standard Drosophila convention: ACh is the principal excitatory
  transmitter, GABA is inhibitory, and Glu acts largely inhibitorily in the fly CNS
  via the GluClalpha channel (Liu & Wilson 2013; Eckstein et al. 2024 use the same
  E={ACh}, I={GABA,Glu} split for FlyWire).  Glu is genuinely AMBIGUOUS (some
  excitatory NMDA/mGluR roles) — we flag it and also report an ACh-only-E variant.
  Modulatory (dopamine/serotonin/octopamine) are treated as EXCITATORY-sign for the
  Dale bookkeeping (they still make an outgoing edge of a definite sign per neuron);
  this is a coarse but explicit choice, reported.

Enforces Dale's law AS GIVEN: each neuron has ONE predicted top_nt -> one sign out.

Deterministic.  Cache the built sparse graph to a .npz so Phase 3 reuses it.

Run:
    PYTHONHASHSEED=0 python analysis/connectome_embed/load_connectome.py
    PYTHONHASHSEED=0 python analysis/connectome_embed/load_connectome.py --min-syn 5
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd
import scipy.sparse as sp

_HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = "/media/data/connectome"
EDGES = os.path.join(CACHE, "flywire_proofread_connections_783.feather")
ANNOT = os.path.join(CACHE, "flywire_neuron_annotations.tsv")
BUILT = os.path.join(CACHE, "flywire_signed_graph.npz")

# sign convention (see module docstring).
E_NT = {"acetylcholine", "dopamine", "serotonin", "octopamine"}
I_NT = {"gaba", "glutamate"}


def _sign_of(nt, ach_only_e: bool = False) -> int:
    if nt is None or (isinstance(nt, float) and nt != nt) or pd.isna(nt):
        return 0
    nt = str(nt).strip().lower()
    if ach_only_e:
        return +1 if nt == "acetylcholine" else (-1 if nt in ("gaba", "glutamate") else 0)
    if nt in E_NT:
        return +1
    if nt in I_NT:
        return -1
    return 0


def load_signs() -> dict:
    """root_id -> sign (+1 E / -1 I / 0 unknown), from top_nt (Dale's law)."""
    t0 = time.time()
    df = pd.read_csv(ANNOT, sep="\t", usecols=["root_id", "top_nt"],
                     dtype={"root_id": "int64", "top_nt": "string"})
    nt_counts = Counter(df["top_nt"].fillna("").tolist())
    signs = {int(r): _sign_of(nt) for r, nt in zip(df["root_id"], df["top_nt"])}
    print(f"  loaded {len(signs):,} neuron signs in {time.time()-t0:.1f}s")
    print(f"  top_nt distribution: {dict(nt_counts.most_common())}")
    return signs, nt_counts


def build_graph(min_syn: int = 1):
    """Return (csr, root_ids, sign_vec, meta).  Aggregate multi-neuropil edges by
    summing syn_count per (pre,post).  Sparse only."""
    import pyarrow.feather as feather
    import pyarrow as pa
    t0 = time.time()
    src = pa.memory_map(EDGES, "r")
    tbl = feather.read_table(src, columns=["pre_pt_root_id", "post_pt_root_id",
                                           "syn_count"])
    pre = tbl.column("pre_pt_root_id").to_numpy()
    post = tbl.column("post_pt_root_id").to_numpy()
    syn = tbl.column("syn_count").to_numpy()
    print(f"  read {len(pre):,} raw edges in {time.time()-t0:.1f}s")

    signs, nt_counts = load_signs()

    # node universe = union of neurons that appear AND have a sign annotation.
    # (edges reference root_ids; keep those present in the annotation table so the
    #  sign is defined.  Report how many edges are dropped for missing sign.)
    sign_keys = np.fromiter(signs.keys(), dtype=np.int64)
    sign_vals = np.fromiter(signs.values(), dtype=np.int8)
    order = np.argsort(sign_keys)
    sign_keys = sign_keys[order]; sign_vals = sign_vals[order]

    def lookup(ids):
        idx = np.searchsorted(sign_keys, ids)
        idx = np.clip(idx, 0, len(sign_keys) - 1)
        hit = sign_keys[idx] == ids
        return hit, idx

    hp, ip = lookup(pre)
    hq, iq = lookup(post)
    keep = hp & hq & (syn >= min_syn)
    dropped = (~(hp & hq)).sum()
    print(f"  edges with both endpoints annotated & syn>={min_syn}: "
          f"{keep.sum():,} (dropped {dropped:,} for missing-sign endpoint)")

    pre_k = pre[keep]; post_k = post[keep]; syn_k = syn[keep]
    # remap root_ids -> contiguous node indices over the ACTIVE node set.
    active = np.unique(np.concatenate([pre_k, post_k]))
    remap = {int(r): i for i, r in enumerate(active)}
    ri = np.array([remap[int(r)] for r in pre_k], dtype=np.int64)
    ci = np.array([remap[int(r)] for r in post_k], dtype=np.int64)
    n = len(active)
    # aggregate duplicate (pre,post) across neuropils by summing syn_count.
    A = sp.coo_matrix((syn_k.astype(np.int64), (ri, ci)), shape=(n, n))
    A = A.tocsr()
    A.sum_duplicates()
    # sign vector over active nodes.
    _, aidx = lookup(active)
    sign_vec = sign_vals[aidx].astype(np.int8)

    meta = {
        "n_nodes": n, "n_edges": A.nnz, "total_syn": int(A.sum()),
        "min_syn": min_syn, "dropped_missing_sign": int(dropped),
        "nt_counts": dict(nt_counts),
    }
    print(f"  built signed CSR: {n:,} nodes, {A.nnz:,} directed edges "
          f"(aggregated), {time.time()-t0:.1f}s total")
    return A, active, sign_vec, meta


def characterize(A: sp.csr_matrix, sign_vec: np.ndarray, meta: dict) -> dict:
    """Degree distributions, E/I split, motif availability — all sparse."""
    n = A.shape[0]
    out_deg = np.asarray((A > 0).sum(axis=1)).ravel()   # # distinct post partners
    in_deg = np.asarray((A > 0).sum(axis=0)).ravel()    # # distinct pre partners
    ei = Counter(sign_vec.tolist())
    # E/I split of NODES (by sign) and of EDGES (by source-neuron sign).
    Acoo = A.tocoo()
    src_sign = sign_vec[Acoo.row]
    edge_sign = Counter(src_sign.tolist())

    # --- motif availability ---
    # (1) high-convergence hubs (gather): neurons with many DISTINCT presynaptic
    #     partners of a MATCHING sign. We report the max in-degree and, per sign,
    #     the max # of same-sign inputs (a gather of that sign).
    #     same-sign in-degree: for each post neuron, count pre partners with sign s.
    def signed_in_degree(sign):
        mask = (src_sign == sign)
        rows = Acoo.row[mask]; cols = Acoo.col[mask]
        # count distinct (pre) partners per post -> use unique per col
        cnt = np.zeros(n, dtype=np.int64)
        np.add.at(cnt, cols, 1)
        return cnt
    in_E = signed_in_degree(+1)
    in_I = signed_in_degree(-1)

    # (2) high-divergence hubs (scatter): max out-degree per sign.
    def signed_out_degree(sign):
        if sign_vec[0] is None:
            pass
        mask = (src_sign == sign)
        rows = Acoo.row[mask]
        cnt = np.zeros(n, dtype=np.int64)
        np.add.at(cnt, rows, 1)
        return cnt
    out_E = signed_out_degree(+1)
    out_I = signed_out_degree(-1)

    # (3) mutual-inhibition (WTA substrate): count reciprocally-connected pairs
    #     where BOTH neurons are inhibitory (i -| j and j -| i). Sparse: intersect
    #     A_I with A_I^T. Restrict to inhibitory sources to keep it cheap.
    Abin = (A > 0).astype(np.int8)
    I_mask = (sign_vec == -1)
    # inhibitory-source adjacency: zero out rows whose source is not inhibitory.
    row_scale = sp.diags(I_mask.astype(np.int8))
    A_I = (row_scale @ Abin).tocsr()          # edges FROM inhibitory neurons
    mutual_I = A_I.multiply(A_I.T)            # i-|j AND j-|i, both inhibitory
    n_mutual_I_pairs = int(mutual_I.nnz // 2)

    # (4) 1-hop inhibitory relays (sign-flip): an inhibitory neuron with >=1 input
    #     and >=1 output — i.e. it can relay a signal and flip its sign. Count
    #     inhibitory neurons that have both in and out edges.
    inhib_relay = int(((in_deg > 0) & (out_deg > 0) & I_mask).sum())
    excit_relay = int(((in_deg > 0) & (out_deg > 0) & (sign_vec == +1)).sum())

    def pct(x, tot):
        return f"{100.0*x/max(1,tot):.1f}%"

    stats = {
        "n_nodes": n, "n_edges": int(A.nnz), "total_syn": meta["total_syn"],
        "ei_nodes": {"E(+1)": ei.get(1, 0), "I(-1)": ei.get(-1, 0),
                     "unknown(0)": ei.get(0, 0)},
        "ei_edges_by_src_sign": {"E": edge_sign.get(1, 0), "I": edge_sign.get(-1, 0),
                                 "unknown": edge_sign.get(0, 0)},
        "max_in_degree": int(in_deg.max()), "max_out_degree": int(out_deg.max()),
        "mean_in_degree": float(in_deg.mean()), "mean_out_degree": float(out_deg.mean()),
        "in_deg_pctiles": {p: int(np.percentile(in_deg, p)) for p in (50, 90, 99, 99.9)},
        "out_deg_pctiles": {p: int(np.percentile(out_deg, p)) for p in (50, 90, 99, 99.9)},
        # motif availability:
        "max_same_sign_in_E": int(in_E.max()),   # biggest excitatory gather
        "max_same_sign_in_I": int(in_I.max()),   # biggest inhibitory gather
        "max_same_sign_out_E": int(out_E.max()), # biggest excitatory scatter
        "max_same_sign_out_I": int(out_I.max()), # biggest inhibitory scatter
        "n_neurons_E_out_ge_31": int((out_E >= 31).sum()),   # scatter for opcode fan
        "n_neurons_E_in_ge_24": int((in_E >= 24).sum()),     # gather for nSP mux
        "n_neurons_E_in_ge_64": int((in_E >= 64).sum()),     # gather for RoPE 64-fan
        "mutual_inhibition_pairs": n_mutual_I_pairs,          # WTA substrate
        "inhibitory_relays(sign-flip)": inhib_relay,
        "excitatory_relays": excit_relay,
    }
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-syn", type=int, default=1,
                    help="min syn_count to keep an edge (proofread edges default>=1)")
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    print("=" * 92)
    print("G_fly — FlyWire full adult brain (783 release), sparse signed directed graph")
    print("=" * 92)
    A, active, sign_vec, meta = build_graph(min_syn=args.min_syn)
    stats = characterize(A, sign_vec, meta)

    print("\n--- G_fly characterization ---")
    for k, v in stats.items():
        print(f"  {k:32s} = {v}")

    # cache the built graph for Phase 3.
    sp.save_npz(BUILT.replace(".npz", "_A.npz"), A)
    np.savez(BUILT, root_ids=active, sign_vec=sign_vec,
             meta=np.array([str(meta)], dtype=object))
    print(f"\n  cached sparse graph -> {BUILT.replace('.npz','_A.npz')} + {BUILT}")
    return stats


if __name__ == "__main__":
    main()
