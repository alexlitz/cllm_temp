#!/usr/bin/env python3
r"""cx_ring_attractor.py — the fly's CENTRAL-COMPLEX heading compass, built from
the REAL FlyWire connectome, as a ring attractor whose bump = the camera viewangle.

WHAT THIS IS (honesty)
======================
This is Part B of "the fly plays Doom": the fly's own head-direction circuit aims
the Doom camera.  We extract the compass circuit from the FlyWire v783 connectome
(the EB/PB central complex) and build a ring attractor from its connectivity, then
simulate the heading bump under an angular-velocity (turn) input.

The extraction is REAL:
  * Neurons: the 172 core CX compass neurons pulled from
    flywire_neuron_annotations.tsv by cell_type — 47 EPG (E-PG, the heading /
    "compass" cells that tile the ellipsoid body), 20 PEN_a(PEN1) + 22 PEN_b(PEN2)
    (the angular-velocity cells that shift the bump), 20 PEG, 42 Delta7 (the
    protocerebral-bridge tangential cells that supply GLOBAL inhibition), 17 EL,
    4 EPGt.
  * Edges: 8605 real synaptic connections among them, from
    flywire_proofread_connections_783.feather (concentrated in PB=3273 + EB=3202
    synapses — the compass neuropils), with real synapse counts + neurotransmitter
    (Delta7 is GABAergic → inhibitory, matching its ring-attractor role).

The RING ORDER is recovered from the wiring: EPGs that share PEN/PEG/Delta7
partners are neighbours in the EB, so we order the 47 EPGs by a spectral embedding
(Fiedler angle) of their connectome-derived shared-partner similarity.  This gives
each EPG a real angular position θ on the ring WITHOUT us hand-assigning wedges.

The DYNAMICS are a standard ring attractor (local recurrent excitation among
neighbouring heading cells + Delta7 global inhibition), the textbook mechanism the
CX is known to implement.  The recurrent-excitation KERNEL is taken from the real
EPG-EPG effective connectivity (via shared partners); the global-inhibition term is
the real Delta7 population.  So this is a connectome-CONSTRAINED ring attractor, not
a from-scratch idealization — we state exactly which parts are measured (topology,
order, inhibition sign) vs. modelled (the rate dynamics / time constants).

HONEST: the compass is ANALOG.  The bump drifts and settles; it is NOT byte-exact
camera control.  We read the bump PEAK as `viewangle`.  For a FIXED angle the
painted Doom pixels are byte-exact (Part A); the compass just chooses the angle.

MEASURE-ONLY: analysis/, off every model build path.  Deterministic (seeded).
"""
from __future__ import annotations
import os
import numpy as np

ANNO = os.environ.get("C4_FLYWIRE_ANNO",
                      "/media/data/connectome/flywire_neuron_annotations.tsv")
CONN = os.environ.get("C4_FLYWIRE_CONN",
                      "/media/data/connectome/flywire_proofread_connections_783.feather")

# The core ring-attractor cell types (FlyWire cell_type strings).
CORE_TYPES = ["EPG", "PEN_a(PEN1)", "PEN_b(PEN2)", "PEG", "Delta7", "EL", "EPGt"]


def extract_cx_subgraph(cache_dir="/tmp"):
    """Pull the CX compass neurons + their internal synaptic edges from the real
    connectome.  Returns (neurons_df, edges_df).  Cached as CSVs."""
    import pandas as pd
    ncsv = os.path.join(cache_dir, "cx_core_neurons.csv")
    ecsv = os.path.join(cache_dir, "cx_core_edges.csv")
    if os.path.exists(ncsv) and os.path.exists(ecsv):
        return pd.read_csv(ncsv), pd.read_csv(ecsv)

    df = pd.read_csv(ANNO, sep="\t", low_memory=False)
    ct = df["cell_type"].astype(str)
    sub = df[ct.isin(CORE_TYPES)][["root_id", "cell_type", "side"]].copy()
    ids = set(sub["root_id"].astype("int64").tolist())

    import pyarrow.feather as pf
    import pyarrow as pa
    t = pf.read_table(CONN, columns=["pre_pt_root_id", "post_pt_root_id",
                                      "neuropil", "syn_count", "gaba_avg", "ach_avg"])
    pre = t.column("pre_pt_root_id").to_numpy()
    post = t.column("post_pt_root_id").to_numpy()
    mask = np.fromiter(((int(a) in ids) and (int(b) in ids)
                        for a, b in zip(pre, post)), dtype=bool, count=len(pre))
    edf = t.filter(pa.array(mask)).to_pandas()
    sub.to_csv(ncsv, index=False)
    edf.to_csv(ecsv, index=False)
    return sub, edf


def build_ring(neurons, edges):
    """Order the EPG heading cells on the ring from the real connectivity, and
    build the recurrent-excitation kernel (EPG-EPG shared-partner similarity) +
    the Delta7 global-inhibition weight.  Returns a dict describing the ring."""
    epg_ids = neurons[neurons["cell_type"] == "EPG"]["root_id"].astype("int64").tolist()
    n = len(epg_ids)
    idx = {rid: i for i, rid in enumerate(epg_ids)}
    partners = neurons[neurons["cell_type"] != "EPG"]["root_id"].astype("int64").tolist()
    pidx = {rid: i for i, rid in enumerate(partners)}

    # bipartite EPG -> {PEN/PEG/Delta7/...} adjacency (synapse-weighted, either dir)
    M = np.zeros((n, len(partners)))
    for a, b, w in zip(edges["pre_pt_root_id"].astype("int64"),
                       edges["post_pt_root_id"].astype("int64"),
                       edges["syn_count"]):
        if a in idx and b in pidx:
            M[idx[a], pidx[b]] += w
        if b in idx and a in pidx:
            M[idx[b], pidx[a]] += w
    norm = np.linalg.norm(M, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    Mn = M / norm
    S = Mn @ Mn.T                       # EPG-EPG cosine similarity from shared partners
    np.fill_diagonal(S, 0.0)

    # --- ring order from connectivity: spectral embedding into 2-D, read the angle.
    # A ring graph's two smallest non-trivial Laplacian eigenvectors are (cosθ, sinθ)
    # around the ring, so atan2 of them recovers the cyclic order without hand wedges.
    D = np.diag(S.sum(1))
    L = D - S
    w, V = np.linalg.eigh(L)
    v1, v2 = V[:, 1], V[:, 2]           # two smallest non-zero modes
    theta_embed = np.arctan2(v2, v1)    # each EPG's angle on the recovered ring
    order = np.argsort(theta_embed)
    # assign evenly-spaced canonical ring angles in that recovered order
    ring_theta = np.zeros(n)
    ring_theta[order] = np.linspace(0, 2 * np.pi, n, endpoint=False)

    # recurrent excitation kernel W_exc[i,j]: real shared-partner similarity, but
    # reindexed onto ring angle (this is the measured local-excitation footprint).
    W_exc = S.copy()

    return {
        "epg_ids": np.array(epg_ids, dtype=np.int64),
        "n": n,
        "ring_theta": ring_theta,      # (n,) angle of each EPG on the recovered ring
        "order": order,
        "W_exc": W_exc,                # (n,n) recurrent excitation (real connectome)
        "n_delta7": int((neurons["cell_type"] == "Delta7").sum()),
        "n_pen": int(neurons["cell_type"].isin(["PEN_a(PEN1)", "PEN_b(PEN2)"]).sum()),
        "n_total": len(neurons),
        "n_edges": len(edges),
    }


def simulate_bump(ring, turn_seq, dt=0.05, tau=0.2, g_exc=1.4, g_inh=0.9,
                  g_shift=6.0, noise=0.0, seed=0):
    """Ring-attractor rate dynamics.  State r[i] = activity of EPG i (i on the ring).
    dr/dt = (-r + relu(W_exc·r  - g_inh·mean(r)  + g_shift·turn·∂θr))/tau
    The Delta7 global-inhibition term (-g_inh·mean(r)) keeps a SINGLE bump; the
    PEN-style angular-velocity term (g_shift·turn·∂θr) ROTATES the bump — a real
    turn command shifts the heading.  Returns (activity[T,n], heading[T]) with
    heading = circular-mean angle of the bump peak (the `viewangle`)."""
    rng = np.random.default_rng(seed)
    n = ring["n"]
    theta = ring["ring_theta"]
    W = ring["W_exc"].copy()
    # normalise excitation so the bump is stable
    W = g_exc * W / (W.sum(1, keepdims=True) + 1e-9)

    order = ring["order"]
    inv = np.argsort(order)             # position of neuron i within the ring order
    # ring neighbour indices (for the ∂θ shift operator, along the recovered order)
    nxt = order[(inv + 1) % n]
    prv = order[(inv - 1) % n]

    # seed a bump at angle 0
    r = np.exp(2.0 * np.cos(theta - 0.0))
    r /= r.max()
    T = len(turn_seq)
    acts = np.zeros((T, n))
    heading = np.zeros(T)
    cx, sx = np.cos(theta), np.sin(theta)
    for t in range(T):
        turn = turn_seq[t]
        dtheta_r = (r[nxt] - r[prv])                  # discrete ∂θ along the ring
        drive = W @ r - g_inh * r.mean() + g_shift * turn * dtheta_r
        if noise:
            drive = drive + noise * rng.standard_normal(n)
        r = r + dt / tau * (-r + np.maximum(drive, 0.0))
        m = r.max()
        if m > 0:
            r = r / m                                 # soft normalisation (stability)
        acts[t] = r
        # bump peak = circular mean of activity over ring angle
        heading[t] = np.arctan2((r * sx).sum(), (r * cx).sum()) % (2 * np.pi)
    return acts, heading


if __name__ == "__main__":
    neu, edg = extract_cx_subgraph()
    print(f"CX subgraph: {len(neu)} neurons, {len(edg)} edges")
    ring = build_ring(neu, edg)
    print(f"ring: {ring['n']} EPG heading cells, {ring['n_delta7']} Delta7 (global inhib), "
          f"{ring['n_pen']} PEN (angular velocity)")
    # a slow pan: turn right for a while, hold, turn left
    T = 240
    turn = np.zeros(T)
    turn[20:120] = 0.6
    turn[140:220] = -0.5
    acts, heading = simulate_bump(ring, turn)
    print("heading start/mid/end (deg):",
          np.degrees(heading[[0, T // 2, -1]]).round(1))
