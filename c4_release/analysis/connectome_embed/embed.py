#!/usr/bin/env python3
r"""embed.py — Phase 3 of the connectome-embedding STUDY.

Attempt to embed G_vm (the fp64-whole c4 VM controller + r/w-head motifs, from
build_gvm.py) into G_fly (the FlyWire adult-brain signed connectome, from
load_connectome.py) under the biological constraints:

  * INJECTIVITY: distinct VM units -> distinct fly neurons.
  * DIRECTION:   a VM edge u->v maps to a fly synapse f(u)->f(v) (or a <=1-hop
                 signed path via one inhibitory interneuron for a sign-flip).
  * SIGN (DALE): a fly neuron emits ONE sign. A VM unit with both +/- OUT edges
                 (a Dale violation) is split into an E-copy + I-copy first. Then a
                 VM edge's sign must equal the mapped fly source neuron's sign, OR
                 be routed through a 1-hop inhibitory relay (report how often).
  * DEGREE:      the fly neuron's out-synapses of the MATCHING sign must be
                 >= the VM unit's (post-split) out-degree of that sign.

Because full subgraph-iso over 138K nodes is intractable, we do:
  (A) Dale E/I split of G_vm  -> G_vm_split (report the expansion).
  (B) A GREEDY constraint-satisfaction placement: process VM units in hardest-first
      order (by required out-degree), assign each to a still-free fly neuron whose
      SIGN matches and whose matching-sign out-degree is sufficient; then verify
      every VM edge has a realizing fly synapse f(u)->f(v) OR a 1-hop inhibitory
      relay; count edges realized directly / via relay / unrealized.
  (C) MOTIF-BY-MOTIF placement report: for each required motif (opcode WTA fan,
      commit-mux gathers, RoPE 64-gather, CAM gather, div sink, sign-flip relays,
      store scatter), report whether a fly neuron/circuit of the needed
      degree+sign exists (a per-motif YES/NO with the specific bottleneck).

This is the HONEST question: not "does a huge host contain a tiny graph" (it
trivially does by degree) but whether the SIGN + DALE + per-edge-realizability
constraints hold, and — separately, in the report — whether FIXED wiring can do
the DYNAMIC content-addressed reads at all.

Run:
    PYTHONHASHSEED=0 python analysis/connectome_embed/embed.py
"""
from __future__ import annotations

import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import scipy.sparse as sp

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
CACHE = "/media/data/connectome"
BUILT_A = os.path.join(CACHE, "flywire_signed_graph_A.npz")
BUILT_M = os.path.join(CACHE, "flywire_signed_graph.npz")

from build_gvm import build_gvm  # noqa: E402


# =========================================================================== #
# (A) Dale E/I split of G_vm.
# =========================================================================== #
def dale_split(b):
    """Expand any VM unit with BOTH + and - OUTGOING edges into an E-copy + I-copy.
    Returns (nodes_sign, edges) where nodes_sign maps split-node-id -> required sign,
    and edges is a list of (u_split, v_split, sign)."""
    out_signs = defaultdict(set)
    for (u, v, s, kind, role) in b._edge_roles:
        out_signs[u].add(s)
    violators = {u for u, ss in out_signs.items() if len(ss) > 1}

    # a node's required OUT sign: if it emits only + -> +1 ; only - -> -1 ;
    # a violator is split into u#E (emits +) and u#I (emits -). A node with no out
    # edges (a pure sink, e.g. an IO output dim) gets sign 0 (any).
    def split_name(u, s):
        if u in violators:
            return f"{u}#{'E' if s > 0 else 'I'}"
        return u

    edges = []
    node_sign = {}
    for (u, v, s, kind, role) in b._edge_roles:
        us = split_name(u, s)
        # the destination: we DON'T split on incoming sign (a neuron can receive
        # both E and I). v keeps its own out-sign identity; if v is a violator we
        # must pick which copy this edge lands on. An edge into a violator can land
        # on either copy (both are the same neuron logically) — we route into the
        # copy that matches v's role continuity; simplest: land on v#E if it has any
        # + out, else v#I. For counting, land incoming edges on the E copy by default
        # (a fly neuron receives inputs regardless of its own output sign).
        vs = v
        if v in violators:
            vs = f"{v}#E"
        edges.append((us, vs, s, kind, role))
        node_sign.setdefault(us, 0)
        # the source node's required out sign:
        node_sign[us] = s if node_sign[us] == 0 else node_sign[us]
        if node_sign[us] != 0 and node_sign[us] != s and us not in violators:
            node_sign[us] = 0  # shouldn't happen post-split, but be safe
    # ensure every endpoint is a node; sinks get sign 0.
    for (us, vs, s, kind, role) in edges:
        node_sign.setdefault(vs, 0)
    # recompute out-sign cleanly (post-split each source emits one sign).
    clean_sign = defaultdict(set)
    for (us, vs, s, kind, role) in edges:
        clean_sign[us].add(s)
    for u, ss in clean_sign.items():
        node_sign[u] = (list(ss)[0] if len(ss) == 1 else 0)
    return node_sign, edges, sorted(violators)


# =========================================================================== #
# Load G_fly (sparse signed) + precompute per-sign degree tables.
# =========================================================================== #
def load_fly():
    A = sp.load_npz(BUILT_A).tocsr()
    M = np.load(BUILT_M, allow_pickle=True)
    root_ids = M["root_ids"]
    sign_vec = M["sign_vec"].astype(np.int8)
    n = A.shape[0]
    Abin = (A > 0).astype(np.int8).tocsr()
    Acoo = Abin.tocoo()
    src_sign = sign_vec[Acoo.row]
    # out-degree of matching sign per neuron (a neuron's out edges all carry ITS
    # sign, so matching-sign out-degree == its total out-degree). Dale => one sign.
    out_deg = np.asarray(Abin.sum(axis=1)).ravel().astype(np.int64)
    in_deg = np.asarray(Abin.sum(axis=0)).ravel().astype(np.int64)
    # same-sign IN degree (how many presynaptic partners of each sign) for gathers.
    in_E = np.zeros(n, dtype=np.int64); in_I = np.zeros(n, dtype=np.int64)
    np.add.at(in_E, Acoo.col[src_sign == +1], 1)
    np.add.at(in_I, Acoo.col[src_sign == -1], 1)
    return {"A": Abin, "Acsr": Abin.tocsr(), "AcsrT": Abin.T.tocsr(),
            "sign": sign_vec, "out_deg": out_deg, "in_deg": in_deg,
            "in_E": in_E, "in_I": in_I, "root_ids": root_ids, "n": n}


# =========================================================================== #
# (B) Greedy constraint-satisfaction placement.
# =========================================================================== #
def greedy_embed(node_sign, edges, fly, seed=0):
    rng = np.random.default_rng(seed)
    n = fly["n"]; sign = fly["sign"]; out_deg = fly["out_deg"]
    A = fly["Acsr"]

    # required out-degree per VM node (post-split, single sign).
    req_out = defaultdict(int)
    for (u, v, s, kind, role) in edges:
        req_out[u] += 1
    for u in node_sign:
        req_out.setdefault(u, 0)

    # candidate pools by sign, sorted by out-degree desc for hardest-first fitting.
    pool = {
        +1: np.where(sign == +1)[0],
        -1: np.where(sign == -1)[0],
        0: np.arange(n),
    }
    used = np.zeros(n, dtype=bool)

    # process VM nodes hardest-first (highest required out-degree).
    vm_nodes = sorted(node_sign.keys(), key=lambda u: -req_out[u])
    assign = {}
    fail_assign = []
    for u in vm_nodes:
        s = node_sign[u]
        need = req_out[u]
        cands = pool[s] if s in (+1, -1) else pool[0]
        # filter by degree + not used. Pick the SMALLEST sufficient out-degree that
        # is free (leave the big hubs for the big fans) — a first-fit-decreasing style.
        deg = out_deg[cands]
        ok = (deg >= need) & (~used[cands])
        avail = cands[ok]
        if len(avail) == 0:
            fail_assign.append((u, s, need))
            continue
        # choose the free neuron with the smallest sufficient out-degree.
        pick = avail[np.argmin(out_deg[avail])]
        assign[u] = int(pick)
        used[pick] = True

    # verify every edge: is there a fly synapse f(u)->f(v) of the right sign, OR a
    # 1-hop inhibitory relay f(u)-|w-|f(v) (w inhibitory) for a sign-flip?
    direct = 0; via_relay = 0; unrealized = 0; unassigned_edge = 0
    relay_needed_signflip = 0
    AcsrT = fly["AcsrT"]
    Acsr = fly["Acsr"]
    inhib = (sign == -1)

    def has_edge(a, bb):
        # a -> bb present?
        row = Acsr.indices[Acsr.indptr[a]:Acsr.indptr[a + 1]]
        return bb in row

    # for speed, build set membership per source lazily.
    row_sets = {}

    def row_set(a):
        if a not in row_sets:
            row_sets[a] = set(Acsr.indices[Acsr.indptr[a]:Acsr.indptr[a + 1]].tolist())
        return row_sets[a]

    edge_status = []
    for (u, v, s, kind, role) in edges:
        if u not in assign or v not in assign:
            unassigned_edge += 1
            edge_status.append((u, v, s, "unassigned"))
            continue
        fu, fv = assign[u], assign[v]
        src_sign_ok = (sign[fu] == s) or (s == 0)
        if fv in row_set(fu) and src_sign_ok:
            direct += 1
            edge_status.append((u, v, s, "direct"))
            continue
        # try a 1-hop inhibitory relay for a sign-flip (u emits + but edge is -,
        # or the direct synapse is missing): fu -> w (w inhibitory) -> fv.
        # look for an inhibitory common neighbor: successors of fu that are
        # inhibitory AND presynaptic to fv.
        succ = Acsr.indices[Acsr.indptr[fu]:Acsr.indptr[fu + 1]]
        pre_v = AcsrT.indices[AcsrT.indptr[fv]:AcsrT.indptr[fv + 1]]
        succ_inhib = succ[inhib[succ]]
        relay = np.intersect1d(succ_inhib, pre_v, assume_unique=False)
        if len(relay) > 0:
            via_relay += 1
            if s == -1:
                relay_needed_signflip += 1
            edge_status.append((u, v, s, "relay"))
        else:
            unrealized += 1
            edge_status.append((u, v, s, "unrealized"))

    return {
        "n_vm_nodes": len(vm_nodes),
        "n_assigned": len(assign),
        "n_unassigned_nodes": len(fail_assign),
        "unassigned_examples": fail_assign[:10],
        "n_edges": len(edges),
        "direct": direct, "via_relay": via_relay, "unrealized": unrealized,
        "unassigned_edge": unassigned_edge,
        "relay_needed_signflip": relay_needed_signflip,
        "assign": assign,
        "edge_status": edge_status,
    }


# =========================================================================== #
# (B2) EDGE-AWARE relational placement.  The greedy node-only placement ignores
# whether the ASSIGNED fly neurons are actually WIRED to each other. This is the
# honest test: place a VM node onto a fly neuron that is a real synaptic partner
# (correct direction + sign) of already-placed VM-neighbors. BFS from the highest-
# out-degree anchor; injective; report how many EDGES are realized by real fly
# synapses (direct) vs need a 1-hop inhibitory relay vs unrealizable.
# =========================================================================== #
def relational_embed(node_sign, edges, fly, seed=0, restarts=12):
    n = fly["n"]; sign = fly["sign"]; out_deg = fly["out_deg"]
    Acsr = fly["Acsr"]; AcsrT = fly["AcsrT"]; inhib = (sign == -1)

    # VM adjacency (post-split).
    vm_succ = defaultdict(list)   # u -> [(v,s)]
    vm_pred = defaultdict(list)   # v -> [(u,s)]
    vm_nodes = set(node_sign)
    for (u, v, s, kind, role) in edges:
        vm_succ[u].append((v, s)); vm_pred[v].append((u, s))
    req_out = {u: sum(1 for _ in vm_succ[u]) for u in vm_nodes}
    for u in vm_nodes:
        req_out.setdefault(u, 0)

    def fly_succ_set(a):
        return set(Acsr.indices[Acsr.indptr[a]:Acsr.indptr[a + 1]].tolist())

    def fly_pred_set(a):
        return set(AcsrT.indices[AcsrT.indptr[a]:AcsrT.indptr[a + 1]].tolist())

    # BFS order over the UNDIRECTED VM graph, seeded at the highest-degree node of
    # each connected component, so a node is placed right after its neighbors and
    # the wiring constraints propagate locally (not scattered by pure degree order).
    und = defaultdict(set)
    for (u, v, s, kind, role) in edges:
        und[u].add(v); und[v].add(u)
    tot_deg = {u: len(und[u]) for u in vm_nodes}
    order = []
    seen = set()
    for anchor in sorted(vm_nodes, key=lambda u: -tot_deg.get(u, 0)):
        if anchor in seen:
            continue
        stack = [anchor]; seen.add(anchor)
        while stack:
            x = stack.pop(0)
            order.append(x)
            for y in sorted(und[x], key=lambda z: -tot_deg.get(z, 0)):
                if y not in seen:
                    seen.add(y); stack.append(y)

    best = None
    for r in range(restarts):
        rng = np.random.default_rng(seed + r)
        assign = {}; used = set()
        # anchor: the hardest VM node -> a random sufficient fly hub of matching sign.
        def cand_for(u, hard_partners_fly_out=None, hard_partners_fly_in=None):
            s = node_sign[u]
            need = req_out[u]
            base = np.where((sign == s) if s in (+1, -1) else np.ones(n, bool))[0]
            ok = out_deg[base] >= need
            cands = base[ok]
            # must be UNused.
            cands = cands[~np.isin(cands, list(used)) if used else np.ones(len(cands), bool)]
            # must be wired consistently with already-placed neighbors:
            # for each placed successor sv with edge u->v: fly f(u) must have f(v) as
            # a successor (direct) OR a 1-hop inhibitory relay. For each placed
            # predecessor pu with edge pu->u: f(pu) must reach f(u).
            return cands

        # BFS placement.
        placed_order = []
        for u in order:
            if u in assign:
                continue
            # gather constraints from already-placed neighbors.
            need_succ = [assign[v] for (v, s) in vm_succ[u] if v in assign]
            need_pred = [assign[p] for (p, s) in vm_pred[u] if p in assign]
            s = node_sign[u]; need = req_out[u]
            base = np.where((sign == s) if s in (+1, -1) else np.ones(n, bool))[0]
            base = base[out_deg[base] >= need]
            if used:
                base = base[~np.isin(base, list(used))]
            # filter to neurons that can satisfy the placed-neighbor edges directly.
            good = []
            # to keep it tractable, if there are placed predecessors, intersect the
            # candidate set with the union of their fly-successors (must be reachable).
            cand_iter = base
            reach = None
            if need_pred:
                # candidate must be a successor of at least one placed predecessor
                # (union) — a direct fly synapse pu->c must exist for the edges.
                r = set()
                for fp in need_pred:
                    r |= fly_succ_set(fp)
                reach = r if reach is None else (reach & r)
            if need_succ:
                r = set()
                for fv in need_succ:
                    r |= fly_pred_set(fv)
                reach = r if reach is None else (reach & r)
            if reach is not None:
                cand_iter = np.array([c for c in base if c in reach],
                                     dtype=np.int64) if len(reach) else base[:0]
            # pick the first candidate that satisfies ALL placed-neighbor edges
            # (direct fly synapse of the right direction; 1-hop relay allowed).
            chosen = None
            probe = cand_iter if len(cand_iter) <= 8000 else rng.choice(cand_iter, 8000, replace=False)
            for c in probe:
                cs = fly_succ_set(c); cp = fly_pred_set(c)
                ok = True
                for fv in need_succ:
                    if fv not in cs:
                        # relay?
                        if not (cs & fly_pred_set(fv) & set(np.where(inhib)[0].tolist()) if False else _relay_ok(cs, fv, fly, inhib)):
                            ok = False; break
                if ok:
                    for fp in need_pred:
                        if c not in fly_succ_set(fp):
                            if not _relay_ok(fly_succ_set(fp), c, fly, inhib):
                                ok = False; break
                if ok:
                    chosen = int(c); break
            if chosen is None:
                # fall back: any free sufficient-degree matching-sign neuron (node
                # placed, but its neighbor edges will count as unrealized).
                free = base[~np.isin(base, list(used))] if used else base
                if len(free) == 0:
                    continue
                chosen = int(free[0])
            assign[u] = chosen; used.add(chosen); placed_order.append(u)

        # score edges.
        direct = relay = unreal = unassigned = 0
        signflip_relay = 0
        unreal_roles = Counter()
        for (u, v, s, kind, role) in edges:
            if u not in assign or v not in assign:
                unassigned += 1; continue
            fu, fv = assign[u], assign[v]
            if fv in fly_succ_set(fu) and (sign[fu] == s or s == 0):
                direct += 1
            elif _relay_ok(fly_succ_set(fu), fv, fly, inhib):
                relay += 1
                if s == -1:
                    signflip_relay += 1
            else:
                unreal += 1
                unreal_roles[role] += 1
        score = direct + relay
        cur = {"assigned": len(assign), "direct": direct, "relay": relay,
               "unreal": unreal, "unassigned": unassigned,
               "signflip_relay": signflip_relay, "score": score,
               "unreal_roles": dict(unreal_roles.most_common(15))}
        if best is None or score > best["score"]:
            best = cur
    best["n_edges"] = len(edges)
    best["n_nodes"] = len(vm_nodes)
    return best


def _relay_ok(fu_succ, fv, fly, inhib):
    """Is there a 1-hop inhibitory relay fu -> w -> fv (w inhibitory)?"""
    AcsrT = fly["AcsrT"]
    pre_v = set(AcsrT.indices[AcsrT.indptr[fv]:AcsrT.indptr[fv + 1]].tolist())
    for w in fu_succ:
        if inhib[w] and w in pre_v:
            return True
    return False


# =========================================================================== #
# (C) Motif-by-motif availability against the fly.
# =========================================================================== #
def motif_report(fly):
    sign = fly["sign"]; out_deg = fly["out_deg"]
    in_E = fly["in_E"]; in_I = fly["in_I"]
    def n_E_out_ge(k): return int(((sign == +1) & (out_deg >= k)).sum())
    def n_I_out_ge(k): return int(((sign == -1) & (out_deg >= k)).sum())
    def n_in_E_ge(k): return int((in_E >= k).sum())
    rep = {}
    # opcode WTA fan-out: an excitatory neuron with >=31 outputs to drive 31 one-hots.
    rep["opcode_dispatch_fan (E out>=31)"] = n_E_out_ge(31)
    # commit-mux gathers: a neuron receiving >=24 same-sign inputs (nSP mux).
    rep["commit_mux_nSP gather (in_E>=24)"] = n_in_E_ge(24)
    rep["commit_mux_nAX gather (in_E>=21)"] = n_in_E_ge(21)
    # RoPE 64-fan gather.
    rep["rope_gather (in_E>=64)"] = n_in_E_ge(64)
    # CAM gather (>=9 addr-match inputs) — small.
    rep["cam_gather (in_E>=9)"] = n_in_E_ge(9)
    # div sink gather (>=9).
    rep["div_sink_gather (in_E>=9)"] = n_in_E_ge(9)
    # sign-flip relays: inhibitory neurons that relay (in>0 and out>0).
    rep["signflip_relays (I with in>0,out>0)"] = int(
        ((sign == -1) & (fly["in_deg"] > 0) & (out_deg > 0)).sum())
    # store scatter: an excitatory neuron with >=3 outputs (3 write channels) — trivial.
    rep["store_scatter (E out>=3)"] = n_E_out_ge(3)
    return rep


def main():
    print("=" * 92)
    print("PHASE 3 — constrained embedding of G_vm into G_fly (FlyWire)")
    print("=" * 92)
    b = build_gvm()
    node_sign, edges, violators = dale_split(b)
    n_E = sum(1 for s in node_sign.values() if s == +1)
    n_I = sum(1 for s in node_sign.values() if s == -1)
    n_0 = sum(1 for s in node_sign.values() if s == 0)
    print(f"\n(A) Dale E/I split of G_vm:")
    print(f"    Dale violators (both +/- out) split into E+I copies = {len(violators)}")
    for v in violators:
        print(f"        * {v}")
    print(f"    G_vm_split nodes = {len(node_sign)}  "
          f"(E={n_E}, I={n_I}, sink/any={n_0})")
    print(f"    G_vm_split edges = {len(edges)}")

    print(f"\n    loading G_fly (sparse signed)...")
    t0 = time.time()
    fly = load_fly()
    print(f"    G_fly: {fly['n']:,} neurons  loaded in {time.time()-t0:.1f}s")

    print(f"\n(B) greedy constraint-satisfaction placement...")
    t0 = time.time()
    res = greedy_embed(node_sign, edges, fly)
    print(f"    done in {time.time()-t0:.1f}s")
    print(f"    nodes assigned      = {res['n_assigned']}/{res['n_vm_nodes']} "
          f"(injective, sign+degree-respecting)")
    print(f"    nodes UNassigned    = {res['n_unassigned_nodes']}  "
          f"{res['unassigned_examples']}")
    print(f"    edges total         = {res['n_edges']}")
    print(f"    edges DIRECT        = {res['direct']}  "
          f"({100.0*res['direct']/res['n_edges']:.1f}%)")
    print(f"    edges via 1-hop I-relay = {res['via_relay']}  "
          f"({100.0*res['via_relay']/res['n_edges']:.1f}%)")
    print(f"      of which sign-flip = {res['relay_needed_signflip']}")
    print(f"    edges UNREALIZED    = {res['unrealized']}  "
          f"({100.0*res['unrealized']/res['n_edges']:.1f}%)")
    print(f"    edges w/ unassigned endpoint = {res['unassigned_edge']}")
    frac = (res['direct'] + res['via_relay']) / res['n_edges']
    print(f"    >>> fraction of G_vm edges realized (direct or 1-hop) = {100*frac:.1f}%")
    print(f"    (node-only greedy IGNORES whether the assigned neurons are WIRED to")
    print(f"     each other — 0% direct is EXPECTED and is the point: degree-fitting")
    print(f"     alone does not realize the dataflow. The edge-aware test is next.)")

    print(f"\n(B2) EDGE-AWARE relational placement (BFS anchored, wiring-consistent)...")
    t0 = time.time()
    rel = relational_embed(node_sign, edges, fly)
    print(f"    done in {time.time()-t0:.1f}s")
    print(f"    nodes assigned      = {rel['assigned']}/{rel['n_nodes']}")
    print(f"    edges DIRECT (real fly synapse, right dir+sign) = {rel['direct']}  "
          f"({100.0*rel['direct']/rel['n_edges']:.1f}%)")
    print(f"    edges via 1-hop I-relay = {rel['relay']}  "
          f"({100.0*rel['relay']/rel['n_edges']:.1f}%)  "
          f"(sign-flip {rel['signflip_relay']})")
    print(f"    edges UNREALIZED    = {rel['unreal']}  "
          f"({100.0*rel['unreal']/rel['n_edges']:.1f}%)")
    print(f"    edges w/ unassigned endpoint = {rel['unassigned']}")
    relfrac = (rel['direct'] + rel['relay']) / rel['n_edges']
    print(f"    >>> fraction of G_vm edges realized by real WIRING = {100*relfrac:.1f}%")
    print(f"    unrealized edges by role (bottleneck): {rel['unreal_roles']}")

    print(f"\n(C) motif-by-motif availability in G_fly:")
    rep = motif_report(fly)
    for k, v in rep.items():
        verdict = "AVAILABLE" if v > 0 else "MISSING"
        print(f"    {k:44s} = {v:>8,d}  [{verdict}]")

    # verdict
    print("\n" + "=" * 92)
    print("EMBEDDING VERDICT")
    print("=" * 92)
    all_assigned = (rel['assigned'] == rel['n_nodes'])
    all_motifs = all(v > 0 for v in rep.values())
    if all_assigned and relfrac >= 0.999:
        verdict = "YES (all nodes placed, ~all edges realized by real wiring)"
    elif all_assigned and relfrac >= 0.7:
        verdict = ("PARTIAL (all nodes placed injectively with sign+degree; "
                   f"{100*relfrac:.0f}% of edges realized by real fly wiring, rest "
                   "need relays/unrealized)")
    else:
        verdict = "PARTIAL/NO (see bottlenecks)"
    print(f"  static structural embedding (EDGE-AWARE): {verdict}")
    print(f"  all required motif SUBSTRATES present (degree+sign): {all_motifs}")
    return res, rel, rep


if __name__ == "__main__":
    main()
