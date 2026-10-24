# attribution2.py — local replacement graphs (Circuit Tracing style, ported
# from wave 3 analysis/interp_transcoder/attribution.py) on the two-MLP
# substrate, scored against the CROSS-LAYER registry and validated by
# intervention on the real machine.
#
# One prompt: x = the transcoder's input (xa for TC1/CLT, x1 for TC2),
# features with frozen ReLU/TopK pattern, an error node e = y - TC(x), the
# linear readout T = x2 @ rvec (gradient g = rvec, constant).  Direct-effect
# edges (zero baseline):  x_j -> f : We[f,j] x_j ;  f -> T : z_f (Wd[:,f].g)
# ; residual x_j -> T : x_j g_j ; skip x_j -> T : x_j (Ws^T g)_j ; err -> T.
# Pruning: |A| row-normalized, influence = A + A^2, keep nodes to
# tau_node = 0.8 then edges to tau_edge = 0.98 (the wave-3 recipe).
#
# Scores:
#   input level  : claimed input dims vs the registry's read sets
#   path level   : (dim, via-MLP)   [no direct residual path exists: the
#                  readout reads only layer-2-written dims, which are 0 at
#                  every transcoder input site — unlike wave-3's R1]
#   unit level   : features mapped to designed units (corr >= 0.9); edges
#                  (in, dim, unit) / (down, unit, dim) vs the registry gold;
#                  strict counts unmapped-feature edges as claims, lenient
#                  drops them
#   cross-layer  : for TC2, precision/recall of the registry's cross edges
#                  (L1-written dim -> L2 unit) and the PHANTOM rate (edges
#                  on raw operand dims a/b/ab*/bb* that NO layer-2 unit
#                  reads)
#   CLT routing  : per operand dim, the 2-hop influence mass routed via
#                  features aligned to L1 units / L2 units / groups /
#                  merged cross-stage atoms (does the flat CLT show the
#                  two-stage structure or flatten it?)
# Validation on the REAL machine (batched): V1 zero-knockout of every
# nonzero input dim (kept vs actually-output-changing); V2 zero-ablation of
# a mapped feature's designed unit vs the graph's predicted dT.
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from analysis.interp_2mlp.machine2 import TwoMLPMachine, build_specs  # noqa: E402
from analysis.interp_2mlp.transcoders2 import (  # noqa: E402
    Transcoder, build_corpus, classify_features, corr_cols, ground_truth,
    io_for)

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
torch.set_num_threads(4)


# ---------------------------------------------------------------------- #
# graph construction (wave-3 recipe)
# ---------------------------------------------------------------------- #
def build_graph(tc, x, y, rvec):
    pre = tc.We_raw @ x + tc.be_raw
    z = tc._act(pre.unsqueeze(0))[0]
    act = torch.nonzero(z > 0).flatten()
    yh = tc.Wd_raw @ z + tc.bd_raw + (tc.Ws_raw @ x if tc.Ws_raw is not None else 0.0)
    err = y - yh
    g = rvec
    E = {}
    nz = torch.nonzero(x != 0).flatten().tolist()
    dg = tc.Wd_raw.T @ g
    fd_dims = {}                     # per-dim down-write decomposition
    for f in act.tolist():
        E[("f", f, "T")] = float(z[f] * dg[f])
        for d in range(tc.d_out):
            w = float(z[f] * tc.Wd_raw[d, f] * g[d])
            if abs(w) > 1e-9:
                fd_dims[("f", f, d)] = w
        for j in nz:
            w = float(tc.We_raw[f, j] * x[j])
            if w != 0.0:
                E[("x", j, ("f", f))] = w
    sk = tc.Ws_raw.T @ g if tc.Ws_raw is not None else None
    for j in nz:
        if g[j] != 0:
            E[("res", j, "T")] = float(x[j] * g[j])
        if sk is not None and sk[j] != 0:
            E[("skip", j, "T")] = float(x[j] * sk[j])
    E[("err", 0, "T")] = float(err @ g)
    return E, z, act, err, fd_dims


def prune(E, tau_node=0.8, tau_edge=0.98):
    inc = {}
    for (kind, s, t), w in E.items():
        if kind == "f":
            src, tgt = ("f", s), "T"
        elif kind in ("res", "skip"):
            src, tgt = ("x", s), "T"
        elif kind == "x":
            src, tgt = ("x", s), t
        else:
            src, tgt = (kind, s), t
        inc.setdefault(tgt, {})
        inc[tgt][(src, kind)] = inc[tgt].get((src, kind), 0.0) + abs(w)
    An = {}
    for t, d in inc.items():
        tot = sum(d.values())
        An[t] = {k: v / tot for k, v in d.items()} if tot > 0 else {}
    infl = {}
    for (src, kind), a in An.get("T", {}).items():
        infl[src] = infl.get(src, 0.0) + a
        if src[0] == "f":
            for (src2, k2), a2 in An.get(src, {}).items():
                infl[src2] = infl.get(src2, 0.0) + a * a2
    tot = sum(infl.values())
    order = sorted(infl.items(), key=lambda kv: -kv[1])
    kept, cum = set(), 0.0
    for n, v in order:
        if tot > 0 and cum >= tau_node * tot:
            break
        kept.add(n); cum += v
    escore = []
    for t, d in An.items():
        it = 1.0 if t == "T" else infl.get(t, 0.0)
        if t != "T" and t not in kept:
            continue
        for (src, kind), a in d.items():
            if src in kept:
                escore.append(((src, kind, t), it * a))
    escore.sort(key=lambda kv: -kv[1])
    etot = sum(v for _, v in escore)
    kept_e, cum = set(), 0.0
    for e, v in escore:
        if etot > 0 and cum >= tau_edge * etot:
            break
        kept_e.add(e); cum += v
    return kept, kept_e, infl, An


def prf(claim, gold):
    tp = len(claim & gold)
    p = tp / len(claim) if claim else (1.0 if not gold else 0.0)
    r = tp / len(gold) if gold else 1.0
    f = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return dict(P=round(p, 4), R=round(r, 4), F1=round(f, 4),
                n_claim=len(claim), n_gold=len(gold))


# ---------------------------------------------------------------------- #
class Analyser:
    def __init__(self, M, c, gt):
        self.M, self.c, self.gt = M, c, gt
        self.rvec = M.rvec

    def feature_map(self, tc, mtype, thr=0.9):
        Xev, _ = io_for(mtype, self.c["eval"])
        z = tc.encode(Xev)
        live = torch.nonzero(self.gt["H"].abs().max(0).values > 0).flatten()
        C = corr_cols(z, self.gt["H"][:, live])
        best = C.max(1)
        fmap = {f: int(live[int(best.indices[f])])
                for f in range(z.shape[1]) if float(best.values[f]) >= thr}
        clsf = classify_features(z, self.gt)
        return fmap, clsf

    def analyse(self, tc, mtype, n_prompts=64, seed=2024, validate=True):
        M, c = self.M, self.c
        fmap, clsf = self.feature_map(tc, mtype)
        ev = c["eval"]
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(ev["a"]), min(n_prompts, len(ev["a"])),
                          replace=False)
        a = ev["a"][pick]; b = ev["b"][pick]; c_ = ev["c"][pick]
        f_true = M.forward(a, b, c_)
        sub = {k: f_true[k] for k in ("xa", "m1", "x1", "m2")}
        sub["yclt"] = f_true["m1"] + f_true["m2"]
        X, Y = io_for(mtype, sub)
        input_cnt, path_cnt, uedge_cnt = {}, {}, {}
        cross_cnt, phantom_cnt = {}, {}
        routing = {}
        v1k, v1m = [], []
        v2_pred, v2_act = [], []
        kept_T_edges = []
        act_feats = []
        kept_sets = []
        for p in range(len(a)):
            E, z, act, err, fdd = build_graph(tc, X[p], Y[p], self.rvec)
            kept, kept_e, infl, An = prune(E)
            feat_to_T = {s[1] for (s, k, t) in kept_e if k == "f"}
            gp = set()
            for (src, kind, t) in kept_e:
                if kind == "res" and src[0] == "x":
                    gp.add((src[1], "direct"))
                elif kind == "skip":
                    gp.add((src[1], "mlp"))
                elif kind == "x" and isinstance(t, tuple) and t[0] == "f" \
                        and t[1] in feat_to_T:
                    gp.add((src[1], "mlp"))
            for pth in gp:
                path_cnt[pth] = path_cnt.get(pth, 0) + 1
            for n in kept:
                if n[0] == "x":
                    input_cnt[n[1]] = input_cnt.get(n[1], 0) + 1
            for (src, kind, t) in kept_e:
                if kind == "x" and isinstance(t, tuple) and t[0] == "f" \
                        and t[1] in feat_to_T:
                    u = fmap.get(t[1])
                    key = ("in", src[1], u) if u is not None \
                        else ("unmapped_in", src[1], t[1])
                    uedge_cnt[key] = uedge_cnt.get(key, 0) + 1
            for (kind, f, d), w in fdd.items():
                if f in feat_to_T:
                    u = fmap.get(f)
                    key = ("down", u, d) if u is not None \
                        else ("unmapped_down", f, d)
                    uedge_cnt[key] = uedge_cnt.get(key, 0) + 1
            if mtype == "TC2":
                for (src, kind, t) in kept_e:
                    if kind == "x" and isinstance(t, tuple) and t[0] == "f" \
                            and t[1] in feat_to_T and t[1] in fmap:
                        u = fmap[t[1]]
                        dim = M.dim_names[src[1]]
                        if dim in M.spec.l1_dims:
                            cross_cnt[(src[1], u)] = \
                                cross_cnt.get((src[1], u), 0) + 1
                        elif dim in ("a", "b") or dim.startswith("ab") \
                                or dim.startswith("bb"):
                            phantom_cnt[(src[1], u)] = \
                                phantom_cnt.get((src[1], u), 0) + 1
            if mtype == "CLT":
                for dimn in ("a", "b", "c"):
                    j = M.D[dimn]
                    for (src, kind), av in An.get("T", {}).items():
                        if src[0] != "f" or kind != "f":
                            continue
                        afd = An.get(src, {}).get((("x", j), "x"), 0.0)
                        if afd > 0:
                            cl = clsf[src[1]]["cls"] \
                                if src[1] < len(clsf) else "none"
                            if cl == "unit":
                                cl = "unit_" + (clsf[src[1]]["layer"] or "?")
                            routing[(dimn, cl)] = routing.get((dimn, cl), 0.0) \
                                + av * afd
            kept_T_edges.append({f: E[("f", f, "T")] for f in feat_to_T})
            act_feats.append(set(act.tolist()))
            kept_sets.append({n[1] for n in kept if n[0] == "x"})
        # ---------------- batched validation on the real machine ----------
        if validate:
            for p in range(len(a)):
                nz = torch.nonzero(X[p] != 0).flatten()
                m = len(nz)
                if mtype == "TC2":
                    x1m = f_true["x1"][p:p + 1].repeat(m, 1).clone()
                    x1m[torch.arange(m), nz] = 0.0
                    h2 = M._mlp(x1m, M.W2_up, M.W2_gate, M.b2_up, M.b2_gate)
                    outk = torch.round((x1m + h2 @ M.W2_down.T) @ M.rvec) \
                        .to(torch.int64)
                else:
                    xm = torch.ones(m, M.d_model, dtype=torch.float64)
                    xm[torch.arange(m), nz] = 0.0
                    outk = M.forward(a[p:p + 1].repeat(m), b[p:p + 1].repeat(m),
                                     c_[p:p + 1].repeat(m), x0_mask=xm)["out"]
                v1k += [int(j) in kept_sets[p] for j in nz.tolist()]
                v1m += (outk != f_true["out"][p]).tolist()
            for p in range(len(a)):
                if not act_feats[p]:
                    continue
                H1, H2 = M.H1, M.H2
                aa = a[p:p + 1].repeat(H1 + H2)
                bb = b[p:p + 1].repeat(H1 + H2)
                cc = c_[p:p + 1].repeat(H1 + H2)
                um1 = torch.cat([torch.eye(H1, dtype=torch.float64),
                                 torch.zeros(H2, H1, dtype=torch.float64)])
                um2 = torch.cat([torch.zeros(H1, H2, dtype=torch.float64),
                                 torch.eye(H2, dtype=torch.float64)])
                fu = M.forward(aa, bb, cc, unit_mask1=um1, unit_mask2=um2)
                for ff in act_feats[p]:
                    if ff in fmap and ff in kept_T_edges[p]:
                        v2_pred.append(-kept_T_edges[p][ff])
                        v2_act.append(float(fu["T"][fmap[ff]]
                                            - f_true["T"][p]))
        # ---------------- aggregate ----------------
        thr1 = 1
        claim_in = {k for k, v in input_cnt.items() if v >= thr1}
        claim_paths = {k for k, v in path_cnt.items() if v >= thr1}
        claim_u = {k for k, v in uedge_cnt.items() if v >= thr1}
        gold = self.gold_sets(mtype)
        r = dict(
            input_level=prf(claim_in, gold["inputs"]),
            path_level=prf({tuple(p) for p in claim_paths},
                           {tuple(p) for p in gold["paths"]}),
            unit_level=prf(claim_u, gold["unit_edges"]),
            unit_level_lenient=prf(
                {e for e in claim_u if not e[0].startswith("unmapped")},
                gold["unit_edges"]),
            claimed_inputs=sorted([M.dim_names[i] for i in claim_in]),
            gold_inputs=sorted(gold["input_names"]),
            n_features_mapped=len(fmap))
        if mtype == "TC2":
            gc = {(M.D[d],
                   M.H1 + [x.name for x in M.spec.units2].index(u2.split(":")[1]))
                  for (u1, d, u2) in M.registry["cross_edges"]}
            claim_cross = {k for k, v in cross_cnt.items() if v >= thr1}
            r["cross_edges"] = prf(claim_cross, gc)
            r["phantom_operand_edges_n"] = len({k for k, v in phantom_cnt.items()
                                                if v >= thr1})
            r["phantom_operand_edge_prompts"] = int(sum(phantom_cnt.values()))
        if mtype == "CLT" and routing:
            tot_by_dim = {}
            for (dn, cl), v in routing.items():
                tot_by_dim[dn] = tot_by_dim.get(dn, 0.0) + v
            r["routing_frac"] = {f"{dn}|{cl}": round(v / max(tot_by_dim[dn], 1e-12), 4)
                                 for (dn, cl), v in sorted(routing.items())}
        if validate:
            K_, Mt = np.array(v1k, dtype=bool), np.array(v1m, dtype=bool)
            r["V1_input_knockout"] = dict(
                n=int(len(K_)),
                kept_vs_output_changes=dict(
                    P=float((K_ & Mt).sum() / max(K_.sum(), 1)),
                    R=float((K_ & Mt).sum() / max(Mt.sum(), 1)),
                    n_kept=int(K_.sum()), n_matter=int(Mt.sum())))
            if v2_pred:
                P, A = np.array(v2_pred), np.array(v2_act)
                r["V2_feature_vs_unit_ablation"] = dict(
                    n=int(len(P)),
                    sign_agree=float(np.mean(np.sign(np.round(P, 6))
                                             == np.sign(np.round(A, 6)))),
                    median_rel_err=float(np.median(
                        np.abs(P - A) / np.maximum(np.abs(A), 1.0))))
        r["_fmap"] = {str(k): M.unit_names[v] for k, v in fmap.items()}
        r["_clsf"] = {str(f): d for f, d in enumerate(clsf)
                      if d["corr"] >= 0.9}
        return r

    def gold_sets(self, mtype):
        M = self.M
        if mtype == "TC1":
            inputs = {M.D[n] for u in M.spec.units1
                      for n in set(u.up) | set(u.gate)}
            unit_edges = {("in", M.D[n], j) for j, u in
                          enumerate(M.spec.units1)
                          for n in set(u.up) | set(u.gate)}
            unit_edges |= {("down", j, M.D[n]) for j, u in
                           enumerate(M.spec.units1) for n, _ in u.writes}
        elif mtype == "TC2":
            inputs = {M.D[n] for u in M.spec.units2
                      for n in set(u.up) | set(u.gate)}
            unit_edges = set()
            for j, u in enumerate(M.spec.units2):
                for n in set(u.up) | set(u.gate):
                    unit_edges.add(("in", M.D[n], M.H1 + j))
                for n, _ in u.writes:
                    unit_edges.add(("down", M.H1 + j, M.D[n]))
        else:   # CLT: the full chain, flattened to the CLT's input level
            inputs = {M.D[n] for u in M.spec.units1
                      for n in set(u.up) | set(u.gate)}
            inputs |= {M.D[n] for u in M.spec.units2
                       for n in set(u.up) | set(u.gate)
                       if n in ("c", "cb0", "cb1", "cb2", "cb3")}
            unit_edges = {("in", M.D[n], j) for j, u in
                          enumerate(M.spec.units1)
                          for n in set(u.up) | set(u.gate)}
            unit_edges |= {("down", j, M.D[n]) for j, u in
                           enumerate(M.spec.units1) for n, _ in u.writes}
            unit_edges |= {("down", M.H1 + j, M.D[n]) for j, u in
                           enumerate(M.spec.units2) for n, _ in u.writes}
            unit_edges |= {("in", M.D[n], M.H1 + j) for j, u in
                           enumerate(M.spec.units2)
                           for n in set(u.up) | set(u.gate)
                           if n in ("c", "cb0", "cb1", "cb2", "cb3")}
        paths = {(i, "mlp") for i in inputs}
        return dict(inputs=inputs, input_names={M.dim_names[i] for i in inputs},
                    unit_edges=unit_edges, paths=paths)


CONFIGS = [
    dict(name="std_skip_topk4_K64", K=64, topk=4, skip=True, norm="std"),
    dict(name="std_noskip_topk4_K64", K=64, topk=4, skip=False, norm="std"),
    dict(name="std_skip_l1c0.3_K64", K=64, l1=0.3, skip=True, norm="std"),
    dict(name="raw_skip_topk4_K64", K=64, topk=4, skip=True, norm="raw"),
]


def main():
    quick = "--quick" in sys.argv
    seeds = (0,) if quick else (0, 1, 2)
    n_prompts = 16 if quick else 64
    out = {}
    for key in build_specs():
        M = TwoMLPMachine(key)
        c = build_corpus(M)
        gt = ground_truth(M, c)
        an = Analyser(M, c, gt)
        tr = c["train"]
        for mtype in ("TC1", "TC2", "CLT"):
            Xtr, Ytr = io_for(mtype, tr)
            for cfg in CONFIGS:
                for s in seeds:
                    kw = {k: v for k, v in cfg.items() if k in ("topk", "l1")}
                    tc = Transcoder(Xtr.shape[1], Ytr.shape[1], cfg["K"],
                                    skip=cfg["skip"], norm=cfg["norm"],
                                    seed=s, steps=3000, **kw).fit(Xtr, Ytr)
                    for variant in ("trained", "refit"):
                        if variant == "refit":
                            tc.refit_decoder_fp64(Xtr, Ytr)
                        r = an.analyse(tc, mtype, n_prompts=n_prompts,
                                       validate=(variant == "trained"))
                        name = f"{key}_{mtype}_{cfg['name']}_s{s}_{variant}"
                        out[name] = r
                        v1 = r.get("V1_input_knockout", {}).get(
                            "kept_vs_output_changes", {})
                        print(f"[{name}] mapped={r['n_features_mapped']} "
                              f"inF1={r['input_level']['F1']:.2f} "
                              f"pathF1={r['path_level']['F1']:.2f} "
                              f"unitF1={r['unit_level']['F1']:.2f} "
                              f"len={r['unit_level_lenient']['F1']:.2f} "
                              + (f"cross={r['cross_edges']['F1']:.2f} "
                                 f"phantom={r['phantom_operand_edges_n']} "
                                 if mtype == "TC2" else "")
                              + (f"V1P/R={v1.get('P'):.2f}/{v1.get('R'):.2f}"
                                 if v1 else ""), flush=True)
                        with open(os.path.join(
                                RES, f"attribution2{'_quick' if quick else ''}.json"),
                                "w") as f:
                            json.dump(out, f, indent=1, default=str)
    print("saved")


if __name__ == "__main__":
    main()
