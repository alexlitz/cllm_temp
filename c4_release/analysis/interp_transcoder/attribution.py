# attribution.py — Q4: local replacement graphs + influence pruning (Ameisen,
# Lindsey et al. 2025 "Circuit Tracing"), scored against the zero-patch ACDC
# gold (gold.py) and VALIDATED by intervention on the REAL machine.
#
# Local replacement model for one prompt (token):  x = xa (attention FROZEN:
# its outputs, dims 40..49, are fixed source nodes), transcoder features with
# their activation pattern frozen (ReLU/TopK selection fixed -> encoder is
# linear in x), an ERROR node e = y_true - TC(x) that makes the replacement
# exact, and the op's linear readout target T_op ('logit', substrate.py).
# Direct-effect edges (zero baseline, the same baseline as zero-patch ACDC):
#   x_j -> f    : We[f,j] x_j                    (f active)
#   f   -> T    : z_f (Wd[:,f] . g)              g = dT/dx1 at the prompt
#   x_j -> T    : x_j g_j          ("res": the residual stream)
#               : x_j (Ws^T g)_j   ("skip": skip-transcoder linear path)
#   err -> T    : e . g ;   bias -> T / f : the constant terms
# Pruning: |A| row-normalized, influence on T = A + A^2 (depth-2 graph);
# keep nodes to tau_node=0.8 cumulative influence, then edges to tau_edge=0.98.
# Scoring (per op, claimed = present in >=50% of the op's prompts):
#   INPUT level : claimed input dims vs gold node-ACDC dims       (mapping-free)
#   PATH level  : (j, via-MLP | direct-residual) vs gold paths    (mapping-free)
#   UNIT level  : features mapped to their best-corr designed unit (corr>=0.9),
#                 edges (j->u), (u->out), (j->readout) vs gold edges (strict:
#                 unmapped-feature and skip edges count as false positives)
# Validation on the REAL machine: (V1) per-prompt zero-knockout of every
# nonzero input dim: graph-predicted dT vs actual dT, and graph-kept vs
# actually-output-changing; (V2) mapped features: predicted dT of ablating
# the feature vs actual dT of zero-ablating its designed unit.
# Plus: the XOR4 story (does the graph read XOR as AND?) and the READ head
# (wave-1's fp32 RoPE head: does the graph assign the inert head a role?).
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from analysis.interp_transcoder.transcoders import (  # noqa: E402
    Transcoder, build_corpus, corr_cols)
from analysis.interp_transcoder.substrate import (  # noqa: E402
    MLP_OPS, OPS, P32, R1Machine, battery, ref_result)
from analysis.interp_transcoder.gold import GOLD_PATH  # noqa: E402
from analysis.interp_sae.minflop_machine import D  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
torch.set_num_threads(8)
SUPPORT_OUT = {"ADD": D["res_add"], "SUB": D["carry"], "MUL": D["res_mul"], "EQ": D["zd"],
               "AND4": D["res_and"], "OR4": D["res_and"], "XOR4": D["res_and"]}
TKEY = {"DIV": "QF", "MOD": "QF"}


def target_grad(op, x1):
    """g = dT_op/dx1 per prompt (N,64)."""
    N = x1.shape[0]
    g = torch.zeros(N, 64, dtype=torch.float64)
    if op == "ADD":
        g[:, D["res_add"]] = P32
    elif op == "SUB":
        g[:, D["carry"]] = P32
    elif op == "MUL":
        g[:, D["res_mul"]] = P32
    elif op == "EQ":
        g[:, D["zd"]] = 1.0
    elif op in ("AND4", "OR4", "XOR4"):
        c = {"AND4": (0.0, 1.0), "OR4": (1.0, -1.0), "XOR4": (1.0, -2.0)}[op]
        for i in range(4):
            g[:, D["abit"] + i] = c[0] * 2 ** i
            g[:, D["bbit"] + i] = c[0] * 2 ** i
        g[:, D["res_and"]] = c[1]
    elif op in ("DIV", "MOD"):
        g[:, D["a"]] = P32 * x1[:, D["sinkval"]]
        g[:, D["sinkval"]] = P32 * x1[:, D["a"]]
    elif op == "LT":
        g[:, D["asign"]] = 1.0; g[:, D["bsign"]] = -1.0
    elif op in ("SHL", "SHR"):
        imm = (32 * x1[:, D["imm"]]).round()
        src = D["a"] if op == "SHL" else D["asign"]
        sc = 2.0 ** imm if op == "SHL" else 2.0 ** (-imm)
        T = P32 * x1[:, src] * sc
        g[:, src] = P32 * sc
        g[:, D["imm"]] = T * 32 * math.log(2) * (1 if op == "SHL" else -1)
    return g


def target_value(op, x1):
    f = R1Machine.targets(x1, x1)
    if op in ("DIV", "MOD"):
        return f["QF"]
    if op in ("SHL", "SHR"):
        imm = (32 * x1[:, D["imm"]]).round()
        src = D["a"] if op == "SHL" else D["asign"]
        return P32 * x1[:, src] * (2.0 ** imm if op == "SHL" else 2.0 ** (-imm))
    return f[op]


# ---------------------------------------------------------------------- #
def build_graph(tc, x, y, op):
    """one prompt -> dict of edge weights.  x,y: (64,) fp64."""
    pre = tc.We_raw @ x + tc.be_raw
    z = tc._act(pre.unsqueeze(0))[0]
    act = torch.nonzero(z > 0).flatten()
    yh = tc.Wd_raw @ z + tc.bd_raw + (tc.Ws_raw @ x if tc.Ws_raw is not None else 0.0)
    err = y - yh
    x1 = (x + y).unsqueeze(0)
    g = target_grad(op, x1)[0]
    E = {}
    nz = torch.nonzero(x != 0).flatten().tolist()
    dg = tc.Wd_raw.T @ g                       # (K,) feature -> T gain
    for f in act.tolist():
        E[("f", f, "T")] = float(z[f] * dg[f])
        for j in nz:
            w = float(tc.We_raw[f, j] * x[j])
            if w != 0.0:
                E[("x", j, ("f", f))] = w
        E[("bias", 0, ("f", f))] = float(tc.be_raw[f])
    sk = tc.Ws_raw.T @ g if tc.Ws_raw is not None else None
    for j in nz:
        if g[j] != 0:
            E[("res", j, "T")] = float(x[j] * g[j])
        if sk is not None and sk[j] != 0:
            E[("skip", j, "T")] = float(x[j] * sk[j])
    E[("err", 0, "T")] = float(err @ g)
    E[("bias", 0, "T")] = float(tc.bd_raw @ g)
    return E, z, act, g, err


def prune(E, tau_node=0.8, tau_edge=0.98):
    """influence pruning on the depth-2 graph.  Node ids: 'T', ('f',f),
    ('x',j), ('err',0), ('bias',0)."""
    inc = {}                                        # target -> {source: |w|}
    for (kind, s, t), w in E.items():
        if kind == "bias":                          # constants are not nodes
            continue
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
    # row-normalize
    An = {}
    for t, d in inc.items():
        tot = sum(d.values())
        An[t] = {k: (v / tot if tot > 0 else 0.0) for k, v in d.items()}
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
    # edges among kept nodes, scored by target influence (T has influence 1)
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
    return kept, kept_e, infl


def graph_paths(kept_e):
    """mapping-free path claims: (j,'mlp') / (j,'direct')."""
    paths = set()
    feat_to_T = {src[1] for (src, kind, t) in kept_e if kind == "f"}
    for (src, kind, t) in kept_e:
        if kind == "res" and src[0] == "x":
            paths.add((src[1], "direct"))
        elif kind == "skip":
            paths.add((src[1], "mlp"))
        elif kind == "x" and isinstance(t, tuple) and t[0] == "f" and t[1] in feat_to_T:
            paths.add((src[1], "mlp"))
    return paths


def gold_paths(gold_op, M):
    ins = [(e[1], e[2]) for e in gold_op["edges"] if e[0] == "in"]
    downs = {e[1] for e in gold_op["edges"] if e[0] == "down"}
    p = {(j, "mlp") for (j, u) in ins if u in downs}
    p |= {(e[1], "direct") for e in gold_op["edges"] if e[0] == "res"}
    return p


def gold_unit_edges(gold_op):
    s = set()
    for e in gold_op["edges"]:
        if e[0] == "in":
            s.add(("in", e[1], e[2]))
        elif e[0] == "down":
            s.add(("down", e[1]))
        else:
            s.add(("res", e[1]))
    return s


def claimed_unit_edges(kept_e, fmap):
    s = set()
    feat_to_T = {src[1] for (src, kind, t) in kept_e if kind == "f"}
    for (src, kind, t) in kept_e:
        if kind == "f":
            u = fmap.get(src[1])
            s.add(("down", u) if u is not None else ("unmapped_f", src[1]))
        elif kind == "res":
            s.add(("res", src[1]))
        elif kind == "skip":
            s.add(("skip", src[1]))
        elif kind == "x" and t[1] in feat_to_T:
            u = fmap.get(t[1])
            s.add(("in", src[1], u) if u is not None else ("unmapped_in", src[1], t[1]))
    return s


def prf(claim, gold):
    tp = len(claim & gold)
    p = tp / len(claim) if claim else (1.0 if not gold else 0.0)
    r = tp / len(gold) if gold else 1.0
    f = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return dict(P=round(p, 4), R=round(r, 4), F1=round(f, 4), n_claim=len(claim), n_gold=len(gold))


# ---------------------------------------------------------------------- #
def feature_map(tc, c, M, thr=0.9):
    ev = c["eval"]
    z = tc.encode(ev["xa"])
    H = ev["h"]
    live = torch.nonzero(H.abs().max(0).values > 0).flatten()
    C = corr_cols(z, H[:, live])
    best = C.max(1)
    fmap = {}
    for f in range(z.shape[1]):
        if float(best.values[f]) >= thr:
            fmap[f] = int(live[int(best.indices[f])])
    # Boolean labels of low-bit functions (for the XOR story)
    a, b = ev["a"], ev["b"]
    fn, nm = [], []
    for i in range(4):
        ai = ((a >> i) & 1).double(); bi = ((b >> i) & 1).double()
        for lab, v in (("AND", ai * bi), ("OR", ((ai + bi) > 0).double()),
                       ("XOR", (ai != bi).double()), ("a", ai), ("b", bi)):
            fn.append(v); nm.append(f"{lab}{i}")
    CB = corr_cols(z, torch.stack(fn, 1))
    bl = CB.max(1)
    blabel = {f: (nm[int(bl.indices[f])], round(float(bl.values[f]), 3)) for f in range(z.shape[1])}
    fcorr = {f: (M.unit_names[int(live[int(best.indices[f])])], round(float(best.values[f]), 3))
             for f in range(z.shape[1])}
    return fmap, blabel, fcorr


def analyse_tc(tc, c, M, gold, n_prompts=64, tau=(0.8, 0.98), seed=2024, validate=True):
    fmap, blabel, fcorr = feature_map(tc, c, M)
    res = {}
    for op in OPS:
        ops, a, b, imm = battery(op, n_prompts, seed=seed)
        f = M.forward(ops, a, b, imm)
        xa, y = f["xa"], f["mlp_out"]
        path_cnt, uedge_cnt, input_cnt = {}, {}, {}
        share = dict(res=0.0, skip=0.0, feat=0.0, err=0.0, bias=0.0)
        feat_lab = {}
        xor_nodirect = 0
        v1 = dict(pred=[], act=[], act_tc=[], kept=[], matters=[])
        v2 = dict(pred=[], act=[])
        for p in range(n_prompts):
            E, z, act, g, err = build_graph(tc, xa[p], y[p], op)
            for (kind, s, t), w in E.items():
                if t == "T":
                    share["feat" if kind == "f" else kind] += abs(w)
                if kind == "f" and op == "XOR4":
                    lab = blabel[s][0]
                    feat_lab[lab[:-1]] = feat_lab.get(lab[:-1], 0.0) + w
            kept, kept_e = prune(E, *tau)[:2]
            gp = graph_paths(kept_e)
            if op == "XOR4" and not any(pp[1] == "direct" for pp in gp):
                xor_nodirect += 1
            for pth in gp:
                path_cnt[pth] = path_cnt.get(pth, 0) + 1
            for ue in claimed_unit_edges(kept_e, fmap):
                uedge_cnt[ue] = uedge_cnt.get(ue, 0) + 1
            kin = {n[1] for n in kept if n[0] == "x"}
            for j in kin:
                input_cnt[j] = input_cnt.get(j, 0) + 1
            if not validate:
                continue
            # ---- V1: zero-knockout of each nonzero input on the REAL machine
            nz = torch.nonzero(xa[p] != 0).flatten().tolist()
            dg = tc.Wd_raw.T @ g
            T0 = float(target_value(op, f["x1"][p:p + 1])[0])
            for j in nz:
                pred = -(E.get(("res", j, "T"), 0.0) + E.get(("skip", j, "T"), 0.0)
                         + sum(E.get(("x", j, ("f", ff)), 0.0) * float(dg[ff]) for ff in act.tolist()))
                xm = torch.ones(64, dtype=torch.float64); xm[j] = 0.0
                fk = M.forward([op], a[p:p + 1], b[p:p + 1], imm[p:p + 1], x0_mask=xm)
                Tk = float(target_value(op, fk["x1"])[0])
                outk = int(fk["out"][0]); out0 = int(f["out"][p])
                # replacement-model knockout (nonlinear TC rerun, error node frozen)
                xk = xa[p] * xm
                yk = tc.predict(xk.unsqueeze(0))[0] + err
                Tk_tc = float(target_value(op, (xk + yk).unsqueeze(0))[0])
                v1["pred"].append(pred); v1["act"].append(Tk - T0); v1["act_tc"].append(Tk_tc - T0)
                v1["kept"].append(j in kin); v1["matters"].append(outk != out0)
            # ---- V2: mapped feature ablation vs designed-unit ablation
            for ff in act.tolist():
                if ff in fmap:
                    um = torch.ones(M.H, dtype=torch.float64); um[fmap[ff]] = 0.0
                    fu = M.forward([op], a[p:p + 1], b[p:p + 1], imm[p:p + 1], masks=dict(unit_mask=um))
                    Tu = float(target_value(op, fu["x1"])[0])
                    v2["pred"].append(-E[("f", ff, "T")]); v2["act"].append(Tu - T0)
        g_op = gold[op]
        r = {}
        for tag, thr in (("", 1), ("_ge10pct", max(1, int(math.ceil(0.1 * n_prompts)))),
                         ("_ge50pct", int(math.ceil(0.5 * n_prompts)))):
            claim_paths = {k for k, v in path_cnt.items() if v >= thr}
            claim_u = {k for k, v in uedge_cnt.items() if v >= thr}
            claim_in = {k for k, v in input_cnt.items() if v >= thr}
            r["input_level" + tag] = prf(claim_in, set(g_op["node_dims"]))
            r["path_level" + tag] = prf(claim_paths, gold_paths(g_op, M))
            r["unit_level" + tag] = prf(claim_u, gold_unit_edges(g_op))
            r["unit_level_lenient" + tag] = prf(
                {e for e in claim_u if not e[0].startswith("unmapped") and e[0] != "skip"},
                gold_unit_edges(g_op))
            if tag == "":
                r["claimed_inputs_union"] = sorted(claim_in)
                r["claimed_paths_union"] = sorted([list(p) for p in claim_paths])
                r["claimed_unit_edges_union_n"] = len(claim_u)
        claim_paths = {k for k, v in path_cnt.items() if v >= int(math.ceil(0.5 * n_prompts))}
        claim_u = {k for k, v in uedge_cnt.items() if v >= int(math.ceil(0.5 * n_prompts))}
        r.update(dict(
            attribution_share={k: round(v / max(sum(share.values()), 1e-300), 4) for k, v in share.items()},
            claimed_paths_ge50pct=sorted([list(p) for p in claim_paths]),
            gold_paths=sorted([list(p) for p in gold_paths(g_op, M)]),
            claimed_unit_edges_ge50pct=sorted([list(map(str, e)) for e in claim_u]),
        ))
        if op == "XOR4":
            r["xor_prompts_with_no_direct_path_frac"] = round(xor_nodirect / n_prompts, 4)
        if op == "XOR4":
            r["xor_feature_label_signed_attr"] = {k: round(v / n_prompts, 4) for k, v in feat_lab.items()}
            r["xor_direct_bit_paths_kept_frac"] = round(
                sum(v for k, v in path_cnt.items() if k[1] == "direct") / max(1, 8 * n_prompts), 4)
        if validate and v1["pred"]:
            P, A, At = (np.array(v1[k]) for k in ("pred", "act", "act_tc"))
            K_, Mt = np.array(v1["kept"]), np.array(v1["matters"])
            scale = np.maximum(np.abs(A), 1.0)
            r["V1_input_knockout"] = dict(
                n=int(len(P)),
                median_rel_err_graph_vs_real=float(np.median(np.abs(P - A) / scale)),
                frac_within_0p5_integer=float(np.mean(np.abs(P - A) <= 0.5)),
                sign_agree=float(np.mean(np.sign(np.round(P, 6)) == np.sign(np.round(A, 6)))),
                median_rel_err_graph_vs_replacement=float(np.median(np.abs(P - At) / np.maximum(np.abs(At), 1.0))),
                kept_vs_output_changes=dict(
                    P=float((K_ & Mt).sum() / max(K_.sum(), 1)),
                    R=float((K_ & Mt).sum() / max(Mt.sum(), 1)),
                    n_kept=int(K_.sum()), n_matter=int(Mt.sum())))
        if validate and v2["pred"]:
            P, A = np.array(v2["pred"]), np.array(v2["act"])
            r["V2_feature_vs_unit_ablation"] = dict(
                n=int(len(P)), median_rel_err=float(np.median(np.abs(P - A) / np.maximum(np.abs(A), 1.0))),
                sign_agree=float(np.mean(np.sign(np.round(P, 6)) == np.sign(np.round(A, 6)))))
        res[op] = r
    agg = {}
    for lvl in ("input_level", "path_level", "unit_level", "unit_level_lenient",
                "input_level_ge50pct", "path_level_ge50pct", "unit_level_ge50pct",
                "path_level_ge10pct", "unit_level_ge10pct"):
        for grp, ops in (("mlp_ops", MLP_OPS), ("all_ops", OPS)):
            agg[f"{lvl}_{grp}_meanF1"] = round(float(np.mean([res[o][lvl]["F1"] for o in ops])), 4)
    res["_aggregate"] = agg
    res["_feature_map"] = {str(k): M.unit_names[v] for k, v in fmap.items()}
    res["_n_features_mapped"] = len(fmap)
    return res


# ---------------------------------------------------------------------- #
# READ head (wave-1 build_read_head; fp32 RoPE; the arc's flagship trap)
# ---------------------------------------------------------------------- #
def read_head_graph(n=64, nbytes=16, seed=5, tau=(0.8, 0.98)):
    sys.path.insert(0, os.path.join(_REPO, "analysis", "interpretability"))
    from common import build_read_head
    import torch.nn.functional as F
    rng = np.random.default_rng(seed)
    head_share, kept_head, n_out, dec_change, pre_change, pred_change = [], 0, 0, 0, [], []
    self_w = []
    for _ in range(n):
        buf = [int(v) for v in rng.integers(0, 256, nbytes)]
        rh = build_read_head(buf)
        at, x = rh.attn, rh.x
        Q = F.linear(x, at.W_q)[0]; Kk = F.linear(x, at.W_k)[0]; V = F.linear(x, at.W_v)[0]
        sc = (Q @ Kk.T) * at.scale
        pos = torch.arange(x.shape[1])
        dist = (pos.view(-1, 1) - pos.view(1, -1)).abs().float()
        sc = sc + at._positional_bias(dist, at.n_heads, x.device)[0, 0]
        w = torch.softmax(torch.cat([torch.zeros_like(sc[:, :1]), sc], dim=-1), dim=-1).detach()  # frozen
        x = x.detach()
        ao = F.linear(w[:, 1:] @ V.detach(), at.W_o).detach()
        out = x[0] + ao
        dp = rh.d_pos
        for o in range(nbytes):
            row = 1 + o
            self_w.append(float(w[row, 1 + row].detach()))
            for k in range(8):
                if not (buf[o] >> k) & 1:
                    continue
                n_out += 1
                d = dp + k
                # edges into out[row,d]: residual x[row,d]; head via source s: w[row,s+1]*x[s,d]
                E = {("res", row, "T"): float(x[0, row, d])}
                for s in range(x.shape[1]):
                    v = float(w[row, 1 + s] * x[0, s, d])
                    if v != 0.0:
                        E[("head", s, "T")] = v
                tot = sum(abs(v) for v in E.values())
                hs = sum(abs(v) for (kk, s, t), v in E.items() if kk == "head") / tot
                head_share.append(hs)
                order = sorted(E.items(), key=lambda kv: -abs(kv[1]))
                cum, keep = 0.0, []
                for e, v in order:
                    if cum >= tau[0] * tot:
                        break
                    keep.append(e); cum += abs(v)
                if any(e[0] == "head" for e in keep):
                    kept_head += 1
                # intervention: zero the head's output at this cell
                pre_change.append(-float(ao[row, d]))
                pred_change.append(-sum(v for (kk, s, t), v in E.items() if kk == "head"))
                dec_change += int((float(out[row, d]) >= 0.5) != (float(x[0, row, d]) >= 0.5))
    return dict(n_buffers=n, n_output_cells=n_out,
                mean_self_attention_weight=float(np.mean(self_w)),
                mean_head_attribution_share=float(np.mean(head_share)),
                frac_cells_head_kept_by_pruning=kept_head / n_out,
                graph_pred_vs_actual_preactivation_change_maxabs=float(np.max(np.abs(np.array(pred_change) - np.array(pre_change)))),
                mean_pred_preactivation_change=float(np.mean(pred_change)),
                frac_cells_decoded_bit_changes_when_head_zeroed=dec_change / n_out,
                gold_zero_patch_acdc="kept = {} (INTERP_ACDC: the entire attention subgraph pruned)")


def main():
    quick = "--quick" in sys.argv
    c = build_corpus()
    M = R1Machine()
    gold = json.load(open(GOLD_PATH))
    tr = c["train"]
    configs = [dict(name="std_skip_topk8_K200", K=200, topk=8, skip=True, norm="std"),
               dict(name="std_noskip_topk8_K200", K=200, topk=8, skip=False, norm="std"),
               dict(name="std_skip_l1c1_K200", K=200, l1=1.0, skip=True, norm="std"),
               dict(name="std_noskip_topk4_K50", K=50, topk=4, skip=False, norm="std"),
               dict(name="raw_skip_topk8_K200", K=200, topk=8, skip=True, norm="raw")]
    seeds = (0,) if quick else (0, 1, 2)
    out = {"READ_head": read_head_graph()}
    print("READ head:", json.dumps(out["READ_head"], indent=1), flush=True)
    for cfg in configs[:2] if quick else configs:
        for s in seeds:
            kw = {k: v for k, v in cfg.items() if k in ("topk", "l1")}
            tc = Transcoder(64, 64, cfg["K"], skip=cfg["skip"], norm=cfg["norm"], seed=s,
                            steps=3000, **kw).fit(tr["xa"], tr["y"])
            for variant in ("trained", "refit_fp64"):
                if variant == "refit_fp64":
                    tc.refit_decoder_fp64(tr["xa"], tr["y"])
                r = analyse_tc(tc, c, M, gold, n_prompts=32 if quick else 64,
                               validate=(variant == "trained" or not quick))
                key = f"{cfg['name']}_s{s}_{variant}"
                out[key] = r
                ag = r["_aggregate"]
                print(f"[{key}] mapped={r['_n_features_mapped']} "
                      f"inF1(mlp)={ag['input_level_mlp_ops_meanF1']} pathF1(mlp)={ag['path_level_mlp_ops_meanF1']} "
                      f"unitF1(mlp)={ag['unit_level_mlp_ops_meanF1']} lenient={ag['unit_level_lenient_mlp_ops_meanF1']} "
                      f"| all: in={ag['input_level_all_ops_meanF1']} path={ag['path_level_all_ops_meanF1']}", flush=True)
                for op in OPS:
                    rr = r[op]
                    v1 = rr.get("V1_input_knockout", {})
                    print(f"   {op:5s} in={rr['input_level']['F1']:.2f} path={rr['path_level']['F1']:.2f} "
                          f"unit={rr['unit_level']['F1']:.2f} path50={rr['path_level_ge50pct']['F1']:.2f} "
                          f"claimed_in={rr['claimed_inputs_union']} share={rr['attribution_share']} "
                          f"V1relerr={v1.get('median_rel_err_graph_vs_real', float('nan')):.2e} "
                          f"V1keptP/R={v1.get('kept_vs_output_changes', {}).get('P', float('nan')):.2f}/"
                          f"{v1.get('kept_vs_output_changes', {}).get('R', float('nan')):.2f}"
                          + (f" XORlab={rr.get('xor_feature_label_signed_attr')} direct_kept={rr.get('xor_direct_bit_paths_kept_frac')} nodirect={rr.get('xor_prompts_with_no_direct_path_frac')}"
                             if op == "XOR4" else ""), flush=True)
            with open(os.path.join(RES, f"attribution{'_quick' if quick else ''}.json"), "w") as f:
                json.dump(out, f, indent=1, default=str)
    print("saved")


if __name__ == "__main__":
    main()
