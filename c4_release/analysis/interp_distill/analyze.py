#!/usr/bin/env python3
"""analyze.py — the interpretability battery on a trained ALU-distilled net.

Arc-standard methods (docs/INTERPRETABILITY_ON_MINFLOP.md: gold = causal
scrubbing + zero-ablation; linear probing with train/eval split):
  ablation  zero + mean ablation per MLP neuron (hooks on mlp.act), zero per
            attention head (head masks); per-op byte-exact breakage fingerprint
            + per-position digit breakage for ADD rows + eta^2 selectivity of
            documented factors + per-head carry probes.
  probe     ridge probes (closed-form, standardized, 80/20 split) for the
            DOCUMENTED intermediates: op one-hot, operand digits a_k/b_k,
            half-add s_k = a_k + b_k (lo/hi split), carry-in c_k (§600), borrow
            d_k, zero-detect z (§574), §593 half products, §653 nibbles of
            (b-1) / qf / dec / inc, shift amount, LT sign.  Constant targets
            are reported CONST (no R^2 — the 0/0 trap).
  scrub     causal scrubbing = conditional resampling: replace the residual
            stream at a site (mid = after block 0) at chosen positions with
            activations from a MATCHED sample (same hypothesized intermediate,
            different everything else); score = byte-exact retention at the
            target positions.  Controls: pairs matched on everything BUT the
            feature (feature mismatched), and random pairs.
  shift     distribution-shift evaluation (held-out operand bands + train
            subset) — separates algorithm from memorizer/lookup.

Usage: python -m analysis.interp_distill.analyze --W 8 [--tag W8]
          [--which ablation,probe,scrub,shift]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from .alu import OPS, OP_IDX, nib, carry_in_add, borrow_in_sub, \
    half_products, div_intermediates, alu_result, signed
from .corpus import tokenize, result_pred_positions, L, gen_op_rows
from .model import TinyALU
from .train import corpus_for, evaluate

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "ckpts")
RES = os.path.join(HERE, "results")


def layout(W):
    D = W // 4
    return dict(
        D=D, T=L(W), pos_op=1,
        pos_a=lambda k: 2 + (D - 1 - k),
        pos_b=lambda k: 2 + D + (D - 1 - k),
        pos_sep_b=3 + 2 * D,
        pos_imm=(4 + 2 * D, 5 + 2 * D),
        pos_eq=6 + 2 * D,
        pos_r=lambda k: 7 + 2 * D + k,     # input position holding r_k
        query=lambda k: 6 + 2 * D + k,     # logits here predict r_k
    )


def load(W, tag, device):
    ck = torch.load(os.path.join(CKPT, f"aluflop_{tag}.pt"),
                    map_location=device, weights_only=False)
    model = TinyALU(L(W), d_model=ck["config"]["d_model"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    tpo = ck["config"].get("train_per_op") or {8: 50_000, 16: 200_000,
                                               32: 200_000}[W]
    corp = corpus_for(W, tpo)
    return model, corp, ck


# --------------------------------------------------------------------------- #
# stats helpers
# --------------------------------------------------------------------------- #
def eta2(act, factor):
    mu = act.mean()
    sst = ((act - mu) ** 2).sum()
    if sst < 1e-12:
        return 0.0
    ssw = 0.0
    for v in np.unique(factor):
        m = factor == v
        ssw += ((act[m] - act[m].mean()) ** 2).sum()
    return float(1.0 - ssw / sst)


def ridge_batch(Xtr, Ytr, Xev, Yev, lam_frac=1e-2):
    """multi-target ridge; returns r2_train (m,), r2_eval (m,), preds (ne, m).
    Columns are standardized; constant target columns must be excluded."""
    xm, xs = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
    Xtr = (Xtr - xm) / xs
    Xev = (Xev - xm) / xs
    ym, ysd = Ytr.mean(0, keepdims=True), Ytr.std(0, keepdims=True) + 1e-12
    Ytr = (Ytr - ym) / ysd
    n, d = Xtr.shape
    A = Xtr.T @ Xtr + lam_frac * n * torch.eye(d, device=Xtr.device)
    Wmat = torch.linalg.solve(A, Xtr.T @ Ytr)
    var = Ytr.var(0).clamp(min=1e-12)
    r2tr = 1 - ((Xtr @ Wmat - Ytr) ** 2).mean(0) / var
    Yev_n = (Yev - ym) / ysd
    P = Xev @ Wmat
    r2ev = 1 - ((P - Yev_n) ** 2).mean(0) / var
    return r2tr.numpy(), r2ev.numpy(), P.numpy()


def auc(y, s):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return None
    r = np.argsort(np.argsort(s)).astype(np.float64)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 - 1) / 2) / (n1 * n0))


# =========================================================================== #
# ABLATION
# =========================================================================== #
@torch.no_grad()
def ablation(model, corp, W, device, eval_rows=2048, chunk=32, tag="W?"):
    lay = layout(W)
    D, T = lay["D"], lay["T"]
    rng = np.random.default_rng(500)
    test = corp["test_uniform"]
    idx = rng.choice(len(test["op"]), eval_rows, replace=False)
    op = test["op"][idx]
    toks = torch.from_numpy(test["tokens"][idx].astype(np.int64)).to(device)
    pp = torch.from_numpy(result_pred_positions(W)).to(device)

    n_layer = len(model.blocks)
    Hm = model.blocks[0].mlp.fc2.in_features
    n_head = model.blocks[0].attn.n_head

    # ---- per-position means of mlp.act on a train slice ----
    stat_rows = rng.choice(len(corp["train"]["op"]), 8192, replace=False)
    stoks = torch.from_numpy(
        corp["train"]["tokens"][stat_rows].astype(np.int64)).to(device)
    stat_op = corp["train"]["op"][stat_rows]
    stat_a = corp["train"]["a"][stat_rows]
    stat_b = corp["train"]["b"][stat_rows]
    stat_imm = corp["train"]["imm"][stat_rows]
    sums = {}

    def mk_accum(li):
        def hook(mod, inp, out):
            s = out.float().sum(0)
            sums[li] = s if li not in sums else sums[li] + s
        return hook

    hs = [model.blocks[li].mlp.act.register_forward_hook(mk_accum(li))
          for li in range(n_layer)]
    for i in range(0, len(stoks), 2048):
        model(stoks[i:i + 2048])
    for h in hs:
        h.remove()
    means = {li: (sums[li] / len(stoks)).cpu() for li in sums}   # (T, H)

    def exact_from(logits, tk):
        pred = logits[:, pp - 1, :].argmax(-1).cpu().numpy()
        tgt = tk[:, pp].cpu().numpy()
        dig = pred == tgt
        return dig, dig.all(-1)

    base_dig, base_exact = exact_from(model(toks), toks)
    results = []

    for mode in ("zero", "mean"):
        for li in range(n_layer):
            for c0 in range(0, Hm, chunk):
                cs = list(range(c0, min(c0 + chunk, Hm)))
                C = len(cs)
                rep = toks.repeat(C, 1)
                rop = np.tile(op, C)
                j_per = torch.tensor(cs, device=device)
                mean_m = means[li].to(device)

                def fill_hook(mod, inp, out, j_per=j_per, mean_m=mean_m,
                              mode=mode, B=len(rep), Tt=T):
                    reps = j_per.repeat_interleave(B // len(j_per))
                    rows = torch.arange(B, device=device).view(B, 1, 1)
                    cols = torch.arange(Tt, device=device).view(1, Tt, 1)
                    jdx = reps.view(B, 1, 1).expand(B, Tt, 1)
                    if mode == "zero":
                        out[rows, cols, jdx] = 0.0
                    else:
                        vals = mean_m[:, reps].T.unsqueeze(2)  # (B,T,1)
                        out[rows, cols, jdx] = vals
                    return out

                h = model.blocks[li].mlp.act.register_forward_hook(fill_hook)
                logits = model(rep)
                h.remove()
                dig, exact = exact_from(logits, rep)
                for ci, j in enumerate(cs):
                    sl = slice(ci * eval_rows, (ci + 1) * eval_rows)
                    e, d, o = exact[sl], dig[sl], rop[sl]
                    bc = base_exact          # same eval rows in every copy
                    # excess break: rows CORRECT at base, wrong after ablation
                    newly = bc & ~e
                    per_op = {}
                    for i in np.unique(o):
                        m = (o == i) & bc
                        per_op[OPS[i]] = float(newly[m].mean()) if m.sum() else 0.0
                    am = o == OP_IDX["ADD"]
                    results.append(dict(
                        kind="mlp", mode=mode, layer=li, unit=j,
                        brk=float(newly[bc].mean()),
                        exact=float(e.mean()),
                        break_per_op=per_op,
                        add_digit_break={str(k): float(
                            1 - d[am & bc][:, k].mean()) for k in range(D)}
                        if (am & bc).sum() > 30 else {},
                    ))

    # heads: zero ablation (documented choice: mean-ablation for heads is
    # ill-defined without a head-output distribution model; zero-patch is the
    # arc's gold standard)
    for li in range(n_layer):
        for hj in range(n_head):
            hm = torch.ones(len(toks), n_head, device=device)
            hm[:, hj] = 0.0
            dig, exact = exact_from(model(toks, head_masks={li: hm}), toks)
            newly = base_exact & ~exact
            per_op = {}
            for i in np.unique(op):
                m = (op == i) & base_exact
                per_op[OPS[i]] = float(newly[m].mean()) if m.sum() else 0.0
            results.append(dict(kind="head", mode="zero", layer=li, unit=hj,
                                brk=float(newly[base_exact].mean()),
                                exact=float(exact.mean()),
                                break_per_op=per_op, add_digit_break={}))

    # ---- eta^2 selectivity of mlp neurons at query(0)/query(1) ----
    acts = {li: [] for li in range(n_layer)}

    def mk_grab(li, qpos):
        def hook(mod, inp, out):
            acts[li].append(out[:, qpos, :].float().cpu())
        return hook

    qpos = torch.tensor([lay["query"](0), lay["query"](1)], device=device)
    hs = [model.blocks[li].mlp.act.register_forward_hook(mk_grab(li, qpos))
          for li in range(n_layer)]
    for i in range(0, len(stoks), 2048):
        model(stoks[i:i + 2048])
    for h in hs:
        h.remove()
    addm = stat_op == OP_IDX["ADD"]
    subm = stat_op == OP_IDX["SUB"]
    eqm = stat_op == OP_IDX["EQ"]
    kk2 = min(2, D - 1)
    factors = dict(
        op=stat_op, a0=nib(stat_a, 0), b0=nib(stat_b, 0),
        s0=nib(stat_a, 0) + nib(stat_b, 0), imm=stat_imm,
        eq_z=(stat_a == stat_b).astype(np.int64),
        carry1=carry_in_add(stat_a, stat_b, 1) if D > 1 else None,
        borrow1=borrow_in_sub(stat_a, stat_b, 1) if D > 1 else None,
    )
    for li in range(n_layer):
        A = torch.cat(acts[li], 0).numpy()              # (n, 2, H)
        for r in results:
            if r["kind"] == "mlp" and r["layer"] == li:
                j = r["unit"]
                sel = {}
                for fname, f in factors.items():
                    if f is None:
                        continue
                    m = eqm if fname == "eq_z" else (
                        addm if fname == "carry1" else (
                            subm if fname == "borrow1" else None))
                    vv = [eta2(A[:, k, j][m] if m is not None else A[:, k, j],
                               f[m] if m is not None else f)
                          for k in (0, 1)]
                    sel[fname] = round(max(vv), 4)
                r["selectivity"] = sel

    # ---- per-head carry probes (from attn pre-proj output at query(1)) ----
    head_probe = []
    if D > 1:
        for li in range(n_layer):
            stash = []

            def grab(mod, inp):
                stash.append(inp[0].detach()[:, lay["query"](1), :]
                             .float().cpu())

            h = model.blocks[li].attn.proj.register_forward_pre_hook(grab)
            for i in range(0, len(stoks), 2048):
                model(stoks[i:i + 2048])
            h.remove()
            y = torch.cat(stash, 0)                     # (n, d)
            for hj in range(n_head):
                Xh = y[:, hj * (y.shape[1] // n_head):
                       (hj + 1) * (y.shape[1] // n_head)]
                Xh = Xh[addm]
                c1 = carry_in_add(stat_a[addm], stat_b[addm], 1)
                n = Xh.shape[0]
                ntr = int(n * 0.8)
                r2tr, r2ev, P = ridge_batch(
                    Xh[:ntr], torch.from_numpy(c1[:ntr]).float().unsqueeze(1),
                    Xh[ntr:], torch.from_numpy(c1[ntr:]).float().unsqueeze(1))
                head_probe.append(dict(
                    layer=li, head=hj, site="attn_preproj@query1",
                    target="carry1(ADD)",
                    r2_eval=round(float(r2ev[0]), 4),
                    auc=auc(c1[ntr:], P[:, 0])))

    out = dict(base_exact=float(base_exact.mean()), eval_rows=eval_rows,
               n_mlp_units=2 * Hm, units=results, head_probe=head_probe)
    with open(os.path.join(RES, f"ablation_{tag}.json"), "w") as f:
        json.dump(out, f)
    return out


# =========================================================================== #
# PROBE
# =========================================================================== #
def targets_for(op, a, b, imm, r, W):
    """the documented intermediate targets per op (dict name -> float array)."""
    D = W // 4
    t = {}
    for k in range(D):
        t[f"a{k}"] = nib(a, k).astype(np.float64)
        t[f"b{k}"] = nib(b, k).astype(np.float64)
        t[f"s{k}"] = (nib(a, k) + nib(b, k)).astype(np.float64)
        t[f"s{k}_lo"] = (t[f"s{k}"] % 16)
        t[f"s{k}_hi"] = np.floor(t[f"s{k}"] / 16)
        if op == "ADD" and k >= 1:
            t[f"carry{k}"] = carry_in_add(a, b, k).astype(np.float64)
        if op == "SUB" and k >= 1:
            t[f"borrow{k}"] = borrow_in_sub(a, b, k).astype(np.float64)
    if op == "MUL":
        for kk, v in half_products(a, b, W).items():
            t[f"p_{kk}"] = v / float(2 ** W)
    if op in ("DIV", "MOD"):
        di = div_intermediates(a, b, W)
        t["qf_scaled"] = di["qf"] / float(2 ** W)
        t["dec"] = di["dec"].astype(np.float64)
        t["inc"] = di["inc"].astype(np.float64)
        t["logb"] = di["logb"] / float(W)
        for j in range(D):
            t[f"nib{j}_bm1"] = di[f"nib{j}"].astype(np.float64)
        t["q_scaled"] = (a // np.maximum(b, 1)) / float(2 ** W)
        t["rem_scaled"] = (a % np.maximum(b, 1)) / float(2 ** W)
    if op == "EQ":
        t["z"] = (a == b).astype(np.float64)
    if op == "LT":
        t["sign"] = np.sign(signed(a, W) - signed(b, W)).astype(np.float64)
    if op in ("SHL", "SHR"):
        t["imm"] = imm.astype(np.float64)
    return t


@torch.no_grad()
def probe(model, corp, W, device, tag="W?", rows_per_op=2000):
    lay = layout(W)
    D = lay["D"]
    val = corp["val"]
    rng = np.random.default_rng(700)
    records = []
    for opi, op in enumerate(OPS):
        m = np.where(val["op"] == opi)[0]
        m = rng.choice(m, min(rows_per_op, len(m)), replace=False)
        a, b, imm = val["a"][m], val["b"][m], val["imm"][m]
        r = val["r"][m]
        toks = torch.from_numpy(val["tokens"][m].astype(np.int64)).to(device)
        tg = targets_for(op, a, b, imm, r, W)
        logits, sites = model(toks, sites=True)
        n = len(m)
        ntr = int(n * 0.8)
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(7))
        tr, ev = perm[:ntr].numpy(), perm[ntr:].numpy()
        site_pos = ([(s, lay["query"](k)) for s in
                     ("embed", "mid", "late") for k in range(D)]
                    + ([("embed", lay["pos_sep_b"]), ("mid", lay["pos_sep_b"]),
                       ("late", lay["pos_sep_b"])]
                       if op in ("DIV", "MOD") else []))
        names = [nm for nm, v in tg.items() if len(np.unique(v)) > 1]
        const = [nm for nm, v in tg.items() if len(np.unique(v)) <= 1]
        for nm in const:
            records.append(dict(op=op, target=nm, site="any", pos=None,
                                const=True, nunique=1, n=n))
        if not names:
            continue
        Y = torch.from_numpy(np.stack([tg[nm] for nm in names], 1)).float()
        for (site, pos) in site_pos:
            X = sites[site][:, pos, :].float().cpu()
            r2tr, r2ev, P = ridge_batch(X[tr], Y[tr], X[ev], Y[ev])
            for ci, nm in enumerate(names):
                rec = dict(op=op, site=site, pos=int(pos), target=nm,
                           const=False, nunique=int(len(np.unique(tg[nm]))),
                           r2_train=round(float(r2tr[ci]), 4),
                           r2_eval=round(float(r2ev[ci]), 4), n=n)
                if rec["nunique"] == 2:
                    rec["auc"] = round(auc(np.asarray(tg[nm])[ev], P[:, ci]), 4)
                records.append(rec)
        # (op one-hot decodability is probed on the MIXED slice below)
    # ---- op one-hot probe on a mixed-op slice ----
    mm = rng.choice(len(val["op"]), min(6000, len(val["op"])), replace=False)
    toks_m = torch.from_numpy(val["tokens"][mm].astype(np.int64)).to(device)
    _, sites_m = model(toks_m, sites=True)
    n_m = len(mm)
    ntr_m = int(n_m * 0.8)
    perm_m = torch.randperm(n_m, generator=torch.Generator().manual_seed(7))
    trm, evm = perm_m[:ntr_m].numpy(), perm_m[ntr_m:].numpy()
    Yoh = torch.nn.functional.one_hot(
        torch.from_numpy(val["op"][mm]), len(OPS)).float()
    for site in ("embed", "mid", "late"):
        X = sites_m[site][:, lay["query"](0), :].float().cpu()
        r2tr, r2ev, P = ridge_batch(X[trm], Yoh[trm], X[evm], Yoh[evm])
        preds = np.zeros((len(evm), len(OPS)))
        preds[:, :] = P
        acc = float((preds.argmax(1) == np.asarray(val["op"][mm])[evm]).mean())
        records.append(dict(op="ANY", site=site, pos=int(lay["query"](0)),
                            target="op_onehot", const=False, n=n_m,
                            r2_eval_mean=round(float(np.mean(r2ev)), 4),
                            r2_eval_min=round(float(np.min(r2ev)), 4),
                            op_acc_eval=round(acc, 4)))
    with open(os.path.join(RES, f"probe_{tag}.json"), "w") as f:
        json.dump(records, f)
    return records


# =========================================================================== #
# SCRUB (conditional-resample causal scrubbing)
# =========================================================================== #
def gen_pool(rng, op, n, W, strata=False):
    a, b, imm = gen_op_rows(rng, n, op, W, exclude_bands=True, strata=strata)
    r = alu_result(op, a, b, imm, W)
    opi = np.full(n, OP_IDX[op], dtype=np.int64)
    return dict(op=opi, a=a, b=b, imm=imm, r=r,
                tokens=tokenize(opi, a, b, imm, r, W))


def match_pairs(rng, keys, need_diff=None, n_pairs=2048, per_bucket_cap=None):
    """(i, j) index pairs with equal keys, optionally requiring need_diff(i,j).
    Caps pairs per key bucket so single dominant buckets (e.g. DIV q=0) don't
    dominate the test; samples candidate pairs in bulk per bucket."""
    uk, inv = np.unique(keys, axis=0, return_inverse=True)
    buckets = [np.where(inv == u)[0] for u in range(len(uk))]
    buckets = [b_ for b_ in buckets if len(b_) >= 2]
    if per_bucket_cap is None:
        per_bucket_cap = max(4, 2 * n_pairs // max(1, len(buckets)))
    pairs = []
    for bidx in buckets:
        want = min(per_bucket_cap, 4 * n_pairs)
        ii = rng.choice(bidx, size=(4 * want, 2))
        got = 0
        for i, j in ii:
            if i == j:
                continue
            if need_diff is not None and not need_diff(i, j):
                continue
            pairs.append((int(i), int(j)))
            got += 1
            if got >= per_bucket_cap:
                break
        if len(pairs) >= 2 * n_pairs:
            break
    rng.shuffle(pairs)
    pairs = pairs[:n_pairs]
    return pairs


def make_patcher(model, T, device):
    """returns run_patched(toks_x, toks_xp, keep_pos, site): replace the
    residual at 'mid' (after block 0) or 'late' at positions NOT in keep_pos
    with the partner sample's activations (conditional resampling)."""
    n_layer = len(model.blocks)

    def run_patched(toks_x, toks_xp, keep_pos, site):
        li = 0 if site == "mid" else n_layer - 1
        cap = {}

        def cap_hook(mod, inp, out):
            cap["v"] = out.detach()

        h = model.blocks[li].register_forward_hook(cap_hook)
        model(toks_xp)
        h.remove()
        patch_pos = torch.tensor([p for p in range(T) if p not in keep_pos],
                                 device=device)

        def rep_hook(mod, inp, out):
            out[:, patch_pos, :] = cap["v"][:, patch_pos, :]
            return out

        h = model.blocks[li].register_forward_hook(rep_hook)
        logits = model(toks_x)
        h.remove()
        return logits

    return run_patched


def retention(toks_x, logits, r_positions):
    """byte-exact retention of x's result digits at the given TOKEN positions."""
    rp = torch.tensor(r_positions, device=toks_x.device)
    pred = logits[:, rp - 1, :].argmax(-1).cpu().numpy()
    tgt = toks_x[:, rp].cpu().numpy()
    ok = pred == tgt
    per_row = ok.all(-1)
    return float(per_row.mean()), ok.mean(0), per_row


@torch.no_grad()
def scrub(model, W, device, tag="W?", n_pairs=2048, seed=900):
    lay = layout(W)
    D, T = lay["D"], lay["T"]
    rng = np.random.default_rng(seed)
    run_patched = make_patcher(model, T, device)

    def toks_of(pool, idx):
        return torch.from_numpy(
            pool["tokens"][np.asarray(idx)].astype(np.int64)).to(device)

    hyps = []

    def add_hyp(name, pool, pairs, keep, r_positions, site="mid", note="",
                bucket_keys=None):
        if not pairs:
            hyps.append(dict(name=name, site=site, n=0, note=note,
                             retention=None))
            return
        allp = []
        basep = []
        bucket_ret = {}
        bs = 512
        for c0 in range(0, len(pairs), bs):
            chunk = pairs[c0:c0 + bs]
            ii = [p[0] for p in chunk]
            jj = [p[1] for p in chunk]
            tx = toks_of(pool, ii)
            logits = run_patched(tx, toks_of(pool, jj), keep, site)
            r, _, rows = retention(tx, logits, r_positions)
            rb, _, rowsb = retention(tx, model(tx), r_positions)
            if bucket_keys is not None:
                for row, p_ in zip(rows.tolist(), chunk):
                    k = str(int(bucket_keys[p_[0]]))
                    bucket_ret.setdefault(k, []).append(float(row))
            allp.append(rows)
            basep.append(rowsb)
        rec = dict(name=name, site=site, n=len(pairs), note=note,
                   retention=round(float(np.concatenate(allp).mean()), 4),
                   baseline_same_rows=round(
                       float(np.concatenate(basep).mean()), 4))
        if bucket_keys is not None:
            rec["retention_by_bucket"] = {
                k: round(float(np.mean(v)), 4)
                for k, v in sorted(bucket_ret.items())}
        hyps.append(rec)

    # ---- H_carry[k] (ADD §600) ----
    pool = gen_pool(rng, "ADD", 80000, W)
    a, b = pool["a"], pool["b"]
    for k in range(1, D):
        keys = np.stack([nib(a, k), nib(b, k), carry_in_add(a, b, k)], 1)
        pairs = match_pairs(rng, keys, n_pairs=n_pairs)
        keep = {0, lay["pos_a"](k), lay["pos_b"](k), lay["query"](k)}
        add_hyp(f"H_carry_ADD_k{k}", pool, pairs, keep, [lay["pos_r"](k)],
                note=f"match (a_{k},b_{k},c_{k}); patch everything else")
        keys2 = np.stack([nib(a, k), nib(b, k)], 1)
        ck = carry_in_add(a, b, k)
        lo_a, lo_b = a % (1 << (4 * k)), b % (1 << (4 * k))

        def diff_carry(i, j, ck=ck, lo_a=lo_a, lo_b=lo_b):
            return ck[i] != ck[j] and (lo_a[i] != lo_a[j]
                                       or lo_b[i] != lo_b[j])
        pairs2 = match_pairs(rng, keys2, need_diff=diff_carry,
                             n_pairs=n_pairs)
        add_hyp(f"CTRL_digitsOnly_k{k}", pool, pairs2, keep,
                [lay["pos_r"](k)],
                note="match (a_k,b_k) but carry DIFFERS — carry must matter")
        pi = rng.permutation(len(a))
        add_hyp(f"CTRL_random_k{k}", pool,
                list(zip(pi[:n_pairs], pi[n_pairs:2 * n_pairs])), keep,
                [lay["pos_r"](k)], note="random partner")
        break
    # remaining k without controls
    for k in range(2, D):
        keys = np.stack([nib(a, k), nib(b, k), carry_in_add(a, b, k)], 1)
        pairs = match_pairs(rng, keys, n_pairs=n_pairs)
        add_hyp(f"H_carry_ADD_k{k}", pool, pairs,
                {0, lay["pos_a"](k), lay["pos_b"](k), lay["query"](k)},
                [lay["pos_r"](k)],
                note=f"match (a_{k},b_{k},c_{k}); patch everything else")
    if D > 1:
        k = 1
        keys = np.stack([nib(a, k), nib(b, k), carry_in_add(a, b, k)], 1)
        pairs = match_pairs(rng, keys, n_pairs=n_pairs)
        add_hyp("H_carry_ADD_k1_late", pool, pairs,
                {0, lay["pos_a"](k), lay["pos_b"](k)}, [lay["pos_r"](k)],
                site="late",
                note="late site, query patched too — head-level sufficiency")

    # ---- H_zd (EQ §574) ----
    pool_eq = gen_pool(rng, "EQ", 40000, W, strata=True)   # equal-pair stratum
    z = (pool_eq["a"] == pool_eq["b"]).astype(np.int64)
    pairs = match_pairs(rng, z.reshape(-1, 1), n_pairs=n_pairs,
                        per_bucket_cap=n_pairs // 2)
    add_hyp("H_zd_EQ", pool_eq, pairs, {lay["query"](0)}, [lay["pos_r"](0)],
            note="match z=[a==b]; patch everything but the query",
            bucket_keys=z)
    pi = rng.permutation(len(z))
    add_hyp("CTRL_random_EQ", pool_eq,
            list(zip(pi[:n_pairs], pi[n_pairs:2 * n_pairs])),
            {lay["query"](0)}, [lay["pos_r"](0)], note="random partner")

    # ---- H_unused_b (SHL/SHR: b is not an input to the documented §597) ----
    # partners are CONSTRUCTED (same (a,imm), fresh b) — exact-value matching
    # is vacuous at W=32 where (a,imm) collisions never occur in a finite pool.
    for op in ("SHL", "SHR"):
        opi_s = OP_IDX[op]
        a1, b1, i1 = gen_op_rows(rng, n_pairs, op, W)
        pool_s = dict(op=np.full(n_pairs, opi_s), a=a1, b=b1, imm=i1,
                      r=alu_result(op, a1, b1, i1, W))
        pool_s["tokens"] = tokenize(pool_s["op"], a1, b1, i1,
                                    pool_s["r"], W)
        bpos = [lay["pos_b"](k) for k in range(D)]
        apos = [lay["pos_a"](k) for k in range(D)]
        for nm, keep_a_side, note in (
                (f"H_unused_b_{op}", True,
                 "patch ONLY b digits (partner same a, imm, fresh b)"),
                (f"CTRL_patch_a_{op}", False,
                 "control: partner same b, imm, fresh a; patch a digits")):
            if keep_a_side:
                pa = a1
                pb = gen_op_rows(rng, n_pairs, op, W)[1]
            else:
                pb = b1
                pa = gen_op_rows(rng, n_pairs, op, W)[0]
            pool_p = dict(op=np.full(n_pairs, opi_s), a=pa, b=pb, imm=i1,
                          r=alu_result(op, pa, pb, i1, W))
            pool_p["tokens"] = tokenize(pool_p["op"], pa, pb, i1,
                                        pool_p["r"], W)
            keep = set(range(T)) - (set(bpos) if keep_a_side else set(apos))
            tx = torch.from_numpy(pool_s["tokens"].astype(np.int64)).to(device)
            tp = torch.from_numpy(pool_p["tokens"].astype(np.int64)).to(device)
            allp = []
            for c0 in range(0, n_pairs, 512):
                sl_ = slice(c0, min(c0 + 512, n_pairs))
                logits = run_patched(tx[sl_], tp[sl_], keep, "mid")
                r, _, _ = retention(tx[sl_], logits,
                                    [lay["pos_r"](k) for k in range(D)])
                allp.append(r)
            hyps.append(dict(name=nm, site="mid", n=n_pairs, note=note,
                             retention=round(float(np.mean(allp)), 4)))

    # ---- H_unused_imm (imm ignored by non-shift ops) ----
    pool_i = gen_pool(rng, "ADD", n_pairs, W)
    imm2 = (pool_i["imm"] + 1 + rng.integers(0, W - 1, n_pairs)) % W
    toks_p = torch.from_numpy(tokenize(
        np.full(n_pairs, OP_IDX["ADD"]), pool_i["a"], pool_i["b"], imm2,
        alu_result("ADD", pool_i["a"], pool_i["b"], imm2, W),
        W).astype(np.int64)).to(device)
    logits = run_patched(toks_of(pool_i, np.arange(n_pairs)), toks_p,
                         set(range(T)) - set(lay["pos_imm"]), "mid")
    ret, _, _ = retention(toks_of(pool_i, np.arange(n_pairs)), logits,
                          [lay["pos_r"](k) for k in range(D)])
    hyps.append(dict(name="H_unused_imm_ADD", site="mid", n=n_pairs,
                     note="patch imm digits (ADD ignores imm)",
                     retention=round(ret, 4)))

    # ---- H_q (DIV) / H_rem (MOD) ----
    for op, nm, keygetter in (("DIV", "q", lambda p: p["r"]),
                              ("MOD", "rem", lambda p:
                               p["a"] % np.maximum(p["b"], 1))):
        pool_d = gen_pool(rng, op, 150000, W, strata=True)
        keys = keygetter(pool_d).reshape(-1, 1)
        pairs = match_pairs(rng, keys,
                            need_diff=lambda i, j: (pool_d["a"][i] != pool_d["a"][j]
                                                    or pool_d["b"][i] != pool_d["b"][j]),
                            n_pairs=n_pairs)
        keep = set([lay["pos_r"](k) for k in range(D)]) | {lay["pos_eq"]}
        add_hyp(f"H_{nm}_{op}", pool_d, pairs, keep,
                [lay["pos_r"](k) for k in range(D)],
                note=f"match {nm}; patch operands+op+imm")
        pi = rng.permutation(len(pool_d["a"]))
        add_hyp(f"CTRL_random_{op}", pool_d,
                list(zip(pi[:n_pairs], pi[n_pairs:2 * n_pairs])), keep,
                [lay["pos_r"](k) for k in range(D)], note="random partner")

    # ---- H_op_dispatch: patch ONLY the op token ----
    n_dp = 256
    rng2 = np.random.default_rng(seed + 1)
    a0, b0, i0 = gen_op_rows(rng2, n_dp, "ADD", W)
    switch = []
    for i, opx in enumerate(OPS):
        row = []
        for j2, opy in enumerate(OPS):
            if i == j2:
                row.append(None)
                continue
            rx = alu_result(opx, a0, b0, i0, W)
            ry = alu_result(opy, a0, b0, i0, W)
            tx = torch.from_numpy(tokenize(
                np.full(n_dp, i), a0, b0, i0, rx, W).astype(np.int64)).to(device)
            tp = torch.from_numpy(tokenize(
                np.full(n_dp, j2), a0, b0, i0, ry, W).astype(np.int64)).to(device)
            logits = run_patched(tx, tp, set(range(T)) - {lay["pos_op"]},
                                 "mid")
            ret_new, _, _ = retention(tx, logits,
                                      [lay["pos_r"](k) for k in range(D)])
            row.append(round(ret_new, 4))
        switch.append(row)
    hyps.append(dict(name="H_op_dispatch", site="mid", n=n_dp,
                     note="patch ONLY the op token; entry [i][j] = fraction "
                          "matching op-j's result (rows true op i)",
                     switch_matrix=switch))

    with open(os.path.join(RES, f"scrub_{tag}.json"), "w") as f:
        json.dump(hyps, f, indent=1)
    return hyps


# =========================================================================== #
# SHIFT
# =========================================================================== #
@torch.no_grad()
def shift(model, corp, W, device, tag="W?"):
    rng = np.random.default_rng(300)
    tr_idx = rng.choice(len(corp["train"]["op"]), 8192, replace=False)
    splits = {"train_sub": dict(op=corp["train"]["op"][tr_idx],
                                tokens=corp["train"]["tokens"][tr_idx]),
              "val": corp["val"], "test_uniform": corp["test_uniform"],
              "test_edges": corp["test_edges"], "band_a": corp["band_a"],
              "band_b": corp["band_b"]}
    out = {name: evaluate(model, sp, W, device) for name, sp in splits.items()}
    with open(os.path.join(RES, f"shift_{tag}.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--W", type=int, required=True)
    ap.add_argument("--tag", type=str, default=None)
    ap.add_argument("--which", type=str, default="ablation,probe,scrub,shift")
    args = ap.parse_args()
    tag = args.tag or f"W{args.W}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, corp, ck = load(args.W, tag, device)
    which = args.which.split(",")
    if "shift" in which:
        r = shift(model, corp, args.W, device, tag)
        print("shift:", {k: round(v["exact"], 4) for k, v in r.items()})
    if "ablation" in which:
        r = ablation(model, corp, args.W, device, tag=tag)
        z = [u for u in r["units"] if u["mode"] == "zero"]
        nb = sum(1 for u in z if (u["brk"] or 0) > 0.05)
        print(f"ablation: {len(z)} zero units, {nb} break>5%")
    if "probe" in which:
        rows = probe(model, corp, args.W, device, tag=tag)
        print(f"probe: {len(rows)} records")
    if "scrub" in which:
        hyps = scrub(model, args.W, device, tag=tag)
        for h in hyps:
            if "retention" in h:
                print(f"scrub {h['name']:26s} {h['retention']}")


if __name__ == "__main__":
    main()
