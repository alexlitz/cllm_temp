"""DECODE LEMMA (frame emission / token decode) for the canonical 0.5B weights.

Statement (checked exhaustively by this script on the real stored weights):

  Let x in R^896 be the fp32 residual entering the final RMSNorm at an emitting row,
  t the reference next token and o the row's own (input) token, (t, o) any pair allowed
  by the 35-token frame grammar (below).  If every one of the 71 lm-head columns of x lies
  in the box  BOX_delta(t, o)  (nominal emission code +- delta, see ``box``), then
  argmax over the FULL 151,936-token vocabulary of
        logits = E . (gamma * fl(x * r))        (E = tied embedding, gamma = final norm,
                                                  r = any positive finite rsqrt value)
  is t, for EVERY summation order of the 896-term head dot products (dense, CSR, COO,
  BLAS with or without FMA): the exact interval margin exceeds the fp32 forward-error
  bound (u + gamma_n(1+u)) * (sum|E_t x| + sum|E_u x|), u = 2^-24, n = row nnz.

  Grammar pairs: byte target (all 256 values) with own token in {all 256 bytes, the five
  register markers PC/AX/SP/BP/STK, MST, MNP}; register/MST/MNP/END marker targets with
  own token any byte; PC marker with own END or SEED; HALT with own END.  The MST vs MNP
  choice is also a marker target over own byte (STK byte 3).

  Nominal code (read off the construction and confirmed on every emitting row of the
  battery in results/decode_envelope.json): the residual keeps the own token's
  embedding payload; a byte emission adds 4*s_j(t) on bit lane j (s = +-1); a marker
  emission adds 8 on the target's MID lane and cancels the own byte's +-1.5 bit lanes;
  the fetched-opcode lanes OPB (40) are free in [-delta, 1+delta] each; the three norm
  anchors are 0 +- delta_anchor (they are stripped at layer 23).

Also proved here (exhaustive, part of the same PROVEN verdict): VOCAB REDUCTION -- all
151,628 non-VM embedding rows are identical to row 0 (so one representative competitor
covers them), and every row agrees on the anchor columns (so anchors cancel exactly in
every logit difference).

Not claimed: that the model's residual actually lands in the box (that is the upstream
hypothesis H_DEC; evidence is the battery envelope, see p05b_decode_envelope.py).

  python p05b_decode_lemma.py [--delta 0.25] [--delta-anchor 1e-3] [--bisect]
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p05b_model as PM  # noqa: E402

U = 2.0 ** -24


def load_E():
    raw = PM._raw()
    info = PM.check_other_rows_identical(raw)         # exhaustive over all rows
    idx, val, (V, D) = raw["model.embed_tokens.weight"]
    rows, cols = idx // D, idx % D
    E = np.zeros((PM.NVM + 1, D), np.float64)
    sel = (rows >= PM.VBASE) & (rows < PM.VBASE + PM.NVM)
    E[rows[sel] - PM.VBASE, cols[sel]] = val[sel].astype(np.float64)
    s0 = rows == 0
    E[PM.OTHER, cols[s0]] = val[s0].astype(np.float64)
    # tied head: model.lm_head is the embedding (no separate tensor in the npz)
    assert not any(k.startswith("lm_head") for k in raw), "untied head?"
    nf = np.zeros(D)
    i, v, _ = raw["model.norm.weight"]
    nf[i] = v
    assert np.all(nf == nf[0]) and nf[0] > 0, "final norm gain not uniform"
    return E, info


def semantics(E):
    """Derive the lane roles from E itself (no hand-typed indices)."""
    nz = np.nonzero(np.abs(E).sum(0))[0]
    allrows = [c for c in nz if np.all(E[:, c] == E[0, c])]
    one = [c for c in allrows if E[0, c] == 1.0]
    anchors = [c for c in allrows if E[0, c] >= 2.0 ** 23]
    assert len(one) == 1 and len(anchors) == 3 and len(allrows) == 4, allrows
    byte = np.arange(256)
    bitb = []
    for j in range(8):
        c = [c for c in nz if E[1 << j, c] == 1.5 and E[0, c] == -1.5]
        assert len(c) == 1
        bitb.append(c[0])
    for v in range(256):
        for j in range(8):
            assert E[v, bitb[j]] == (1.5 if (v >> j) & 1 else -1.5)
    isbyte = [c for c in nz if np.all(E[byte, c] == 1) and np.all(E[256:, c] == 0)]
    ismark = [c for c in nz if np.all(E[byte, c] == 0) and E[257, c] == 1 and
              c not in allrows and np.count_nonzero(E[256:PM.NVM, c]) >= 40]
    assert len(isbyte) == 1 and len(ismark) == 1, (isbyte, ismark)
    phase = [c for c in nz if c not in bitb + isbyte + allrows and np.any(E[byte, c] != 0)]
    assert len(phase) == 4 and np.all(E[256:, phase] == 0)
    mid = {}
    for t in range(256, PM.NVM):
        c = [c for c in nz if E[t, c] == 1.0 and c not in allrows + ismark and
             np.count_nonzero(E[byte, c]) == 0]
        mid[t] = c
    opb = [c for c in nz if np.count_nonzero(E[266:306, c]) == 1 and
           np.all(E[:266, c] == 0) and np.all(E[306:, c] == 0)]
    assert len(opb) == 40
    return dict(one=one[0], anchors=anchors, bitb=bitb, isbyte=isbyte[0],
                ismark=ismark[0], phase=phase, mid=mid, opb=opb, cols=nz)


VB = PM.VBASE
T_END, T_MARK0, T_MST, T_MNP, T_SEED, T_HALT = 257, 258, 263, 264, 306, 307


def grammar_pairs():
    regs = list(range(258, 263))
    pairs = []
    for t in range(256):
        for o in list(range(256)) + regs + [T_MST, T_MNP]:
            pairs.append((t, o))
    for t in regs[1:] + [T_MST, T_MNP, T_END]:
        for o in range(256):
            pairs.append((t, o))
    pairs += [(regs[0], T_END), (regs[0], T_SEED), (T_HALT, T_END)]
    return pairs


def box(E, sem, t, o, delta, dA):
    """[lo, hi] for every one of the 896 lanes (only head columns matter)."""
    D = E.shape[1]
    nom = E[o].copy()
    for a in sem["anchors"]:
        nom[a] = 0.0
    if t < 256:
        for j, c in enumerate(sem["bitb"]):
            nom[c] += 4.0 if (t >> j) & 1 else -4.0
    else:
        tm = [c for c in sem["mid"][t] if c not in sem["opb"]]
        assert len(tm) == 1, (t, sem["mid"][t])
        nom[tm[0]] += 8.0
        for c in sem["bitb"]:
            nom[c] = 0.0
    lo, hi = nom - delta, nom + delta
    for c in sem["opb"]:
        lo[c], hi[c] = -delta, 1.0 + delta
    for a in sem["anchors"]:
        lo[a], hi[a] = -dA, dA
    return lo, hi


def check(E, sem, delta, dA, pairs, want_detail=False):
    cols = sem["cols"]
    Ec = E[:, cols]                                  # [309, 71]
    nnz = np.count_nonzero(Ec, axis=1)
    worst = (np.inf, None)
    fails = []
    for (t, o) in pairs:
        lo, hi = box(E, sem, t, o, delta, dA)
        lo, hi = lo[cols], hi[cols]
        d = Ec[t][None, :] - Ec                      # [309, 71]   exact in float64
        mn = np.where(d > 0, d * lo, d * hi).sum(1)  # exact interval minimum (real arith)
        absmax = np.maximum(np.abs(lo), np.abs(hi))
        S = np.abs(Ec) @ absmax                      # bound on sum |E_c x_c| over box
        # float64 rounding of the computation of mn itself
        f64err = 80 * 2.0 ** -52 * (np.abs(d) @ absmax)
        n = np.maximum(nnz[t], nnz)
        gn = n * U / (1 - n * U)
        need = (U + gn * (1 + U)) * (S[t] + S) + f64err
        marg = mn - need
        marg[t] = np.inf
        k = int(np.argmin(marg))
        if marg[k] < worst[0]:
            worst = (float(marg[k]), (t, o, k, float(mn[k]), float(need[k])))
        if marg[k] <= 0:
            fails.append((t, o, k, float(mn[k]), float(need[k])))
    return worst, fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta", type=float, default=0.25)
    ap.add_argument("--delta-anchor", type=float, default=1e-3)
    ap.add_argument("--bisect", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    E, info = load_E()
    sem = semantics(E)
    pairs = grammar_pairs()
    if a.smoke:
        pairs = pairs[::997] + pairs[-300:]
    worst, fails = check(E, sem, a.delta, a.delta_anchor, pairs)
    out = dict(pairs=len(pairs), delta=a.delta, delta_anchor=a.delta_anchor,
               worst_margin_after_fp32_bound=worst[0], worst_case=worst[1],
               fails=fails[:20], n_fails=len(fails), vocab_reduction=dict(
                   other_rows=info["other_rows"], channels=info["channels"]),
               lanes=dict(one=int(sem["one"]), anchors=[int(c) for c in sem["anchors"]],
                          bitb=[int(c) for c in sem["bitb"]], phase=[int(c) for c in sem["phase"]],
                          isbyte=int(sem["isbyte"]), ismark=int(sem["ismark"]), head_cols=len(sem["cols"])))
    if a.bisect and not fails:
        lo_d, hi_d = a.delta, 8.0
        for _ in range(12):
            mid = (lo_d + hi_d) / 2
            _, f = check(E, sem, mid, a.delta_anchor, pairs)
            lo_d, hi_d = (mid, hi_d) if not f else (lo_d, mid)
        out["max_delta_found"] = lo_d
    res = Path(__file__).resolve().parent / "results"
    res.mkdir(exist_ok=True)
    (res / ("decode_lemma_smoke.json" if a.smoke else "decode_lemma.json")).write_text(
        json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != "fails"}, default=str))
    if fails:
        print("PROOF_RESULT: REFUTED decode box delta=%g: (target, own, competitor, "
              "interval_min, fp_bound) %s" % (a.delta, fails[:3]))
        sys.exit(1)
    if a.smoke:
        print("PROOF_RESULT: INCONCLUSIVE smoke slice only (%d pairs)" % len(pairs))
        sys.exit(1)
    print("PROOF_RESULT: PROVEN decode lemma: %d grammar (target, own-token) pairs x 309 "
          "reduced competitors (= full 151,936 vocab), box delta=%g (anchors %g), worst "
          "margin after fp32 any-order error bound %.4g; vocab reduction exhaustive over "
          "%d non-VM rows" % (len(pairs), a.delta, a.delta_anchor, worst[0], info["other_rows"]))


if __name__ == "__main__":
    main()
