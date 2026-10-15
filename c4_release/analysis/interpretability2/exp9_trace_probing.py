#!/usr/bin/env python3
"""EXP 9 — ALGORITHM-TRACE PROBING / TRANSCODER PROBING.

The designed algorithms have KNOWN intermediates (ADD: the carry bit; MUL: the
cross chunk-product; DIV: the reciprocal 1/b, the floored q0, the ±1 correction
branch; XOR: the per-bit product; CMP: the equality flag).  We probe the staged
activations at every depth for each intermediate with (a) a LINEAR ridge probe
and (b) a small MLP probe, on a train/test split of operands, and compare where
each intermediate becomes decodable vs where the CONSTRUCTION puts it.

Score per intermediate: linear-decodable exactly at its production depth?
MLP-decodable earlier (the depth is doing real nonlinearity)?
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from harness import (add_staged, mul_staged, div_staged, bitwise_staged, cmp_staged,
                     battery, save_json)

torch.manual_seed(0)
NTR, NTE = 1400, 600


def lin_probe(Xtr, ytr, Xte, yte, cls):
    Xm = Xtr.mean(0); Xs = Xtr.std(0) + 1e-12
    A = torch.linalg.lstsq(torch.cat([((Xtr - Xm) / Xs), torch.ones(len(Xtr), 1)], 1),
                           ytr.unsqueeze(1)).solution
    pred = (torch.cat([((Xte - Xm) / Xs), torch.ones(len(Xte), 1)], 1) @ A).squeeze(1)
    if cls:
        return float(((pred > 0.5).to(torch.float64) == yte).float().mean())
    ss = ((yte - yte.mean()) ** 2).sum()
    return float(1 - ((pred - yte) ** 2).sum() / ss)


def mlp_probe(Xtr, ytr, Xte, yte, cls, hidden=32, steps=1200):
    Xm, Xs = Xtr.mean(0), Xtr.std(0) + 1e-12
    ym, ys = (ytr.mean(), ytr.std() + 1e-12)
    net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], hidden), torch.nn.ReLU(),
                              torch.nn.Linear(hidden, 1)).double()
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    Xt = (Xtr - Xm) / Xs
    Yt = (ytr - ym) / ys
    for _ in range(steps):
        opt.zero_grad()
        out = net(Xt).squeeze(1)
        loss = (torch.sigmoid(out * 4) - ytr).pow(2).mean() if cls else (out - Yt).pow(2).mean()
        loss.backward(); opt.step()
    with torch.no_grad():
        pred = net((Xte - Xm) / Xs).squeeze(1)
        if cls:
            return float(((torch.sigmoid(pred * 4) > 0.5).to(torch.float64) == yte).float().mean())
        pred = pred * ys + ym
        ss = ((yte - yte.mean()) ** 2).sum()
        return float(1 - ((pred - yte) ** 2).sum() / ss)


def states_and_targets():
    """Return list of (op, intermediate, target, cls, {depth: features})."""
    out = []
    a, b = battery(NTR + NTE, seed=41)

    # ADD: carry_out of column 2, produced at depth 1 (the ripple lives in L1).
    tr = add_staged(a, b)
    y = tr["carry_out"][2]
    feats = {"0 (inputs)": torch.stack([a, b], 1),
             "1 (col0 raw+carry)": torch.stack([a, b] + [tr["a_cols"][0], tr["b_cols"][0],
                                                         tr["raw"][0], tr["carry_out"][0]], 1)}
    out.append(("ADD", "carry_bit[col2]", y, True, feats))

    # MUL: cross chunk product p_lh = al*bh, produced at depth 1.
    tr = mul_staged(a, b)
    y = tr["p_lh"]
    feats = {"0 (inputs whole)": torch.stack([a, b], 1),
             "0b (halves)": torch.stack([tr["al"], tr["ah"], tr["bl"], tr["bh"]], 1),
             "1 (chunk products)": torch.stack([tr["p_ll"], tr["p_lh"], tr["p_hl"], tr["p_hh"]], 1)}
    out.append(("MUL", "p_lh=al*bh", y, False, feats))

    # DIV: recip (d2), q0 (d4), corr_dir (d5).
    tr = div_staged(a, b)
    nib = tr["nibbles"]
    half = {"0 (inputs)": torch.stack([a, b], 1),
            "1 (log-keys)": torch.cat([torch.stack([a, b], 1), nib], 1),
            "2 (recip)": torch.stack([a, b, tr["recip"]], 1),
            "3 (qf)": torch.stack([a, b, tr["recip"], tr["qf"]], 1),
            "4 (q0)": torch.stack([a, b, tr["q0"]], 1),
            "5 (q)": torch.stack([a, b, tr["q0"], tr["q"]], 1)}
    out.append(("DIV", "recip 1/b", tr["recip"], False, half))
    out.append(("DIV", "q0 floor", tr["q0"], False, half))

    # DIV corr_dir: balanced battery — the ±1 correction fires ~1e-3 on
    # small-divisor operands; harvest positives in chunks until balanced.
    rng = np.random.default_rng(9)
    pos_a, pos_b, neg_a, neg_b = [], [], [], []
    WANT = 400
    while len(pos_a) < WANT:
        NBk = 100000
        da = torch.from_numpy(rng.integers(1 << 24, 1 << 32, NBk, dtype=np.int64)).to(torch.float64)
        db = torch.from_numpy(rng.integers(1, 4096, NBk, dtype=np.int64)).to(torch.float64)
        trb = div_staged(da, db)
        fire = (trb["corr_dir"] != 0).numpy()
        pos_a.append(da.numpy()[fire]); pos_b.append(db.numpy()[fire])
        nf = np.nonzero(~fire)[0]
        sel = rng.choice(nf, size=min(WANT, len(nf)), replace=False)
        neg_a.append(da.numpy()[sel]); neg_b.append(db.numpy()[sel])
    da = torch.from_numpy(np.concatenate(pos_a + neg_a)).to(torch.float64)
    db = torch.from_numpy(np.concatenate(pos_b + neg_b)).to(torch.float64)
    pm = rng.permutation(len(da))
    da, db = da[pm][:2 * WANT], db[pm][:2 * WANT]
    trb = div_staged(da, db)
    NTRc, NTEc = int(0.7 * len(da)), int(0.3 * len(da))
    y = (trb["corr_dir"] != 0).to(torch.float64)
    nibb = trb["nibbles"]
    feats = {"0 (inputs)": torch.stack([da, db], 1),
             "1 (log-keys)": torch.cat([torch.stack([da, db], 1), nibb], 1),
             "2 (recip)": torch.stack([da, db, trb["recip"]], 1),
             "3 (qf)": torch.stack([da, db, trb["recip"], trb["qf"]], 1),
             "4 (q0)": torch.stack([da, db, trb["q0"]], 1),
             "5 (q)": torch.stack([da, db, trb["q0"], trb["q"]], 1)}
    out.append(("DIV", "correction fires (balanced)", y, True, feats, NTRc, NTEc))

    # XOR: per-bit product (bit 5) and per-bit result (bit 5, XOR).
    tr = bitwise_staged(a, b, "XOR")
    yprod = tr["prod"][:, 5]
    yxor = tr["rbits"][:, 5]
    fb = {"0 (bit pair)": torch.stack([tr["abits"][:, 5], tr["bbits"][:, 5]], 1),
          "1 (per-bit product)": torch.stack([tr["abits"][:, 5], tr["bbits"][:, 5], yprod], 1)}
    out.append(("XOR", "xor_bit[5]=a5^b5", yxor, True, fb))

    # CMP: EQ flag (produced at depth 2, the §574 zero detector) and LT —
    # half EQUAL pairs so EQ is 50/50 (uniform operands make EQ degenerate).
    ae = a.clone(); ae[:NTR + NTE // 2] = b[:NTR + NTE // 2]
    pm = torch.randperm(NTR + NTE)          # shuffle so BOTH halves are 50/50
    ae, b_eq = ae[pm], b[pm]
    b = b_eq
    tr = cmp_staged(ae, b, "EQ")
    y = tr["out"].to(torch.float64)
    fc = {"0 (inputs)": torch.stack([ae, b], 1),
          "1 (delta)": torch.stack([tr["da"], tr["db"], tr["delta"]], 1),
          "2 (eqz)": torch.stack([tr["delta"], tr["eqz"]], 1)}
    out.append(("CMP", "EQ flag (50/50)", y, True, fc))
    tr = cmp_staged(a, b, "LT")
    y = tr["out"].to(torch.float64)
    fc = {"0 (inputs)": torch.stack([a, b], 1),
          "1 (delta)": torch.stack([tr["da"], tr["db"], tr["delta"]], 1),
          "2 (out)": torch.stack([tr["delta"], tr["eqz"], y], 1)}
    out.append(("CMP", "LT flag", y, True, fc))
    return out


def main():
    rows = []
    for item in states_and_targets():
        op, tgt_name, y, cls, feats = item[:5]
        ntr, nte = (item[5], item[6]) if len(item) > 5 else (NTR, NTE)
        ytr, yte = y[:ntr], y[ntr:ntr + nte]
        row = {"op": op, "target": tgt_name, "type": "cls" if cls else "reg", "depths": {}}
        for dname, X in feats.items():
            Xtr, Xte = X[:ntr], X[ntr:ntr + nte]
            la = lin_probe(Xtr, ytr, Xte, yte, cls)
            ma = mlp_probe(Xtr, ytr, Xte, yte, cls)
            row["depths"][dname] = {"linear": round(la, 4), "mlp": round(ma, 4)}
            print(f"  {op:4s} {tgt_name:18s} depth {dname:22s} "
                  f"linear {la:.3f}  mlp {ma:.3f}")
        rows.append(row)
        print()
    save_json("exp9_trace_probing.json", {"split": f"{NTR} train / {NTE} test",
                                          "probes": rows})


if __name__ == "__main__":
    main()
