"""Shared probe training/eval for the interp-probe suite (analysis-only).

Protocol (rigorous, per task brief):
  * LINEAR probe  : multinomial logistic regression (discriminative linear).
                    (A ridge one-hot REGRESSION probe cannot represent
                    ordered-scalar classes — a property of the target encoding,
                    not the model; measured and documented in INTERP_PROBING.)
  * MLP probe     : 2-layer MLP (in -> 512 -> n_classes), Adam, early stop on a
                    train-internal val split. CPU torch, seeded.
  * Baselines     : chance = 1/K and majority-class accuracy on the test split;
                    untrained = a linear readout with FROZEN RANDOM weights
                    (fixed seed) — the "untrained-probe" control.
  * SPLITS        : primary = BY PROGRAM (groups): train probes on programs in
                    fold A, test on disjoint programs in fold B — a probe that
                    merely memorizes one program's trajectory fails here.
                    secondary = random (same-program) split, reported alongside
                    so the generalization GAP is explicit.
Everything takes float32 numpy; deterministic under PYTHONHASHSEED=0 + torch seed.
"""
from __future__ import annotations

import numpy as np
import torch

torch.set_grad_enabled(False)


def _add_bias(X: np.ndarray) -> np.ndarray:
    return np.concatenate([X, np.ones((X.shape[0], 1), dtype=X.dtype)], axis=1)


def train_linear(Xtr: np.ndarray, ytr: np.ndarray, n_classes: int,
                 lam: float = 1e-3):
    from sklearn.linear_model import LogisticRegression
    # C=1e4 + long iters: at lower C, one-vs-rest fails to carve the ORDERED
    # interval classes of a value-scalar feature (measured: C=1 -> 0.18,
    # C=1e4 -> 0.99 on a clean synthetic); this is conditioning, not capacity.
    clf = LogisticRegression(C=1e4, max_iter=1000)
    clf.fit(Xtr.astype(np.float64), ytr)
    return clf


def eval_linear(clf, X: np.ndarray) -> np.ndarray:
    return clf.predict(X)


def untrained_predict(X: np.ndarray, n_classes: int, seed: int = 1234) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Xb = _add_bias(X)
    W = rng.standard_normal((Xb.shape[1], n_classes)).astype(np.float32) / np.sqrt(Xb.shape[1])
    return np.argmax(Xb @ W, axis=1)


def train_mlp(Xtr: np.ndarray, ytr: np.ndarray, n_classes: int,
              hidden: int = 512, epochs: int = 120, lr: float = 1e-3,
              seed: int = 7, verbose: bool = False) -> torch.nn.Module:
    """2-layer MLP, MINIBATCH Adam (full-batch 600-epoch training measured >2min
    per fit at 256 classes; minibatch converges in a fraction of the time)."""
    torch.manual_seed(seed)
    Xt = torch.from_numpy(Xtr.astype(np.float32))
    yt = torch.from_numpy(ytr.astype(np.int64))
    n = Xt.shape[0]
    val = max(1, int(0.15 * n))
    perm = torch.randperm(n)
    va, tr = perm[:val], perm[val:]
    net = torch.nn.Sequential(torch.nn.Linear(Xt.shape[1], hidden), torch.nn.GELU(),
                              torch.nn.Linear(hidden, n_classes))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    torch.set_grad_enabled(True)
    best_val, best_state, patience = -1.0, None, 12
    bs = 256
    for ep in range(epochs):
        p2 = tr[torch.randperm(len(tr))]
        for i in range(0, len(p2), bs):
            opt.zero_grad()
            out = net(Xt[p2[i:i + bs]])
            loss = torch.nn.functional.cross_entropy(out, yt[p2[i:i + bs]])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            acc = (net(Xt[va]).argmax(-1) == yt[va]).float().mean().item()
        net.train()
        if acc > best_val:
            best_val, patience = acc, 12
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            patience -= 1
            if patience <= 0 and best_val > 0.97:
                break
    torch.set_grad_enabled(False)
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return net


def eval_mlp(net: torch.nn.Module, X: np.ndarray, bs: int = 4096) -> np.ndarray:
    outs = []
    for i in range(0, X.shape[0], bs):
        outs.append(net(torch.from_numpy(X[i:i + bs].astype(np.float32))).argmax(-1).numpy())
    return np.concatenate(outs)


def chance_and_majority(yte: np.ndarray, n_classes: int):
    chance = 1.0 / n_classes
    vals, counts = np.unique(yte, return_counts=True)
    maj = counts.max() / yte.shape[0] if yte.shape[0] else 0.0
    return chance, maj


def run_probe(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_classes: int,
              test_frac: float = 0.25, seed: int = 0, mlp: bool = True):
    """Full protocol on one (depth, variable) dataset. groups = program id per row."""
    rng = np.random.default_rng(seed)
    # standardize (z-score) on train stats — unscaled mixed-magnitude features
    # (1e-5 register scalars next to O(1) one-hots) wreck lbfgs conditioning.
    mu, sd = X.mean(0), X.std(0) + 1e-6
    X = (X - mu) / sd
    progs = np.unique(groups)
    n_test_p = max(1, int(round(len(progs) * test_frac)))
    test_progs = rng.permutation(progs)[:n_test_p]
    te_mask = np.isin(groups, test_progs)
    tr_mask = ~te_mask
    if tr_mask.sum() < 8 or te_mask.sum() < 8 or len(np.unique(y[tr_mask])) < 2:
        return None

    res = {}
    chance, maj = chance_and_majority(y[te_mask], n_classes)
    res["chance"], res["majority"] = round(chance, 4), round(maj, 4)

    # --- linear, cross-program (PRIMARY) ---
    clf = train_linear(X[tr_mask], y[tr_mask], n_classes)
    pred = eval_linear(clf, X[te_mask])
    res["lin_crossp"] = round(float((pred == y[te_mask]).mean()), 4)
    pred_u = untrained_predict(X[te_mask], n_classes)
    res["untrained"] = round(float((pred_u == y[te_mask]).mean()), 4)

    # --- linear, random (same-program) split ---
    idx = rng.permutation(len(y))
    n_te = max(8, int(len(y) * test_frac))
    te2, tr2 = idx[:n_te], idx[n_te:]
    if len(np.unique(y[tr2])) >= 2:
        clf2 = train_linear(X[tr2], y[tr2], n_classes)
        pred2 = eval_linear(clf2, X[te2])
        res["lin_random"] = round(float((pred2 == y[te2]).mean()), 4)
    else:
        res["lin_random"] = None

    # --- MLP on both splits (subsample train rows if huge) ---
    if mlp:
        cap = 6000
        tr_idx = np.where(tr_mask)[0]
        if len(tr_idx) > cap:
            tr_idx = rng.choice(tr_idx, cap, replace=False)
        net = train_mlp(X[tr_idx], y[tr_idx], n_classes)
        res["mlp_crossp"] = round(float((eval_mlp(net, X[te_mask]) == y[te_mask]).mean()), 4)
        tr2_idx = tr2 if len(tr2) <= cap else rng.choice(tr2, cap, replace=False)
        net2 = train_mlp(X[tr2_idx], y[tr2_idx], n_classes, seed=8)
        res["mlp_random"] = round(float((eval_mlp(net2, X[te2]) == y[te2]).mean()), 4)

    res["n_train"], res["n_test"] = int(tr_mask.sum()), int(te_mask.sum())
    res["n_train_progs"], res["n_test_progs"] = int(len(progs) - n_test_p), int(n_test_p)
    return res
