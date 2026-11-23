"""E2(1): PRIVATE KEY LANES for the full-ISA bounded-LUT read-out — does the basin return
to the 6-op subset's width?

Background (docs/SGD_FULLISA_ATTRACTOR.md): scaling #910 from 6 ops / 8 feature lanes to
31 ops / 17 lanes narrowed the static basin from ~3e-4 to 1e-4, and at sigma=1e-3 the
decision family recovered worst under GD.  This script measures WHY and whether private
lanes fix it.

A "private key lane" here is STRUCTURAL sparsity of the key table: a fixed 0/1 buffer
`lane_mask[op, lane]` multiplies W_key, so an op's key can only read the lanes its
construction uses (plus nothing else).  The mask is architecture (non-trainable), exactly
like a sparse connection pattern; perturbations / gradients on masked entries do nothing.

Arms (same data, same K=8 shared-block substrate, same T=30, same protocol functions):
  shared        : the committed full-ISA model (every op row reads all 17 lanes)
  private_dec   : private lanes for the 6 DECISION ops only
  private_all   : private lanes for every op
  shared_noST   : shared lanes, decision ops WITHOUT the #918 straight-through decode
  private_all_noST
plus the #910 6-op subset model (loaded from git 826b1a4a) on the SAME sigma grid/trials,
so "does it return to the subset's basin" is an apples-to-apples number.

Measured per arm: per-family static basin (fraction of perturbation trials that stay
100% byte-exact, and mean acc), and GD recovery (AdamW lr 1e-3, wd 1e-4, margin loss)
at sigma in {3e-4, 1e-3, 3e-3} with per-family final accuracy.

Run:  cd c4_release && PYTHONHASHSEED=0 python c4_min/_agent_sgd_fullisa_private_lanes.py
"""
from __future__ import annotations

import functools
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from c4_min import _agent_sgd_fullisa as M  # noqa: E402

print = functools.partial(print, flush=True)

FAMILIES = {
    "linear": ["IMM", "LEA", "ADD", "SUB", "ADJ"],
    "nonlinear-value": ["MUL", "DIV", "MOD", "OR", "XOR", "AND", "SHL", "SHR"],
    "decision": ["EQ", "NE", "LT", "GT", "LE", "GE"],
    "memory-state": ["LI", "LC", "SI", "SC", "PSH", "JMP", "BZ", "BNZ", "JSR", "ENT",
                     "LEV", "NOP"],
}
SIGMAS = [1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3]
REC_SIGMAS = [3e-4, 1e-3, 3e-3]
TEMP = 30.0
N_BLOCKS = 8


class LaneALU(M.BoundedALU):
    """BoundedALU + (a) optional structural lane mask, (b) switchable straight-through."""

    def __init__(self, L, temp=TEMP, straight_through=True):
        super().__init__(L, temp=temp)
        self.register_buffer("lane_mask", torch.ones(self.n_ops, M.IN_DIM))
        self.use_st = bool(straight_through)

    def _key(self, x):
        L = self.L
        feats = self._in_feats(x)
        op_onehot = x[..., L.OP[0]:L.OP[0] + self.n_ops]
        keys = torch.einsum("...i,oi->...o", feats, self.W_key * self.lane_mask)
        return (keys * op_onehot).sum(-1, keepdim=True)

    def forward(self, x):
        L = self.L
        key = self._key(x)
        soft = self._decode(key, straight_through=False)
        if self.use_st:
            dec_idx = [M.OP_ID[o] for o in M.DECISION_OPS]
            onehot = x[..., L.OP[0]:L.OP[0] + self.n_ops]
            st_mask = onehot[..., dec_idx].sum(-1, keepdim=True) > 0
            hard = self._decode(key, straight_through=True)
            decoded = torch.where(st_mask, hard, soft).squeeze(-1)
        else:
            decoded = soft.squeeze(-1)
        out = torch.zeros_like(x)
        out[..., L.RESULT] = decoded - x[..., L.RESULT]
        return out


def build_arm(L, arm: str):
    st = not arm.endswith("_noST")
    alu = LaneALU(L, straight_through=st)
    M.construct_byte_exact(alu, L)
    support = (alu.W_key.detach() != 0).float()
    mask = torch.ones_like(support)
    base = arm.replace("_noST", "")
    if base == "private_dec":
        for op in FAMILIES["decision"]:
            mask[M.OP_ID[op]] = support[M.OP_ID[op]]
    elif base == "private_all":
        mask = support.clone()
    elif base != "shared":
        raise ValueError(arm)
    alu.lane_mask.copy_(mask)
    model = M.VMModel(L, alu, n_blocks=N_BLOCKS)
    return model, int(mask.sum().item())


@torch.no_grad()
def correct_vec(model, Wh, bh, X, tgt):
    raw = model(X)
    logits = F.linear(raw, Wh, bh).double()
    fin = torch.isfinite(logits).all(1)
    return (logits.argmax(1) == tgt) & fin


def family_index(op_of):
    return {fam: torch.tensor([i for i, o in enumerate(op_of) if o in ops])
            for fam, ops in FAMILIES.items()}


@torch.no_grad()
def static_basin_families(model, Wh, bh, X, tgt, W0, fam_idx, trials=20, seed=0):
    out = {}
    for sigma in SIGMAS:
        stay = {f: 0 for f in fam_idx}
        stay["ALL"] = 0
        acc = {f: 0.0 for f in fam_idx}
        acc["ALL"] = 0.0
        for t in range(trials):
            torch.manual_seed(seed + t)
            M.set_weight_vec(model, W0 + sigma * torch.randn_like(W0))
            ok = correct_vec(model, Wh, bh, X, tgt)
            for f, idx in fam_idx.items():
                a = float(ok[idx].float().mean())
                acc[f] += a / trials
                stay[f] += int(a == 1.0)
            a = float(ok.float().mean())
            acc["ALL"] += a / trials
            stay["ALL"] += int(a == 1.0)
        out[sigma] = dict(stay_frac={k: v / trials for k, v in stay.items()}, mean_acc=acc)
    M.set_weight_vec(model, W0)
    width = {}
    for k in list(fam_idx) + ["ALL"]:
        w = 0.0
        for sigma in SIGMAS:
            if out[sigma]["stay_frac"][k] == 1.0:
                w = sigma
            else:
                break
        width[k] = w
    return out, width


def recovery_families(model, Wh, bh, X, tgt, W0, fam_idx, sigma, n_steps, trials=5,
                      lr=1e-3, wd=1e-4, seed=100):
    res = []
    for t in range(trials):
        torch.manual_seed(seed + t)
        M.set_weight_vec(model, W0 + sigma * torch.randn_like(W0))
        acc0 = float(correct_vec(model, Wh, bh, X, tgt).float().mean())
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        rec_at = None
        for g in range(n_steps):
            opt.zero_grad(set_to_none=True)
            loss = M.margin_loss(model, Wh, bh, X, tgt, M.MARGIN_M)
            if not torch.isfinite(loss):
                break
            loss.backward()
            opt.step()
            if g % 20 == 19 or g == n_steps - 1:
                if bool(correct_vec(model, Wh, bh, X, tgt).all()):
                    rec_at = g + 1
                    break
        ok = correct_vec(model, Wh, bh, X, tgt)
        res.append(dict(acc_after_pert=acc0, recovered=bool(ok.all()), rec_step=rec_at,
                        final_acc=float(ok.float().mean()),
                        fam_acc={f: float(ok[idx].float().mean())
                                 for f, idx in fam_idx.items()}))
    M.set_weight_vec(model, W0)
    return dict(sigma=sigma, n_steps=n_steps, trials=trials,
                recovery_rate=float(np.mean([r["recovered"] for r in res])),
                mean_acc_after_pert=float(np.mean([r["acc_after_pert"] for r in res])),
                mean_final_acc=float(np.mean([r["final_acc"] for r in res])),
                mean_fam_acc={f: float(np.mean([r["fam_acc"][f] for r in res]))
                              for f in fam_idx},
                per_trial=res)


def subset_910_reference(trials=20):
    """The #910 6-op subset model from git, static basin on the SAME sigma grid."""
    repo = subprocess.check_output(["git", "rev-parse", "--show-toplevel"],
                                   cwd=HERE, text=True).strip()
    src = subprocess.check_output(
        ["git", "show", "826b1a4a:c4_release/c4_min/_agent_sgd_stable_byteexact.py"],
        cwd=repo, text=True)
    with tempfile.NamedTemporaryFile("w", suffix="_ref910.py", delete=False) as fh:
        fh.write(src)
        path = fh.name
    spec = importlib.util.spec_from_file_location("ref910", path)
    R = importlib.util.module_from_spec(spec)
    sys.modules["ref910"] = R
    spec.loader.exec_module(R)
    L = R.Layout()
    data = R.make_dataset(32, seed=1)
    X, tgt = R.build_batch(L, data)
    Wh, bh = R.head_matrix(L)
    alu = R.BoundedALU(L, temp=TEMP)
    R.construct_byte_exact(alu, L)
    model = R.VMModel(L, alu, n_blocks=N_BLOCKS)
    W0 = R.weight_vec(model)
    base = R.eval_metrics(model, Wh, bh, X, tgt)["acc"]
    out = {}
    for sigma in SIGMAS:
        n_ok = 0
        accs = []
        for t in range(trials):
            torch.manual_seed(t)
            R.set_weight_vec(model, W0 + sigma * torch.randn_like(W0))
            met = R.eval_metrics(model, Wh, bh, X, tgt)
            accs.append(met["acc"])
            n_ok += int(met["finite"] and met["acc"] == 1.0)
        out[sigma] = dict(stay_frac=n_ok / trials, mean_acc=float(np.mean(accs)))
    width = 0.0
    for sigma in SIGMAS:
        if out[sigma]["stay_frac"] == 1.0:
            width = sigma
        else:
            break
    os.unlink(path)
    return dict(n_params=int(W0.numel()), n_samples=len(data), base_acc=base,
                in_dim=int(R.IN_DIM), static=out, width=width)


def main():
    t0 = time.time()
    quick = os.environ.get("SGD_QUICK", "0") == "1"
    torch.manual_seed(0)
    torch.set_num_threads(int(os.environ.get("SGD_THREADS", "4")))
    L = M.Layout()
    data = M.make_dataset(12 if quick else 32, seed=1)
    X, tgt = M.build_batch(L, data)
    Wh, bh = M.head_matrix(L)
    op_of = [s.op for s in data]
    fam_idx = family_index(op_of)
    results = dict(sigmas=SIGMAS, n_samples=len(data), temp=TEMP, n_blocks=N_BLOCKS,
                   families=FAMILIES)

    print("=== #910 6-op subset reference (git 826b1a4a), same sigma grid ===")
    ref = subset_910_reference(trials=8 if quick else 20)
    results["subset_910"] = ref
    print(f"  base_acc={ref['base_acc']*100:.1f}%  lanes={ref['in_dim']}  "
          f"params={ref['n_params']}  static width={ref['width']:g}")
    print("   " + "  ".join(f"{s:g}:{ref['static'][s]['stay_frac']*100:.0f}%"
                            for s in SIGMAS))

    arms = ["shared", "private_dec", "private_all", "shared_noST", "private_all_noST"]
    results["arms"] = {}
    for arm in arms:
        model, n_eff = build_arm(L, arm)
        W0 = M.weight_vec(model)
        base = correct_vec(model, Wh, bh, X, tgt)
        print(f"\n=== arm {arm}: effective key entries={n_eff}  "
              f"byte-exact at W0={float(base.float().mean())*100:.2f}% ===")
        static, width = static_basin_families(model, Wh, bh, X, tgt, W0, fam_idx,
                                              trials=8 if quick else 20)
        for sigma in SIGMAS:
            sf = static[sigma]["stay_frac"]
            ma = static[sigma]["mean_acc"]
            print(f"  static sigma={sigma:<6g} stay100%: "
                  + "  ".join(f"{k}={sf[k]*100:5.1f}%" for k in sf)
                  + f"   | mean acc ALL={ma['ALL']*100:.2f}% dec={ma['decision']*100:.2f}%")
        print("  static basin width: " + "  ".join(f"{k}={v:g}" for k, v in width.items()))
        rec = {}
        # Two optimizer budgets: the committed protocol's (AdamW lr 1e-3, 300 steps) and
        # a SMALL-STEP budget (AdamW lr 1e-4, 1500 steps).  Adam's per-parameter step is
        # ~lr, so lr 1e-3 is itself a kick LARGER than a 2e-4..5e-4 basin — the lr 1e-4
        # arm separates "not an attractor" from "optimizer step exceeds the basin".
        budgets = [(1e-3, 150)] if quick else [(1e-3, 300), (1e-4, 1500)]
        if arm.endswith("_noST") and not quick:
            budgets = [(1e-3, 300)]
        for sigma in REC_SIGMAS:
            for lr, n_steps in budgets:
                r = recovery_families(model, Wh, bh, X, tgt, W0, fam_idx, sigma, n_steps,
                                      trials=2 if quick else 5, lr=lr)
                r["lr"] = lr
                rec[f"{sigma:g}@lr{lr:g}x{n_steps}"] = r
                print(f"  recovery sigma={sigma:g} lr={lr:g} steps<={n_steps}: "
                      f"after_pert={r['mean_acc_after_pert']*100:.1f}%  "
                      f"rate={r['recovery_rate']*100:.0f}%  "
                      f"final={r['mean_final_acc']*100:.2f}%  "
                      + "  ".join(f"{f}={a*100:.1f}%"
                                  for f, a in r["mean_fam_acc"].items()))
        results["arms"][arm] = dict(effective_entries=n_eff, static=static,
                                    static_width=width, recovery=rec)
        M.poll_rss()

    results["elapsed_s"] = time.time() - t0
    results["peak_rss_gb"] = M.PEAK_RSS
    out = os.path.join(HERE, "_agent_sgd_fullisa_private_lanes_results.json")
    with open(out, "w") as fh:
        json.dump(results, fh, indent=1, default=str)
    print(f"\nWrote {out}  (elapsed {results['elapsed_s']:.0f}s, "
          f"peak RSS {M.PEAK_RSS:.2f} GB)")


if __name__ == "__main__":
    main()
