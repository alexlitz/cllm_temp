# tiny_units.py — Q2: the 16 "tiny-magnitude load-bearing units" of INTERP_SAE.
#
# (a) WHAT ARE THEY?  re-derive the 16 from the fp64 ground-truth matrix
#     (|series|max < 1e-5, the INTERP_SAE criterion) and measure, per unit:
#     max|series|, #nonzero over all 75k corpus tokens, R1 load-bearing-ness
#     (zero-ablate the unit on the gold batteries -> fraction of outputs /
#     of low bytes that change).
# (b) PRECISION: is the unit's contribution even REPRESENTABLE in fp32 on the
#     shared bus it writes?  (the SAE/TC training data is fp32)
# (c) TRANSCODERS (output-matching): best |corr| of any latent with each tiny
#     unit + probe R^2 (NaN for constant series), and whether the splice
#     preserves the unit's causal effect (ADD/SUB byte-0 exactness).
# (d) THE PRINCIPLED FIXES:  fp64 training; end-to-end losses on the
#     downstream readout targets T_op (e2e-MSE: per-op-standardized MSE, the
#     regression analogue of e2e-SAE's KL;  e2e-bits: sum_op log(1+dT^2), which
#     weights every output BIT equally = the byte-exact criterion); and the
#     closed-form fp64 decoder refit (exact solver).
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from analysis.interp_transcoder.transcoders import (  # noqa: E402
    DEV, Transcoder, align, build_corpus, probe_r2)
from analysis.interp_transcoder.substrate import (  # noqa: E402
    MLP_OPS, OPS, P32, R1Machine, battery, mixed_battery, ref_result)
from analysis.interp_sae.minflop_machine import D  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
torch.set_num_threads(8)


def byte_correct(got, ref, k):
    return float((((got >> (8 * k)) & 0xFF) == ((ref >> (8 * k)) & 0xFF)).double().mean())


def part_a(c, M):
    ev = c["eval"]
    U, names = ev["U63"], ev["U63_names"]
    tiny = (U.abs().max(0).values < 1e-5)
    Hall = torch.cat([c["train"]["h"], ev["h"]])
    rows = []
    bats = {o: battery(o, 512, seed=77) for o in MLP_OPS}
    for u in torch.nonzero(tiny).flatten().tolist():
        nm = names[u]
        base = nm[len("contrib_"):].rsplit("_dim", 1)[0] if nm.startswith("contrib_") else nm
        ui = M.unit_names.index(base)
        hs = Hall[:, ui]
        um = torch.ones(M.H, dtype=torch.float64); um[ui] = 0.0
        eff = {}
        for o, bat in bats.items():
            ops, a, b, imm = bat
            f0 = M.forward(ops, a, b, imm)
            f1 = M.forward(ops, a, b, imm, masks=dict(unit_mask=um))
            ch = float((f0["out"] != f1["out"]).double().mean())
            if ch > 0 or o in ("ADD", "SUB"):
                eff[o] = dict(out_changed=ch,
                              byte0_changed=1.0 - byte_correct(f1["out"], f0["out"], 0))
        rows.append(dict(
            unit=nm, h_unit=base, series_absmax=float(U[:, u].abs().max()),
            h_absmax_75k=float(hs.abs().max()), h_nonzero_75k=int((hs != 0).sum()),
            n_tokens=int(hs.numel()),
            ablation_effect=eff,
            verdict=("DEAD-BY-CONSTRUCTION (identically 0.0: silu(-1e6*x)=-0.0 for every integer x>=1, "
                     "0*gate for x=0)" if float(hs.abs().max()) == 0.0 else
                     "LIVE, tiny only in OUTPUT space (h is loud; 1/(SCALE*2^32) down-weight)")))
    return rows


def part_b(c, M):
    """fp32 representability of the low-byte contributions on the shared bus."""
    out = {}
    for o, dim, base in (("ADD", D["res_add"], "add_b0"), ("SUB", D["carry"], "sub_b0")):
        ops, a, b, imm = battery(o, 20000, seed=5)
        f = M.forward(ops, a, b, imm)
        bus64 = f["x1"][:, dim]
        bus32 = bus64.float().double()
        Tref = f["T"][o].round().to(torch.int64) & 0xFFFFFFFF
        T32 = ((P32 * bus32 + (1.0 if o == "SUB" else 0.0)).round().to(torch.int64)) & 0xFFFFFFFF
        ui = M.unit_names.index(base)
        contrib = (f["h"][:, ui] * M.W_down[dim, ui]).abs()
        ulp = torch.from_numpy(np.spacing(bus32.float().numpy()).astype(np.float64)).abs()
        out[o] = dict(
            n=20000, bus_fp32_err_integer_units_max=float((P32 * (bus32 - bus64)).abs().max()),
            byte0_correct_from_fp32_bus=byte_correct(T32, Tref, 0),
            byte1_correct_from_fp32_bus=byte_correct(T32, Tref, 1),
            byte3_correct_from_fp32_bus=byte_correct(T32, Tref, 3),
            exact_from_fp32_bus=float((T32 == Tref).double().mean()),
            unit=base, contrib_absmax=float(contrib.max()),
            frac_tokens_contrib_below_half_fp32_ulp=float((contrib < 0.5 * ulp).double().mean()),
            fp32_ulp_at_bus_median=float(ulp.median()))
    # the SAE corpus itself (fp32 x1): byte-0 of a+b recoverable from dim 52?
    sae = torch.load("/dev/shm/sae_corpus.pt", weights_only=False)["eval"]
    sel = sae["op"] == 0
    a, b = sae["a"][sel], sae["b"][sel]
    v = (P32 * sae["x1"][sel, D["res_add"]].double()).round().to(torch.int64) & 0xFFFFFFFF
    ref = (a + b) & 0xFFFFFFFF
    out["SAE_corpus_fp32_x1_dim52_ADD_tokens"] = dict(
        n=int(sel.sum()), byte0_correct=byte_correct(v, ref, 0),
        byte1_correct=byte_correct(v, ref, 1), byte3_correct=byte_correct(v, ref, 3),
        exact=float((v == ref).double().mean()))
    return out


# ---------------------------------------------------------------------- #
# e2e losses (raw fp64 downstream targets of the MLP ops)
# ---------------------------------------------------------------------- #
_TKEYS = ["ADD", "SUB", "MUL", "EQ", "AND4", "OR4", "XOR4"]


def _targets(x1):
    return R1Machine.targets(x1, x1)


def make_e2e(kind, Tstd):
    def loss_fn(tc, yh_n, y_n, xraw):
        ny = tc.ny
        sd = ny.sd.to(yh_n.device, torch.float64); mu = ny.mu.to(yh_n.device, torch.float64)
        yh = yh_n.double() * sd + mu
        y = y_n.double() * sd + mu
        if ny.mode == "std":
            cm = ny.const.to(yh_n.device)
            yh = torch.where(cm, mu.expand_as(yh), yh)
            y = torch.where(cm, mu.expand_as(y), y)
        Th, T = _targets(xraw + yh), _targets(xraw + y)
        tot = 0.0
        for k in _TKEYS:
            dT = Th[k] - T[k]
            if kind == "mse":
                tot = tot + (dT ** 2).mean() / Tstd[k] ** 2
            else:
                tot = tot + torch.log1p(dT ** 2).mean()
        return (tot / len(_TKEYS)).to(yh_n.dtype)
    return loss_fn


def evaluate(tc, M, c, bat):
    ops, a, b, imm = bat
    f = M.forward(ops, a, b, imm, mlp_fn=tc.predict)
    opn = np.asarray(ops)
    ex, bytes_ = {}, {}
    for o in OPS:
        sel = torch.from_numpy(np.nonzero(opn == o)[0])
        ref = ref_result(o, a[sel], b[sel], imm[sel])
        ex[o] = float((f["out"][sel] == ref).double().mean())
        if o in ("ADD", "SUB", "MUL"):
            bytes_[o] = [byte_correct(f["out"][sel], ref, k) for k in range(4)]
    ev = c["eval"]
    z = tc.encode(ev["xa"])
    U, names = ev["U63"], ev["U63_names"]
    idx, best, second = align(z, U)
    pick = ["contrib_add_b0_dim52", "contrib_sub_b0_dim53", "add_b0", "sub_b0", "add_b3"]
    tinyc = {nm: dict(corr=round(float(best[names.index(nm)]), 4),
                      second=round(float(second[names.index(nm)]), 4))
             for nm in pick}
    r2 = probe_r2(z, U)
    tiny = (U.abs().max(0).values < 1e-5)
    return dict(exact=ex, byte_correct=bytes_,
                mlp_ops_mean=float(np.mean([ex[o] for o in MLP_OPS])),
                inert_ops_mean=float(np.mean([ex[o] for o in OPS if o not in MLP_OPS])),
                tiny_unit_corr=tinyc,
                tiny_probe_r2={names[u]: (None if torch.isnan(r2[u]) else round(float(r2[u]), 4))
                               for u in torch.nonzero(tiny).flatten().tolist()},
                l0=float((z > 0).sum(1).double().mean()))


def part_cd(c, M, quick=False):
    tr = c["train"]
    bat = mixed_battery(512, seed=31337)
    Tall = _targets(tr["xa"] + tr["y"])
    Tstd = {k: float(Tall[k].std()) for k in _TKEYS}
    steps = 1500 if quick else 4000
    seeds = (0,) if quick else (0, 1, 2)
    variants = []
    for skip in (True, False):
        for prec, loss in (("fp32", "mse"), ("fp64", "mse"), ("fp64", "e2e_mse"), ("fp64", "e2e_bits")):
            variants.append((skip, prec, loss))
    rows = []
    for skip, prec, loss in variants:
        for s in seeds:
            t0 = time.time()
            dt = torch.float32 if prec == "fp32" else torch.float64
            tc = Transcoder(64, 64, 200, topk=8, skip=skip, seed=s, norm="std",
                            steps=steps, dtype=dt, lr=1e-3)
            lf = None
            if loss == "e2e_mse":
                lf = make_e2e("mse", Tstd)
            elif loss == "e2e_bits":
                lf = make_e2e("bits", Tstd)
            tc.fit(tr["xa"], tr["y"], loss_fn=lf)
            r = dict(skip=skip, precision=prec, loss=loss, seed=s, K=200, method="topk8",
                     trained=evaluate(tc, M, c, bat))
            tc.refit_decoder_fp64(tr["xa"], tr["y"])
            r["refit_fp64"] = evaluate(tc, M, c, bat)
            r["wall"] = time.time() - t0
            rows.append(r)
            t, rf = r["trained"], r["refit_fp64"]
            print(f"[skip={int(skip)} {prec} {loss:8s} s{s}] trained: MLPops={t['mlp_ops_mean']:.3f} "
                  f"ADD={t['exact']['ADD']:.3f} ADDbytes={[round(x,3) for x in t['byte_correct']['ADD']]} "
                  f"SUB={t['exact']['SUB']:.3f} EQ={t['exact']['EQ']:.3f} AND4={t['exact']['AND4']:.3f} "
                  f"| refit: ADD={rf['exact']['ADD']:.3f} SUB={rf['exact']['SUB']:.3f} "
                  f"MUL={rf['exact']['MUL']:.3f} EQ={rf['exact']['EQ']:.3f} AND4={rf['exact']['AND4']:.3f} "
                  f"| corr(add_b0)={t['tiny_unit_corr']['add_b0']['corr']} ({r['wall']:.0f}s)", flush=True)
    return rows


def main():
    quick = "--quick" in sys.argv
    c = build_corpus()
    M = R1Machine()
    out = {}
    out["a_units"] = part_a(c, M)
    for r in out["a_units"]:
        print(f"{r['unit']:28s} absmax={r['series_absmax']:.3e} h_nonzero={r['h_nonzero_75k']}/{r['n_tokens']} "
              f"effect={ {k: v['out_changed'] for k, v in r['ablation_effect'].items()} }")
    out["b_precision"] = part_b(c, M)
    print(json.dumps(out["b_precision"], indent=1))
    out["cd_transcoders"] = part_cd(c, M, quick)
    path = os.path.join(RES, f"tiny_units{'_quick' if quick else ''}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("saved", path)


if __name__ == "__main__":
    main()
