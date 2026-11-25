"""A5 basin / recovery protocol on 0.5B v4 (build(version=4), sha 3528187f) and on
bounded_decode + v4.

*[draft — AI-written, pending review]*

Thin wrapper over c4_min/_agent_05b_sgd_stable.py (the v2 study): identical gates,
perturbations, CSR execution, relative-coordinate AdamW recovery.  Only the build changes:
version=4 (v3 memory fixes + order-free v4b divide).  The v4 hash is checked; nothing is
written to any package.  Extra gate `full62` = divmod34 + nodiv28 (every program of both).
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import torch  # noqa: E402

from c4_min import _agent_05b_sgd_stable as S  # noqa: E402
from c4_min import _agent_a5_canonical_basin as A5  # noqa: E402
from c4_min import autonomous_qwen05b_divmod_endpark as E  # noqa: E402

V4_SHA = "3528187f2ef599ed274b83c3bb29d62e9541846d2547d28eb2d19ce73574a2f1"


def build(variant, device="cpu"):
    vm = E.build(device=None, version=4)
    info = dict(variant=variant, version=4, canonical_sha256=S.state_sha(vm.model))
    assert info["canonical_sha256"] == V4_SHA, info
    if variant == "bounded_decode":
        m = vm.model
        mlp = m.model.layers[23].mlp
        with torch.no_grad():
            removed = []
            for u, ch in S.anchor_cancel_units(vm):
                mlp.gate_proj.weight[u].zero_()
                mlp.up_proj.weight[u].zero_()
                mlp.down_proj.weight[:, u].zero_()
                removed.append(dict(unit=u, channel=ch))
            for ch in vm.norm_anchor_channels:
                m.model.norm.weight[ch] = 0.0
        info.update(removed_units=removed, final_norm_zeroed=list(vm.norm_anchor_channels))
    elif variant != "canonical":
        raise ValueError(variant)
    info["sha256"] = S.state_sha(vm.model)
    if device:
        vm.model.to(device)
    return vm, info


def divide_unit_ranges():
    from c4_min import divide_radix16_feasibility as R
    import gc
    d = E._DIVMOD.build(device=None, step_gain=R.silu_exact_step_gain(), exact_setup=True,
                        divide="v4b")
    rng = {L: (d.ffn_units[L] - n, d.ffn_units[L]) for L, n in d.div_added_units.items() if n}
    del d
    gc.collect()
    return rng


_orig_cases = A5.V.cases
_orig_nodiv = S.nodiv_cases


def full62_cases():
    out = dict(_orig_cases())
    nd = _orig_nodiv()
    assert not set(out) & set(nd)
    out.update(nd)
    return out


DIV_BANDS = [(2, 2), (3, 5), (6, 8), (9, 11), (12, 14), (15, 17), (18, 20), (21, 21), (22, 22),
             (23, 23)]
_orig_masks = S.mechanism_masks


DIVBAND = [False]
DIVTIGHT = [False]
# the accumulator rows at >= 0.93 of the fp32 exact range in the v4 order-free proof
# (analysis/rebuild_05b_v4_divide/order_free_v4_result.json): UH ch619 (L5..L17),
# BORROW_15 ch141 (L3..L18), the MOD decoder ch126 (L21)
TIGHT_CH = (619, 141, 126)


def mechanism_masks(vm, sup, split="gain"):
    """--mech-split divband: the divide's units per layer band (setup L2, the radix-16 digit
    stages in triplets, the decoders L21/L22/L23); everything else as split='divide'."""
    if not (split == "divide" and DIVBAND[0]):
        return _orig_masks(vm, sup, split)
    masks = _orig_masks(vm, sup, "divide")
    if DIVTIGHT[0]:
        tight_units = {}
        for it in sup.items:
            if ".mlp.down_proj" in it["name"]:
                W = it["p"].data
                cols = torch.nonzero(W[list(TIGHT_CH)] != 0)[:, 1].unique().tolist()
                tight_units[it["layer"]] = set(int(c) for c in cols)
        for it, mk in zip(sup.items, masks):
            if "ffn_divide" not in mk:
                continue
            p_ = it["p"]
            units = ((it["idx"] % p_.shape[1]) if "down_proj" in it["name"]
                     else (it["idx"] // p_.shape[1])).tolist()
            tu = tight_units.get(it["layer"], set())
            t = torch.tensor([u in tu for u in units], dtype=torch.bool)
            d = mk.pop("ffn_divide")
            mk["div_tight"] = d & t
            mk["div_loose"] = d & ~t
        return masks
    for it, mk in zip(sup.items, masks):
        if "ffn_divide" in mk:
            li = it["layer"]
            band = next(f"div_L{a:02d}-{b:02d}" for a, b in DIV_BANDS if a <= li <= b)
            mk[band] = mk.pop("ffn_divide")
    return masks


if __name__ == "__main__":
    S.build = build
    S.divide_unit_ranges = divide_unit_ranges
    S.mechanism_masks = mechanism_masks
    if "--mech-split" in sys.argv and sys.argv[sys.argv.index("--mech-split") + 1] == "divband":
        sys.argv[sys.argv.index("--mech-split") + 1] = "divide"
        DIVBAND[0] = True
    if "--mech-split" in sys.argv and sys.argv[sys.argv.index("--mech-split") + 1] == "divtight":
        sys.argv[sys.argv.index("--mech-split") + 1] = "divide"
        DIVBAND[0] = True
        DIVTIGHT[0] = True
    if "--gate" in sys.argv and sys.argv[sys.argv.index("--gate") + 1] == "full62":
        i = sys.argv.index("--gate")
        sys.argv[i + 1] = "nodiv28"          # route through the n-program static path ...
        S.nodiv_cases = full62_cases         # ... with the union program set
    S.main()
