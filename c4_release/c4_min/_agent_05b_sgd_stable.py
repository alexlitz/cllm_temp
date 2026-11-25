"""0.5B v2 SGD-stability: mechanism attribution of the thin basin, a bounded-decode
variant, and the A5 protocol (static basin, attribution, recovery) on both.

*[draft — AI-written, pending review]*

Builds (never touches the canonical package weights; everything is rebuilt in memory):
  canonical       c4_min/autonomous_qwen05b_divmod_endpark.build()  (v2, sha 8306321d)
  bounded_decode  canonical, then the decode path is made bounded:
                    * the three L23 anchor-cancel SwiGLU units are removed (they subtract
                      the 2.5e7 / 1.7e7 / 8.4e6 RMSNorm anchors with ONE weight each, so a
                      one-ulp change leaves a residue of ~1-2 in a channel the tied LM head
                      multiplies by 2.5e7 for EVERY token);
                    * the final RMSNorm gamma is set to 0 on the three anchor channels.
                  The anchors therefore stay in the residual stream up to the final norm,
                  which is then the same exact identity as every other norm (rms = 2^20,
                  gamma = 2^20), and the logits are E . x over the payload channels: the
                  `2v.x - v^2`-style byte readout of the +/-1.5 bit pattern against the
                  computed +/-4 bit band, margins O(10) instead of O(1e7).  Zeros are not
                  parameters under the protocol, so the removed entries stay removed.

Measurement = the A5 protocol (c4_min/_agent_a5_canonical_basin.py, imported, unchanged):
34-program divmod gate, token-only, literal AR loop, CSR execution of each Linear.

Stages
  static   --mode ulp|elementwise  : sigma grid x seeds, programs byte-exact
  mech     --mode ulp              : one MECHANISM CLASS perturbed at a time (element masks)
  attrib   --mode ulp              : A5's family / layer attribution
  recover                          : perturb, then AdamW (wd=0) on the hinge margin loss over
                                     all teacher-forced reference positions, gradient on the
                                     non-zero support only.  Weights span 1e-18..3.5e13, so the
                                     optimiser runs in RELATIVE coordinates: w = w_p * exp(theta),
                                     theta trained by AdamW (lr = relative step per weight);
                                     zeros stay zero.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from c4_min import _agent_a5_canonical_basin as A5  # noqa: E402
from c4_min import autonomous_qwen05b_divmod_endpark as E  # noqa: E402

print = A5.print
V2_SHA = "8306321db10eae869dd5949cd1482ee8e5a7c337b8c014b584edd81c8bcec6e4"


def state_sha(model):
    pkg = os.path.join(os.path.dirname(os.path.dirname(HERE)), "hf_release",
                       "llmvm-qwen2.5-0.5b")
    if pkg not in sys.path:
        sys.path.insert(0, pkg)
    from llmvm_qwen05b import sparse_io
    return sparse_io.state_dict_sha256(model)


# --------------------------------------------------------------------------- #
#  builds                                                                       #
# --------------------------------------------------------------------------- #
def anchor_cancel_units(vm):
    """The L23 units that subtract the RMSNorm anchors before the final norm."""
    mlp = vm.model.model.layers[23].mlp
    one = vm.B.ONE[0]
    out = []
    for ch in vm.norm_anchor_channels:
        cand = torch.nonzero(mlp.up_proj.weight[:, ch] != 0).view(-1).tolist()
        for u in cand:
            if (float(mlp.gate_proj.weight[u, one]) == 32.0
                    and float(mlp.down_proj.weight[ch, u]) == -1 / 32
                    and int((mlp.gate_proj.weight[u] != 0).sum()) == 1
                    and int((mlp.up_proj.weight[u] != 0).sum()) == 1
                    and int((mlp.down_proj.weight[:, u] != 0).sum()) == 1):
                out.append((u, ch))
    assert len(out) == 3, out
    return out


def build(variant, device="cpu"):
    vm = E.build(device=None)
    info = dict(variant=variant, canonical_sha256=state_sha(vm.model))
    assert info["canonical_sha256"] == V2_SHA, info
    if variant == "bounded_decode":
        m = vm.model
        mlp = m.model.layers[23].mlp
        with torch.no_grad():
            removed = []
            for u, ch in anchor_cancel_units(vm):
                mlp.gate_proj.weight[u].zero_()
                mlp.up_proj.weight[u].zero_()
                mlp.down_proj.weight[:, u].zero_()
                removed.append(dict(unit=u, channel=ch))
            for ch in vm.norm_anchor_channels:
                m.model.norm.weight[ch] = 0.0
        info.update(removed_units=removed, final_norm_zeroed=list(vm.norm_anchor_channels))
    elif variant != "canonical":
        raise ValueError(variant)
    info["sha256"] = state_sha(vm.model)
    if device:
        vm.model.to(device)
    return vm, info


# --------------------------------------------------------------------------- #
#  mechanism classes (element level)                                            #
# --------------------------------------------------------------------------- #
def divide_unit_ranges():
    """[start, end) of the units _wire_divmod appended, per layer (the later v2 fixes
    append after them, so the ranges are read off a divmod-only build)."""
    from c4_min import divide_radix16_feasibility as R
    import gc
    d = E._DIVMOD.build(device=None, step_gain=R.silu_exact_step_gain(), exact_setup=True)
    rng = {L: (d.ffn_units[L] - n, d.ffn_units[L]) for L, n in d.div_added_units.items() if n}
    del d
    gc.collect()
    return rng


def mechanism_masks(vm, sup, split="gain"):
    """For every support item: {class: bool mask over its non-zero entries}.
    split='gain': FFN units by gate gain / role; split='divide': FFN units appended by the
    radix-16 DIV/MOD wiring vs all other FFN units."""
    div_rng = divide_unit_ranges() if split == "divide" else {}
    B = vm.B
    m = vm.model
    anchors = set(vm.norm_anchor_channels)
    # the 1/(p+1) positional scalar every phase-compensation spline unit gates on
    scalar_cols = {vm.phase_compensation["reciprocal_channel"]}
    cancel = set()
    try:
        cancel = {u for u, _ in anchor_cancel_units(vm)}
    except AssertionError:
        pass
    unit_class = {}
    for li, L in enumerate(m.model.layers):
        g = L.mlp.gate_proj.weight
        gmax = g.abs().max(1).values
        uses = (g != 0).any(1) | (L.mlp.up_proj.weight != 0).any(1)
        spl = torch.zeros_like(uses)
        for c in scalar_cols:
            spl |= g[:, c] != 0
        cls = []
        for u in range(g.shape[0]):
            if not bool(uses[u]):
                cls.append(None)
            elif split == "divide":
                a, b = div_rng.get(li, (0, 0))
                cls.append("ffn_divide" if a <= u < b else "ffn_non_divide")
            elif li == 23 and u in cancel:
                cls.append("ffn_anchor_cancel")
            elif bool(spl[u]):
                cls.append("ffn_phase_spline")
            elif float(gmax[u]) >= 2.0 ** 16:
                cls.append("ffn_high_gain")
            else:
                cls.append("ffn_bounded_gain")
        unit_class[li] = cls
    out = []
    for it in sup.items:
        name, idx = it["name"], it["idx"]
        p = it["p"]
        masks = {}
        if "norm" in name:
            masks["norm_gamma"] = torch.ones(it["n"], dtype=torch.bool)
        elif "embed" in name or "lm_head" in name:
            cols = idx % p.shape[1]
            a = torch.zeros(it["n"], dtype=torch.bool)
            for c in anchors:
                a |= cols == c
            masks["embed_anchor_cols"] = a
            masks["embed_payload"] = ~a
        elif ".mlp." in name:
            li = it["layer"]
            if "down_proj" in name:
                units = (idx % p.shape[1]).tolist()
            else:
                units = (idx // p.shape[1]).tolist()
            lab = [unit_class[li][u] for u in units]
            for c in set(lab):
                masks[c] = torch.tensor([x == c for x in lab], dtype=torch.bool)
        elif "q_proj" in name or "k_proj" in name:
            masks["attn_qk"] = torch.ones(it["n"], dtype=torch.bool)
        elif "v_proj" in name or "o_proj" in name:
            masks["attn_vo"] = torch.ones(it["n"], dtype=torch.bool)
        else:
            masks["other"] = torch.ones(it["n"], dtype=torch.bool)
        out.append(masks)
    return out


@torch.no_grad()
def perturb_masked(sup, frac, seed, masks, cls):
    """A5's ulp perturbation (same RNG draw order) restricted to elements of class
    ``cls`` (None = all)."""
    g = torch.Generator(device=sup.device).manual_seed(int(seed))
    for it, mk in zip(sup.items, masks):
        noise = torch.randn(it["n"], generator=g, device=sup.device, dtype=it["w0"].dtype)
        pick = torch.rand(it["n"], generator=g, device=sup.device) < frac
        if cls is not None:
            sel = mk.get(cls)
            if sel is None:
                continue
            pick &= sel
        toward = torch.where(noise >= 0, torch.full_like(it["w0"], float("inf")),
                             torch.full_like(it["w0"], float("-inf")))
        it["p"].data.view(-1)[it["idx"]] = torch.where(
            pick, torch.nextafter(it["w0"], toward), it["w0"])
    if sup.on_change:
        sup.on_change()


def stage_mech(vm, sup, fast, args, res):
    masks = mechanism_masks(vm, sup, split=args.mech_split)
    counts = defaultdict(int)
    for mk in masks:
        for c, v in mk.items():
            counts[c] += int(v.sum())
    out = res.setdefault("mech_ulp", dict(class_nnz=dict(counts)))
    out["class_nnz"] = dict(counts)
    print("mechanism classes:", dict(counts))
    for frac in args.mech_fracs:
        o = out.setdefault(f"{frac:g}", {})
        for c in sorted(counts):
            if args.mech_classes and c not in args.mech_classes:
                continue
            if c in o:
                continue
            passes, moved, failed = [], [], []
            for seed in range(args.attrib_seeds):
                perturb_masked(sup, frac, seed, masks, c)
                moved.append(sup.count_changed())
                ok, fb, _ = fast(vm)
                sup.restore()
                passes.append(sum(ok.values()))
                failed.append({k: fb.get(k) for k, v in sorted(ok.items()) if not v})
            o[c] = dict(nnz=counts[c], weights_moved=moved, passed=passes, failed=failed,
                        mean_pass=sum(passes) / len(passes))
            print(f"  [mech ulp frac={frac:g}] {c:20s} nnz {counts[c]:7d} moved {moved} "
                  f"-> {passes}/34")
            A5.save_json(args.report, res)
    assert sup.check_restored()


# --------------------------------------------------------------------------- #
#  recovery: AdamW (wd=0) in relative coordinates on the hinge margin loss      #
# --------------------------------------------------------------------------- #
def stage_recover(vm, sup, ex, fast, args, res):
    key = f"recover_{args.mode}_{args.rec_sigma:g}_s{args.rec_seed}_lr{args.lr:g}"
    out = res.setdefault(key, {})
    ge = A5.GradExec(vm.model, sup, ex)
    batches = A5.tf_batches(args.tf_batch)
    t = time.time()
    st0, _ = A5.tf_loss_and_grad(vm, ge, batches, m=0.0, need_grad=False)
    assert st0["wrong"] == 0, st0
    m = 0.5 * st0["min_margin"]
    out["w0"] = dict(st0, hinge_margin_m=m, seconds=time.time() - t)
    print(f"  W0 TF: {st0['positions']} positions, min margin {st0['min_margin']:.4g} "
          f"-> m = {m:.4g}")
    if args.mode == "ulp":
        perturb_masked(sup, args.rec_sigma, args.rec_seed,
                       [dict() for _ in sup.items], None)
    else:
        sup.perturb(args.rec_sigma, args.rec_seed, mode=args.mode)
    ex.enable()
    ok, _, _ = fast(vm)
    ex.disable()
    out["perturbation"] = dict(mode=args.mode, sigma=args.rec_sigma, seed=args.rec_seed,
                               weights_changed=sup.count_changed(), gate=sum(ok.values()))
    print(f"  perturbed: {out['perturbation']}")
    A5.save_json(args.report, res)
    wp = [it["p"].data.view(-1)[it["idx"]].clone() for it in sup.items]
    theta = [torch.zeros_like(w) for w in wp]
    mom = [torch.zeros_like(w) for w in wp]
    vel = [torch.zeros_like(w) for w in wp]
    b1, b2, eps = 0.9, 0.999, 1e-12
    log = []
    gate_now = sum(ok.values())
    for step in range(args.rec_steps + 1):
        t = time.time()
        st, grads = A5.tf_loss_and_grad(vm, ge, batches, m=m, need_grad=True)
        row = dict(step=step, loss=st["loss"], wrong=st["wrong"],
                   below_margin=st["below_margin"], min_margin=st["min_margin"],
                   nonfinite_logits=st["nonfinite_logits"],
                   weights_differing_from_w0=sup.count_changed())
        gcat_ok = all(bool(torch.isfinite(g).all()) for g in grads)
        row["grad_finite"] = gcat_ok
        if st["wrong"] == 0 or step == args.rec_steps or step % args.rec_gate_every == 0:
            ex.enable()
            okg, _, _ = fast(vm)
            ex.disable()
            gate_now = sum(okg.values())
            row["gate"] = gate_now
        row["seconds"] = time.time() - t
        log.append(row)
        out["log"] = log
        A5.save_json(args.report, res)
        print(f"  step {step}: loss {st['loss']:.4g} wrong {st['wrong']} below-m "
              f"{st['below_margin']} min-margin {st['min_margin']:.4g} grad-finite {gcat_ok}"
              f" | gate {row.get('gate')} ({row['seconds']:.0f}s)")
        if row.get("gate") == fast.n and st["wrong"] == 0:
            break
        if step == args.rec_steps or not gcat_ok:
            break
        with torch.no_grad():
            k = step + 1
            for i, (it, g) in enumerate(zip(sup.items, grads)):
                gt = (g * it["p"].data.view(-1)[it["idx"]]).double().float()  # d/d theta
                mom[i].mul_(b1).add_(gt, alpha=1 - b1)
                vel[i].mul_(b2).addcmul_(gt, gt, value=1 - b2)
                mh = mom[i] / (1 - b1 ** k)
                vh = vel[i] / (1 - b2 ** k)
                theta[i] -= args.lr * mh / (vh.sqrt() + eps)
                it["p"].data.view(-1)[it["idx"]] = wp[i] * torch.exp(theta[i])
    out["final_gate"] = gate_now
    out["returned_to_all"] = bool(gate_now == fast.n)
    sup.restore()
    A5.save_json(args.report, res)


def stage_static_n(vm, sup, fast, args, res):
    """A5's static sweep for a gate of fast.n programs (same perturbation draws)."""
    out = res.setdefault(f"static_{args.mode}_{args.gate}", {})
    width = 0.0
    for sigma in A5.SIGMAS:
        rows = []
        for seed in range(args.seeds):
            sup.perturb(sigma, seed, mode=args.mode)
            changed = sup.count_changed()
            ok, fb, _ = fast(vm)
            sup.restore()
            rows.append(dict(seed=seed, passed=sum(ok.values()), weights_changed=changed,
                             failed=sorted(k for k, v in ok.items() if not v)))
            print(f"  [{args.mode} {args.gate}] sigma={sigma:g} seed={seed}: "
                  f"{rows[-1]['passed']}/{fast.n} ({changed} weights changed)")
        o = out[f"{sigma:g}"] = dict(sigma=sigma, trials=rows,
                                     mean_pass=sum(r["passed"] for r in rows) / len(rows),
                                     all_frac=sum(r["passed"] == fast.n for r in rows) / len(rows))
        print(f"  => sigma={sigma:g}: mean {o['mean_pass']:.1f}/{fast.n}, all-pass in "
              f"{o['all_frac']*100:.0f}% of seeds")
        A5.save_json(args.report, res)
        if o["mean_pass"] == 0 and args.stop_at_zero:
            break
    for sigma in A5.SIGMAS:
        o = out.get(f"{sigma:g}")
        if o and o["all_frac"] == 1.0:
            width = sigma
        else:
            break
    out["width_all_seeds"] = width
    assert sup.check_restored()
    A5.save_json(args.report, res)


def nodiv_cases():
    """A second gate with NO DIV/MOD: the 14 two-operand ALU/compare ops of the VM, each on
    two fixed 32-bit operand pairs (IMM a; PSH; IMM b; OP; HALT).  Expected AX comes from the
    reference interpreter (A.ref_steps), so the program set is the only choice made here."""
    A = A5.V.A
    P = A.isa.assemble
    pairs = [(0xDEADBEEF, 0x01234567), (0x80000001, 0x0000001F)]
    out = {}
    for op in ("ADD", "SUB", "MUL", "AND", "OR", "XOR", "SHL", "SHR",
               "EQ", "NE", "LT", "GT", "LE", "GE"):
        for i, (a, b) in enumerate(pairs):
            if op in ("SHL", "SHR"):
                b &= 31
            code = P([("IMM", a), ("PSH", 0), ("IMM", b), (op, 0), ("HALT", 0)])
            out[f"{op.lower()}_{i}"] = (code, A.ref_steps(code)[len(code) - 1]["ax"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", default="divmod34", choices=["divmod34", "nodiv28"])
    ap.add_argument("--variant", default="canonical", choices=["canonical", "bounded_decode"])
    ap.add_argument("--stage", default="static",
                    choices=["baseline", "static", "mech", "attrib", "recover", "margins"])
    ap.add_argument("--mode", default="ulp", choices=["ulp", "elementwise", "tensor_rms"])
    ap.add_argument("--sigmas", type=float, nargs="*", default=[1e-5, 1e-4, 1e-3, 1e-2])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--attrib-seeds", type=int, default=2)
    ap.add_argument("--attrib-sigmas", type=float, nargs="*", default=[1.0])
    ap.add_argument("--attrib-kinds", nargs="*", default=["family", "layer"])
    ap.add_argument("--mech-split", default="gain", choices=["gain", "divide"])
    ap.add_argument("--mech-classes", nargs="*", default=None)
    ap.add_argument("--mech-fracs", type=float, nargs="*", default=[1.0])
    ap.add_argument("--stop-at-zero", action="store_true")
    ap.add_argument("--rec-sigma", type=float, default=1e-3)
    ap.add_argument("--rec-seed", type=int, default=0)
    ap.add_argument("--rec-steps", type=int, default=20)
    ap.add_argument("--rec-gate-every", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--tf-batch", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=34)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--report", required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    res = A5.load_json(args.report)
    if args.gate == "nodiv28":
        A5.V.cases = nodiv_cases
    A5.SIGMAS = list(args.sigmas)
    t0 = time.time()
    vm, info = build(args.variant)
    sup = A5.Support(vm.model)
    cen = sup.census()
    res["build"] = dict(info, nonzero=cen["nnz"], build_seconds=time.time() - t0,
                        families={k: dict(nnz=v["nnz"], absmin=v["absmin"], absmax=v["absmax"])
                                  for k, v in cen["families"].items()})
    print(f"built {args.variant}: sha {info['sha256'][:16]}, {cen['nnz']:,} non-zero")
    ex = A5.SparseExec(vm.model, sup)
    fast = A5.FastGate(args.batch_size)
    if args.stage == "recover":
        stage_recover(vm, sup, ex, fast, args, res)
        return
    if args.stage == "margins":
        ge = A5.GradExec(vm.model, sup, ex)
        st, _ = A5.tf_loss_and_grad(vm, ge, A5.tf_batches(args.tf_batch), m=0.0,
                                    need_grad=False)
        res["w0_teacher_forced"] = st
        A5.save_json(args.report, res)
        print(st)
        return
    ex.enable()
    t = time.time()
    ok, fb, nfw = fast(vm)
    res["baseline"] = dict(passed=sum(ok.values()), n=len(ok), seconds=time.time() - t,
                           forwards=nfw, first_bad=fb)
    print(f"baseline gate: {sum(ok.values())}/34 ({time.time()-t:.0f}s)")
    A5.save_json(args.report, res)
    if args.stage == "baseline":
        return
    assert sum(ok.values()) == fast.n
    if args.stage == "static" and fast.n != 34:
        stage_static_n(vm, sup, fast, args, res)
    elif args.stage == "static":
        A5.stage_static(vm, sup, fast, args, res)
    elif args.stage == "mech":
        stage_mech(vm, sup, fast, args, res)
    elif args.stage == "attrib":
        A5.stage_attrib(vm, sup, fast, args, res)
    A5.save_json(args.report, res)


if __name__ == "__main__":
    main()
