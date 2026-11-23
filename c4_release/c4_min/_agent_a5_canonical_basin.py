"""Checklist A5: stability of the ACTUAL canonical 0.5B weights (forward-only first).

Model: ``autonomous_qwen05b_divmod_endpark.build()`` — a stock Qwen2.5-0.5B-config
``Qwen2ForCausalLM`` (494M parameters, ~423K non-zero) that runs the c4 VM through the
plain autoregressive loop.  NOTE: this construction was NOT built from the #910 bounded
softmax-LUT primitives (it uses saturated gates, large-gain attention selects, RoPE
phase tricks); a narrow basin is therefore the EXPECTED result and not a failure of the
bounded-LUT method — this script measures how narrow.

Gate: the 34-program divmod gate of ``validate_divmod_integrated.py`` (the same
``run_batch`` — token-only input, no masks, each sequence feeds its own argmax; a
program passes iff its whole emitted stream equals the reference frames + HALT).

Measurements
  static   : perturb ONLY the non-zero weights, noise = sigma * s_T * N(0,1) with s_T
             the RMS of tensor T's non-zero entries (zeros stay exactly zero, so the
             sparsity pattern is untouched); sigma grid 1e-5 .. 1e-2, several seeds;
             report the fraction of the 34 programs that stay byte-exact.
  attrib   : at the breaking sigma, perturb ONE tensor family / ONE layer at a time.
  elem     : secondary noise model, multiplicative per weight (w * (1 + sigma * N)).
  recover  : (optional, ``--recover``) margin loss on teacher-forced reference frames,
             gradient restricted to the non-zero support, from just outside the basin.

Sparse handling: the model itself is the stock dense module (that is the artifact under
test); perturbation/restoration touch only the ~423K supported entries by flat index —
no dense copy of the weights is ever made.

Run:  cd c4_release && PYTHONHASHSEED=0 python c4_min/_agent_a5_canonical_basin.py \
          --device cuda:0 --stage static
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import re
import sys
import time
from collections import defaultdict

import torch

print = functools.partial(print, flush=True)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from c4_min import autonomous_qwen05b_divmod_endpark as E  # noqa: E402
from c4_min import validate_divmod_integrated as V  # noqa: E402

V.G.A = V.A
SIGMAS = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]


# --------------------------------------------------------------------------- #
#  gate                                                                         #
# --------------------------------------------------------------------------- #
def gate_groups(batch_size):
    groups = defaultdict(list)
    for name, (code, want) in V.cases().items():
        groups[len(code)].append((name, (code, {len(code) - 1: want})))
    out = []
    for g in groups.values():
        for i in range(0, len(g), batch_size):
            out.append(g[i:i + batch_size])
    return out


@torch.inference_mode()
def run_gate(vm, batches):
    ok = {}
    first_bad = {}
    for b in batches:
        res, _ = V.run_batch(vm, b)
        for name, r in res.items():
            ok[name] = bool(r["ok"])
            if not r["ok"]:
                fb = r.get("first_bad", {})
                first_bad[name] = (fb.get("step"), fb.get("offset"))
    return ok, first_bad


class FastGate:
    """Same contract as ``V.run_batch`` (token-only ``input_ids`` + ``past_key_values``
    + ``use_cache``; no masks; each sequence feeds its OWN argmax), with one harness
    optimisation: a sequence whose emitted stream has already diverged from the
    reference is dropped from the batch (its verdict is final — byte-exact means the
    whole stream), and the run stops when none is left.  The reference streams are
    computed once up front and are used ONLY for the verdict / drop decision, never fed
    to the model.  Verdicts are cross-checked against ``V.run_batch`` in main()."""

    def __init__(self, batch_size):
        A, G = V.A, V.G
        groups = defaultdict(list)
        for name, (code, want) in V.cases().items():
            trace = A.ref_steps(code)
            assert trace[len(code) - 1]["ax"] == want, name
            expected = sum((G.frame_tokens(st) for st in trace), []) + [A.T_HALT]
            groups[len(code)].append((name, A.build_prompt(code), expected))
        self.batches = []
        for g in groups.values():
            for i in range(0, len(g), batch_size):
                self.batches.append(g[i:i + batch_size])
        self.n = sum(len(b) for b in self.batches)

    @torch.inference_mode()
    def __call__(self, vm):
        from transformers import DynamicCache
        device = next(vm.model.parameters()).device
        ok, first_bad, forwards = {}, {}, 0
        for batch in self.batches:
            names = [b[0] for b in batch]
            expected = [b[2] for b in batch]
            assert len({len(b[1]) for b in batch}) == 1
            assert len({len(e) for e in expected}) == 1
            alive = list(range(len(batch)))
            ids = torch.tensor([b[1] for b in batch], device=device, dtype=torch.long)
            cache = DynamicCache()
            for t in range(len(expected[0])):
                out = vm.model(input_ids=ids, past_key_values=cache, use_cache=True)
                forwards += 1
                nxt = out.logits[:, -1].argmax(dim=-1)
                vals = nxt.tolist()
                keep = []
                for row, (i, v) in enumerate(zip(alive, vals)):
                    if v == expected[i][t]:
                        keep.append(row)
                    else:
                        ok[names[i]] = False
                        first_bad[names[i]] = divmod(t, V.A.FRAME)
                if not keep:
                    alive = []
                    break
                if len(keep) != len(alive):
                    sel = torch.tensor(keep, device=device)
                    cache.batch_select_indices(sel)
                    nxt = nxt[sel]
                    alive = [alive[r] for r in keep]
                ids = nxt.view(-1, 1)
            for i in alive:
                ok[names[i]] = True
        return ok, first_bad, forwards


# --------------------------------------------------------------------------- #
#  non-zero support                                                             #
# --------------------------------------------------------------------------- #
class Support:
    def __init__(self, model):
        self.items = []
        seen = set()
        for name, p in model.named_parameters():
            if id(p) in seen or p.data_ptr() in seen:
                continue
            seen.add(id(p))
            seen.add(p.data_ptr())
            flat = p.data.view(-1)
            idx = torch.nonzero(flat, as_tuple=False).view(-1)
            if idx.numel() == 0:
                continue
            w0 = flat[idx].clone()
            m = re.match(r"model\.layers\.(\d+)\.(.*)", name)
            if m:
                layer = int(m.group(1))
                fam = m.group(2).replace("self_attn.", "").replace("mlp.", "")
            else:
                layer = -1 if "embed" in name or "lm_head" in name else 99
                fam = ("embed(tied lm_head)" if "embed" in name or "lm_head" in name
                       else name.replace("model.", "final_"))
            self.items.append(dict(name=name, p=p, idx=idx, w0=w0, layer=layer, fam=fam,
                                   rms=float(w0.double().pow(2).mean().sqrt()),
                                   absmax=float(w0.abs().max()),
                                   absmin=float(w0.abs().min()), n=int(idx.numel()),
                                   size=int(flat.numel())))
        self.device = self.items[0]["p"].device
        self.on_change = None

    def census(self):
        fam = defaultdict(lambda: dict(nnz=0, size=0, tensors=0, absmax=0.0,
                                       absmin=float("inf")))
        for it in self.items:
            f = fam[it["fam"]]
            f["nnz"] += it["n"]; f["size"] += it["size"]; f["tensors"] += 1
            f["absmax"] = max(f["absmax"], it["absmax"])
            f["absmin"] = min(f["absmin"], it["absmin"])
        lay = defaultdict(int)
        for it in self.items:
            lay[it["layer"]] += it["n"]
        return dict(nnz=sum(i["n"] for i in self.items),
                    supported_tensor_size=sum(i["size"] for i in self.items),
                    families=dict(fam), layer_nnz=dict(sorted(lay.items())))

    @torch.no_grad()
    def perturb(self, sigma, seed, select=None, mode="tensor_rms"):
        g = torch.Generator(device=self.device).manual_seed(int(seed))
        for it in self.items:
            # draw for every tensor so a family-restricted run uses the SAME noise the
            # all-tensor run applied to that family
            noise = torch.randn(it["n"], generator=g, device=self.device,
                                dtype=it["w0"].dtype)
            if select is not None and not select(it):
                continue
            if mode == "tensor_rms":
                new = it["w0"] + sigma * it["rms"] * noise
            elif mode == "ulp":
                # move a random FRACTION ``sigma`` of the non-zero weights by exactly
                # one float32 ulp, in a random direction; the rest stay bit-identical
                pick = torch.rand(it["n"], generator=g, device=self.device) < sigma
                toward = torch.where(noise >= 0, torch.full_like(it["w0"], float("inf")),
                                     torch.full_like(it["w0"], float("-inf")))
                new = torch.where(pick, torch.nextafter(it["w0"], toward), it["w0"])
            else:
                new = it["w0"] * (1.0 + sigma * noise)
            it["p"].data.view(-1)[it["idx"]] = new
        if self.on_change:
            self.on_change()

    @torch.no_grad()
    def restore(self):
        for it in self.items:
            it["p"].data.view(-1)[it["idx"]] = it["w0"]
        if self.on_change:
            self.on_change()

    @torch.no_grad()
    def count_changed(self):
        return int(sum(int((it["p"].data.view(-1)[it["idx"]] != it["w0"]).sum())
                       for it in self.items))

    @torch.no_grad()
    def check_restored(self):
        return all(bool((it["p"].data.view(-1)[it["idx"]] == it["w0"]).all())
                   for it in self.items)


class SparseExec:
    """Execute the SAME stock module with every nn.Linear applied through a CSR view
    of its weight (99.8% of the entries are exact zeros).  Nothing about the model
    changes — parameters stay the dense tensors of the stock Qwen2ForCausalLM; each
    Linear's forward is swapped for ``csr @ x`` built from the current values at the
    non-zero support.  ``sync()`` re-gathers the values after a perturbation.  The dense
    stock forward is restored by ``disable()``; equality of verdicts/logits between the
    two executions is checked in the ``crosscheck`` stage."""

    def __init__(self, model, sup):
        by_ptr = {it["p"].data_ptr(): it for it in sup.items}
        self.mods = []
        for name, mod in model.named_modules():
            if isinstance(mod, torch.nn.Linear):
                out_f, in_f = mod.weight.shape
                it = by_ptr.get(mod.weight.data_ptr())
                if it is None:
                    self.mods.append((mod, None, None, None, out_f, in_f))
                    continue
                rows = it["idx"] // in_f
                cols = it["idx"] % in_f
                counts = torch.bincount(rows, minlength=out_f)
                crow = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
                self.mods.append((mod, it, crow, cols, out_f, in_f))
        self.enabled = False
        sup.on_change = self.sync

    def sync(self):
        if not self.enabled:
            return
        for mod, it, crow, cols, out_f, in_f in self.mods:
            if it is None:
                mod._a5_csr = None
            else:
                vals = mod.weight.data.view(-1)[it["idx"]]
                mod._a5_csr = torch.sparse_csr_tensor(crow, cols, vals,
                                                      size=(out_f, in_f))

    def enable(self):
        self.enabled = True
        self.sync()
        for mod, it, crow, cols, out_f, in_f in self.mods:
            def fwd(x, mod=mod, out_f=out_f):
                sh = x.shape
                x2 = x.reshape(-1, sh[-1])
                if mod._a5_csr is None:
                    y = x2.new_zeros(x2.shape[0], out_f)
                else:
                    y = (mod._a5_csr @ x2.T).T
                if mod.bias is not None:
                    y = y + mod.bias
                return y.reshape(*sh[:-1], out_f)
            mod.forward = fwd

    def disable(self):
        self.enabled = False
        for mod, *_ in self.mods:
            if "forward" in mod.__dict__:
                del mod.__dict__["forward"]


@torch.inference_mode()
def teacher_forced_logits(vm, entries):
    """One forward over prompt + reference stream for equal-length programs; returns
    the logits at every position that predicts an emitted token."""
    A, G = V.A, V.G
    seqs, n_prompt = [], None
    for name, (code, _) in entries:
        prompt = A.build_prompt(code)
        stream = sum((G.frame_tokens(st) for st in A.ref_steps(code)), []) + [A.T_HALT]
        seqs.append(prompt + stream[:-1])
        n_prompt = len(prompt)
    device = next(vm.model.parameters()).device
    ids = torch.tensor(seqs, device=device, dtype=torch.long)
    out = vm.model(input_ids=ids, use_cache=False)
    return out.logits[:, n_prompt - 1:].float()


def stage_crosscheck(vm, sup, ex, args, res):
    """Dense stock forward vs sparse execution: identical argmax at every predicted
    position, at W0 and under perturbed weights (both noise models)."""
    entries = []
    for name, (code, want) in V.cases().items():
        if len(code) == 5 and len(entries) < args.crosscheck_programs:
            entries.append((name, (code, want)))
    rows = []
    for mode, sigma, seed in [(None, 0.0, 0), ("elementwise", 1e-4, 0),
                              ("elementwise", 1e-3, 1), ("elementwise", 1e-2, 2),
                              ("tensor_rms", 1e-5, 0), ("tensor_rms", 1e-3, 1)]:
        if mode:
            sup.perturb(sigma, seed, mode=mode)
        ex.disable()
        t = time.time()
        ld = teacher_forced_logits(vm, entries)
        td = time.time() - t
        ex.enable()
        t = time.time()
        ls = teacher_forced_logits(vm, entries)
        ts = time.time() - t
        sup.restore()
        fin = torch.isfinite(ld) & torch.isfinite(ls)
        same = bool((ld.argmax(-1) == ls.argmax(-1)).all())
        rel = float(((ld - ls).abs()[fin] / (ld.abs()[fin] + 1.0)).max()) if fin.any() \
            else float("nan")
        rows.append(dict(mode=mode or "W0", sigma=sigma, seed=seed, positions=int(
            ld.shape[0] * ld.shape[1]), argmax_identical=same, max_rel_logit_diff=rel,
            nonfinite_dense=int((~torch.isfinite(ld)).sum()),
            nonfinite_sparse=int((~torch.isfinite(ls)).sum()),
            dense_seconds=td, sparse_seconds=ts))
        print(f"  crosscheck {mode or 'W0'} sigma={sigma:g}: argmax identical={same} over "
              f"{rows[-1]['positions']} positions, max rel logit diff {rel:.2e} "
              f"(dense {td:.1f}s, sparse {ts:.1f}s)")
    res["sparse_vs_dense"] = rows
    save_json(args.report, res)
    assert all(r["argmax_identical"] for r in rows), "sparse execution != dense"


# --------------------------------------------------------------------------- #
#  stages                                                                       #
# --------------------------------------------------------------------------- #
def load_json(path):
    return json.load(open(path)) if os.path.exists(path) else {}


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=str)
    os.replace(tmp, path)


def stage_static(vm, sup, batches, args, res):
    key = f"static_{args.mode}"
    out = res.setdefault(key, {})
    for sigma in SIGMAS:
        rows = []
        for seed in range(args.seeds):
            sup.perturb(sigma, seed, mode=args.mode)
            changed = sup.count_changed()
            t = time.time()
            ok, fb, nfw = batches(vm)
            sup.restore()
            n = sum(ok.values())
            rows.append(dict(seed=seed, passed=n, failed=sorted(k for k, v in ok.items()
                                                                 if not v),
                             first_bad=fb, forwards=nfw, weights_changed=changed,
                             seconds=time.time() - t))
            print(f"  [{args.mode}] sigma={sigma:g} seed={seed}: {n}/34 byte-exact "
                  f"({changed} weights changed bitwise; {time.time()-t:.0f}s)")
        out[f"{sigma:g}"] = dict(
            sigma=sigma, trials=rows,
            mean_pass=sum(r["passed"] for r in rows) / len(rows),
            min_pass=min(r["passed"] for r in rows),
            all34_frac=sum(r["passed"] == 34 for r in rows) / len(rows))
        save_json(args.report, res)
        print(f"  => sigma={sigma:g}: mean {out[f'{sigma:g}']['mean_pass']:.1f}/34, "
              f"min {out[f'{sigma:g}']['min_pass']}, 34/34 in "
              f"{out[f'{sigma:g}']['all34_frac']*100:.0f}% of seeds")
        if out[f"{sigma:g}"]["mean_pass"] == 0 and args.stop_at_zero:
            break
    width = 0.0
    for sigma in SIGMAS:
        o = out.get(f"{sigma:g}")
        if o and o["all34_frac"] == 1.0:
            width = sigma
        else:
            break
    out["width_all_seeds_34"] = width
    assert sup.check_restored()
    save_json(args.report, res)
    print(f"  STATIC BASIN ({args.mode}): largest sigma with 34/34 in every seed = "
          f"{width:g}")


def stage_attrib(vm, sup, batches, args, res):
    out = res.setdefault(f"attrib_{args.mode}", {})
    fams = sorted({it["fam"] for it in sup.items})
    layers = sorted({it["layer"] for it in sup.items})
    for sigma in args.attrib_sigmas:
        o = out.setdefault(f"{sigma:g}", dict(sigma=sigma, family={}, layer={}))
        for kind, keys in (("family", fams), ("layer", layers)):
            if kind not in args.attrib_kinds:
                continue
            for k in keys:
                if str(k) in o[kind]:
                    continue
                sel = (lambda it, k=k: it["fam"] == k) if kind == "family" else \
                      (lambda it, k=k: it["layer"] == k)
                nnz = sum(it["n"] for it in sup.items if sel(it))
                passes = []
                for seed in range(args.attrib_seeds):
                    sup.perturb(sigma, seed, select=sel, mode=args.mode)
                    ok, _, _ = batches(vm)
                    sup.restore()
                    passes.append(sum(ok.values()))
                o[kind][str(k)] = dict(nnz=nnz, passed=passes,
                                       mean_pass=sum(passes) / len(passes))
                print(f"  [attrib {args.mode} sigma={sigma:g}] {kind} {k}: "
                      f"{passes} /34  (nnz {nnz})")
                save_json(args.report, res)
    assert sup.check_restored()


# --------------------------------------------------------------------------- #
#  recovery probe: teacher-forced margin loss, gradient on the non-zero support #
# --------------------------------------------------------------------------- #
class _CsrLinear(torch.autograd.Function):
    """y = (CSR(values) @ x^T)^T with the SAME csr-matmul the gate execution uses (so the
    differentiable forward is numerically the forward that is being gated), and explicit
    gradients for both the dense input and the supported values."""

    @staticmethod
    def forward(ctx, x2, values, crow, cols, rows, out_f, in_f):
        csr = torch.sparse_csr_tensor(crow, cols, values.detach(), size=(out_f, in_f))
        ctx.save_for_backward(x2, values)
        ctx.meta = (crow, cols, rows, out_f, in_f)
        return (csr @ x2.T).T

    @staticmethod
    def backward(ctx, gy):
        x2, values = ctx.saved_tensors
        crow, cols, rows, out_f, in_f = ctx.meta
        gx = gv = None
        if ctx.needs_input_grad[0]:
            # W^T gy : transpose via COO (order-insensitive use: this is a gradient)
            wt = torch.sparse_coo_tensor(torch.stack([cols, rows]), values.detach(),
                                         (in_f, out_f))
            gx = torch.sparse.mm(wt, gy.T).T
        if ctx.needs_input_grad[1]:
            gv = torch.empty_like(values)
            gyt, xt = gy.T.contiguous(), x2.T.contiguous()
            step = max(1, (64 << 20) // max(1, gy.shape[0]))
            for i in range(0, values.numel(), step):
                sl = slice(i, i + step)
                gv[sl] = (gyt[rows[sl]] * xt[cols[sl]]).sum(1)
        return gx, gv, None, None, None, None, None


class GradExec:
    """Differentiable execution of the same module: every supported nn.Linear runs as
    ``sparse_coo(indices, leaf_values) @ x`` with ``leaf_values`` a fresh leaf holding
    the CURRENT values at the non-zero support, so autograd returns d loss / d value
    for exactly the supported entries (zeros are not parameters here).  Dense small
    tensors (norm weights, biases) and the embedding lookup use their own .grad,
    gathered at the support."""

    def __init__(self, model, sup, ex):
        self.model, self.sup, self.ex = model, sup, ex
        self.by_ptr = {it["p"].data_ptr(): it for it in sup.items}
        self.linear_ptrs = set()
        self.info = []
        for mod, it, crow, cols, out_f, in_f in ex.mods:
            if it is None:
                continue
            rows = it["idx"] // in_f
            self.info.append((mod, it, (crow, cols, rows), out_f, in_f))
            self.linear_ptrs.add(it["p"].data_ptr())
        self.coo = False            # True: plain COO autograd path (order-check only)

    def enable(self):
        self.ex.disable()
        for it in self.sup.items:
            it["leaf"] = it["p"].data.view(-1)[it["idx"]].clone().requires_grad_(True)
            it["p"].requires_grad_(it["p"].data_ptr() not in self.linear_ptrs
                                   or "embed" in it["name"])
            it["p"].grad = None
        for mod, it, ind, out_f, in_f in self.info:
            def fwd(x, mod=mod, it=it, ind=ind, out_f=out_f, in_f=in_f):
                sh = x.shape
                x2 = x.reshape(-1, sh[-1])
                crow, cols, rows = ind
                if self.coo:
                    S = torch.sparse_coo_tensor(torch.stack([rows, cols]), it["leaf"],
                                                (out_f, in_f))
                    y = torch.sparse.mm(S, x2.T).T
                else:
                    y = _CsrLinear.apply(x2, it["leaf"], crow, cols, rows, out_f, in_f)
                if mod.bias is not None:
                    y = y + mod.bias
                return y.reshape(*sh[:-1], out_f)
            mod.forward = fwd
        for mod, it, crow, cols, out_f, in_f in self.ex.mods:
            if it is None:
                mod.forward = (lambda x, mod=mod, out_f=out_f:
                               x.new_zeros(*x.shape[:-1], out_f)
                               + (mod.bias if mod.bias is not None else 0.0))

    def disable(self):
        for mod, *_ in self.ex.mods:
            if "forward" in mod.__dict__:
                del mod.__dict__["forward"]
        for it in self.sup.items:
            it["p"].requires_grad_(False)
            it["p"].grad = None
            it.pop("leaf", None)

    def collect(self):
        """Per-support-item gradient vectors (after backward calls accumulated)."""
        out = []
        for it in self.sup.items:
            g = torch.zeros_like(it["w0"])
            if it["leaf"].grad is not None:
                g = g + it["leaf"].grad
            if it["p"].grad is not None:
                g = g + it["p"].grad.view(-1)[it["idx"]]
            out.append(g)
        return out


def tf_batches(tf_batch):
    A, G = V.A, V.G
    groups = defaultdict(list)
    for name, (code, want) in V.cases().items():
        prompt = A.build_prompt(code)
        stream = sum((G.frame_tokens(st) for st in A.ref_steps(code)), []) + [A.T_HALT]
        groups[len(code)].append((name, prompt, stream))
    out = []
    for g in groups.values():
        for i in range(0, len(g), tf_batch):
            out.append(g[i:i + tf_batch])
    return out


def tf_loss_and_grad(vm, ge, batches, m, need_grad=True):
    """Hinge margin loss over every predicted position of every gate program
    (teacher-forced reference frames).  Returns stats (+ support gradients)."""
    n_pos = sum(len(b) * len(b[0][2]) for b in batches)
    stats = dict(loss=0.0, positions=n_pos, wrong=0, below_margin=0,
                 min_margin=float("inf"), nonfinite_logits=0)
    ge.enable()
    for b in batches:
        n_prompt = len(b[0][1])
        ids = torch.tensor([x[1] + x[2][:-1] for x in b], dtype=torch.long)
        tgt = torch.tensor([x[2] for x in b], dtype=torch.long)
        with torch.set_grad_enabled(need_grad):
            lg = vm.model(input_ids=ids, use_cache=False).logits[:, n_prompt - 1:]
            stats["nonfinite_logits"] += int((~torch.isfinite(lg)).sum())
            cor = lg.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            wrong = lg.masked_fill(
                torch.nn.functional.one_hot(tgt, lg.shape[-1]).bool(), float("-inf"))
            mg = cor - wrong.max(-1).values
            loss = torch.clamp(m - mg, min=0.0).sum() / n_pos
            if need_grad and loss.requires_grad:
                loss.backward()
        stats["loss"] += float(loss)
        stats["wrong"] += int((mg <= 0).sum())
        stats["below_margin"] += int((mg < m).sum())
        stats["min_margin"] = min(stats["min_margin"], float(mg.min()))
        del lg, wrong, mg, cor, loss
    grads = ge.collect() if need_grad else None
    ge.disable()
    return stats, grads


def stage_recover(vm, sup, ex, fast, args, res):
    out = res.setdefault("recover", {})
    ge = GradExec(vm.model, sup, ex)
    batches = tf_batches(args.tf_batch)
    # W0: the margin scale of the unperturbed model
    t = time.time()
    ge.coo = True
    st_coo, _ = tf_loss_and_grad(vm, ge, batches, m=0.0, need_grad=False)
    ge.coo = False
    out["w0_coo_summation_order"] = st_coo
    print(f"  W0 teacher-forced, SAME weights applied by COO sparse-mm (a different but "
          f"mathematically equivalent summation order): wrong {st_coo['wrong']} of "
          f"{st_coo['positions']} positions, min margin {st_coo['min_margin']:.4g}")
    st0, _ = tf_loss_and_grad(vm, ge, batches, m=0.0, need_grad=False)
    assert st0["wrong"] == 0, "CSR teacher-forced forward is not exact at W0"
    m = 0.5 * st0["min_margin"]
    out["w0"] = dict(st0, hinge_margin_m=m, seconds=time.time() - t)
    print(f"  W0 teacher-forced: {st0['positions']} positions, wrong {st0['wrong']}, "
          f"min margin {st0['min_margin']:.4g} -> hinge m = {m:.4g} "
          f"({time.time()-t:.0f}s)")
    save_json(args.report, res)
    # perturbation just outside the static basin
    sup.perturb(args.rec_sigma, args.rec_seed, mode=args.mode)
    n_changed0 = sup.count_changed()
    ex.enable()
    ok, _, _ = fast(vm)
    ex.disable()
    print(f"  perturbed ({args.mode} sigma={args.rec_sigma:g} seed={args.rec_seed}): "
          f"{n_changed0} weights changed, gate {sum(ok.values())}/34")
    log = []
    out["perturbation"] = dict(mode=args.mode, sigma=args.rec_sigma, seed=args.rec_seed,
                               weights_changed=n_changed0, gate=sum(ok.values()))
    k = args.rec_k
    prev = None
    for step in range(args.rec_steps + 1):
        t = time.time()
        st, grads = tf_loss_and_grad(vm, ge, batches, m=m, need_grad=True)
        gcat = torch.cat([g.double() for g in grads])
        finite = bool(torch.isfinite(gcat).all())
        row = dict(step=step, **st, grad_finite=finite,
                   grad_nonfinite=int((~torch.isfinite(gcat)).sum()),
                   grad_nonzero=int((gcat != 0).sum()),
                   grad_norm=float(torch.nan_to_num(gcat, posinf=0, neginf=0).norm()),
                   weights_differing_from_w0=sup.count_changed(), k=k,
                   seconds=time.time() - t)
        gate_now = None
        if st["wrong"] == 0 or step == args.rec_steps or step % args.rec_gate_every == 0:
            ex.enable()
            okg, _, _ = fast(vm)
            ex.disable()
            gate_now = sum(okg.values())
            row["gate"] = gate_now
        log.append(row)
        print(f"  step {step}: loss {st['loss']:.4g} wrong {st['wrong']} below-m "
              f"{st['below_margin']} min-margin {st['min_margin']:.4g} | grad finite="
              f"{finite} nonzero {row['grad_nonzero']} norm {row['grad_norm']:.3g} | "
              f"differs-from-W0 {row['weights_differing_from_w0']} | gate {gate_now} "
              f"({time.time()-t:.0f}s)")
        out["log"] = log
        save_json(args.report, res)
        if gate_now == 34 or step == args.rec_steps:
            break
        if not finite or row["grad_nonzero"] == 0:
            out["stopped"] = "gradient non-finite or identically zero"
            break
        # ulp-resolution greedy coordinate descent: move the k supported weights with
        # the largest first-order gain |g| * ulp(w) by exactly one ulp against the grad
        scores, moves = [], []
        for it, g in zip(sup.items, grads):
            cur = it["p"].data.view(-1)[it["idx"]]
            ulp = (torch.nextafter(cur.abs(), torch.full_like(cur, float("inf")))
                   - cur.abs())
            scores.append((g.abs() * ulp).double())
        allsc = torch.cat(scores)
        kk = min(k, int((allsc > 0).sum()))
        thr = torch.topk(allsc, kk).values[-1] if kk > 0 else float("inf")
        moved = 0
        with torch.no_grad():
            for it, g, sc in zip(sup.items, grads, scores):
                pick = (sc >= thr) & (sc > 0)
                if not bool(pick.any()):
                    continue
                cur = it["p"].data.view(-1)[it["idx"]]
                toward = torch.where(g > 0, torch.full_like(cur, float("-inf")),
                                     torch.full_like(cur, float("inf")))
                it["p"].data.view(-1)[it["idx"]] = torch.where(
                    pick, torch.nextafter(cur, toward), cur)
                moved += int(pick.sum())
        row["moved"] = moved
    out["final_gate"] = log[-1].get("gate")
    out["returned_to_34"] = bool(log[-1].get("gate") == 34)
    sup.restore()
    save_json(args.report, res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--stage", default="static",
                    choices=["baseline", "static", "attrib", "crosscheck", "recover"])
    ap.add_argument("--exec", default="sparse", choices=["sparse", "dense"],
                    help="sparse: CSR view of each Linear (CPU-cheap); dense: the "
                         "unmodified stock forward (what the CUDA gate runs)")
    ap.add_argument("--tf-batch", type=int, default=4)
    ap.add_argument("--rec-sigma", type=float, default=1e-3)
    ap.add_argument("--rec-seed", type=int, default=0)
    ap.add_argument("--rec-steps", type=int, default=20)
    ap.add_argument("--rec-k", type=int, default=64)
    ap.add_argument("--rec-gate-every", type=int, default=5)
    ap.add_argument("--mode", default="tensor_rms",
                    choices=["tensor_rms", "elementwise", "ulp"])
    ap.add_argument("--attrib-kinds", nargs="*", default=["family", "layer"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--attrib-seeds", type=int, default=3)
    ap.add_argument("--attrib-sigmas", type=float, nargs="*", default=[])
    ap.add_argument("--batch-size", type=int, default=34)
    ap.add_argument("--stop-at-zero", action="store_true")
    ap.add_argument("--crosscheck-programs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--sigmas", type=float, nargs="*", default=None)
    ap.add_argument("--report", default=os.path.join(
        HERE, "_agent_a5_canonical_basin_results.json"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    res = load_json(args.report)
    global SIGMAS
    if args.sigmas:
        SIGMAS = list(args.sigmas)

    t0 = time.time()
    vm = E.build(device=args.device)
    model = vm.model
    sup = Support(model)
    batches = gate_groups(args.batch_size)
    cen = sup.census()
    n_params = sum(p.numel() for p in model.parameters())
    res["model"] = dict(
        build="c4_min/autonomous_qwen05b_divmod_endpark.py", cls=type(model).__name__,
        layers=model.config.num_hidden_layers, hidden=model.config.hidden_size,
        intermediate=model.config.intermediate_size, parameters=n_params,
        nonzero=cen["nnz"],
        tied=model.model.embed_tokens.weight.data_ptr() == model.lm_head.weight.data_ptr(),
        dtype=str(next(model.parameters()).dtype), device=args.device,
        build_seconds=time.time() - t0)
    res["census"] = cen
    print(f"built {res['model']['cls']} {n_params:,} params, {cen['nnz']:,} non-zero, "
          f"dtype {res['model']['dtype']}, {time.time()-t0:.0f}s")
    for f, c in sorted(cen["families"].items()):
        print(f"   {f:28s} nnz {c['nnz']:7d} of {c['size']:11d}  |w| in "
              f"[{c['absmin']:.3g}, {c['absmax']:.3g}]")

    ex = SparseExec(model, sup)
    fast = FastGate(args.batch_size)
    if args.stage == "crosscheck":
        # (i) the validator's own dense run_batch, (ii) FastGate dense, (iii) FastGate
        # sparse — all at W0; then dense-vs-sparse logits under perturbation.
        t = time.time()
        ok, fb = run_gate(vm, batches)
        td = time.time() - t
        print(f"validator run_batch (dense stock forward): {sum(ok.values())}/34 "
              f"({td:.0f}s)")
        ex.enable()
        t = time.time()
        ok2, _, nfw = fast(vm)
        ts = time.time() - t
        print(f"FastGate (sparse execution): {sum(ok2.values())}/34 ({ts:.0f}s, "
              f"{nfw} forwards)")
        res["baseline_crosscheck"] = dict(validator_dense_pass=sum(ok.values()),
                                          dense_seconds=td,
                                          fast_sparse_pass=sum(ok2.values()),
                                          sparse_seconds=ts, identical=(ok == ok2))
        assert ok == ok2 and sum(ok.values()) == 34
        stage_crosscheck(vm, sup, ex, args, res)
        save_json(args.report, res)
        return
    if args.stage == "recover":
        stage_recover(vm, sup, ex, fast, args, res)
        return
    if args.exec == "sparse":
        ex.enable()
    t = time.time()
    ok, fb, nfw = fast(vm)
    res["baseline"] = dict(passed=sum(ok.values()), n=len(ok), seconds=time.time() - t,
                           forwards=nfw, execution=(
                               "sparse CSR view of the stock module" if args.exec == "sparse"
                               else "dense stock forward (unmodified nn.Linear)"))
    print(f"baseline gate ({args.exec} execution): {sum(ok.values())}/{len(ok)} byte-exact "
          f"({time.time()-t:.0f}s, {nfw} forwards)")
    save_json(args.report, res)
    assert sum(ok.values()) == len(ok) == 34, "baseline gate is not 34/34"
    batches = fast

    if args.stage == "static":
        stage_static(vm, sup, batches, args, res)
    elif args.stage == "attrib":
        stage_attrib(vm, sup, batches, args, res)
    if args.device.startswith("cuda"):
        res.setdefault("cuda_peak_gib", {})[args.stage] = (
            torch.cuda.max_memory_allocated(args.device) / 2 ** 30)
    save_json(args.report, res)


if __name__ == "__main__":
    main()
