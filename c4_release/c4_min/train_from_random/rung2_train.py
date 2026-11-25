#!/usr/bin/env python3
r"""rung2_train.py — train a stock-Qwen2.5-0.5B-shaped model FROM RANDOM WEIGHTS to
emit the v2 model's 35-byte-token VM frames.  *[draft — AI-written, pending review]*

Arms
  masked    only the v2 build's non-zero positions are trainable (915,996 entries of
            494,032,768; the sparsity mask is read from the v2 sparse export, the
            VALUES are random); every other weight is held at exactly 0.
            Parametrisation w = sinh(u) per entry (as rung 1).
  unmasked  every weight trainable, stock HF init, plain parametrisation.
  proxy     unmasked, smaller depth/width (--layers/--hidden), if the full model
            does not fit next to other jobs.
Loss: cross-entropy on frame positions + margin hinge relu(m - (z_y - max_{k!=y} z_k)).
Targets are the reference frame tokens = the v2 teacher's argmax on these programs
(teacher logits are saturated one-hots, so logit distillation reduces to them).
Hard-example replay (CEGIS-style): training programs that are not yet exact are
replayed with probability 1/2.
Exact = teacher-forced argmax equal to the target at EVERY frame position of the
program; this is equivalent to the autoregressive run being byte-exact.
fp32 everywhere, TF32 off (bf16/fp16 are measured negatives for the teacher).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
V2PKG = Path(os.environ.get("C4_V2_PKG", "/home/alexlitz/Documents/misc/c4_release/.claude/"
                                         "worktrees/rebuild-05b-v2/hf_release/llmvm-qwen2.5-0.5b"))
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def wait_gpu(dev, need_mib, minutes=240):
    idx = int(str(dev).split(":")[-1])
    t0 = time.time()
    while True:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                              "--format=csv,noheader,nounits", "-i", str(idx)],
                             capture_output=True, text=True).stdout.strip()
        used, tot = map(int, out.split(","))
        if tot - used >= need_mib:
            return tot - used
        if time.time() - t0 > minutes * 60:
            raise SystemExit(f"GPU {idx} never had {need_mib} MiB free")
        time.sleep(30)


def build_model(args, dev):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    cfg = json.loads((V2PKG / "llmvm_qwen05b" / "qwen2.5-0.5b.config.json").read_text())
    if args.arm == "proxy":
        cfg["num_hidden_layers"] = args.layers
        cfg["hidden_size"] = args.hidden
        cfg["intermediate_size"] = args.hidden * 4
        cfg["num_attention_heads"] = max(2, args.hidden // 64)
        cfg["num_key_value_heads"] = 2 if cfg["num_attention_heads"] % 2 == 0 else 1
    cfg.pop("architectures", None)
    conf = Qwen2Config(**{k: v for k, v in cfg.items() if not k.startswith("_")})
    conf.attn_implementation = "sdpa"
    torch.manual_seed(args.seed)
    with torch.device(dev):
        model = Qwen2ForCausalLM(conf).to(torch.float32)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    return model


class MaskedParams:
    """sparse trainable values u (w = sinh(u)) scattered into the dense model."""

    def __init__(self, model, dev, seed):
        z = np.load(V2PKG / "weights" / "llmvm_qwen05b.sparse.npz")
        meta = json.loads(bytes(z["meta"]).decode())
        sd = dict(model.named_parameters())
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.items = []
        self.nnz = 0
        for key, m in meta["tensors"].items():
            p = sd[key]
            idx = torch.from_numpy(z[f"i{m['slot']}"]).to(dev)
            is_norm = key.endswith("norm.weight")
            if is_norm:
                u0 = torch.full((idx.numel(),), math.asinh(1.0), dtype=torch.float64)
            else:
                u0 = torch.randn(idx.numel(), generator=g, dtype=torch.float64) * 0.02
            u = u0.to(dev, torch.float32).requires_grad_(True)
            self.items.append((key, p, idx, u))
            self.nnz += idx.numel()
            with torch.no_grad():
                p.zero_()
            p.requires_grad_(True)
        # every parameter not in the export stays zero (none expected)
        names = {k for k, *_ in self.items}
        self.untouched = [k for k in sd if k not in names and k != "lm_head.weight"]
        self.params = [u for *_, u in self.items]

    @torch.no_grad()
    def scatter(self):
        for _k, p, idx, u in self.items:
            p.view(-1).index_copy_(0, idx, torch.sinh(u))

    def pull_grads(self):
        for _k, p, idx, u in self.items:
            g = p.grad.view(-1).index_select(0, idx) if p.grad is not None else torch.zeros_like(u)
            u.grad = g * torch.cosh(u.detach())
            p.grad = None


class BF16Adam(torch.optim.Optimizer):
    """Adam with bfloat16 first/second-moment buffers (fp32 weights and update
    math) — halves optimizer-state memory for the unmasked 0.5B arm."""

    def __init__(self, params, lr=3e-4, betas=(0.9, 0.98), eps=1e-10):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["t"] = 0
                    st["m"] = torch.zeros_like(p, dtype=torch.bfloat16)
                    st["v"] = torch.zeros_like(p, dtype=torch.bfloat16)
                st["t"] += 1
                gr = p.grad
                m = st["m"].float().mul_(b1).add_(gr, alpha=1 - b1)
                v = st["v"].float().mul_(b2).addcmul_(gr, gr, value=1 - b2)
                st["m"].copy_(m); st["v"].copy_(v)
                mh = m / (1 - b1 ** st["t"]); vh = v / (1 - b2 ** st["t"])
                p.add_(mh / (vh.sqrt() + g["eps"]), alpha=-g["lr"])
                del m, v, mh, vh


def seq_tensors(s, dev):
    ids = s["prompt"] + s["target"]
    x = torch.tensor(ids, dtype=torch.long, device=dev)
    lo = len(s["prompt"])
    return x, lo


def loss_on(model, s, dev, margin):
    x, lo = seq_tensors(s, dev)
    out = model(input_ids=x[None]).logits[0]                  # (T, V)
    z = out[lo - 1:-1]                                         # predictions of target tokens
    y = x[lo:]
    ce = torch.nn.functional.cross_entropy(z, y)
    zy = z.gather(1, y[:, None])[:, 0]
    zo = z.scatter(1, y[:, None], float("-inf")).max(-1).values
    hinge = torch.relu(margin - (zy - zo)).mean()
    with torch.no_grad():
        correct = (z.argmax(-1) == y)
    return ce + hinge, correct


@torch.no_grad()
def evaluate(model, seqs, dev, chunk=4096):
    n_ok = tok_ok = tok = 0
    first_bad = []
    for s in seqs:
        x, lo = seq_tensors(s, dev)
        if x.numel() > chunk:
            # long sequence: run in one forward if it fits, else skip with a note
            pass
        z = model(input_ids=x[None]).logits[0, lo - 1:-1]
        c = (z.argmax(-1) == x[lo:])
        tok_ok += int(c.sum()); tok += c.numel()
        ok = bool(c.all())
        n_ok += ok
        if not ok:
            first_bad.append(int((~c).nonzero()[0]))
    return dict(programs=len(seqs), exact=n_ok, tok_acc=tok_ok / max(tok, 1),
                first_bad_median=float(np.median(first_bad)) if first_bad else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["masked", "unmasked", "proxy"], required=True)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--need-mib", type=int, default=14000)
    ap.add_argument("--max-len", type=int, default=1600)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-long", action="store_true")
    args = ap.parse_args()
    dev = torch.device(args.device)
    tag = f"{args.arm}_seed{args.seed}" + (f"_L{args.layers}H{args.hidden}" if args.arm == "proxy" else "") + ("_cpu" if args.device == "cpu" else "") + (f"_lr{args.lr:g}" if args.lr and args.arm == "masked" else "")
    outj = HERE / "results" / f"rung2_{tag}.json"
    ckpt = Path(os.environ.get("C4_RUNG2_CKPT", "/home/alexlitz/c4_runs/train_from_random")) / f"{tag}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    free = wait_gpu(dev, args.need_mib) if dev.type == "cuda" else None
    if dev.type == "cpu":
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    data = json.loads((HERE / "results" / "rung2_data.json").read_text())
    train = [s for s in data["train"] if len(s["prompt"]) + len(s["target"]) <= args.max_len]
    model = build_model(args, dev)
    rep = dict(arm=args.arm, seed=args.seed, args=vars(args), gpu_free_at_start_mib=free,
               n_train=len(train), curve=[])
    if args.arm == "masked":
        MP = MaskedParams(model, dev, args.seed)
        MP.scatter()
        params = MP.params
        rep["trainable"] = MP.nnz
        rep["untouched_params"] = MP.untouched
        lr = args.lr or 1e-2
    else:
        params = [p for p in model.parameters() if p.requires_grad]
        rep["trainable"] = sum(p.numel() for p in params)
        lr = args.lr or 3e-4
        MP = None
    if MP is None:
        opt = BF16Adam(params, lr=lr)
    else:
        opt = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.98), eps=1e-10)
    step0 = 0
    if args.resume and ckpt.exists():
        st = torch.load(ckpt, map_location=dev)
        if MP:
            for (k, p, idx, u), v in zip(MP.items, st["u"]):
                u.data.copy_(v)
            MP.scatter()
        else:
            model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step0 = st["step"]
        rep = json.loads(outj.read_text()) if outj.exists() else rep
    rng = np.random.default_rng(args.seed + step0)
    hard = []
    evsets = {k: data[k] for k in ("eval88", "evalops")}
    if args.eval_long:
        evsets["evallong"] = data["evallong"]
    t0 = time.time()
    model.train()
    for step in range(step0, args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            ev = {k: evaluate(model, v, dev) for k, v in evsets.items()}
            sub = [train[i] for i in rng.choice(len(train), 64, replace=False)]
            ev["train64"] = evaluate(model, sub, dev)
            model.train()
            rep["curve"].append(dict(step=step, wall_s=round(time.time() - t0, 1), lr=lr, **ev))
            print(json.dumps(rep["curve"][-1]), flush=True)
            json.dump(rep, open(outj, "w"), indent=1)
            st = dict(step=step, opt=opt.state_dict())
            if MP:
                st["u"] = [u.detach() for *_, u in MP.items]
            else:
                st["model"] = model.state_dict()
            torch.save(st, ckpt)
            if step == args.steps:
                break
        i = (hard.pop(rng.integers(len(hard))) if hard and rng.random() < 0.5
             else int(rng.integers(len(train))))
        s = train[i]
        L, correct = loss_on(model, s, dev, args.margin)
        opt.zero_grad(set_to_none=True)
        L.backward()
        if MP:
            MP.pull_grads()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if MP:
            MP.scatter()
        if not bool(correct.all()) and len(hard) < 2000:
            hard.append(i)
        if not math.isfinite(float(L)):
            rep["diverged_at"] = step
            break
    rep["wall_s"] = round(time.time() - t0, 1)
    json.dump(rep, open(outj, "w"), indent=1)


if __name__ == "__main__":
    main()
