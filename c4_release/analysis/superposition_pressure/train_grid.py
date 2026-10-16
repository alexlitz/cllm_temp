# train_grid.py — train one (K, d) GROUP of models in a single process:
# models = seeds x sparsity conditions, batched along a leading model axis
# (mathematically independent runs: elementwise AdamW, per-model loss sum,
# per-model grad clipping). Fixed STEP budget for every cell (not wall time),
# so task frequency translates into a fixed expected number of examples.
#
# usage: CUDA_VISIBLE_DEVICES=1 PYTHONHASHSEED=0 python train_grid.py --K 8 --d 16 \
#            --sparsities uniform,zipf --seeds 0,1,2 --steps 30000
import os, sys, time, json, argparse, math
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (TASK_SETS, ND, EQ_POS, T_IN, init_params, forward, make_batch, task_probs,
                    eval_tasks, slice_model, n_params, task_status, DEV, HERE)

torch.set_num_threads(12)
CKPT = os.path.join(HERE, "ckpts")
RES = os.path.join(HERE, "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--d", type=int, required=True)
    ap.add_argument("--sparsities", default="uniform,zipf")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--tag", default="")
    ap.add_argument("--log_every", type=int, default=2000)
    args = ap.parse_args()
    K, d, L = args.K, args.d, args.layers
    tasks = TASK_SETS[K]
    sps = args.sparsities.split(",") if K > 1 else ["uniform"]
    seeds = [int(s) for s in args.seeds.split(",")]
    cfgs = [dict(K=K, d=d, layers=L, sparsity=sp, seed=s, tasks=tasks,
                 probs=[float(x) for x in task_probs(K, sp, perm_seed=s)]) for sp in sps for s in seeds]
    M = len(cfgs)
    name = f"K{K}_d{d}_L{L}{args.tag}"
    print(f"=== group {name}: M={M} models, params/model={n_params(d, L)}, steps={args.steps}", flush=True)
    for c in cfgs:
        print("   ", c["sparsity"], c["seed"], np.round(c["probs"], 3).tolist(), flush=True)

    # per-model init depends only on (seed, d, L): identical init across sparsity conditions
    per = [init_params(1, d, L, seed=c["seed"] * 1000 + d) for c in cfgs]
    p = {k: torch.cat([q[k].detach() for q in per], 0).requires_grad_(True) for k in per[0]}
    opt = torch.optim.AdamW(list(p.values()), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.01)
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps))))
    probs = torch.tensor([c["probs"] for c in cfgs], device=DEV, dtype=torch.float)
    # TF32 matmuls for TRAINING only (~2x faster on the shared GPU); the final
    # eval below and every analysis script run in full fp32.
    torch.backends.cuda.matmul.allow_tf32 = True
    gen = torch.Generator(device=DEV).manual_seed(7919 * K + 31 * d + 17 * L)
    CH = 50
    B = args.bs
    # fixed small balanced monitor set
    mgen = torch.Generator(device=DEV).manual_seed(4242)
    mon_ids = torch.arange(K, device=DEV).repeat_interleave(200)
    mon = make_batch(mon_ids, tasks, mgen)
    t0 = time.time(); log = []
    step = 0
    while step < args.steps:
        tids = torch.multinomial(probs, CH * B, replacement=True, generator=gen)   # (M, CH*B)
        toks = make_batch(tids.reshape(-1), tasks, gen).reshape(M, CH, B, -1)
        for c in range(CH):
            x = toks[:, c]
            logits = forward(p, x[:, :, :-1], L)
            lg = logits[:, :, EQ_POS:EQ_POS + ND].reshape(M, -1, logits.shape[-1])
            tgt = x[:, :, EQ_POS + 1:].reshape(M, -1)
            loss_m = F.cross_entropy(lg.transpose(1, 2), tgt, reduction="none").mean(1)   # (M,)
            opt.zero_grad(set_to_none=True)
            loss_m.sum().backward()
            with torch.no_grad():
                sq = sum((g.grad.reshape(M, -1) ** 2).sum(1) for g in p.values())
                scale = (1.0 / (sq.sqrt() + 1e-6)).clamp(max=1.0)
                for g in p.values():
                    g.grad.mul_(scale.view(M, *([1] * (g.grad.dim() - 1))))
            opt.step(); sched.step(); step += 1
        if step % args.log_every == 0 or step >= args.steps:
            with torch.no_grad():
                lgm = forward(p, mon[None, :, :-1].expand(M, -1, -1), L)
                pred = lgm[:, :, EQ_POS:EQ_POS + ND].argmax(-1)
                ok = (pred == mon[None, :, EQ_POS + 1:]).float().mean(-1)          # (M, N)
                per_task = ok.reshape(M, K, 200).mean(-1).cpu().numpy()
            ent = dict(step=step, t=round(time.time() - t0, 1), loss=[round(float(v), 4) for v in loss_m],
                       tf_acc=[[round(float(v), 3) for v in row] for row in per_task])
            log.append(ent)
            print(f"step {step} ({ent['t']}s) loss {ent['loss']}", flush=True)
            for m in range(M):
                print(f"   m{m} {cfgs[m]['sparsity']:>7} s{cfgs[m]['seed']} " +
                      " ".join(f"{t}:{a:.2f}" for t, a in zip(tasks, per_task[m])), flush=True)
    wall = time.time() - t0
    torch.backends.cuda.matmul.allow_tf32 = False
    # final eval per model: greedy exact match + teacher-forced token acc, 1000/task
    results = []
    for m in range(M):
        pm = slice_model(p, m)
        ev = eval_tasks(pm, tasks, n_per_task=1000, seed=999, n_layers=L)
        for t in tasks:
            e = ev[t]
            e["status"] = task_status(e["exact_match"], e["greedy_token_acc"], e["majority_token_baseline"])
        r = dict(cfgs[m]); r.update(params=n_params(d, L), steps=args.steps, wall_s=round(wall, 1),
                                    final_loss=float(loss_m[m]), eval=ev)
        results.append(r)
        print(f"FINAL m{m} {cfgs[m]['sparsity']} s{cfgs[m]['seed']}: " +
              " ".join(f"{t}:{ev[t]['exact_match']:.3f}/{ev[t]['status'][0]}" for t in tasks), flush=True)
    os.makedirs(CKPT, exist_ok=True); os.makedirs(RES, exist_ok=True)
    torch.save(dict(cfgs=cfgs, params={k: v.detach().cpu() for k, v in p.items()}),
               os.path.join(CKPT, f"{name}.pt"))
    json.dump(dict(group=name, args=vars(args), wall_s=wall, models=results, log=log),
              open(os.path.join(RES, f"train_{name}.json"), "w"), indent=1)
    print(f"=== done {name} in {wall:.0f}s", flush=True)


if __name__ == "__main__":
    main()
