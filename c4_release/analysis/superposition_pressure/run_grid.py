# run_grid.py — run the training grid as a queue with N concurrent workers on
# one GPU (each worker = one train_grid.py group process). Writes the plan and
# per-group wall time to results/grid_plan.json / results/grid_runtime.json.
# Concurrency counts ALL running train_grid.py processes (so a restarted
# orchestrator does not oversubscribe the GPU while earlier groups finish).
#
# GRID ACTUALLY RUN (revised once, at 12:25, after measuring d=64 at ~52 ms/step
# on the shared GPU): K=2/4 drop d=24; K=8 d=128 uses 4 models
# (uniform,zipf2 x seeds 0,1) instead of 9; a 3x-longer K=8 d=12 uniform run
# (90k steps) is appended as a training-budget robustness check.
#
# usage: CUDA_VISIBLE_DEVICES=1 PYTHONHASHSEED=0 python run_grid.py [--workers 3]
import os, sys, json, time, subprocess, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
LOGD = "/dev/shm/wave3_superpos/logs"

SPARS = "uniform,zipf1,zipf2"
SEEDS = "0,1,2"
STEPS = 30000


def plan():
    g = []
    for d in [8, 12, 16, 24, 32, 64]:          # K=8 (first wave, already launched in this order)
        g.append(dict(K=8, d=d, sparsities=SPARS, seeds=SEEDS, steps=STEPS, tag=""))
    for d in [8, 12, 16, 24, 32, 64]:
        g.append(dict(K=1, d=d, sparsities="uniform", seeds=SEEDS, steps=STEPS, tag=""))
    for d in [8, 12, 16, 32, 64]:
        g.append(dict(K=4, d=d, sparsities=SPARS, seeds=SEEDS, steps=STEPS, tag=""))
    # longest jobs next (makespan), then K=2
    g.append(dict(K=8, d=128, sparsities="uniform,zipf2", seeds="0,1", steps=STEPS, tag=""))
    g.append(dict(K=8, d=12, sparsities="uniform", seeds=SEEDS, steps=90000, tag="_long"))
    for d in [8, 12, 16, 32, 64]:
        g.append(dict(K=2, d=d, sparsities=SPARS, seeds=SEEDS, steps=STEPS, tag=""))
    for x in g:
        x["n_models"] = len(x["sparsities"].split(",")) * len(x["seeds"].split(",")) if x["K"] > 1 else len(x["seeds"].split(","))
        x["name"] = f"K{x['K']}_d{x['d']}_L2{x['tag']}"
    return g


def n_running():
    try:
        out = subprocess.run(["pgrep", "-f", "train_grid.py --K"], capture_output=True, text=True).stdout
        return len([l for l in out.split() if l.strip()])
    except Exception:
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(RES, exist_ok=True); os.makedirs(LOGD, exist_ok=True)
    groups = plan()
    json.dump(dict(groups=groups, workers=args.workers, n_models=sum(g["n_models"] for g in groups)),
              open(os.path.join(RES, "grid_plan.json"), "w"), indent=1)
    print(f"plan: {len(groups)} groups, {sum(g['n_models'] for g in groups)} models", flush=True)
    rt_path = os.path.join(RES, "grid_runtime.json")
    runtime = json.load(open(rt_path)) if os.path.exists(rt_path) else {}
    running_ext = subprocess.run(["pgrep", "-af", "train_grid.py --K"], capture_output=True, text=True).stdout
    queue = []
    for g in groups:
        if os.path.exists(os.path.join(HERE, "ckpts", f"{g['name']}.pt")):
            continue
        sig = f"--K {g['K']} --d {g['d']} "
        if sig in running_ext and g["tag"] == "":
            print(f"already running externally: {g['name']}", flush=True); continue
        queue.append(g)
    running = []
    while queue or running:
        while queue and n_running() < args.workers:
            g = queue.pop(0)
            name = g["name"]
            cmd = [sys.executable, os.path.join(HERE, "train_grid.py"), "--K", str(g["K"]), "--d", str(g["d"]),
                   "--sparsities", g["sparsities"], "--seeds", g["seeds"], "--steps", str(g["steps"])]
            if g["tag"]:
                cmd += ["--tag", g["tag"]]
            fh = open(os.path.join(LOGD, f"{name}.log"), "w")
            running.append((name, subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT), time.time(), fh))
            print(f"[{time.strftime('%H:%M:%S')}] start {name}", flush=True)
            time.sleep(3)
        time.sleep(10)
        still = []
        for name, pr, t0, fh in running:
            if pr.poll() is None:
                still.append((name, pr, t0, fh)); continue
            fh.close()
            runtime[name] = dict(wall_s=round(time.time() - t0, 1), rc=pr.returncode)
            json.dump(runtime, open(rt_path, "w"), indent=1)
            print(f"[{time.strftime('%H:%M:%S')}] done {name} rc={pr.returncode} {time.time() - t0:.0f}s", flush=True)
        running = still


if __name__ == "__main__":
    main()
