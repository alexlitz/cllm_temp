# run_sae_queue.py — dictionary-vs-probe runs on a chosen SUBSET of models
# (seed 0; uniform + zipf2; widths spanning clean -> superposed), one at a time,
# polling for checkpoints. Model index inside a group = sparsity_idx*3 + seed
# (train_grid order: for sp in sparsities: for s in seeds).
# usage: CUDA_VISIBLE_DEVICES=1 PYTHONHASHSEED=0 python run_sae_queue.py
import os, sys, json, time, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
LOGD = "/dev/shm/wave3_superpos/logs"
SEL = {8: [16, 24, 32, 64, 128], 4: [12, 16, 32, 64], 2: [8, 12, 32, 64], 1: [12, 16, 32, 64]}
jobs = []
for K, ds in SEL.items():
    for d in ds:
        models = "0" if K == 1 else "0,6"          # uniform s0, zipf2 s0
        jobs.append((f"K{K}_d{d}_L2", models))
pending = list(jobs)
while pending:
    progressed = False
    for job in list(pending):
        g, models = job
        if not os.path.exists(os.path.join(HERE, "ckpts", f"{g}.pt")):
            continue
        t0 = time.time()
        with open(os.path.join(LOGD, f"sae_{g}.log"), "w") as fh:
            rc = subprocess.call([sys.executable, os.path.join(HERE, "sae_probe.py"), "--group", g, "--models", models],
                                 stdout=fh, stderr=subprocess.STDOUT)
        print(f"[{time.strftime('%H:%M:%S')}] sae {g} [{models}] rc={rc} {time.time() - t0:.0f}s", flush=True)
        pending.remove(job); progressed = True
    if not progressed:
        time.sleep(60)
