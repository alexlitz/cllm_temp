# run_census_queue.py — run census.py on every trained group (one at a time),
# polling for newly finished checkpoints until the whole grid is censused.
# usage: CUDA_VISIBLE_DEVICES=1 PYTHONHASHSEED=0 python run_census_queue.py
import os, sys, json, time, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_grid import plan

LOGD = "/dev/shm/wave3_superpos/logs"
os.makedirs(LOGD, exist_ok=True)
names = [g["name"] for g in plan()]
if "--reverse" in sys.argv:          # a 2nd worker walks the plan from the other end
    names = names[::-1]
done = set()
while len(done) < len(names):
    progressed = False
    for n in names:
        if n in done:
            continue
        if os.path.exists(os.path.join(HERE, "results", f"census_{n}.json")):
            done.add(n); continue
        if not os.path.exists(os.path.join(HERE, "ckpts", f"{n}.pt")):
            continue
        busy = subprocess.run(["pgrep", "-f", f"census.py --group {n}$"], capture_output=True, text=True).stdout.strip()
        if busy:          # a census for this group is already running (e.g. from a previous queue)
            continue
        t0 = time.time()
        with open(os.path.join(LOGD, f"census_{n}.log"), "w") as fh:
            rc = subprocess.call([sys.executable, os.path.join(HERE, "census.py"), "--group", n], stdout=fh, stderr=subprocess.STDOUT)
        print(f"[{time.strftime('%H:%M:%S')}] census {n} rc={rc} {time.time() - t0:.0f}s", flush=True)
        done.add(n); progressed = True
    if not progressed:
        time.sleep(30)
