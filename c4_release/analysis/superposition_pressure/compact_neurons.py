# compact_neurons.py — shrink results/neurons/*.json.gz for the repo: drop the
# per-neuron sensitivity dict ('sens', already summarized per model in
# census_*.json 'sensitivity'), 'rho' and 'corr0' (secondary swap stats), and round
# floats. Full-fidelity copies are kept in /dev/shm/wave3_superpos/neurons_full/
# (regenerate with census.py). aggregate.py only needs the compact fields.
import os, glob, gzip, json, shutil
HERE = os.path.dirname(os.path.abspath(__file__))
FULL = "/dev/shm/wave3_superpos/neurons_full"
os.makedirs(FULL, exist_ok=True)


def rnd(x):
    if isinstance(x, float):
        return round(x, 5)
    if isinstance(x, list):
        return [rnd(v) for v in x]
    if isinstance(x, dict):
        return {k: rnd(v) for k, v in x.items()}
    return x


for f in sorted(glob.glob(os.path.join(HERE, "results", "neurons", "*.json.gz"))):
    D = json.load(gzip.open(f, "rt"))
    if D.get("compact"):
        continue
    shutil.copy(f, os.path.join(FULL, os.path.basename(f)))
    for u in D["units"]:
        for k in ("sens", "rho", "corr0"):
            u.pop(k, None)
    D = rnd(D); D["compact"] = True
    with gzip.open(f, "wt") as fh:
        json.dump(D, fh)
    print(os.path.basename(f), os.path.getsize(f))
