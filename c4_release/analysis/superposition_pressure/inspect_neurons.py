# inspect_neurons.py — print per-neuron census records of one model for eyeballing.
# usage: python inspect_neurons.py K8_d12_L2_uniform_s0 [class] [n] [--top]
#   class in {mixing, shared, dedicated, redundant, ...} (tmean causal class)
#   --top: the n neurons with the largest summed tmean effect (else random)
import sys, os, gzip, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
name = sys.argv[1]
cls = sys.argv[2] if len(sys.argv) > 2 else "mixing"
nshow = int(sys.argv[3]) if len(sys.argv) > 3 else 6
D = json.load(gzip.open(os.path.join(HERE, "results", "neurons", f"{name}.json.gz"), "rt"))
tasks = D["cfg"]["tasks"]
us = [u for u in D["units"] if u["causal_tmean"] == cls]
print(f"{name}: {len(us)} '{cls}' units (tmean)")
if "--top" in sys.argv:
    us = sorted(us, key=lambda u: -sum(u["err_tmean"]))[:nshow]
else:
    rng = np.random.default_rng(0)
    us = [us[i] for i in rng.choice(len(us), min(nshow, len(us)), replace=False)]
for u in us:
    lb = u["lb_tmean"]
    print(f"--- L{u['layer']} u{u['unit']} sel={u['sel_class']} lb_tmean={[tasks[i] for i in lb]} "
          f"lb_zero={[tasks[i] for i in u['lb_zero']]} task_eta={u['task_eta']:.2f}")
    if len(lb) >= 2:
        print("    swap-corr among LB tasks (row=inputs of, col=token of; None=off-distribution):")
        for i in lb:
            print("     ", f"{tasks[i]:>5}", " ".join(f"{tasks[j]}:{u['corr'][i][j]}" for j in lb if j != i))
    vmax = max(u["var"])
    for i, t in enumerate(tasks):
        pt = u["per_task"][i]
        print(f"   {t:>5} var={u['var'][i]/vmax:5.2f} dom={pt['dominant']:>6} eta1={pt['eta1']:.2f} m={pt['margin']:.2f} "
              f"errT={u['err_tmean'][i]:.3f} errZ={u['err_zero'][i]:.3f}  eta={pt['eta']}")
