"""Localise a summation-order token flip (proof/complete-all order_cex.py) to matrices.

Uses order_cex.SeqModel's sequential-fp32 evaluation on a chosen set of matrices (tags like
'L3.down_proj'); runs one divgate program and reports whether its tokens change.
  python analysis/rebuild_05b_v3/order_localize.py --id mod_below --order posfirst --tags L3.down_proj L4.gate_proj
  python analysis/rebuild_05b_v3/order_localize.py --id mod_below --order posfirst --kinds down_proj   (each layer's down_proj alone)
Needs the proof/complete-all tree (CA env var, default its worktree) on sys.path.
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, torch
CA = Path(os.environ.get('CA', '/home/alexlitz/Documents/misc/c4_release/.claude/worktrees/proof-complete-all/c4_release/analysis/proof_complete_all'))
sys.path.insert(0, str(CA)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'proof_05b_step'))
import p05b_model as PM  # noqa: E402  (this tree's copy first: honours LLMVM_05B_PKG_DIR)
import order_cex as O, cif_run  # noqa: E402

KINDS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class Sel(O.SeqModel):
    def __init__(self, order, tags):
        PM.Sparse05B.__init__(self, order="csr_torch")
        self.seq = {}
        for L in range(PM.NL):
            for nm in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                       "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
                tag = f"L{L}.{nm.split('.')[1]}"
                if tag in tags:
                    i, v, sh = self.raw[f"model.layers.{L}." + nm + ".weight"]
                    if len(i):
                        self.seq[id(self.layers[L][nm.split('.')[1]])] = O.seq_matrix(i, v, sh, order)
        self.n_seq = len(self.seq)


def run(prog, order, tags):
    m = Sel(order, set(tags))
    ids = torch.tensor([prog["ids"]]); npr = prog["npr"]
    lg = m.forward(ids, keep=list(range(npr - 1, len(prog["ids"]) - 1)))[0]
    got = lg.argmax(-1).numpy(); want = np.array([PM.to_reduced(t) for t in prog["ids"][npr:]])
    bad = np.nonzero(got != want)[0]
    return m.n_seq, bad[:5].tolist()


ap = argparse.ArgumentParser()
ap.add_argument('--set', default='divgate'); ap.add_argument('--id', default='mod_below')
ap.add_argument('--order', default='posfirst'); ap.add_argument('--tags', nargs='*', default=[])
ap.add_argument('--kinds', nargs='*', default=[]); ap.add_argument('--layers', default='0:24')
a = ap.parse_args()
torch.set_num_threads(2)
prog = [p for p in cif_run.programs(a.set) if p['id'] == a.id][0]
print('weights', PM.SHA[:8], flush=True)
if a.tags:
    print(json.dumps(dict(tags=a.tags, result=run(prog, a.order, a.tags))), flush=True)
lo, hi = map(int, a.layers.split(':'))
for k in a.kinds:
    if k == 'ALL':
        tags = [f"L{L}.{kk}" for L in range(lo, hi) for kk in KINDS]
        print(json.dumps(dict(tags=f'all kinds L{lo}..{hi-1}', result=run(prog, a.order, tags))), flush=True)
        continue
    tags = [f"L{L}.{k}" for L in range(lo, hi)]
    print(json.dumps(dict(tags=f'{k} L{lo}..{hi-1}', result=run(prog, a.order, tags))), flush=True)
