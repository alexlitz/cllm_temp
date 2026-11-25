"""Channel liveness of a sparse export: for each residual channel, which layers read/write it."""
import sys, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from sparse_load import load
def liveness(path):
    info, T, mat = load(path)
    D = 896
    ev = {c: [] for c in range(D)}
    e = mat('model.embed_tokens.weight')
    for c in np.unique(e['c']): ev[int(c)].append((-1, 'W', 'emb'))
    for L in range(24):
        for nm, kind, axis in (('self_attn.q_proj', 'R', 'c'), ('self_attn.k_proj', 'R', 'c'), ('self_attn.v_proj', 'R', 'c'),
                               ('self_attn.o_proj', 'W', 'r'), ('mlp.gate_proj', 'R', 'c'), ('mlp.up_proj', 'R', 'c'),
                               ('mlp.down_proj', 'W', 'r')):
            m = mat(f'model.layers.{L}.{nm}.weight')
            for c in np.unique(m[axis]):
                ev[int(c)].append((L, kind, nm.split('.')[1]))
    return ev
if __name__ == '__main__':
    ev = liveness(sys.argv[1])
    lo, hi = int(sys.argv[2]), int(sys.argv[3])
    for c in range(lo, hi):
        print(c, ' '.join(f'{L}{k}:{n}' for L, k, n in ev[c]))
