"""Load a sparse export (sparse_io format) into per-matrix scipy CSR / numpy, no full densify."""
import json, numpy as np
def load(path):
    z = np.load(path)
    info = json.loads(bytes(z['meta']).decode())
    T = info['tensors']
    def mat(key):
        m = T[key]; idx = z[f"i{m['slot']}"]; val = z[f"v{m['slot']}"]
        shape = m['shape']
        if len(shape) == 1:
            w = np.zeros(shape[0], np.float32); w[idx] = val; return w
        r, c = np.divmod(idx.astype(np.int64), shape[1])
        return dict(r=r, c=c, v=val, shape=shape)
    return info, T, mat
def dense(m):
    w = np.zeros(m['shape'], np.float32); w[m['r'], m['c']] = m['v']; return w
