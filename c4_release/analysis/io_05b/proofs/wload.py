"""Load single tensors of the I/O build's sparse export (no dense model)."""
import json, os, hashlib
import numpy as np

NPZ = {m: os.path.join(os.path.expanduser(os.environ.get('IO05B_DIR', '~/c4_runs/io05b')), f'llmvm_qwen05b_io_{m}.sparse.npz') for m in ('neural', 'tool')}


class W:
    def __init__(self, mode):
        self.path = NPZ[mode]
        self.z = np.load(self.path)
        self.info = json.loads(bytes(self.z['meta']).decode())
        self.sha = self.info['state_dict_sha256']
        with open(self.path, 'rb') as f:
            self.file_sha = hashlib.sha256(f.read()).hexdigest()

    def coo(self, key):
        m = self.info['tensors'][key]
        idx, val = self.z[f"i{m['slot']}"], self.z[f"v{m['slot']}"]
        return m['shape'], idx, val

    def dense(self, key, dtype=np.float32):
        shape, idx, val = self.coo(key)
        out = np.zeros(int(np.prod(shape)), dtype=dtype)
        out[idx] = val
        return out.reshape(shape)

    def rows(self, key, rows):
        """dense rows of a 2-D tensor (float32)."""
        shape, idx, val = self.coo(key)
        r = idx // shape[1]
        sel = np.isin(r, rows)
        out = np.zeros((len(rows), shape[1]), dtype=np.float32)
        pos = {x: k for k, x in enumerate(rows)}
        for i, v in zip(idx[sel], val[sel]):
            out[pos[int(i // shape[1])], int(i % shape[1])] = v
        return out

    def L(self, layer, name):
        return self.dense(f'model.layers.{layer}.{name}.weight')
