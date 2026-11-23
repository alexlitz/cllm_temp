"""Sparse export / reload of the hand-placed weights, and the state-dict hash.

The model is a stock ``Qwen2ForCausalLM`` (494,032,768 parameters, tied embeddings)
whose weights are almost all zero.  ``export_sparse`` stores, per tensor, the flat
indices and float32 values of the non-zero entries; ``load_sparse`` rebuilds the dense
state dict inside a fresh stock model.  ``state_dict_sha256`` hashes every tensor's raw
little-endian float32 bytes in sorted key order (the tied ``lm_head.weight`` is the same
tensor as ``model.embed_tokens.weight`` and is hashed once, under the embedding key).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

CONFIG = Path(__file__).with_name("qwen2.5-0.5b.config.json")
TIED = "lm_head.weight"


def _items(model):
    sd = model.state_dict()
    for key in sorted(sd):
        if key == TIED:
            continue
        yield key, sd[key]


def state_dict_sha256(model) -> str:
    h = hashlib.sha256()
    for key, t in _items(model):
        h.update(key.encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.detach().to("cpu", torch.float32).contiguous().numpy().tobytes())
    return h.hexdigest()


def census(model) -> dict:
    total = nonzero = 0
    for _key, t in _items(model):
        total += t.numel()
        nonzero += int(torch.count_nonzero(t))
    return dict(total=total, nonzero=nonzero)


def export_sparse(model, path) -> dict:
    arrays, meta = {}, {}
    for n, (key, t) in enumerate(_items(model)):
        flat = t.detach().to("cpu", torch.float32).reshape(-1)
        idx = torch.nonzero(flat, as_tuple=False).reshape(-1)
        arrays[f"i{n}"] = idx.numpy().astype(np.int64)
        arrays[f"v{n}"] = flat[idx].numpy().astype(np.float32)
        meta[key] = dict(slot=n, shape=list(t.shape), nnz=int(idx.numel()))
    info = dict(format="llmvm-sparse-v1", tensors=meta, state_dict_sha256=state_dict_sha256(model),
                **census(model))
    arrays["meta"] = np.frombuffer(json.dumps(info).encode(), dtype=np.uint8)
    np.savez_compressed(path, **arrays)
    return info


def load_sparse(path, device=None):
    """Rebuild the dense stock model from a sparse export.  Returns the model."""
    from transformers.models.qwen2 import Qwen2Config, Qwen2ForCausalLM
    z = np.load(path)
    info = json.loads(bytes(z["meta"]).decode())
    cfg = Qwen2Config.from_json_file(str(CONFIG))
    model = Qwen2ForCausalLM(cfg).to(torch.float32).eval()
    sd = model.state_dict()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        for key, m in info["tensors"].items():
            t = sd[key]
            assert list(t.shape) == m["shape"], key
            t.reshape(-1)[torch.from_numpy(z[f"i{m['slot']}"])] = torch.from_numpy(z[f"v{m['slot']}"])
    assert model.lm_head.weight is model.model.embed_tokens.weight or \
        model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr(), "embeddings must be tied"
    got = state_dict_sha256(model)
    assert got == info["state_dict_sha256"], (got, info["state_dict_sha256"])
    if device:
        model.to(device)
    return model
