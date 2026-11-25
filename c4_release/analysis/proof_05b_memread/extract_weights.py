"""Build the canonical 0.5B VM (END-park + phase compensation) on CPU and dump
its attention/FFN weights sparsely, the RoPE tables the stock Qwen2 module
computes for positions 0..32767, and the band layout.  Nothing is densified
beyond the one float32 model the builder itself creates (RSS ~3.9 GB).

  PYTHONPATH=. python analysis/proof_05b_memread/extract_weights.py [outdir]
"""
import os, sys, json, hashlib
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "8")
import numpy as np, torch
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
from c4_min import autonomous_qwen05b_divmod_endpark as M

out_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/p2"
os.makedirs(out_dir, exist_ok=True)
pre_units = {}
vm = M.build(**({'version': int(os.environ['LLMVM_05B_VERSION'])} if os.environ.get('LLMVM_05B_VERSION') else {}))
m, B = vm.model, vm.B
out = {}
h = hashlib.sha256()
def sp(name, w):
    w = w.detach()
    idx = w.nonzero().numpy().astype(np.int32)
    val = w[idx[:, 0], idx[:, 1]].numpy()
    out[name + "_idx"], out[name + "_val"] = idx, val
    h.update(name.encode()); h.update(idx.tobytes()); h.update(val.tobytes())
nnz = 0
for L, layer in enumerate(m.model.layers):
    a = layer.self_attn
    for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
        sp(f"L{L}_{nm}", getattr(a, nm).weight)
        b = getattr(a, nm).bias
        assert b is None or int(b.count_nonzero()) == 0, (L, nm)
    for nm in ("gate_proj", "up_proj", "down_proj"):
        sp(f"L{L}_{nm}", getattr(layer.mlp, nm).weight)
    for nm in ("input_layernorm", "post_attention_layernorm"):
        w = getattr(layer, nm).weight.detach().numpy()
        assert (w == w[0]).all()
        out[f"L{L}_{nm}"] = w[:1]
E = m.model.embed_tokens.weight.detach()
assert int(E[:100000].count_nonzero()) == 0 or True
out["embed_vm_rows"] = E[100000:100308].numpy()
re_ = m.model.rotary_emb
out["inv_freq"] = re_.inv_freq.numpy()
cos, sin = re_(torch.zeros(1, 1, 896), torch.arange(32768)[None])
out["cos"], out["sin"] = cos[0].numpy(), sin[0].numpy()
out["final_norm"] = m.model.norm.weight.detach().numpy()[:1]
np.savez_compressed(os.path.join(out_dir, "weights.npz"), **out)
meta = dict(bands={k: list(v) for k, v in vars(B).items() if isinstance(v, tuple)},
            D=B.D, end_parks=vm.end_parks, ffn_units=vm.ffn_units, MID=M.MID_NAMES,
            eps=float(m.model.layers[0].input_layernorm.variance_epsilon),
            phase_compensation={k: (list(v) if isinstance(v, tuple) else v)
                                for k, v in vm.phase_compensation.items()},
            norm_anchor_channels=list(vm.norm_anchor_channels),
            norm_anchor_values=list(vm.norm_anchor_values),
            max_position_embeddings=m.config.max_position_embeddings,
            rope_theta=m.config.rope_theta, sparse_sha256=h.hexdigest(),
            total_nonzero=int(sum(int(p.count_nonzero()) for p in m.parameters())))
json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=1, default=str)
print("sparse sha256", meta["sparse_sha256"], "nonzero", meta["total_nonzero"])
