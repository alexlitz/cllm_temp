"""Which open checkpoints can host the min-flop machine as a plain LLM with implicit zeros?

A host "fits" a VM build when
  (1) its architecture emulates the VM's (model_subsets ``le``: same block types, or a
      more-general one that reaches them by zero/one weights), and
  (2) it is at least as large on every axis: hidden, FFN width, layers, query heads, KV
      heads, and the same head_dim (padding = implicit zeros; extra layers are zeroed,
      i.e. identity on the residual).

The VM builds are the min-flop machine already written as stock Qwen2ForCausalLM decoders.

    python analysis/host_fit/minflop_host_fit.py --subsets /path/to/model_subsets
"""
import argparse
import json
import os
import sys
from collections import Counter

VM_BUILDS = {
    # min-param fp64 LOOPED: one shared block applied 6x per step (c4_census N-tied)
    "minparam-fp64-looped": dict(model_type="qwen2", architectures=["Qwen2ForCausalLM"],
                               hidden_size=64, intermediate_size=64, num_hidden_layers=1,
                               num_loops=6, num_attention_heads=8, num_key_value_heads=8,
                               head_dim=8, vocab_size=276, hidden_act="silu", rms_norm_eps=1e-6,
                               tie_word_embeddings=False, max_position_embeddings=32768),
    # #913: fp32 full ISA with MUL/DIV as bytecode subroutines (qwen_fit_solver, e44dbde3)
    "fits05b-913-subroutine": dict(model_type="qwen2", architectures=["Qwen2ForCausalLM"],
                               hidden_size=896, intermediate_size=896, num_hidden_layers=14,
                               num_attention_heads=14, num_key_value_heads=2, head_dim=64,
                               vocab_size=267, hidden_act="silu", rms_norm_eps=1e-6,
                               tie_word_embeddings=False, max_position_embeddings=32768),
    # min-param fp32 as a dense vanilla decoder (c4_census: d64, max_depth 32 = long division)
    "minparam-fp32-vanilla": dict(model_type="qwen2", architectures=["Qwen2ForCausalLM"],
                               hidden_size=64, intermediate_size=64, num_hidden_layers=32,
                               num_attention_heads=8, num_key_value_heads=8, head_dim=8,
                               vocab_size=276, hidden_act="silu", rms_norm_eps=1e-6,
                               tie_word_embeddings=False, max_position_embeddings=32768),
    # min-param fp64 as a dense vanilla decoder (fp64_vs_fp32_census_and_pythia_fit, b-bind)
    "minparam-fp64-vanilla": dict(model_type="qwen2", architectures=["Qwen2ForCausalLM"],
                               hidden_size=64, intermediate_size=64, num_hidden_layers=6,
                               num_attention_heads=8, num_key_value_heads=8, head_dim=8,
                               vocab_size=276, hidden_act="silu", rms_norm_eps=1e-6,
                               tie_word_embeddings=False, max_position_embeddings=32768),
    # FULLISA_MONOLITH_PARAMCOUNT_2026_09_06.md
    "minflop-qwen2-d896": dict(model_type="qwen2", architectures=["Qwen2ForCausalLM"],
                               hidden_size=896, intermediate_size=17534, num_hidden_layers=24,
                               num_attention_heads=14, num_key_value_heads=2, head_dim=64,
                               vocab_size=267, hidden_act="silu", rms_norm_eps=1e-6,
                               tie_word_embeddings=False, max_position_embeddings=32768),
    # MINFLOP_IS_A_VANILLA_TRANSFORMER_2026_09_06.md (native-efficient d3200)
    "minflop-qwen2-d3200": dict(model_type="qwen2", architectures=["Qwen2ForCausalLM"],
                                hidden_size=3200, intermediate_size=7920, num_hidden_layers=136,
                                num_attention_heads=14, num_key_value_heads=2, head_dim=64,
                                vocab_size=267, hidden_act="silu", rms_norm_eps=1e-6,
                                tie_word_embeddings=False, max_position_embeddings=32768),
}


def num(d, *keys, default=None):
    for k in keys:
        v = d.get(k)
        if isinstance(v, (int, float)) and v:
            return int(v)
    return default


def shape(d):
    h = num(d, "hidden_size", "n_embd", "d_model")
    nh = num(d, "num_attention_heads", "n_head")
    hd = num(d, "head_dim") or (h // nh if h and nh else None)
    return dict(hidden=h, ffn=num(d, "intermediate_size", "n_inner", "ffn_dim"),
                layers=num(d, "num_hidden_layers", "n_layer"), q=nh,
                kv=num(d, "num_key_value_heads", default=nh), head_dim=hd)


def total_params(d):
    """Dense parameter count from a config (decoder: attn + gated MLP + norms + embed/head)."""
    s = shape(d)
    h, f, L, q, kv, hd = s["hidden"], s["ffn"], s["layers"], s["q"], s["kv"], s["head_dim"]
    V = num(d, "vocab_size", default=0)
    if not all((h, f, L, q, kv, hd)):
        return None
    attn = h * q * hd + 2 * h * kv * hd + q * hd * h
    mlp = 3 * h * f
    tied = d.get("tie_word_embeddings", True)
    return L * (attn + mlp + 2 * h) + V * h * (1 if tied else 2) + h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", default="/home/alexlitz/Documents/misc/model_subsets")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(a.subsets, "graph"))
    import model_graph as MG
    hosts = json.load(open(os.path.join(a.subsets, "graph", "hub_10k.json")))
    out = {}
    for name, vm in VM_BUILDS.items():
        vmc = MG.classify(vm)
        vs = shape(vm)
        n_lm = 0
        fits, why = [], Counter()
        for h in hosts:
            cfg = h["config"]
            try:
                hc = MG.classify(cfg)
            except Exception:
                hc = None
            if hc is None:
                continue
            n_lm += 1
            same = all(hc[s] == vmc[s] for s, _ in MG.SLOTS)
            arch_ok = same or MG.le(vmc, hc)[0]
            if not arch_ok:
                why["architecture cannot emulate"] += 1
                continue
            hs = shape(MG._lm_config(cfg))
            lmc = MG._lm_config(cfg)
            h_phys, h_eff = MG._loop_depth(lmc, hs["layers"] or 0) if MG._looped(lmc) else (hs["layers"], hs["layers"])
            v_phys, v_eff = MG._loop_depth(vm, vs["layers"]) if MG._looped(vm) else (vs["layers"], vs["layers"])
            short = [k for k in ("hidden", "ffn", "q", "kv") if not hs[k] or hs[k] < vs[k]]
            if not h_eff or h_eff < v_eff:
                short.append("layers")
            # head_dim: a wider host head holds the VM head as zero padding (the RoPE
            # frequency table is a settable buffer -- model_subsets rope_fits); the
            # 1/sqrt(head_dim) scale change is absorbed by rescaling W_q.
            if not hs["head_dim"] or hs["head_dim"] < vs["head_dim"]:
                short.append("head_dim")
            # GQA: each VM KV group (q/kv query heads) must fit inside one host group
            if hs["q"] and hs["kv"] and (hs["q"] // hs["kv"]) < (vs["q"] // vs["kv"]):
                short.append("gqa_group")
            if short:
                why["too small: " + ",".join(short)] += 1
                continue
            fits.append((h["id"], h.get("downloads", 0), total_params(MG._lm_config(cfg))))
        fits.sort(key=lambda t: -t[1])
        smallest = sorted([f for f in fits if f[2]], key=lambda t: t[2])[:8]
        out[name] = dict(vm_shape=vs, vm_total_params=total_params(vm), n_lm_checkpoints=n_lm,
                         n_fit=len(fits), smallest_hosts=smallest, top_fits=fits[:25],
                         reasons=why.most_common(12))
        print(f"\n=== {name}  {vs}")
        print(f"  {len(fits)} / {n_lm} LM checkpoints can host it")
        for r, c in why.most_common(8):
            print(f"    {c:5d}  {r}")
        for i, d, tp in smallest:
            print(f"    smallest host: {i}  ({tp:,} params, {d:,} downloads)")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
