#!/usr/bin/env python3
"""Materialise the weights from code, record their hash, and export them sparsely.

    PYTHONHASHSEED=0 python tools/build_weights.py            # build + hash + sparse export
    PYTHONHASHSEED=0 python tools/build_weights.py --dense DIR  # also save_pretrained (≈2 GB, not shipped)

The dense model is a stock Qwen2ForCausalLM (494,032,768 parameters).  It is not shipped:
the sparse export plus ``llmvm_qwen05b.load_sparse`` reproduces it exactly, and this
script rebuilds it from the vendored builder with no network access.
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
import transformers  # noqa: E402

from llmvm_qwen05b import api, sparse_io  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "weights" / "llmvm_qwen05b.sparse.npz")
    ap.add_argument("--dense", type=Path, default=None)
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--version", type=int, default=None, help="builder version (default: the package default)")
    a = ap.parse_args()
    t0 = time.time()
    vm = api.build() if a.version is None else api.build(version=a.version)
    model = vm.model
    cfg = model.config
    tied = model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    manifest = dict(
        build=f"v{vm.version}: END-park (autonomous_qwen05b_divmod_endpark.build(version={vm.version}), "
              f"phase compensation horizon {vm.phase_compensation['horizon']}, divide step gain {vm.step_gain}"
              + (", fetch CAM phase compensation + instruction-entry ROLE veto, exact L2 divide operand setup, MNP-marker memory flags, END-row zero sinks" if vm.version >= 2 else "") + ")",
        version=vm.version,
        config=dict(hidden_size=cfg.hidden_size, intermediate_size=cfg.intermediate_size,
                    num_hidden_layers=cfg.num_hidden_layers, num_attention_heads=cfg.num_attention_heads,
                    num_key_value_heads=cfg.num_key_value_heads, vocab_size=cfg.vocab_size,
                    rope_theta=cfg.rope_theta, max_position_embeddings=cfg.max_position_embeddings,
                    tie_word_embeddings=cfg.tie_word_embeddings),
        tied_embeddings=bool(tied), dtype=str(next(model.parameters()).dtype),
        channels_used=int(vm.B.D), end_parks=len(vm.end_parks),
        state_dict_sha256=sparse_io.state_dict_sha256(model), **sparse_io.census(model),
        torch=torch.__version__, transformers=transformers.__version__,
        build_seconds=round(time.time() - t0, 1))
    if not a.no_export:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        info = sparse_io.export_sparse(model, a.out)
        manifest["sparse_export"] = dict(path=str(a.out.relative_to(HERE)), bytes=a.out.stat().st_size,
                                         nonzero=info["nonzero"])
        del model, vm
        reloaded = sparse_io.load_sparse(a.out)          # asserts the hash internally
        manifest["sparse_reload_hash_matches"] = (sparse_io.state_dict_sha256(reloaded)
                                                  == manifest["state_dict_sha256"])
        model = reloaded
    if a.dense:
        model.save_pretrained(a.dense, safe_serialization=True)
        manifest["dense_saved_to"] = str(a.dense)
    manifest["peak_rss_mib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    (HERE / "build_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
