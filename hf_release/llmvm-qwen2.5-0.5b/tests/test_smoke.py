"""Fast CPU smoke test: build-or-load the model, run tiny programs end to end through the
plain greedy loop, compare every emitted frame with the independent reference.

    PYTHONHASHSEED=0 python -m pytest tests/test_smoke.py -q        (a few minutes on CPU)
"""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from llmvm_qwen05b import api, sparse_io  # noqa: E402

SPARSE = os.path.join(HERE, "weights", "llmvm_qwen05b.sparse.npz")
MANIFEST = json.load(open(os.path.join(HERE, "build_manifest.json")))


@pytest.fixture(scope="module")
def model():
    return api.load_sparse(SPARSE)


def test_stock_shape_and_hash(model):
    cfg = model.config
    assert (cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers) == (896, 4864, 24)
    assert (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.vocab_size) == (14, 2, 151936)
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    assert sum(p.numel() for p in model.parameters()) == 494_032_768
    assert sparse_io.state_dict_sha256(model) == MANIFEST["state_dict_sha256"]


def test_imm_halt_under_forward_guard(model):
    code = api.assemble([("IMM", 42), ("HALT", 0)])
    with api.forward_guard() as calls:
        r = api.check(model, code, max_steps=8)
    assert calls["n"] > 0
    assert r["exact"] and r["halted"] and r["exit_code"] == 42, r


def test_c_program(model):
    code = api.compile_c("int main() { return 6 * 7; }")
    r = api.check(model, code, max_steps=32)
    assert r["exact"] and r["exit_code"] == 42, r


def test_guard_rejects_inputs_embeds(model):
    import torch
    ids = torch.tensor([[api._M.T_BOS]])
    with api.forward_guard():
        with pytest.raises(AssertionError):
            model(inputs_embeds=model.model.embed_tokens(ids))


def test_unsupported_programs_are_refused():
    with pytest.raises(ValueError):
        api.compile_c("int main(int argc, char **argv) { return argc; }")
