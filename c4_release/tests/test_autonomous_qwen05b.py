"""Fast oracle/harness regressions plus an opt-in genuine CUDA token gate."""
import os
from types import SimpleNamespace

import pytest
import torch

from c4_min import autonomous_qwen05b as A
from c4_min import validate_autonomous_qwen05b as V


@pytest.mark.parametrize('name', sorted(V.EXPECTED_AX))
def test_fixture_answers(name):
    trace = A.ref_steps(V.programs()[name], max_steps=20)
    assert trace[-1]['halt'] == 1
    assert trace[-1]['ax'] == V.EXPECTED_AX[name]
    if name == 'sum15':
        assert len(trace) == 14
        assert trace[-1]['stk'] == 0
    if name in ('func', 'func_locals', 'nested_calls'):
        assert trace[-1]['sp'] == trace[-1]['bp'] == A.SP_INIT


def test_word_store_preserves_high_bytes():
    trace = A.ref_steps(V.programs()['wide_word'])
    assert trace[3]['mrow'] == (0x12345678, 0x89abcdef)
    tokens = V.frame_tokens(trace[3])
    assert len(tokens) == 35
    assert tokens[25:34] == [A.T_MST] + [A.T_BYTE(v) for v in
        (0x78, 0x56, 0x34, 0x12, 0xef, 0xcd, 0xab, 0x89)]


def test_reference_addresses_wrap_as_unsigned_words():
    code = A.isa.assemble([('ENT',0x4000),('IMM',0x12345678),('PSH',0),
                           ('IMM',0xfffffff8),('LI',0),('HALT',0)])
    trace = A.ref_steps(code)
    assert trace[0]['sp'] == 0xfffffffc
    assert trace[2]['mrow'] == (0xfffffff8, 0x12345678)
    assert trace[-1]['ax'] == 0x12345678


def test_role_margin_covers_the_distant_marker_counterexample():
    old_margin, old_peak = A.role_selector_margin(2048, query_gain=1)
    assert old_peak == 2042 and old_margin < 0
    repaired_margin, _ = A.role_selector_margin(32768)
    assert repaired_margin > 0


@pytest.mark.parametrize('name', sorted(V.memory_history_programs()))
def test_history_fixtures_keep_live_and_missing_words_distinct(name):
    code = V.memory_history_programs()[name]
    trace = A.ref_steps(code, max_steps=80)
    assert trace[-1]['halt']
    assert trace[-1]['ax'] == (0 if 'missing' in name else 0xdeadbeef)
    assert trace[-1]['sp'] == trace[-1]['bp'] == A.SP_INIT
    assert len(trace) == len(code)
    for state in trace:
        if state['op'] == A.isa.NOP:
            assert state['mrow'] is None
            assert V.frame_tokens(state)[25:34] == [A.T_MNP] + [A.T_BYTE(0)] * 8


@pytest.mark.parametrize('bad_offset', [None, 5, 27, 70])
def test_validator_rejects_marker_memory_and_halt_corruption(monkeypatch, bad_offset):
    code = V.programs()['imm_halt']
    rows = [V.frame_tokens(s) for s in A.ref_steps(code)]
    emitted = sum(rows, []) + [A.T_HALT]
    if bad_offset is not None:
        emitted[bad_offset] = A.T_BYTE(99)
    model = SimpleNamespace(forward=lambda **kwargs: None)
    vm = SimpleNamespace(model=model)

    def fake_run(vm, code, max_steps):
        for index in range(len(emitted)):
            ids = A.build_prompt(code) if index == 0 else [emitted[index-1]]
            vm.model.forward(input_ids=torch.tensor([ids], dtype=torch.long),
                             past_key_values=None, use_cache=True)
        return [emitted[:35], emitted[35:70]], emitted, len(emitted), emitted[-1] == A.T_HALT

    monkeypatch.setattr(A, 'run_program', fake_run)
    result = V.run_case(vm, code, max_steps=4)
    assert result['ok'] == (bad_offset is None)
    if bad_offset is not None:
        assert result['first_bad']['step'] * 35 + result['first_bad']['offset'] == bad_offset


@pytest.mark.skipif(os.environ.get('AQ_RUN_GPU') != '1', reason='Set AQ_RUN_GPU=1 for the full stock-model gate')
def test_genuine_token_loop():
    vm = A.build(device=os.environ.get('AQ_DEVICE', 'cuda:1'))
    for name in ('sum15', 'wide_word', 'near_miss_zfod', 'nested_calls'):
        result = V.run_case(vm, V.programs()[name], 20, V.EXPECTED_AX[name])
        assert result['ok'], (name, result)
