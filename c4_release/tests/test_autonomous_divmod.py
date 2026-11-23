"""Isolated fp32 FFN tests; the full causal audit is a separate model run."""
import json
from pathlib import Path
import random

import pytest
import torch

from c4_min import autonomous_divide05b as d
from tests.test_autonomous_divide_newton import apply, state


@pytest.fixture(scope="module", autouse=True)
def bounded_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_final_divmod_datapath_matches_unsigned_integer_oracle():
    edge = [(0, 0), (1, 0), (0xFFFFFFFF, 0), (0, 1), (1, 1), (255, 1),
            (65535, 1), (0xFFFFFF, 1), (0xFFFFFFFF, 1), (0xFFFFFFFF, 2),
            (0xFFFFFFFF, 3), (0xFFFFFFFF, 7), (0xFFFFFFFF, 0xFFFFFFFF),
            (0xFFFFFFFE, 0xFFFFFFFF), (0x80000000, 0x80000000),
            (0x7FFFFFFF, 0x80000000), (123456789, 65535), (0xDEADBEEF, 257),
            (65536, 65535)]
    edge += [(0xFFFFFFFF, ((1 << 33)//3)+offset) for offset in (-1, 0, 1)]
    rng = random.Random(93)
    edge += [(rng.randrange(1 << 32), rng.randrange(1, 1 << 32)) for _ in range(16)]
    cases = []
    for a, b in edge:
        # Exact attention interfaces are supplied ONLY in this unit test.
        # Exercise both admissible reciprocal errors; b=1 needs a 40-bit value.
        rs = [2048] if b == 0 else sorted({min((1 << 40)-1, (1 << 40)//b), (1 << 40)//b-1})
        cases += [(a, b, reciprocal) for reciprocal in rs]
    n = len(cases)

    x = state(["A0M"]*n)
    for row, (a, _, reciprocal) in enumerate(cases):
        x[row, d.L.ANIB:d.L.ANIB+8] = torch.tensor([(a >> (4*j)) & 15 for j in range(8)])
        x[row, d.L.RNIB:d.L.RNIB+11] = torch.tensor([(reciprocal >> (4*j)) & 15 for j in range(11)])
    x = apply(x, d._nib_products_spec(d.L.hidden))
    columns = x[:, d.L.NTCA:d.L.NTCA+19].clone()

    carries = []
    total_spec = d._cw_tot_spec(d.L.hidden)
    floor_spec = d._cw_carry_spec(d.L.hidden, range(18))
    for k in range(18):
        x = state(["A0M" if k == 0 else f"CW{k-1}"]*n)
        x[:, d.L.NTCA:d.L.NTCA+19] = columns
        if k:
            x[:, d.L.CIN] = carries[-1]
        x = apply(apply(x, total_spec), floor_spec)
        carries.append(x[:, d.L.SNFT].round())
    qhi = [0]*n
    qspecs = [d._full_tot_spec(d.L.hidden, d._qhi_positions(), d.L.NTCA, d.L.CVAL, offset=10),
              d._full_floor_spec(d.L.hidden, d._qhi_positions(), d._product_carry_bounds(8, 10, 18)[10:18]),
              d._full_nib_spec(d.L.hidden, d._qhi_positions())]
    for j, own in enumerate(d._qhi_positions()):
        x = state([own]*n)
        x[:, d.L.NTCA:d.L.NTCA+19] = columns
        for k in range(8):
            x[:, d.L.CVAL+k] = carries[k+9]
        for spec in qspecs:
            x = apply(x, spec)
        for row, value in enumerate(x[:, d.L.SNIB].round().to(torch.int64).tolist()):
            assert 0 <= value < 16
            qhi[row] |= value << (4*j)
    assert qhi == [(a*reciprocal) >> 40 for a, _, reciprocal in cases]

    x = state(["QHI7"]*n)
    for row, ((_, b, _), q) in enumerate(zip(cases, qhi)):
        x[row, d.L.QNIB:d.L.QNIB+8] = torch.tensor([(q >> (4*j)) & 15 for j in range(8)])
        x[row, d.L.BNIB:d.L.BNIB+8] = torch.tensor([(b >> (4*j)) & 15 for j in range(8)])
    x = apply(x, d._full_products_spec(d.L.hidden))
    gcols = x[:, d.L.GCOLS:d.L.GCOLS+8].clone()
    gcpos = ["QHI7"]+[f"GC{k}" for k in range(7)]
    gcarries = []
    total_spec = d._full_gc_tot_spec(d.L.hidden)
    floor_spec = d._full_floor_spec(d.L.hidden, gcpos, d._product_carry_bounds(8, 8, 8))
    for k, own in enumerate(gcpos):
        x = state([own]*n)
        x[:, d.L.GCOLS:d.L.GCOLS+8] = gcols
        if k:
            x[:, d.L.CIN] = gcarries[-1]
        x = apply(apply(x, total_spec), floor_spec)
        gcarries.append(x[:, d.L.SNFT].round())

    remainder_tokens = []
    rspecs = [d._full_tot_spec(d.L.hidden, d._rem_positions(), d.L.GCOLS, d.L.CVALX),
              d._full_floor_spec(d.L.hidden, d._rem_positions(), d._product_carry_bounds(8, 8, 8)),
              d._full_nib_spec(d.L.hidden, d._rem_positions()),
              d._full_subtract_spec(d.L.hidden, d._rem_positions(), d.L.ANIB, d.L.SNIB, scalar_right=True)]
    for j, own in enumerate(d._rem_positions()):
        x = state([own]*n, [0]*n if j == 0 else remainder_tokens[-1])
        x[:, d.L.GCOLS:d.L.GCOLS+8] = gcols
        for k in range(1, 8):
            x[:, d.L.CVALX+k] = gcarries[k-1]
        for row, (a, _, _) in enumerate(cases):
            x[row, d.L.ANIB:d.L.ANIB+8] = torch.tensor([(a >> (4*k)) & 15 for k in range(8)])
        for spec in rspecs:
            x = apply(x, spec)
        remainder_tokens.append(x[:, d.L.CMPS].round().to(torch.int64).tolist())
    raw = [sum((remainder_tokens[k][row] & 15) << (4*k) for k in range(8)) for row in range(n)]
    assert raw == [a-q*b for (a, b, _), q in zip(cases, qhi)]

    difference_tokens = []
    compare_spec = d._full_subtract_spec(d.L.hidden, d._compare_positions(), d.L.CNV, d.L.BNIB)
    for j, own in enumerate(d._compare_positions()):
        x = state([own]*n, [0]*n if j == 0 else difference_tokens[-1])
        for row, (_, b, _) in enumerate(cases):
            x[row, d.L.CNV:d.L.CNV+8] = torch.tensor([remainder_tokens[k][row] & 15 for k in range(8)])
            x[row, d.L.BNIB:d.L.BNIB+8] = torch.tensor([(b >> (4*k)) & 15 for k in range(8)])
        x = apply(x, compare_spec)
        difference_tokens.append(x[:, d.L.CMPS].round().to(torch.int64).tolist())
    correction = [int(value < 16) for value in difference_tokens[-1]]
    assert correction == [int(r >= b) for r, (_, b, _) in zip(raw, cases)]

    final_specs = [d._full_final_prepare_spec(d.L.hidden), d._full_final_adjust_spec(d.L.hidden),
                   d._full_final_zero_spec(d.L.hidden)]
    emitted = []
    qpos, rpos = d._final_positions()
    for j, own in enumerate(qpos+rpos):
        x = state([own]*n, difference_tokens[-1] if j == 0 else emitted[-1])
        for row, ((_, b, _), q) in enumerate(zip(cases, qhi)):
            x[row, d.L.QNIB:d.L.QNIB+8] = torch.tensor([(q >> (4*k)) & 15 for k in range(8)])
            x[row, d.L.CNV:d.L.CNV+8] = torch.tensor([remainder_tokens[k][row] & 15 for k in range(8)])
            x[row, d.L.RNIB:d.L.RNIB+8] = torch.tensor([difference_tokens[k][row] & 15 for k in range(8)])
            x[row, d.L.GE] = correction[row]
            x[row, d.L.ZERO] = int(b == 0)
        for spec in final_specs:
            x = apply(x, spec)
        values = x[:, d.L.FINAL].round().to(torch.int64).tolist()
        assert all(0 <= value < 256 for value in values)
        emitted.append(values)
    actual = [(sum(emitted[k][row] << (8*k) for k in range(4)),
               sum(emitted[k+4][row] << (8*k) for k in range(4))) for row in range(n)]
    assert actual == [(a//b, a % b) if b else (0, 0) for a, b, _ in cases]


def test_zero_divisor_predicate_and_aliases_stay_inside_reserved_channels():
    x = state(["Z7"]*4)
    x[:, d.L.ZV] = torch.tensor([0, 0, 1, 1])
    x[:, d.L.Z01] = torch.tensor([0, 1, 0, 1])
    x = apply(x, d._full_zero_spec(d.L.hidden))
    torch.testing.assert_close(x[:, d.L.ZERO], torch.tensor([0., 0., 0., 1.]))
    assert d.L.QNIB+8 == d.L.GCOLS
    assert d.L.GCOLS+8 <= d.L.XV
    assert d.L.D_used == 896


def test_recorded_genuine_traces_and_audit_rejects_corruption():
    path = Path(__file__).parents[1]/"docs/results/autonomous_divide05b_divmod.json"
    report = json.loads(path.read_text())
    for case in report["cases"]:
        audit = d.audit_divmod_trace(case["emitted_tokens"], case["a"], case["b"])
        assert audit["arithmetic_exact"] and audit["divmod_exact"]
        assert audit["correction_bound_holds"]
    case = next(c for c in report["cases"] if c["a"] == d.MASK32 and c["b"] == 3)
    for offset in (191, 241, 249):
        corrupted = case["emitted_tokens"].copy()
        corrupted[offset] += 1
        audit = d.audit_divmod_trace(corrupted, case["a"], case["b"])
        assert not audit["arithmetic_exact"]
        assert audit["first_error"]["offset"] == offset
        assert audit["divmod_exact"] == (offset != 241)
    assert report["input_contract"]["physical_forward_calls"] == 250
    assert report["input_contract"]["batch_size"] == len(report["cases"])
    assert report["input_contract"]["total_emitted_sequence_tokens"] == 250*len(report["cases"])
