"""CPU checks of emitted-token arithmetic; these are not HF integration results."""
import pytest
import torch
from types import SimpleNamespace

from c4_min import autonomous_divide05b as d


@pytest.fixture(scope="module", autouse=True)
def bounded_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def state(families, values=None):
    x = torch.zeros(len(families), d.L.hidden)
    x[:, d.L.ONE] = 1
    for row, family in enumerate(families):
        x[row, d._tag_lane(family)] = 1
        if values is not None:
            x[row, d.L.BYTE + values[row]] = 1
    return x


def apply(x, spec):
    # Evaluate the exact FFN spec; omit only identically zero matrix columns.
    active = ((spec["W_up"] != 0).any(0) | (spec["W_gate"] != 0).any(0)).nonzero().flatten()
    output = (spec["W_down"] != 0).any(1).nonzero().flatten()
    up = x[:, active] @ spec["W_up"][:, active].T + spec["b_up"]
    gate = x[:, active] @ spec["W_gate"][:, active].T + spec["b_gate"]
    y = x.clone()
    y[:, output] += (torch.nn.functional.silu(up) * gate) @ spec["W_down"][output].T
    return y


def test_complement_keeps_explicit_borrow_and_uses_2_pow_41():
    cases = [(k, nibble, borrow) for k in range(11)
             for nibble in range(16) for borrow in range(2 if k else 1)]
    x = state(["AC17" if k == 0 else f"CN{k-1}" for k, _, _ in cases],
              [16 * borrow for _, _, borrow in cases])
    x[:, d.L.SNIB] = torch.tensor([nibble for _, nibble, _ in cases])
    y = apply(x, d._cn_comp_spec(d.L.hidden))
    expected = []
    for k, nibble, borrow in cases:
        delta = (2 if k == 10 else 0) - nibble - borrow
        expected.append((delta & 15) + 16 * int(delta < 0))
    torch.testing.assert_close(y[:, d.L.CMPS], torch.tensor(expected, dtype=d.DT), atol=.02, rtol=0)


def test_complement_column_floor_handles_multi_product_carries():
    totals = list(range(0, 1816, 7)) + [239, 240, 255, 256, 511, 1799, 1800, 1815]
    x = state(["CN6"] * len(totals))
    x[:, d.L.SNTOT] = torch.tensor(totals)
    y = apply(x, d._cn_floor_spec(d.L.hidden))
    torch.testing.assert_close(y[:, d.L.SNFT], torch.tensor(totals, dtype=d.DT) // 16,
                               atol=.02, rtol=0)


def test_shift_keeps_column_10_carry_and_top_carry_without_band_alias():
    x = state(["BC19"] + [f"X2N{j-1}" for j in range(1, 11)])
    for j in range(11):
        x[j, d.L.CVALX + j] = 3 + j
        if j < 10:
            x[j, d.L.BTCA + 10 + j] = 16 * j
    x[:, d.L.GTCA] = 999  # Adjacent band is not product column 20.
    y = apply(x, d._x2_tot_spec(d.L.hidden))
    expected = [16 * j + 3 + j if j < 10 else 13 for j in range(11)]
    torch.testing.assert_close(y[:, d.L.SNTOT], torch.tensor(expected, dtype=d.DT), atol=.01, rtol=0)
    assert d.L.ATCA + 18 <= d.L.BTCA
    assert d.L.CVAL + 11 <= d.L.CVALX
    assert d.L.CVALX + 11 <= d.L.BNIB
    assert d.L.D_used <= 896


def test_byte_borrow_cascade_uses_prior_layer_values():
    cases = [(b, k) for b in [1, 0x100, 0x10000, 0x1000000, 0x1000001, 0xFFFFFFFF]
             for k in range(4)]
    x = state(["EXT" if k == 0 else f"RECIP{k-1}" for _, k in cases],
              [0 if k == 0 else ((b - 1) >> (8 * (k - 1))) & 255 for b, k in cases])
    for row, (b, _) in enumerate(cases):
        x[row, d.L.BV:d.L.BV+4] = torch.tensor([(b >> (8 * j)) & 255 for j in range(4)])
    for baker in [d._bp_a_spec, d._bp_b_spec, d._bp_c_spec]:
        x = apply(x, baker(d.L.hidden))
    expected = [((b - 1) >> (8 * k)) & 255 for b, k in cases]
    torch.testing.assert_close(x[:, d.L.BP], torch.tensor(expected, dtype=d.DT), atol=.03, rtol=0)


@pytest.mark.parametrize("family,count", [("X2N0", 16), ("CN0", 32), ("SD0", 256)])
def test_requant_matches_byte_and_nibble_embedding_conventions(family, count):
    own = "BC19"
    x = state([own] * count)
    x[:, d.L.CMPS] = torch.arange(count)
    triples = [(own, d.L.CMPS, family)]
    x = apply(x, d._requant_s1_spec(d.L.hidden, triples))
    x = apply(x, d._requant_s2_spec(d.L.hidden, triples))
    if family in d.NIBBLE_FAMS:
        scores = x[:, d.L.NH:d.L.NH + 16]
    else:
        scores = torch.stack([x[:, d.L.NH + (v >> 4)] + x[:, d.L.NL + (v & 15)]
                              for v in range(count)], dim=1)
    assert scores.argmax(1).tolist() == list(range(count))


def test_reused_carry_lanes_are_cleared():
    x = state(["AC17", "CN10"])
    x[:, d.L.CVAL:d.L.CVAL + 18] = torch.arange(18) + .37
    x = apply(x, d._with_reset(d._noop_spec(d.L.hidden), range(d.L.CVAL, d.L.CVAL + 18)))
    torch.testing.assert_close(x[:, d.L.CVAL:d.L.CVAL + 18], torch.zeros(2, 18), atol=.00001, rtol=0)


def test_one_step_accuracy_claim_has_integer_counterexample():
    b = 0xA0000000
    seed = round((1 << 32) / b)
    x0 = seed << 8
    x1 = (x0 * ((1 << 41) - b * x0)) >> 40
    assert ((1 << 40) // b, x1) == (409, 384)
    # This ideal rounded seed still misses by 25. A +/-1 result is not guaranteed.


def test_seed_power_of_two_gate_preserves_small_and_large_data():
    values = [0, 1, 2, 17, 255, 2**24, 2**32]
    x = state(["SD3"] * len(values))
    x[:, d.L.SVG] = torch.tensor(values, dtype=d.DT)
    spec = d._empty(d.L.hidden)
    count = d._mul_sat_gate(spec, 0, d.L.SVG, d._tag_lane("SD3"), d.L.SB, 256.0)
    y = apply(x, d._truncate(spec, count))
    torch.testing.assert_close(y[:, d.L.SB], x[:, d.L.SVG] * 256, atol=0, rtol=0)


def test_seed_scalar_does_not_add_one_to_the_reciprocal():
    x = state(["SINKC"] * 4)
    x[:, d.L.RSCALAR] = torch.tensor([1.0, .5, 2**-24, 2**-32])
    y = apply(x, d._seed_sv_spec(d.L.hidden))
    torch.testing.assert_close(y[:, d.L.SV], x[:, d.L.RSCALAR] * 2**32, atol=0, rtol=0)


def test_divisor_one_seed_saturates_without_cancelling_large_float_values():
    for j, own in enumerate(["SINKC", "SD3", "SD2", "SD1"]):
        x = state([own] * 3)
        x[:, d.L.SV] = x[:, d.L.SVG] = torch.tensor([2**32-65536, 2**32, 2**32+65536])
        x[:, d.L.IND1] = torch.tensor([1-1e-6, 1, 1+1e-6])
        x[:, d.L.XV:d.L.XV+4] = 255
        y = apply(x, d._seed_scaled_spec(d.L.hidden, j))
        torch.testing.assert_close(y[:, d.L.SB], torch.full((3,), 255.0), atol=.001, rtol=0)


@pytest.mark.parametrize("iteration", [1, 2, 3])
def test_newton_integer_datapath_against_independent_big_integer_oracle(iteration):
    """Exercise actual FFN specs, with attention/token interfaces supplied exactly.

    This isolates arithmetic from the learned-position gathers and seed. The
    independent oracle is a single Python big-integer Newton expression.
    """
    bs = [1, 2, 3, 5, 255, 256, 65535, 65536, 0xFF0000, 0xF0F0F0F,
          0x80000000, 0xA0000000, 0xFFFFFF00, 0xFFFFFFFF]
    seeds = [min(0xFFFFFFFF, round((1 << 32) / b)) for b in bs]
    xs = [seed << 8 for seed in seeds]
    for _ in range(iteration-1):
        xs = [(x * ((1 << 41) - b*x)) >> 40 for b, x in zip(bs, xs)]
    n = len(bs)
    x = state(["SD0"] * n)
    for row, (b, value) in enumerate(zip(bs, xs)):
        x[row, d.L.BNIB:d.L.BNIB + 8] = torch.tensor([(b >> (4*j)) & 15 for j in range(8)])
        x[row, d.L.SDN:d.L.SDN + 8] = torch.tensor([(value >> (4*(j+2))) & 15 for j in range(8)])
        x[row, d.L.SDN+8:d.L.SDN+10] = torch.tensor([value & 15, (value >> 4) & 15])
    x = apply(x, d._a_products_spec(d.L.hidden))
    a_cols = x[:, d.L.ATCA:d.L.ATCA + 18].clone()
    seed_nibs = x[:, d.L.SDN:d.L.SDN + 10].clone()

    def carry_chain(columns, first, prefix, tot_spec, floor_spec):
        carries = []
        for k in range(columns.shape[1]):
            y = state([first if k == 0 else f"{prefix}{k-1}"] * n)
            base = d.L.ATCA if prefix == "AC" else d.L.BTCA
            y[:, base:base + columns.shape[1]] = columns
            if k:
                y[:, d.L.CIN] = carries[-1]
            y = apply(apply(y, tot_spec), floor_spec)
            carries.append(y[:, d.L.SNFT].round())
        return carries

    a_carry = carry_chain(a_cols, "SD0" if iteration == 1 else "X2N10", "AC", d._a_tot_spec(d.L.hidden),
                          d._a_carry_spec(d.L.hidden, range(18)))
    cn_specs = [baker(d.L.hidden) for baker in
                [d._cn_tot_spec, d._cn_floor_spec, d._cn_nib_spec, d._cn_comp_spec]]
    cn_tokens = []
    for k in range(11):
        y = state(["AC17" if k == 0 else f"CN{k-1}"] * n,
                  [0] * n if k == 0 else cn_tokens[-1])
        y[:, d.L.ATCA:d.L.ATCA + 18] = a_cols
        for j in range(1, 11):
            y[:, d.L.CVAL + j] = a_carry[j-1]
        for spec in cn_specs:
            y = apply(y, spec)
        cn_tokens.append(y[:, d.L.CMPS].round().to(torch.int64).tolist())

    x = state(["CN10"] * n)
    x[:, d.L.SDN:d.L.SDN + 10] = seed_nibs
    for k in range(11):
        x[:, d.L.CNV + k] = torch.tensor([v & 15 for v in cn_tokens[k]])
    x = apply(x, d._b_products_spec(d.L.hidden))
    b_cols = x[:, d.L.BTCA:d.L.BTCA + 20].clone()
    b_carry = carry_chain(b_cols, "CN10", "BC", d._b_tot_spec(d.L.hidden),
                          d._b_carry_spec(d.L.hidden, range(20)))
    x2_specs = [baker(d.L.hidden) for baker in [d._x2_tot_spec, d._x2_floor_spec, d._x2_nib_spec]]
    x2 = [0] * n
    for j in range(11):
        y = state(["BC19" if j == 0 else f"X2N{j-1}"] * n)
        y[:, d.L.BTCA:d.L.BTCA + 20] = b_cols
        for k in range(11):
            y[:, d.L.CVALX + k] = b_carry[k+9]
        for spec in x2_specs:
            y = apply(y, spec)
        for row, value in enumerate(y[:, d.L.SNIB].round().to(torch.int64).tolist()):
            assert 0 <= value < 16
            x2[row] |= value << (4*j)
    assert x2 == [(value * ((1 << 41) - b * value)) >> 40
                  for b, value in zip(bs, xs)]


def test_second_iteration_keeps_all_ten_nibbles_without_widening():
    x = state(["CN0", "X2N10"])
    x[:, d.L.SDN:d.L.SDN+8] = 3
    x[:, d.L.RNIB:d.L.RNIB+10] = torch.arange(10)
    x[:, d.L.ITER2] = torch.tensor([0, 1])
    y = apply(x, d._sdn_override_spec(d.L.hidden))
    assert y[0, d.L.SDN:d.L.SDN+10].round().tolist() == [3]*8 + [0, 0]
    assert y[1, d.L.SDN:d.L.SDN+10].round().tolist() == list(range(2, 10)) + [0, 1]
    assert d.L.D_used == 896


def test_complement_borrow_tolerates_small_accumulated_roundoff():
    x = state(["CN1", "CN1", "CN9", "CN9"], [16, 16, 16, 16])
    x[:, d.L.SNIB] = torch.tensor([-.02, .02, .98, 1.02])
    y = apply(x, d._cn_comp_spec(d.L.hidden))
    torch.testing.assert_close(y[:, d.L.CMPS], torch.tensor([31.02, 30.98, .02, -.02]), atol=.002, rtol=0)


def empty_attention():
    return SimpleNamespace(**{name: SimpleNamespace(weight=torch.zeros(rows, d.L.hidden))
                              for name, rows in [("q_proj", 896), ("k_proj", 128),
                                                 ("v_proj", 128), ("o_proj", 896)]})


def test_gqa_recency_cannot_override_a_family_match():
    attention = empty_attention()
    d._add_recency(attention, 1, 11)
    for head in range(1, 12):
        q = attention.q_proj.weight[head*d.HD+9, d.L.ONE]
        k = attention.k_proj.weight[(head//7)*d.HD+9, d.L.ONE]
        maximum_recency_swing = 2 * abs(float(q*k)) / 8
        content_gap = d.AW**2 / 8
        assert maximum_recency_swing < content_gap


def test_stop_attention_reads_the_latest_completed_ordinal():
    attention = empty_attention()
    d._add_done_head(attention)
    head, kv = 12, 1
    slow = d.SLOW_LANES[head % 8]
    tag = d._tag_lane("X2N10")
    q = attention.q_proj.weight[head*d.HD+slow, d.L.GQ+head]
    current_content = q * attention.k_proj.weight[kv*d.HD+slow, tag] / 8
    sink_score = q * attention.k_proj.weight[kv*d.HD+slow, d.L.BOSLANE] / 8
    oscillation = (attention.q_proj.weight[head*d.HD+10, d.L.GQ+head]
                   * attention.k_proj.weight[kv*d.HD+10, tag] / 8)
    frequency = 1e6 ** (-10/32)
    current_score = current_content + oscillation
    previous_score = current_content + oscillation * torch.cos(torch.tensor(60*frequency))
    weights = torch.softmax(torch.stack([sink_score, previous_score, current_score]), 0)
    for ordinal in range(3):
        value = attention.v_proj.weight[kv*d.HD+35, d.L.BYTE+16*ordinal]
        assert value == ordinal
        assert float(weights[-1]*value) == pytest.approx(ordinal, abs=1e-6)


def test_second_iteration_start_emits_nonzero_carry_without_extra_phase_write():
    x = state(["X2N10"])
    x[:, d.L.ATCA] = 15*15
    x = apply(x, d._a_tot_spec(d.L.hidden))
    x = apply(x, d._a_carry_spec(d.L.hidden, range(7)))
    assert x[0, d.L.SNFT].round().item() == 14
    x = apply(x, d._requant_s1_spec(d.L.hidden, [("X2N10", d.L.SNFT, "AC0")]))
    x = apply(x, d._requant_s2_spec(d.L.hidden, [("X2N10", d.L.SNFT, None)]))
    assert x[0, d.L.NL:d.L.NL+16].argmax().item() == 14
    assert x[0, d.L.PH+d._ph_index("AC0")] == 0


def test_reciprocal_tokens_encode_iteration_without_losing_the_data_nibble():
    x = state(["BC19"]*48)
    for ordinal in range(3):
        rows = slice(16*ordinal, 16*(ordinal+1))
        x[rows, d.L.SNIB] = torch.arange(16)
        x[rows, d.L.ITER2] = int(ordinal > 0)
        x[rows, d.L.DONE] = max(0, ordinal-1)
    x = apply(x, d._requant_s2_spec(d.L.hidden, [("BC19", d.L.SNIB, "X2N0")]))
    scores = torch.stack([x[:, d.L.NH+(v & 15)] + x[:, d.L.BYTE+v] for v in range(48)], 1)
    assert scores.argmax(1).tolist() == list(range(48))


def test_third_iteration_gate_and_full_trace_accuracy_are_separate():
    b, seed = (1 << 33)//3, 2
    prefix = [d.MARK_ID["EXT"]] + [d.fam_token(f"RECIP{k}", ((b-1) >> (8*k)) & 255)
                                   for k in range(4)] + [d.MARK_ID["SINKC"]]
    prefix += [d.fam_token(f"SD{3-j}", (seed >> (8*(3-j))) & 255) for j in range(4)]
    tokens = prefix[:]
    value = seed << 8
    for ordinal in range(3):
        encoded, value = d._reference_newton_tokens(b, value, ordinal)
        tokens.extend(encoded)
        if ordinal == 1:
            report = d.audit_newton_iterations(tokens + [d.fam_token("A0M", 0)], b, 2)
            assert report["arithmetic_exact"]
            assert not report["within_one"]
    tokens.append(d.fam_token("A0M", 0))
    report = d.audit_newton_iterations(tokens, b, 3)
    assert report["arithmetic_exact"] and report["within_one"]
    tokens[119] -= 16  # Same data nibble, wrong iteration ordinal.
    report = d.audit_newton_iterations(tokens, b, 3)
    assert not report["arithmetic_exact"]
    assert report["first_error"]["offset"] == 119
