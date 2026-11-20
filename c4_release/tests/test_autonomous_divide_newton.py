"""CPU checks of emitted-token arithmetic; these are not HF integration results."""
import pytest
import torch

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
        x[j, d.L.CVAL + j] = 3 + j
        if j < 10:
            x[j, d.L.BTCA + 10 + j] = 16 * j
    x[:, d.L.GTCA] = 999  # Adjacent band is not product column 20.
    y = apply(x, d._x2_tot_spec(d.L.hidden))
    expected = [16 * j + 3 + j if j < 10 else 13 for j in range(11)]
    torch.testing.assert_close(y[:, d.L.SNTOT], torch.tensor(expected, dtype=d.DT), atol=.01, rtol=0)
    assert d.L.ATCA + 18 <= d.L.BTCA
    assert d.L.CVAL + 18 <= d.L.BNIB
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


def test_newton_integer_datapath_against_independent_big_integer_oracle():
    """Exercise actual FFN specs, with attention/token interfaces supplied exactly.

    This isolates arithmetic from the learned-position gathers and seed. The
    independent oracle is a single Python big-integer Newton expression.
    """
    bs = [1, 2, 3, 5, 255, 256, 65535, 65536, 0xFF0000, 0xF0F0F0F,
          0x80000000, 0xA0000000, 0xFFFFFF00, 0xFFFFFFFF]
    seeds = [min(0xFFFFFFFF, round((1 << 32) / b)) for b in bs]
    n = len(bs)
    x = state(["SD0"] * n)
    for row, (b, seed) in enumerate(zip(bs, seeds)):
        x[row, d.L.BNIB:d.L.BNIB + 8] = torch.tensor([(b >> (4*j)) & 15 for j in range(8)])
        x[row, d.L.SDN:d.L.SDN + 8] = torch.tensor([(seed >> (4*j)) & 15 for j in range(8)])
    x = apply(x, d._a_products_spec(d.L.hidden))
    a_cols = x[:, d.L.ATCA:d.L.ATCA + 18].clone()
    seed_nibs = x[:, d.L.SDN:d.L.SDN + 8].clone()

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

    a_carry = carry_chain(a_cols, "SD0", "AC", d._a_tot_spec(d.L.hidden),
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
    x[:, d.L.SDN:d.L.SDN + 8] = seed_nibs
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
            y[:, d.L.CVAL + k] = b_carry[k+9]
        for spec in x2_specs:
            y = apply(y, spec)
        for row, value in enumerate(y[:, d.L.SNIB].round().to(torch.int64).tolist()):
            assert 0 <= value < 16
            x2[row] |= value << (4*j)
    assert x2 == [((seed << 8) * ((1 << 41) - b * (seed << 8))) >> 40
                  for b, seed in zip(bs, seeds)]
