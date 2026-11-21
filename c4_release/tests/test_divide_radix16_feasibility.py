"""Component gates for an explicitly rejected strict-frame candidate."""
import pytest
import torch

from c4_min import divide_radix16_feasibility as d


@pytest.fixture(scope="module", autouse=True)
def bounded_threads():
    previous=torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def cases():
    return [(d.MASK,16),(d.MASK-1,d.MASK),(0x12345678,0x10101),(16,16)]


def test_fp32_stock_swiglu_arithmetic_control(cases):
    report=d.probe(cases,normalize=False)
    assert report["quotient_exact"] == len(cases)
    assert report["rounded_remainder_exact"] == len(cases)
    assert report["all_intermediate_limbs_within_half_unit"] == len(cases)
    assert report["stages"] == 21
    assert max(report["ffn_units"]) < d.INTERMEDIATE
    assert report["scratch_channels"] == 109
    assert not report["causal_model_run"]


def test_actual_vm_rmsnorm_exposes_scalar_state_failure(cases):
    report=d.probe(cases,norm_k=3000.,background_channels=64)
    assert report["rounded_remainder_exact"] < len(cases)
    assert report["all_intermediate_limbs_within_half_unit"] < len(cases)
    assert any(case["first_failure"] is not None for case in report["cases"])
    # This negative gate prevents the arithmetic-only control being presented
    # as a successful normalized or causal strict-frame divider.
    assert not report["mod_byte_decoder_implemented"]
    assert not report["small_divisors_implemented"]


def test_leading_nibble_shortcut_rejects_unsupported_small_divisors():
    with pytest.raises(AssertionError,match="Small divisors"):
        d.probe([(123,15)],normalize=False)


@torch.inference_mode()
def test_compensated_linear_primitive_reduces_first_order_scale_error():
    factors=torch.tensor([.999,.9999921321868896,1.,1.00001])
    x=torch.zeros(len(factors),d.HIDDEN)
    x[:,d.L.ONE]=factors
    x[:,d.L.UL]=.625*factors
    outputs=[]
    for compensate in (False,True):
        c=d.Compiler(compensate_linear=compensate)
        c.linear({d.L.UL:1.},{d.L.UH:1.})
        outputs.append(c.compile()(x)[:,d.L.UH])
    raw_error=(outputs[0]-.625).abs()
    corrected_error=(outputs[1]-.625).abs()
    assert corrected_error.max() < 3e-6
    assert corrected_error[0] < raw_error[0]/100
    assert corrected_error[1] < raw_error[1]/8
