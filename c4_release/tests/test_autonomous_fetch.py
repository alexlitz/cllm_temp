"""Independent bounded programs expose low-byte instruction-index aliases."""
import pytest

from c4_min import autonomous_qwen05b as A
from c4_min import validate_autonomous_fetch as F


@pytest.mark.parametrize('name',sorted(F.programs()))
def test_cross_page_fixtures(name):
    code,answer=F.programs()[name]
    trace=A.ref_steps(code,max_steps=8)
    assert trace[-1]['halt']
    assert trace[-1]['ax']==answer
    assert any(row['pc']>=256 for row in trace)
    assert trace[-1]['sp']==trace[-1]['bp']==A.SP_INIT


def test_prompt_refuses_silent_index_wrap():
    with pytest.raises(ValueError,match='16 instruction-index bits'):
        A.build_prompt([A.isa.Instr(A.isa.NOP,0)]*65537)
