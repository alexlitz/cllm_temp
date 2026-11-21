"""Literal-answer regressions for the independent byte-memory oracle."""
from c4_min import isa
from c4_min.byte_memory_oracle import byte_ref_steps


def trace(instructions):
    return byte_ref_steps(isa.assemble(instructions))


def store(address, value, op='SI'):
    return [('IMM',address),('PSH',0),('IMM',value),(op,0)]


def test_unaligned_word_and_independent_zero_fill():
    rows=trace(store(0x10003,0x11223344)+[('IMM',0x10002),('LI',0),
               ('IMM',0x10004),('LI',0),('HALT',0)])
    assert rows[5]['ax']==0x22334400
    assert rows[7]['ax']==0x00112233


def test_sc_preserves_neighbor_bytes_and_lc_sign_extends():
    rows=trace(store(0x10004,0x11223344)+store(0x10005,0xffffff80,'SC')+
               [('IMM',0x10004),('LI',0),('IMM',0x10005),('LC',0),('HALT',0)])
    assert rows[7]['mrow']==(0x10005,0x80)
    assert rows[9]['ax']==0x11228044
    assert rows[11]['ax']==0xffffff80


def test_word_wraparound_is_per_byte():
    rows=trace(store(0xffffffff,0x44332211)+[('IMM',0),('LI',0),('HALT',0)])
    assert rows[5]['ax']==0x00443322


def test_same_step_store_forwarding_to_stack():
    for address,value,op,want in ((0x10000,0x11223344,'SI',0x11223344),
                                  (0xffff,0x11223344,'SI',0x00112233),
                                  (0x10001,0x80,'SC',0x00008000)):
        rows=trace(store(address,value,op)+[('HALT',0)])
        assert rows[3]['sp']==0x10000
        assert rows[3]['stk']==want


def test_overlapping_word_stores_compose_bytes():
    rows=trace(store(0x10004,0x11223344)+store(0x10006,0xaabbccdd)+
               [('IMM',0x10004),('LI',0),('HALT',0)])
    assert rows[9]['ax']==0xccdd3344


def test_ent_allocation_wraps_before_stack_read():
    rows=trace([('ENT',0x40000000),('HALT',0)])
    assert rows[0]['sp']==rows[0]['bp']==0xfffc
    assert rows[0]['stk']==0x10000


def test_model_gate_fixtures_have_literal_answers():
    from c4_min.validate_autonomous_byte_memory import programs
    for name,(code,answers,fields) in programs().items():
        rows=byte_ref_steps(code)
        assert rows[-1]['halt'], name
        assert {step:rows[step]['ax'] for step in answers}==answers, name
        for step,want in fields.items():
            assert {k:rows[step][k] for k in want}==want, name


def test_byte_oracle_supports_canonical_arithmetic_semantics():
    for op,left,right,want in [('MUL',0x80000001,3,0x80000003),
                              ('SHL',1,31,0x80000000),('SHL',1,32,0),
                              ('SHL',1,0x100,0),('SHR',0x80000000,31,0xffffffff),
                              ('SHR',0x80000000,32,0xffffffff),
                              ('SHR',0x7fffffff,0xffffffff,0)]:
        rows=trace([('IMM',left),('PSH',0),('IMM',right),(op,0),('HALT',0)])
        assert rows[3]['ax']==want
        assert rows[3]['sp']==0x10000
