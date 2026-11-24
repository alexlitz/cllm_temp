"""pytest gates for the looping-Doom driver pieces (CPU, about a minute).

    PYTHONHASHSEED=0 python -m pytest c4_min/doom_indefinite/test_gates.py -q
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import common as C  # noqa: E402
import gate_signed_div as G  # noqa: E402
import translate_signed as TS  # noqa: E402


def _ref_run(ps, bridged):
    code, checks = G.program(ps, bridged)
    ref = C.make_reference_class()(code, b"", 0x10000000)
    want = {pc: (op, x, y) for pc, op, x, y in checks}
    bad = done = 0
    while not ref.halted:
        ref.step(None)
        if ref.pc in want:
            op, x, y = want[ref.pc]
            exp = G.c_div(x, y) if op == TS.DIV else G.c_mod(x, y)
            done += 1
            bad += int((ref.ax & C.MASK) != exp or ref.sp != 0x10000000)
    return done, bad


def test_bridge_on_reference_2000_pairs():
    """The helper routines, executed with UNSIGNED DIV/MOD, give C signed results."""
    ps = G.pairs(2000, 7)
    done, bad = _ref_run(ps, True)
    assert done == 4000 and bad == 0


def test_bare_unsigned_divmod_is_not_signed():
    """Negative control: without the bridge the same operands do differ."""
    done, bad = _ref_run(G.pairs(400, 7), False)
    assert done == 800 and bad > 0


def test_bridge_on_shipped_fp64_machine():
    import torch
    torch.set_num_threads(1)
    r = G.run("fp64", G.pairs(24, 11), True)
    assert r["operations"] == 48 and r["differ_from_signed"] == 0
    assert r["machine_vs_reference_register_diffs"] == 0 and r["halted"] == [True, True]


def test_translation_shape():
    code, _data, argc_at, _hdr = C.load_c4img()
    t, src = TS.translate_doom_signed(code, argc_at)
    assert len(t) == len(src) == 894559
    n_div = sum(1 for op, _ in code if op in (TS.DIV, TS.MOD))
    # every source DIV/MOD became a call; the only DIV/MOD left are the two in the helpers
    assert sum(1 for op, _ in t if op in (TS.DIV, TS.MOD)) == 2
    assert sum(1 for (op, _), s in zip(t, src) if op == TS.JSR and s is not None
               and code[s][0] in (TS.DIV, TS.MOD)) == n_div


def test_input_rule_delivers_one_tic_late():
    out = bytearray()
    h = C.Host(out)
    assert h.read_stdin(64) == b"\xff\x00"          # batch 0 at start
    out += b"0" * 128000 + b"\n"                    # frame 0
    h.after_output()
    assert h.frames == 1 and len(out) == 0          # drained
    assert h.read_stdin(64) == b""                  # the read right after the newline
    assert h.read_stdin(64) == b"\xff\x00"          # batch 1, one tic later
