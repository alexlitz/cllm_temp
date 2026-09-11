"""The FUSED FULL VM runs through a genuine ``Qwen2Model.forward`` — compute AND
control in one forward per step. Every test drives programs through an actual
``transformers`` ``Qwen2Model`` (RoPE + RMSNorm + plain-softmax GQA + SwiGLU) with
the whole VM step baked in, and asserts argmax-exactness vs the ``isa.interpret``
reference. See ``c4_min/qwen_full_vm.py``.
"""
from __future__ import annotations

import pytest

from c4_min import isa
from c4_min import qwen_full_vm as Q
from c4_min import qwen_full_vm_corpus as C


# The FUNCTION opcodes (JSR/ENT/ADJ/LEV) are interpreted by ``isa.interpret`` on
# the qwen-full-vm-fuse ISA, but the chat-interface-eliza-io base ISA that this
# branch is built on carries the §File Operations opcodes (OPEN/READ/CLOS/PRTF) —
# which ELIZA's tool-use I/O needs — INSTEAD of the JSR/ENT/LEV interpreter (the
# two ISA variants are exclusive in the current tree). So the function-family
# reference check raises ``NotImplementedError`` here. ELIZA needs the file ISA,
# not functions, so those tests are skipped on this branch (the qwen VM itself
# still bakes the function dispatch; only the reference oracle is absent).
# The two ISA variants are exclusive: the fuse ISA INTERPRETS JSR/ENT/LEV but drops
# the file opcodes; the base (this branch's) ISA carries READ/PRTF and does NOT
# interpret functions (``isa.interpret`` raises on JSR). Presence of the READ file
# opcode is the discriminator (only the base/file ISA has it in ``NAMES``).
_FUNCS_IN_ISA = getattr(isa, "READ", None) not in getattr(isa, "NAMES", {})
_skip_no_func_isa = pytest.mark.skipif(
    not _FUNCS_IN_ISA,
    reason="base ISA carries the file opcodes (READ/PRTF for ELIZA) not the "
           "JSR/ENT/LEV interpreter; function reference check is absent")


@pytest.fixture(scope="module")
def vm_base():
    return Q.build(code_size=24, subset=Q.SUBSET_BASE)


@pytest.fixture(scope="module")
def vm_memcmp():
    return Q.build(code_size=24, subset=Q.SUBSET_MEM_CMP)


def _exact(vm, prog):
    return Q.run_program(vm, isa.assemble(prog), max_steps=48)


# -- the model is a genuine Qwen2 (not a look-alike), fits stock 0.5B for base --
def test_it_is_a_real_qwen2_model(vm_base):
    from transformers.models.qwen2 import Qwen2Model
    assert isinstance(vm_base.qmodel, Qwen2Model)
    cfg = vm_base.qmodel.config
    assert cfg.num_attention_heads == 14 and cfg.num_key_value_heads == 2   # GQA
    assert cfg.hidden_act == "silu"                                         # SwiGLU
    assert cfg.rms_norm_eps == 1e-6                                         # RMSNorm
    assert cfg.head_dim == 64 and cfg.rope_theta == 1_000_000.0            # RoPE ladder


def test_base_subset_fits_stock_0_5b(vm_base):
    """The base op-family model fits the STOCK Qwen2.5-0.5B budget."""
    assert vm_base.hidden_size <= 896        # stock hidden_size
    assert vm_base.intermediate_size <= 4864  # stock intermediate_size
    assert vm_base.n_layers <= 24            # stock num_hidden_layers
    assert vm_base.fits_stock


# -- arith / branch / control through the fused forward ----------------------
@pytest.mark.parametrize("a,b", [(3, 4), (200, 55), (255, 1)])
def test_add_through_qwen(vm_base, a, b):
    r = _exact(vm_base, [("IMM", a), ("PSH", 0), ("IMM", b), ("ADD", 0), ("HALT", 0)])
    assert r["exact"], r


@pytest.mark.parametrize("a,b", [(9, 4), (7, 9), (0, 1)])
def test_sub_through_qwen(vm_base, a, b):
    r = _exact(vm_base, [("IMM", a), ("PSH", 0), ("IMM", b), ("SUB", 0), ("HALT", 0)])
    assert r["exact"], r


def test_branch_bz_bnz_jmp(vm_base):
    assert _exact(vm_base, [("IMM", 0), ("BZ", 3), ("IMM", 99), ("IMM", 7),
                            ("HALT", 0)])["exact"]
    assert _exact(vm_base, [("IMM", 1), ("BNZ", 3), ("IMM", 99), ("IMM", 7),
                            ("HALT", 0)])["exact"]
    assert _exact(vm_base, [("JMP", 2), ("IMM", 99), ("IMM", 5), ("HALT", 0)])["exact"]


def test_loop_backbranch(vm_base):
    r = _exact(vm_base, [("IMM", 3), ("PSH", 0), ("IMM", 1), ("SUB", 0),
                         ("BNZ", 1), ("HALT", 0)])
    assert r["exact"], r


# -- #691 BUG 2 regression: a countdown from >= 64 runs > 256 VM steps (each loop
#    body is PSH/IMM/SUB/BNZ = 4 steps, so 4n+2 > 256 for n >= 64).  The default
#    isa.interpret cap (max_steps=256) TRUNCATED the golden while the driver ran the
#    loop to completion, so the correct model trace mismatched a short reference.
#    run_program now runs the oracle to the SAME step budget; the model counts down
#    byte-exact across the nibble-carry boundaries (100 = 0x64, 200 = 0xC8).
@pytest.mark.parametrize("n", [50, 63, 64, 99, 100, 101, 200, 255])
def test_countdown_over_256_steps(vm_base, n):
    code = isa.assemble([("IMM", n), ("PSH", 0), ("IMM", 1), ("SUB", 0),
                         ("BNZ", 1), ("HALT", 0)])
    r = Q.run_program(vm_base, code, max_steps=n * 4 + 20)
    assert r["exact"], (n, len(r["ax_trace"]), len(r["ref_trace"]))
    assert r["ax_trace"][-1] == 0                 # counted all the way to 0
    assert len(r["ref_trace"]) == 4 * n + 2       # full trace, not the 256 cap


# -- FUNCTIONS (JSR/ENT/ADJ/LEV) through the fused forward -------------------
@_skip_no_func_isa
def test_function_call_leaf(vm_base):
    """main JSRs a leaf that ENTers a frame, returns 42, LEVs back."""
    r = _exact(vm_base, [("IMM", 0), ("JSR", 4), ("PSH", 0), ("HALT", 0),
                         ("ENT", 0), ("IMM", 42), ("LEV", 0)])
    assert r["exact"], r


@_skip_no_func_isa
def test_function_nested_calls(vm_base):
    """main -> f -> g; g returns 0x37 propagated back through two frames."""
    r = _exact(vm_base, [("IMM", 1), ("JSR", 4), ("HALT", 0), ("NOP", 0),
                         ("ENT", 0), ("JSR", 8), ("LEV", 0), ("NOP", 0),
                         ("ENT", 0), ("IMM", 0x37), ("LEV", 0)])
    assert r["exact"], r


@_skip_no_func_isa
def test_function_adj_ent(vm_base):
    assert _exact(vm_base, [("IMM", 0x99), ("PSH", 0), ("ADJ", 1),
                            ("IMM", 0x11), ("HALT", 0)])["exact"]
    assert _exact(vm_base, [("ENT", 8), ("IMM", 5), ("HALT", 0)])["exact"]


# -- comparisons through the fused forward -----------------------------------
@pytest.mark.parametrize("op,a,b,want", [
    ("EQ", 5, 5, 1), ("EQ", 7, 9, 0), ("NE", 7, 9, 1), ("LT", 7, 9, 1),
    ("GT", 9, 7, 1), ("LE", 9, 7, 0), ("GE", 9, 7, 1),
])
def test_cmp_through_qwen(vm_memcmp, op, a, b, want):
    r = _exact(vm_memcmp, [("IMM", a), ("PSH", 0), ("IMM", b), (op, 0), ("HALT", 0)])
    assert r["exact"], r
    assert r["ax_trace"][-1] == want


# -- #691 BUG 1 regression: the ORDERING compares (LT/GT/LE/GE) must NOT
#    degenerate to a constant.  Without the cmp-finalize block CMP_GT/CMP_LT stay 0,
#    so LT/GT always returned 0 and LE/GE always 1, REGARDLESS of operands (passing
#    only when the constant happened to be the correct answer).  This matrix drives
#    BOTH orderings of every op across the byte range (incl. equal, a<b, a>b, the
#    0/255 boundary and 128-255 "negative bytes") and checks the model matches
#    isa.interpret (the unsigned 8-bit-fold order, which == signed for values <2^31).
@pytest.mark.parametrize("op", ["EQ", "NE", "LT", "GT", "LE", "GE"])
@pytest.mark.parametrize("a,b", [
    (0, 0), (5, 5), (255, 255), (7, 9), (9, 7), (0, 255), (255, 0),
    (200, 100), (100, 200), (128, 127), (127, 128), (255, 254), (254, 255),
])
def test_cmp_ordering_matrix_through_qwen(vm_memcmp, op, a, b):
    r = _exact(vm_memcmp, [("IMM", a), ("PSH", 0), ("IMM", b), (op, 0), ("HALT", 0)])
    assert r["exact"], (op, a, b, r)


# -- memory (SI/LI) + variables + ZFOD through the fused forward -------------
def test_memory_store_load(vm_memcmp):
    r = _exact(vm_memcmp, [("IMM", 5), ("PSH", 0), ("IMM", 0x23), ("SI", 0),
                           ("IMM", 5), ("LI", 0), ("HALT", 0)])
    assert r["exact"], r


def test_memory_zfod_unwritten_reads_zero(vm_memcmp):
    """An unwritten address loads 0 (softmax1 ZFOD reproduced by the BOS sink)."""
    r = _exact(vm_memcmp, [("IMM", 50), ("LI", 0), ("HALT", 0)])
    assert r["exact"] and r["ax_trace"][-1] == 0, r


def test_memory_latest_write_wins(vm_memcmp):
    """Two stores to one address; the load returns the LATEST (RoPE recency)."""
    r = _exact(vm_memcmp, [("IMM", 30), ("PSH", 0), ("IMM", 1), ("SI", 0),
                           ("IMM", 30), ("PSH", 0), ("IMM", 9), ("SI", 0),
                           ("IMM", 30), ("LI", 0), ("HALT", 0)])
    assert r["exact"] and r["ax_trace"][-1] == 9, r


def test_variable_via_memory(vm_memcmp):
    """A local variable: store x, load it, add — the c4 var idiom."""
    r = _exact(vm_memcmp, [("IMM", 10), ("PSH", 0), ("IMM", 7), ("SI", 0),
                           ("IMM", 10), ("LI", 0), ("PSH", 0), ("IMM", 3),
                           ("ADD", 0), ("HALT", 0)])
    assert r["exact"], r


# -- MUL/DIV/MOD via the EFFICIENT ALU (nibble_alu32, NOT the lookup table) ----
# The efficient ALU replaces the 256x256x3 table (intermediate ~160465 -> ~45 GB)
# with the spec's genuine 32-bit fp32 FFN gadgets: byte MUL schoolbook + base-16
# long division.  It trades that table WIDTH for DEPTH (MUL ~10 blocks, DIV/MOD ~262
# long-division iterations); ``recurrent_divmod`` reuses ONE iteration-body layer 8x
# (Qwen ``layers`` gets repeated module refs).  Built once per module (large model).
@pytest.fixture(scope="module")
def vm_efficient_recurrent():
    return Q.build(code_size=16, subset=Q.SUBSET_MULDIV, efficient_alu=True,
                   recurrent_divmod=True)


def test_efficient_alu_is_not_the_lookup_table(vm_efficient_recurrent):
    """The efficient ALU has NO 256x256 lookup table: intermediate is O(1e3), not the
    ~160465 (45 GB) table width; and the recurrent divmod stores << the applied
    layer count (one reused long-division iteration body)."""
    vm = vm_efficient_recurrent
    assert vm.efficient_alu
    # NOT the ~160465 (45 GB) table wall.  Under the full-32-bit default the schoolbook
    # MUL + tight arithmetic shifter widen the intermediate to ~7.9K (still 20x below the
    # table); the C4_FULL32_K=0 escape build is ~4.3K.  The bound discriminates the table
    # wall from the fp32 gadget path in either config.
    assert vm.intermediate_size < 20000             # NOT the ~160465 table wall
    assert vm.n_applied > vm.n_layers               # recurrent: applies more than stored
    from transformers.models.qwen2 import Qwen2Model
    assert isinstance(vm.qmodel, Qwen2Model)


@pytest.mark.slow
@pytest.mark.parametrize("op,a,b", [
    ("MUL", 6, 7), ("MUL", 12, 12), ("MUL", 200, 3), ("MUL", 16, 16),
    ("DIV", 84, 7), ("DIV", 100, 7), ("DIV", 5, 0),
    ("MOD", 84, 5), ("MOD", 100, 7), ("MOD", 41, 42),
])
def test_muldiv_through_qwen(vm_efficient_recurrent, op, a, b):
    """MUL/DIV/MOD is byte-exact vs isa.interpret (8-bit) AND 32-bit-exact
    vs nibble_muldivmod, through the genuine Qwen2Model.forward.  The efficient
    nibble_alu32 ALU is the ONLY MUL/DIV/MOD path (the 256x256 lookup table is
    removed).  The FULL 32-bit
    result lives in the AX nibble band at the ALU-op step (the trailing HALT reads
    the scalar AX_VAL, folded mod 256), so read the 32-bit value at the op step."""
    from c4_min.nibble_muldivmod import mul32, divmod32, mod32
    vm = vm_efficient_recurrent
    prog = isa.assemble([("IMM", a), ("PSH", 0), ("IMM", b), (op, 0), ("HALT", 0)])
    r = Q.run_program(vm, prog, max_steps=32, mask=0xFFFFFFFF)
    got32 = r["ax_trace"][3]                     # index 3 = the ALU op (IMM;PSH;IMM;OP)
    ref32 = {"MUL": mul32(a, b), "DIV": divmod32(a, b)[0], "MOD": mod32(a, b)}[op]
    assert got32 == ref32, (op, a, b, got32, ref32)                  # 32-bit-exact
    assert [v & 0xFF for v in r["ax_trace"]] == r["ref_trace"]       # 8-bit == isa


# -- SHIFT-VIA-MUL/DIV : SHL/SHR retire the ~20K barrel shifter -------------
# NOTE: shift-via-mul is the C4_FULL32_K=0 (golden-escape) path.  Under the full-32-bit
# DEFAULT, QwenFullLayout forces shift_via_mul=False and routes SHL/SHR through the TIGHT
# arithmetic shifter (byte-exact, sign-aware, whole 32-bit range — the DIV route is
# ~2^16-limited + unsigned).  These two tests exercise the shift-via-mul gating/retirement,
# so they pin C4_FULL32_K=0.
def test_shift_via_mul_gating(monkeypatch):
    """``shift_via_mul`` is enabled ONLY for a subset with BOTH muldiv (the MUL/DIV
    gadgets a shift reuses) and bitwise (the SHL/SHR ops); a muldiv-less bitwise
    subset keeps the barrel shifter, base/muldiv-only subsets are untouched.
    (C4_FULL32_K=0: the full-32 default disables shift-via-mul in favour of the tight
    shifter.)"""
    monkeypatch.setenv("C4_FULL32_K", "0")
    # FULL (bitwise+muldiv) -> on; SHL/SHR ride the MUL/DIV gadgets (alu-shift-* route).
    QLf = Q.QwenFullLayout(24, Q.SUBSET_FULL, efficient_alu=True, shift_via_mul=True)
    assert QLf.shift_via_mul is True
    sf = Q._block_specs(QLf.L, 24, Q.SUBSET_FULL, efficient_alu=True,
                        shift_via_mul=QLf.shift_via_mul)
    names = [n for n, _ in sf]
    assert "alu-shift-onehot" in names and "alu-shift-pow2" in names
    # SHL/SHR own no shifter blocks here (they ride MUL/DIV): no tight/log shift blocks.
    assert not any(n.startswith("bw-tshift") or n.startswith("bw-shift") for n in names)
    # muldiv-LESS bitwise -> off (no MUL/DIV gadget), the SHIFTER owns SHL/SHR.  The
    # DEFAULT shifter is the TIGHT direct-nibble one (C4_TIGHT_SHIFT), NOT the legacy
    # dense barrel select — so the bw-tshift-* pipeline is present, no alu-shift route.
    QLb = Q.QwenFullLayout(24, Q.SUBSET_BITWISE, efficient_alu=True, shift_via_mul=True)
    assert QLb.shift_via_mul is False
    sb = Q._block_specs(QLb.L, 24, Q.SUBSET_BITWISE, efficient_alu=True,
                        shift_via_mul=QLb.shift_via_mul)
    bnames = [n for n, _ in sb]
    assert any(n.startswith("bw-tshift") for n in bnames)         # tight shifter present
    assert "alu-shift-pow2" not in bnames
    # base / muldiv-only carry no SHL/SHR -> off.
    assert Q.QwenFullLayout(24, Q.SUBSET_BASE).shift_via_mul is False
    assert Q.QwenFullLayout(24, Q.SUBSET_MULDIV, efficient_alu=True,
                            shift_via_mul=True).shift_via_mul is False
    # FULL-32-BIT DEFAULT (flag unset): shift-via-mul is FORCED OFF, the tight shifter
    # owns SHL/SHR (arithmetic, whole-range).
    monkeypatch.delenv("C4_FULL32_K", raising=False)
    QLd = Q.QwenFullLayout(24, Q.SUBSET_FULL, efficient_alu=True, shift_via_mul=True)
    assert QLd.shift_via_mul is False
    sd = Q._block_specs(QLd.L, 24, Q.SUBSET_FULL, efficient_alu=True,
                        shift_via_mul=QLd.shift_via_mul)
    dnames = [n for n, _ in sd]
    assert any(n.startswith("bw-tshift") for n in dnames)         # tight shifter default
    assert "alu-shift-pow2" not in dnames


def test_shift_via_mul_retires_the_shifter_weights(monkeypatch):
    """Shift-via-mul RETIRES the standalone shifter: with shift_via_mul OFF the bitwise
    FFN carries the whole TIGHT direct-nibble SHL/SHR pipeline (bw-tshift-*, several K
    nz); with it ON, SHL/SHR ride the MUL/DIV gadgets and the bitwise FFN keeps only the
    OR/XOR/AND bitplanes+combine, adding just a ~1.1K-nz pow2 route (alu-shift-*).  So
    shift-via-mul is the LEANER path (the standalone shifter weights are retired).
    (C4_FULL32_K=0: shift-via-mul is the golden-escape path.)"""
    monkeypatch.setenv("C4_FULL32_K", "0")
    def nz(specs, pred):
        tot = 0
        for name, s in specs:
            if pred(name):
                tot += sum(int((s[k] != 0).sum()) for k in
                           ("W_up", "b_up", "W_gate", "b_gate", "W_down", "b_down")
                           if k in s)
        return tot
    QLoff = Q.QwenFullLayout(24, Q.SUBSET_FULL, efficient_alu=True, shift_via_mul=False)
    off = Q._block_specs(QLoff.L, 24, Q.SUBSET_FULL, efficient_alu=True,
                         shift_via_mul=QLoff.shift_via_mul)
    QLon = Q.QwenFullLayout(24, Q.SUBSET_FULL, efficient_alu=True, shift_via_mul=True)
    on = Q._block_specs(QLon.L, 24, Q.SUBSET_FULL, efficient_alu=True,
                        shift_via_mul=QLon.shift_via_mul)
    bw_off = nz(off, lambda n: n.startswith("bw-"))
    bw_on = nz(on, lambda n: n.startswith("bw-"))
    sh_on = nz(on, lambda n: n.startswith("alu-shift"))
    tshift_off = nz(off, lambda n: n.startswith("bw-tshift"))
    assert tshift_off > 3000                    # tight SHL/SHR pipeline present when OFF
    assert bw_on < bw_off                        # SHL/SHR shifter blocks retired from bw-*
    assert sh_on < 1500                          # tiny pow2 table + operand route
    assert (bw_off - bw_on) > 3000               # the tight shifter (>3K nz) retired
    assert (bw_on + sh_on) < bw_off              # shift-via-mul is the leaner path


@pytest.fixture(scope="module")
def vm_full_shift():
    # FULL subset (bitwise + muldiv); recurrent divmod stores one reused long-division
    # body so the build is light (the shift REUSES the same MUL/DIV gadgets).
    return Q.build(code_size=8, subset=Q.SUBSET_FULL, efficient_alu=True,
                   recurrent_divmod=True, code_from_memory=True, shift_via_mul=True)


@pytest.mark.slow
@pytest.mark.parametrize("op", ["SHL", "SHR"])
@pytest.mark.parametrize("x,n", [
    (5, 0), (5, 1), (5, 7), (1, 15), (1, 31), (5, 32), (5, 40),
    (200, 3), (255, 1), (255, 8), (0x80, 1),
])
def test_shift_via_mul_byte_exact_through_forward(vm_full_shift, op, x, n):
    """SHL/SHR run byte-exact through the REAL Qwen forward.  Under the full-32-bit
    DEFAULT the TIGHT direct-nibble shifter owns SHL/SHR (shift_via_mul forced OFF): it
    writes the whole 32-bit result into the AX nibble band, is bit-exact over the whole
    range and ARITHMETIC-correct for SHR (sign-fill).  Checked at 32-bit (vs
    ``ref_interpret(mask=0xFFFFFFFF)``): SHL logical, SHR arithmetic; all test operands
    are POSITIVE at 32-bit (bit 31 clear) so arithmetic == logical here, but the
    negative-source arithmetic path is covered by ``_full32_battery`` (SHR 2080/2080
    incl 0x80000000>>n) and the standalone tight-shifter tests in test_nibble_bitwise.

    NB — the 8-bit fold comparison uses the 32-bit result's low byte, NOT
    ``isa.interpret``: ``isa.interpret`` is an 8-bit machine that signs a SHR at bit 7
    (a byte >= 0x80 is a negative char), while this Qwen forward is a 32-bit machine
    that signs at bit 31, so their SHR low bytes legitimately differ on a high-bit byte
    operand.  (With ``C4_FULL32_K=0`` the escape build uses shift-via-DIV, LOGICAL for a
    genuinely-negative 32-bit source; the full-32 default's tight shifter IS arithmetic.)"""
    from c4_min.nibble_pure_forward_complete import ref_interpret
    opc = getattr(isa, op)
    prog = [isa.Instr(isa.IMM, x), isa.Instr(isa.PSH), isa.Instr(isa.IMM, n),
            isa.Instr(opc), isa.Instr(isa.HALT)]
    r = Q.run_program(vm_full_shift, prog, max_steps=8, mask=0xFFFFFFFF)
    got32 = r["ax_trace"][3]                     # index 3 = the shift op (IMM;PSH;IMM;OP)
    ref32 = ref_interpret(prog, max_steps=8, mask=0xFFFFFFFF)[3]
    assert got32 == ref32, (op, x, n, got32, ref32)             # 32-bit-exact
    assert (got32 & 0xFF) == (ref32 & 0xFF)                     # 8-bit fold (32-bit view)


# -- the compute really runs in the Qwen forward, not a python gadget --------
def test_compute_is_in_the_qwen_forward(vm_base):
    """Zeroing the Qwen MLPs annihilates the result -> the arithmetic is Qwen's
    own SwiGLU, not a python copy."""
    import torch
    prog = isa.assemble([("IMM", 6), ("PSH", 0), ("IMM", 7), ("ADD", 0), ("HALT", 0)])
    assert Q.run_program(vm_base, prog)["exact"]
    saved = {}
    with torch.no_grad():
        for li, layer in enumerate(vm_base.qmodel.layers):
            for nm, lin in (("g", layer.mlp.gate_proj), ("u", layer.mlp.up_proj),
                            ("d", layer.mlp.down_proj)):
                saved[(li, nm)] = lin.weight.clone()
                lin.weight.zero_()
    got = Q.run_program(vm_base, prog)
    with torch.no_grad():
        for li, layer in enumerate(vm_base.qmodel.layers):
            for nm, lin in (("g", layer.mlp.gate_proj), ("u", layer.mlp.up_proj),
                            ("d", layer.mlp.down_proj)):
                lin.weight.copy_(saved[(li, nm)])
    assert not got["exact"]                 # no MLP -> no compute
    assert Q.run_program(vm_base, prog)["exact"]  # restored


# -- the corpus deliverable: argmax-exact fraction through Qwen2Model.forward -
@_skip_no_func_isa
def test_corpus_base_families_100pct():
    """arith / if / loop / func — the families that fit the STOCK 0.5B budget —
    are 100% argmax-exact through the real Qwen2 forward. (Skipped on the ELIZA/
    file-ISA branch: the base corpus includes func programs that need the
    JSR/ENT/LEV interpreter this branch's ISA trades for the file opcodes.)"""
    rep = C.run(subsets=["base"])
    assert rep["n_pass"] == rep["n_total"], [r for r in rep["results"] if not r["exact"]]
    assert rep["n_total"] >= 20


def test_corpus_memcmp_families_100pct():
    """cmp / memory / var — 100% argmax-exact through the real Qwen2 forward."""
    rep = C.run(subsets=["mem+cmp"])
    assert rep["n_pass"] == rep["n_total"], [r for r in rep["results"] if not r["exact"]]


# -- SELF-EMULATION wall: byte-exact matmul-multiply through the self-emulating VM --
# The measurement module (``measure_self_emulation_wall``) builds a large efficient-ALU
# recurrent VM (~5.6 GB CUDA) — heavy, so this test is BOTH ``@slow`` AND opt-in via
# ``C4_SELF_EMU_DEV`` (unset -> skipped even under ``--runslow``).  It asserts only the
# CHEAP byte-exact core (scalar MAC + tiny [R×1]@[1] matvec) at a small step cap; the
# timing / extrapolation is left to the module's ``main``.
import os as _os


@pytest.mark.slow
@pytest.mark.skipif(not _os.environ.get("C4_SELF_EMU_DEV"),
                    reason="opt-in: set C4_SELF_EMU_DEV=cuda:1 to run the heavy "
                           "self-emulation build (~5.6 GB)")
def test_self_emulation_matvec_byte_exact():
    """The multiply a matmul forward is built from is BYTE-EXACT through the
    self-emulating VM: scalar MAC == numpy/isa, and a tiny [R×1]@[1] matvec matches
    numpy.  Also pins TOKENS-PER-STEP = 7 (structural) and the #702 width-2 divergence."""
    import numpy as np
    from c4_min import measure_self_emulation_wall as M

    dev = _os.environ["C4_SELF_EMU_DEV"]
    vm = M.build_vm(dev)

    # scalar MAC (the matmul multiply), byte-exact.
    r = Q.run_program(vm, isa.assemble(M.scalar_mac_prog(3, 5)), max_steps=16)
    assert r["ax_trace"][-1] == (3 * 5) & 0xFF, r

    # tiny [R×1]@[1] matvec, byte-exact vs numpy.
    W, x0 = [3, 5, 7, 9], 11
    got = [Q.run_program(vm, isa.assemble(M.scalar_mac_prog(w, x0)),
                         max_steps=16)["ax_trace"][-1] for w in W]
    assert got == [int(v) for v in (np.array(W) * x0) & 0xFF], got

    # TOKENS-PER-STEP is the structural pinning quantity: BOS + 5-reg frame + query = 7.
    wins = []
    orig = Q._forward
    def _probe(vm_, xx):
        wins.append(int(xx.shape[1])); return orig(vm_, xx)
    Q._forward = _probe
    try:
        Q.run_program(vm, isa.assemble(M.scalar_mac_prog(3, 5)), max_steps=16)
    finally:
        Q._forward = orig
    assert wins and min(wins) == max(wins) == 7, wins

    # #702: a width-2 dot needs depth-2 -> diverges on the 1-slot machine.
    ref2 = isa.interpret(isa.assemble(M.dot2_prog([3, 5], [10, 4])))[-1]
    got2 = Q.run_program(vm, isa.assemble(M.dot2_prog([3, 5], [10, 4])),
                        max_steps=16)["ax_trace"][-1]
    assert ref2 == 50 and got2 != ref2, (ref2, got2)

    # #692 OVERCOME: the SAME width-2 dot is BYTE-EXACT with the KV-MEMORY-BACKED
    # stack (spill_stack_to_kv) — the depth-1 wall dissolves.  Default(1-slot) still
    # diverges; the KV-backed run matches numpy.  Arbitrary width + a real 2x2 matmul.
    d2 = M.dot_prog([3, 5], [7, 11])
    assert Q.run_program(vm, isa.assemble(d2), max_steps=64,
                         spill_stack_to_kv=True)["ax_trace"][-1] == 76
    assert Q.run_program(vm, isa.assemble(d2), max_steps=64)["ax_trace"][-1] != 76  # wall OFF
    # width-3 / width-4 dots (deeper stack) byte-exact vs numpy.
    for w, x in ([3, 5, 7], [2, 4, 6]), ([1, 2, 3, 4], [5, 6, 7, 8]):
        got = Q.run_program(vm, isa.assemble(M.dot_prog(w, x)), max_steps=128,
                            spill_stack_to_kv=True)["ax_trace"][-1]
        assert got == int(np.dot(w, x)) & 0xFF, (w, x, got)
    # a real 2x2 @ 2x1 matmul: each element one KV-backed dot, byte-exact vs numpy.
    Mm, v = np.array([[3, 5], [7, 2]]), np.array([4, 6])
    mm = [Q.run_program(vm, isa.assemble(M.dot_prog(list(Mm[i]), list(v))),
                        max_steps=128, spill_stack_to_kv=True)["ax_trace"][-1]
          for i in range(2)]
    assert mm == [int(Mm[i] @ v) & 0xFF for i in range(2)], mm
