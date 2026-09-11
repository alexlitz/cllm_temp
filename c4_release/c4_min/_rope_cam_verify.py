"""GOAL 2 verification: the #923 whole-ISA pipeline's FOUR baked CAMs
(register / code / memory / recip-sink) run under RoPE + NORMAL softmax, byte-exact.

This probe confirms, on the REAL assembled forward (``_e2e_inline_bake_916.build_sparse``),
that:

  (1) the attention forward is RoPE + PLAIN ``torch.softmax`` (NOT softmax1, NOT ALiBi);
  (2) each of the 4 CAMs delivers a byte-exact read through that forward:
        * register CAM  — reconstruct SP/BP/STACK0 from the frame tokens;
        * code CAM      — fetch mem_code[PC] (op + imm), address-keyed on the code frames
                          (every branch step re-fetches via this CAM);
        * memory CAM    — LI after SI (address-keyed load, latest-write-wins);
        * recip sink    — the DIV/MOD reciprocal 1/b sink (the ONE CAM whose formula IS
                          softmax1's ``1/(1+Σ)`` — realised via a REAL BOS/sink row at
                          logit 0 under NORMAL softmax, the proven normal-softmax==softmax1
                          BOS-sink equivalence).

``C4_ATTN_LEGACY``: the #923 pipeline has NO softmax1+ALiBi forward to fall back to —
the 4 CAMs are baked for RoPE + normal softmax and there is no alternate legacy forward
in the pipeline (the softmax1+ALiBi legacy head lives only in the separate min-flop
runtime's READ head, ``nibble_io_position``, gated by its own ``C4_ATTN_LEGACY``).  So
here ``C4_ATTN_LEGACY=1`` is REJECTED with a clear message rather than silently ignored.

Run:  PYTHONHASHSEED=0 OMP_NUM_THREADS=4 C4_VM_CACHE_DIR=... C4_LOGSINK_DIV=1 \
      python -u -m c4_min._rope_cam_verify
"""
from __future__ import annotations

import os

os.environ.setdefault("C4_LOGSINK_DIV", "1")

M = 0xFFFFFFFF


def _assert_rope_normal_softmax():
    """Confirm the SparseLeanVM attention is RoPE + normal softmax (source-level)."""
    import inspect
    from . import _e2e_inline_bake_916 as E
    src = inspect.getsource(E.SparseLeanVM._attn)
    assert "_apply_rope(q" in src and "_apply_rope(k" in src, "RoPE not applied in _attn"
    assert "torch.softmax(scores" in src, "not plain softmax"
    assert "alibi" not in src.lower(), "ALiBi present in the pipeline forward"
    # softmax1 would be an explicit (1 + Σ) denominator, not torch.softmax; assert none.
    assert "softmax1" not in src.lower(), "softmax1 present in the pipeline forward"
    src2 = inspect.getsource(E.SparseLeanVM._rope_cos_sin)
    assert "inv_freq" in src2, "no RoPE inv_freq ladder"
    return True


def _decode(state, L, base):
    from .nibble_pure_forward_complete import _decode_reg_from_nibbles
    return _decode_reg_from_nibbles(state, L, base) & M


def verify():
    import torch  # noqa
    from . import _e2e_inline_bake_916 as E
    from . import _e2e_battery_916 as B
    from . import qwen_full_vm as Q
    from . import isa

    if os.environ.get("C4_ATTN_LEGACY", "0") not in ("0", "", "false", "False"):
        raise SystemExit(
            "C4_ATTN_LEGACY is not supported by the #923 pipeline: its register/code/"
            "memory/recip CAMs are baked for RoPE + NORMAL softmax and the pipeline has "
            "no softmax1+ALiBi forward to fall back to (that legacy head lives only in "
            "the min-flop runtime's READ head). RoPE + normal softmax is the sole path.")

    print("=" * 90)
    print("GOAL 2: #923 pipeline CAMs under RoPE + NORMAL softmax — byte-exact verify")
    print("=" * 90)

    E._rss_watchdog(6000)
    ok_forward = _assert_rope_normal_softmax()
    print(f"  [1] forward = RoPE + plain torch.softmax (no ALiBi / softmax1): {ok_forward}")

    vm, info = E.build_sparse("full")
    L = vm.QL.L
    print(f"      assembled {info['n_layers']} layers; attn CAM layers "
          f"{info['attn_layers']} = register(0)/code/memory/recip")

    results = {}

    # ---- (A) REGISTER CAM: reconstruct SP/BP/STACK0 from the frame tokens. ----
    reg_state = {"PC": 0, "AX": 0xDEADBEEF, "SP": 0x0001F400,
                 "BP": 0x0001F3F0, "STACK0": 0x12345678}
    code = isa.assemble([("IMM", 0)])
    x = Q._build_stream_and_overlay(vm, code, reg_state, [], None)
    st = vm.forward(x, q_positions=None)[0, -1]
    reg_ok = 0
    for r, base in (("SP", L.SP), ("BP", L.BP), ("STACK0", L.STACK0)):
        got = _decode(st, L, base)
        want = reg_state[r] & M
        reg_ok += int(got == want)
        print(f"  [2] register CAM  {r:<6} got={got:#010x} want={want:#010x} "
              f"{'OK' if got == want else 'FAIL'}")
    results["register-CAM"] = (reg_ok, 3)

    # ---- (B) CODE + MEMORY CAM: the multi-op corpus (branches re-fetch via the code
    #          CAM; LI/SI use the memory CAM). Byte-exact vs isa.interpret. ----
    progs = dict(B.multiop_programs())
    cm_ok = cm_tot = 0
    for name, prog in progs.items():
        cm_tot += 1
        r = E.run_program(vm, isa.assemble(prog), max_steps=120)
        cm_ok += int(bool(r["exact"]))
        if not r["exact"]:
            print(f"       {name}: FAIL ax={r['ax_trace']} ref={r['ref_trace']}")
    results["code+memory-CAM(multiop)"] = (cm_ok, cm_tot)
    print(f"  [3] code + memory CAM (multi-op corpus): {cm_ok}/{cm_tot} byte-exact")

    # ---- (C) MEMORY CAM latest-write-wins: store 77@5, RE-store 42@5, LI@5 -> 42.
    #          SI stores STACK0 to mem[AX]; the second store to the SAME address must
    #          win (RoPE recency tiebreak among same-address stores). ----
    mem_prog = [("IMM", 77), ("PSH", 0), ("IMM", 5), ("SI", 0),
                ("IMM", 42), ("PSH", 0), ("IMM", 5), ("SI", 0),
                ("IMM", 5), ("LI", 0), ("HALT", 0)]
    r = E.run_program(vm, isa.assemble(mem_prog), max_steps=40)
    want_lw = isa.interpret(isa.assemble(mem_prog), max_steps=40)[-1]  # reference = 42
    lw_ok = int(bool(r["exact"]) and r["ax_trace"] and r["ax_trace"][-1] == want_lw)
    got_lw = r['ax_trace'][-1] if r['ax_trace'] else None
    results["memory-CAM(latest-write)"] = (lw_ok, 1)
    print(f"  [4] memory CAM latest-write-wins (SI 77@5; SI 42@5; LI@5): "
          f"got={got_lw} want={want_lw} {'OK' if lw_ok else 'FAIL'}")

    # ---- (D) RECIP SINK CAM: DIV across the byte-exact range (1/b BOS sink). ----
    div_cases = [(1788, 7), (60000, 7), (40963, 256), (255, 3), (100, 7), (65535, 255)]
    rc_ok = 0
    for a, b in div_cases:
        got = B._run_one_op_32bit(vm, "DIV", a, b) & M
        rc_ok += int(got == (a // b) & M)
    results["recip-sink-CAM(DIV)"] = (rc_ok, len(div_cases))
    print(f"  [5] recip-sink CAM (DIV via 1/b BOS-sink): {rc_ok}/{len(div_cases)}")

    print("\n" + "=" * 90)
    allok = all(o == t for o, t in results.values())
    for k, (o, t) in results.items():
        print(f"  {k:<26}: {o}/{t}")
    print(f"\n  ALL 4 CAMs RoPE + normal-softmax byte-exact: {allok}")
    print(f"  peak RSS: {E._rss_mb()} MB")
    return allok


if __name__ == "__main__":
    ok = verify()
    print(f"\nGOAL2 ROPE-CAM VERIFY PASS: {ok}")
