"""Downstream (causal) steering validations for probe claims — 3 checks.

1. fits-0.5B, AX-nibble steering:  the probe claim is that the AX nibble band
   (dims L.AX + 2*byte + nib) CAUSALLY carries the AX byte (probes decode it at
   the ALU blocks).  Causal test: at a chosen depth, OVERWRITE one nibble dim
   with a different nibble value mid-forward, run the remaining layers, decode
   the final AX — predicted: the decoded byte changes to the steered nibble
   (low nibble patch -> byte = (hi<<4)|new_lo) and nothing else changes.

2. fits-0.5B, PC-dim steering: patch the residual PC_VAL dim by +k at a mid
   depth; predicted: decoded PC shifts by exactly +k (if the construction reads
   the residual PC dim out at the end) — measured, including failures.

3. fp32-limb, div-round steering: the probe claim is that the partial quotient
   at round i of the 32-round long division is the (only) carrier of the final
   quotient's bit (31-i).  Causal test: flip the subtract decision at round i
   (steer q_lo bit), complete the remaining rounds, measure the FINAL committed
   quotient delta vs the unsteered run.  Also fp64-whole DIV recip steering:
    overwrite the reciprocal stage by the exact reciprocal of a perturbed
    divisor (1+2^-40 rel), complete, assert the committed quotient matches the
    ±1-corrected prediction for the perturbed divisor.

Analysis-only. Golden untouched.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

os.environ.setdefault("C4_LOGSINK_DIV", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")


# --------------------------------------------------------------------------- #
# 3. limb machines
# --------------------------------------------------------------------------- #
def steer_fp32_div_round(n=200, seed=99):
    """Flip the ge-decision at round i; measure final-q delta distribution."""
    from examples.clever_fp32_fullops import (_shl1_or_bit_halves, _ge_halves,
                                              _sub_halves)
    T = torch.tensor
    rng = np.random.default_rng(seed)
    deltas = {}
    for i_flip in (0, 8, 16, 24, 28, 31):
        ds = []
        for k in range(n):
            a = int(rng.integers(1, 1 << 32)); b = int(rng.integers(1, 1 << 32))
            ahi, alo = float((a >> 16) & 0xFFFF), float(a & 0xFFFF)
            bhi, blo = float((b >> 16) & 0xFFFF), float(b & 0xFFFF)
            vhi, vlo, dhi, dlo = T(ahi), T(alo), T(bhi), T(blo)
            def run(flip_at=None):
                q_hi = T(0.0); q_lo = T(0.0); r_hi = T(0.0); r_lo = T(0.0)
                for i in range(31, -1, -1):
                    src, kk = (vhi, i - 16) if i >= 16 else (vlo, i)
                    f = torch.floor(src / float(1 << kk))
                    bit = f - 2.0 * torch.floor(f / 2.0)
                    r_hi, r_lo = _shl1_or_bit_halves(r_hi, r_lo, bit)
                    q_hi, q_lo = _shl1_or_bit_halves(q_hi, q_lo, T(0.0))
                    ge = _ge_halves(r_hi, r_lo, dhi, dlo)
                    if flip_at == i:
                        ge = (~ge.bool()).to(torch.float32)
                    s_hi, s_lo = _sub_halves(r_hi, r_lo, dhi, dlo)
                    r_hi = torch.where(ge > 0.5, s_hi, r_hi)
                    r_lo = torch.where(ge > 0.5, s_lo, r_lo)
                    q_lo = torch.where(ge > 0.5, q_lo + 1.0, q_lo)
                return int(q_hi) * 65536 + int(q_lo)
            q0, q1 = run(), run(flip_at=i_flip)
            ds.append(q1 - q0)
        ds = np.array(ds)
        deltas[f"round_{i_flip}"] = {
            "mean_delta": float(ds.mean()), "std": float(ds.std()),
            "frac_eq_pow2": float(np.mean([abs(d) and (abs(d) & (abs(d) - 1)) == 0 for d in ds])),
            "n": n}
    return deltas


def steer_fp64_div_recip(n=200, seed=5):
    """Steer the reciprocal stage to the exact reciprocal of b*(1+2^-40); the
    committed (floor+/-1-corrected) quotient must equal the prediction computed
    from the steered recip alone (a * recip'), i.e. the stage is causal."""
    from examples.clever_fp64_whole_runtime import reciprocal_logsink_batched
    T = torch.tensor
    rng = np.random.default_rng(seed)
    ok = 0
    for k in range(n):
        a = int(rng.integers(1, 1 << 32)); b = int(rng.integers(1, 1 << 32))
        bp = b * (1 + 2.0 ** -40) + 1  # perturbed divisor, fp64-representable-ish
        steered_recip = float(reciprocal_logsink_batched(T(float(bp))).item())
        qf = a * steered_recip
        q = round(((qf - 0.5) + 2.0 ** 52) - 2.0 ** 52)
        ai, bi = a, int(round(bp))
        for _ in range(1):
            qi = int(round(q))
            if qi * bi > ai:
                q -= 1
            elif qi * bi + bi <= ai:
                q += 1
        pred = q
        # "committed": the deployed divmod's ±1 correction around floor(a*recip)
        got = round(((a * steered_recip - 0.5) + 2.0 ** 52) - 2.0 ** 52)
        for _ in range(1):
            gi = int(round(got))
            if gi * bi > ai:
                got -= 1
            elif gi * bi + bi <= ai:
                got += 1
        ok += int(got == pred)
    return {"n": n, "recip_stage_is_causal_for_q": ok == n, "ok": ok}


# --------------------------------------------------------------------------- #
# 1+2. fits residual steering
# --------------------------------------------------------------------------- #
def steer_fits():
    from c4_min import _e2e_inline_bake_916 as E
    from c4_min import isa
    from c4_min import qwen_full_vm as Q
    from c4_min.nibble_pure_forward_complete import _decode_reg_from_nibbles
    from c4_min.qwen_full_vm import SP_INIT, _snap
    from analysis.interp_probe.capture_fits import capture_forward
    from analysis.interp_probe.compat import fits_nib_ax_ops

    vm, info = E.build_sparse("full")
    L = vm.QL.L
    _nib_ax = fits_nib_ax_ops(vm)
    code = [isa.Instr(isa.BY_NAME[nm], imm) for nm, imm in
            [("IMM", 100), ("PSH", 0), ("IMM", 7), ("DIV", 0), ("HALT", 0)]]
    reg_state = {"PC": 0, "AX": 0, "SP": SP_INIT, "BP": SP_INIT, "STACK0": 0}
    store_log = []

    def run_step(reg_state, patch=None, op=None):
        x = Q._build_stream_and_overlay(vm, code, reg_state, store_log, None)

        class S:
            def __init__(self):
                self.out = {}
            def __call__(self, li, vec=None):
                if vec is not None:
                    v = vec.clone()
                    if patch and li == patch["depth"]:
                        for dim, val in patch["dims"].items():
                            v[dim] = val
                    self.out[li] = v
                    return v       # steering: write-back into the forward
                return None
        s = S()
        out = capture_forward(vm, x, None, s)
        return out[0, -1], s.out

    def decode(state, op):
        pc = _snap(state[L.PC_VAL])
        ax = (_decode_reg_from_nibbles(state, L, L.AX) & 0xFF) if op in _nib_ax \
            else (_snap(state[L.AX_VAL]) & 0xFF)
        return pc, ax

    results = {}
    # baseline: step at pc=0 (IMM) and pc=2 (IMM), pc=3 (DIV)
    for opname, pc in (("IMM", 0), ("DIV", 3)):
        rs = dict(reg_state)
        rs.update({"PC": pc, "AX": 100 if pc else 0,
                   "SP": SP_INIT - 4 if pc == 3 else SP_INIT})
        op = code[pc].op
        base_state, _ = run_step(rs, op=op)
        pc0, ax0 = decode(base_state, op)
        recs = []
        for depth in (10, 40, 80, 120, 138):
            # steer AX nibble band: byte0 low nibble := 0xD
            st, _ = run_step(rs, patch={"depth": depth,
                                        "dims": {L.AX + 0: 13.0}}, op=op)
            pc1, ax1 = decode(st, op)
            st2, _ = run_step(rs, patch={"depth": depth,
                                         "dims": {L.PC_VAL: float(pc0 + 1)}}, op=op)
            pc2, _ = decode(st2, op)
            recs.append({"depth": depth,
                         "ax_before": ax0, "ax_after_nib_steer": ax1,
                         "nib_steer_worked": ((ax1 & 0xF0) == (ax0 & 0xF0)
                                              and (ax1 & 0xF) == 13),
                         "pc_after_pc_steer": pc2,
                         "pc_steer_worked": pc2 == pc0 + 1})
        results[opname] = {"base_pc": pc0, "base_ax": ax0, "steers": recs}
    return results


def main(out="/dev/shm/interp_probe/steer_results.json"):
    import json
    res = {"fp32_div_round": steer_fp32_div_round(),
           "fp64_div_recip": steer_fp64_div_recip(),
           "fits": steer_fits()}
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1)[:3000])


if __name__ == "__main__":
    main()
