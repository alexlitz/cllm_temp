"""fits-0.5B capture — per-layer residual states over controlled program runs.

Substrate: c4_min._e2e_inline_bake_916.build_sparse('full') — the 139-block
sparse fp64 whole-ISA stack (hidden 2560, RoPE+softmax, SwiGLU, nibble-encoded
registers).  We re-run the deployed ``run_program`` driver loop verbatim but with
a HOOKED forward that records the residual h[0, -1] (the step-state token) after
EVERY layer (depth 0..138) plus the final-norm output (depth 139).

Ground truth per step (from the driver's own reg_state bookkeeping):
  pre_pc, pre_ax, op, post pc/ax/sp/bp/stack0, halted.

Outputs (to /dev/shm):
  fits_resid.npy   (N, 140, H) fp16 memmap  — per-step per-depth residual
  fits_targets.npz — per-step target vars + program ids + step idx + meta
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

from analysis.interp_probe.probes import run_probe  # noqa: E402  (import check)


def capture_forward(vm, x, q_positions=None, sink=None):
    """Byte-identical copy of SparseLeanVM.forward that records h[0,-1] per layer."""
    import torch.nn.functional as F
    from c4_min._e2e_inline_bake_916 import _spmm
    B, S, H = x.shape
    if q_positions is None:
        q_pos = torch.arange(S).unsqueeze(0).expand(B, S)
    else:
        q_pos = q_positions.to(dtype=torch.long)
        if q_pos.dim() == 1:
            q_pos = q_pos.unsqueeze(0).expand(B, S)
    h = x
    for li, layer in enumerate(vm.layers):
        xn = vm._rmsnorm(h, layer.ln1)
        if layer.has_attn:
            h = h + vm._attn(layer, xn, q_pos)
        xn2 = vm._rmsnorm(h, layer.ln2)
        xn2f = xn2.reshape(B * S, H)
        g = _spmm(layer.gate_csr, xn2f)
        u = _spmm(layer.up_csr, xn2f)
        act = F.silu(g) * u
        d = _spmm(layer.down_csr, act).reshape(B, S, H)
        h = h + d
        if sink is not None:
            ret = sink(li, h[0, -1].detach().clone())
            if ret is not None:          # steering: write the patched vec back
                h = h.clone()
                h[0, -1] = ret
    hf = vm._rmsnorm(h, vm.final_norm)
    if sink is not None:
        ret = sink(len(vm.layers), hf[0, -1].detach().clone())
        if ret is not None:
            hf = hf.clone()
            hf[0, -1] = ret
    return hf


class _Sink:
    def __init__(self, depth, store):
        self.depth, self.store = depth, store

    def __call__(self, li, vec=None):
        if vec is not None:
            self.store[li] = vec
            return None          # capture-only: never write back into the forward
        return self.depth


def gen_programs():
    """Controlled program battery: per-op operand sweeps + mixed control-flow
    programs.  Each program is an independent group for the BY-PROGRAM split."""
    progs = {}

    def _bin(a, b, op):
        return [("IMM", a), ("PSH", 0), ("IMM", b), (op, 0), ("HALT", 0)]

    # per-op operand sweeps (8-bit range: the sparse battery's mask) — 6 progs/op
    for op in ("ADD", "SUB", "MUL", "DIV", "MOD", "AND", "OR", "XOR",
               "SHL", "SHR", "EQ", "NE", "LT", "GT", "LE", "GE"):
        for pi in range(6):
            rows = []
            for k in range(8):
                a = (17 * k + 31 * pi + 5) & 0xFF
                b = (13 * k + 7 * pi + 11 * (pi + 3)) & 0xFF
                if op in ("DIV", "MOD", "SHR") and b == 0:
                    b = 7
                rows.append((a, b, op))
            # one program = the 8-instruction chain of back-to-back binops
            code = []
            for a, b, o in rows:
                code += [("IMM", a), ("PSH", 0), ("IMM", b), (o, 0)]
            code.append(("HALT", 0))
            progs[f"{op.lower()}_sweep_{pi}"] = code

    # mixed control flow (from the battery, parametrized)
    for n in (5, 7, 9, 12):
        progs[f"countdown{n}"] = [("IMM", n), ("PSH", 0), ("IMM", 1), ("SUB", 0),
                                  ("BNZ", 1), ("HALT", 0)]
    progs["si_li"] = [("IMM", 77), ("PSH", 0), ("IMM", 5), ("SI", 0),
                      ("IMM", 5), ("LI", 0), ("HALT", 0)]
    progs["div_loop"] = [("IMM", 100), ("PSH", 0), ("IMM", 7), ("DIV", 0),
                         ("BNZ", 6), ("IMM", 0), ("HALT", 0)]
    progs["mixed1"] = [("IMM", 200), ("PSH", 0), ("IMM", 7), ("DIV", 0), ("PSH", 0),
                       ("IMM", 3), ("MUL", 0), ("HALT", 0)]
    progs["mixed2"] = [("IMM", 9), ("PSH", 0), ("IMM", 25), ("MUL", 0), ("PSH", 0),
                       ("IMM", 4), ("MOD", 0), ("HALT", 0)]
    progs["mixed3"] = [("IMM", 51), ("PSH", 0), ("IMM", 3), ("SHL", 0), ("PSH", 0),
                       ("IMM", 200), ("XOR", 0), ("HALT", 0)]
    progs["cmp_branch"] = [("IMM", 4), ("PSH", 0), ("IMM", 9), ("LT", 0),
                           ("BZ", 3), ("IMM", 42), ("HALT", 0)]
    # random straight-line mixed programs (seeded, per-program seeds)
    rng = np.random.default_rng(20260912)
    ops = ["ADD", "SUB", "MUL", "DIV", "MOD", "AND", "OR", "XOR", "SHL", "SHR"]
    for pi in range(12):
        code = []
        ax = 0
        for k in range(6):
            a = int(rng.integers(1, 256))
            b = int(rng.integers(1, 256))
            op = ops[int(rng.integers(0, len(ops)))]
            ax = 0
            code += [("IMM", a), ("PSH", 0), ("IMM", b), (op, 0)]
        code.append(("HALT", 0))
        progs[f"rand_{pi}"] = code
    return progs


def main(out_dir="/dev/shm/interp_probe", max_steps=40, limit=None):
    from c4_min import _e2e_inline_bake_916 as E
    from c4_min import isa
    from c4_min import qwen_full_vm as Q
    from c4_min.nibble_pure_forward_complete import _decode_reg_from_nibbles
    from c4_min.qwen_full_vm import SP_INIT, _snap

    os.makedirs(out_dir, exist_ok=True)
    vm, info = E.build_sparse("full")
    names = info["block_names"]
    L = vm.QL.L
    H = vm.hidden_size
    n_depth = vm.n_layers + 1

    progs = gen_programs()
    if limit:
        items = list(progs.items())[:limit]
    else:
        items = list(progs.items())

    _POP_OPS = {isa.ADD, isa.SUB, isa.MUL, isa.DIV, isa.MOD, isa.AND, isa.OR,
                isa.XOR, isa.SHL, isa.SHR, isa.EQ, isa.NE, isa.LT, isa.GT,
                isa.LE, isa.GE}
    # match run_program's _nib_ax routing (env-dependent full32 adds ops)
    from .compat import fits_nib_ax_ops
    _nib_ax = fits_nib_ax_ops(vm)

    # pass 1: count steps to size the memmap
    def run(code, sink=None, emit=None):
        reg_state = {"PC": 0, "AX": 0, "SP": SP_INIT, "BP": SP_INIT, "STACK0": 0}
        store_log, ax_trace, recs = [], [], []
        cur_pc = 0
        call_stack, stack_kv = [], []
        run_code = list(code)
        for _ in range(max_steps):
            op = run_code[cur_pc].op if 0 <= cur_pc < len(run_code) else None
            prev = dict(reg_state)
            load_addr = None
            if vm.subset.memory and op in (isa.LI, isa.LC):
                load_addr = prev["AX"] & 0xFF
            x = Q._build_stream_and_overlay(vm, run_code, reg_state, store_log, load_addr)
            state_h = (capture_forward(vm, x, None, sink) if sink is not None
                       else vm.forward(x, q_positions=None))
            state = state_h[0, -1]
            pc = _snap(state[L.PC_VAL])
            if op in _nib_ax:
                ax = _decode_reg_from_nibbles(state, L, L.AX) & 0xFF
            else:
                ax = _snap(state[L.AX_VAL]) & 0xFF
            sp = _snap(state[L.SP_VAL]); bp = _snap(state[L.BP_VAL])
            halted = float(state[L.HALTED]) > 0.5
            if op == isa.PSH:
                stack_kv.append((sp & 0xFF, prev["AX"] & 0xFF))
            elif op in _POP_OPS and stack_kv:
                stack_kv.pop()
            if op == isa.JSR:
                call_stack.append((cur_pc + 1, prev["BP"]))
            elif op == isa.LEV and call_stack:
                ret_pc, saved_bp = call_stack.pop()
                pc = ret_pc if ret_pc is not None else pc
                bp = saved_bp if saved_bp is not None else bp
            new_stk = stack_kv[-1][1] if stack_kv else 0
            recs.append({"pre_pc": cur_pc, "pre_ax": prev["AX"], "pre_sp": prev["SP"],
                         "pre_bp": prev["BP"], "pre_stk": prev["STACK0"],
                         "op": op if op is not None else -1,
                         "pc": pc, "ax": ax, "sp": sp, "bp": bp, "stk": new_stk,
                         "halted": int(halted)})
            ax_trace.append(ax)
            if emit is not None:
                emit(recs[-1], dict(sink.store) if sink is not None else None)
            reg_state = {"PC": pc, "AX": ax, "SP": sp, "BP": bp, "STACK0": new_stk}
            cur_pc = pc
            if halted or cur_pc < 0 or cur_pc >= len(run_code):
                break
        return ax_trace, recs

    # sanity: hooked forward must match vm.forward outputs on one program
    def conv(code):
        return [isa.Instr(isa.BY_NAME[nm], imm) for nm, imm in code]
    progs = {n: conv(c) for n, c in progs.items()}
    items = list(progs.items()) if limit is None else list(progs.items())[:limit]
    ref_ax, _ = run(progs["div_loop"])
    sink = _Sink(0, {})
    hooked_ax, _ = run(progs["div_loop"], sink=sink)
    assert ref_ax == hooked_ax, "hooked forward diverges from vm.forward"

    # PASS 1: dry-run to count steps (sizes the memmap; no residuals kept)
    total = 0
    kept = {}
    for name, code in items:
        ax_trace, recs = run(code)
        kept[name] = (ax_trace, recs)
        total += len(recs)
    print(f"[capture_fits] {len(items)} programs, {total} steps, "
          f"{n_depth} depths, H={H}")

    resid = np.lib.format.open_memmap(
        os.path.join(out_dir, "fits_resid.npy"), mode="w+",
        dtype=np.float32, shape=(total, n_depth, H))
    t = {"prog": np.zeros(total, dtype=np.int32)}
    keys = ["pre_pc", "pre_ax", "pre_sp", "pre_bp", "pre_stk", "op",
            "pc", "ax", "sp", "bp", "stk", "halted"]
    for k in keys:
        t[k] = np.zeros(total, dtype=np.int32)
    # PASS 2: re-run each program with the sink; write residuals PER STEP
    # (the earlier form kept only the LAST step's store — a real bug, fixed here)
    idx = {"i": 0}
    for pid, (name, code) in enumerate(items):
        store = {}
        sink = _Sink(0, store)
        def emit(r, st, pid=pid):
            i = idx["i"]
            for d in range(n_depth):
                resid[i, d] = st[d]
            for k in keys:
                t[k][i] = int(r[k])
            t["prog"][i] = pid
            idx["i"] += 1
        ax2, recs2 = run(code, sink=sink, emit=emit)
        assert ax2 == kept[name][0], f"hooked re-run diverged for {name}"
    assert idx["i"] == total
    resid.flush()
    pnames = [n for n, _ in items]
    np.savez(os.path.join(out_dir, "fits_targets.npz"),
             prog_names=np.array(pnames), block_names=np.array(names),
             n_depth=n_depth, hidden=H, **t)
    print(f"[capture_fits] wrote {total}x{n_depth}x{H} fp32 -> {out_dir}")


if __name__ == "__main__":
    main()
