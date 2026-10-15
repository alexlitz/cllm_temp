"""LATEST-WRITE-WINS regression gate (the INTERP_FITS05B finding fix).

The #923 memory CAM's latest-write-wins used to be carried ONLY by the driver's
store-log COMPACTION (duplicate-address frames never reached the bake); with
duplicates present the RoPE recency margin was ~1.1 logits -> softmax split
0.754/0.245 -> blended WRONG value (33.9 instead of 42).  The bake now resolves
same-address duplicates BY DESIGN (per-address write-ordinal thermometer on the
MEM_ORD band + ordinal-class probe heads -> MEM_TSTAR -> the mem-CAM head's
ordinal exact-match key; see ``qwen_full_vm._bake_memory_cam``).

This test runs UNCOMPACTED store logs (duplicate-address frames present, the
path the stock driver never exercises) through the real assembled forward and
asserts the LATEST value comes back byte-exact, plus the invariants that must
NOT move: single-store reads, ZFOD, cross-address (older exact match vs newer
near-miss), and the measured decisive margin (>= 40 logits) between the latest
and the superseded same-address rows.

Run:  PYTHONPATH=<c4_release> python -m c4_min.test_latest_wins_memcam
"""
from __future__ import annotations

import sys

import torch

torch.set_grad_enabled(False)

from . import _e2e_floor_r16lean_916 as F16  # noqa: E402  (the #923 lean machine)
from . import isa                            # noqa: E402
from . import qwen_full_vm as Q              # noqa: E402


def _load_step(vm, block_names, store_log, load_addr):
    """One LI step over an UNCOMPACTED store log: return (decoded value at the
    mem-CAM head-0 value lanes, dup softmax split, latest-vs-superseded margin)."""
    import torch.nn.functional as F
    import c4_min._e2e_inline_bake_916 as E
    mem = block_names.index("mem-cam")
    code = isa.assemble([("IMM", 0), ("LI", 0), ("HALT", 0)])
    reg_state = {"PC": 1, "AX": load_addr, "SP": Q.SP_INIT, "BP": Q.SP_INIT,
                 "STACK0": 0}
    x = Q._build_stream_and_overlay(vm, code, reg_state, store_log, load_addr)
    S = x.shape[1]
    B, H = 1, x.shape[2]
    q_pos = torch.arange(S).unsqueeze(0).expand(B, S)
    h = x
    val = p_dup = margin = None
    for li in range(mem + 1):
        layer = vm.layers[li]
        xn = vm._rmsnorm(h, layer.ln1)
        if layer.has_attn:
            if li == mem:
                nh, nkv, hd = vm.n_heads, vm.n_kv_heads, vm.head_dim
                q = F.linear(xn, layer.q_w, layer.q_b).view(B, S, nh, hd).transpose(1, 2)
                k = F.linear(xn, layer.k_w, layer.k_b).view(B, S, nkv, hd).transpose(1, 2)
                v = F.linear(xn, layer.v_w, layer.v_b).view(B, S, nkv, hd).transpose(1, 2)
                cos, sin = vm._rope_cos_sin(q_pos)
                q = vm._apply_rope(q, cos, sin)
                k = vm._apply_rope(k, cos, sin)
                Kr = k[:, :, None].expand(B, nkv, nh // nkv, S, hd).reshape(B, nh, S, hd)
                Vr = v[:, :, None].expand(B, nkv, nh // nkv, S, hd).reshape(B, nh, S, hd)
                sc = torch.matmul(q, Kr.transpose(-2, -1)) * hd ** -0.5
                sc = sc.masked_fill(
                    (q_pos.unsqueeze(1) > q_pos.unsqueeze(2)).unsqueeze(1),
                    float("-inf"))
                p = torch.softmax(sc, -1)
                headout = torch.matmul(p, Vr)
                nibs = [float(headout[0, 0, -1, j]) for j in range(8)]
                val = int(sum(round(n) * (16 ** j) for j, n in enumerate(nibs)))
                n_logsink = 9 if getattr(vm, "div_logsink", False) else 0
                dup_rows = [1 + n_logsink + i for i in range(len(store_log))
                            if store_log[i]["addr"] == load_addr]
                if len(dup_rows) >= 2:
                    p_dup = [float(p[0, 0, -1, r]) for r in dup_rows]
                    s_dup = [float(sc[0, 0, -1, r]) for r in dup_rows]
                    margin = max(s_dup) - min(s_dup)
            h = h + vm._attn(layer, xn, q_pos)
        xn2 = vm._rmsnorm(h, layer.ln2)
        xn2f = xn2.reshape(B * S, H)
        g = E._spmm(layer.gate_csr, xn2f)
        u = E._spmm(layer.up_csr, xn2f)
        h = h + E._spmm(layer.down_csr, F.silu(g) * u).reshape(B, S, H)
    return val, p_dup, margin


def main():
    vm, info = F16.build_sparse_r16lean(dtype=torch.float32)
    assert getattr(vm.QL, "mem_ord_state", {"T": 0})["T"] > 0, \
        "ordinal classes disabled (C4_MEM_ORD_CLASSES?) — latest-wins bake absent"

    def st(addr, val):
        return {"addr": addr, "val": val}

    cases = [
        # (name, uncompacted store log, load addr, expected AX value)
        ("adjacent dup: 9@3 then 42@3 -> 42", [st(3, 9), st(3, 42)], 3, 42),
        ("3-way dup: 9,21,42 @3 -> 42",
         [st(3, 9), st(3, 21), st(3, 42)], 3, 42),
        ("far dup: 9@3, 77@5, 42@3 -> 42",
         [st(3, 9), st(5, 77), st(3, 42)], 3, 42),
        ("7 writes (1 past class cap) -> 42",
         [st(3, i) for i in (1, 2, 3, 4, 5, 9)] + [st(3, 42)], 3, 42),
        ("single store 42@3 -> 42 (control)", [st(3, 42)], 3, 42),
        ("zfod: addr 3 never stored -> 0", [st(5, 77)], 3, 0),
        ("cross-address: OLD exact 77@5 beats NEWER near-miss 22@7 -> 77",
         [st(5, 77), st(7, 22)], 5, 77),
        ("cross-address far: 5@9 ... latest 200@9 -> 200",
         [st(9, 5), st(12, 6), st(15, 7), st(9, 200)], 9, 200),
    ]
    ok = True
    for name, log, laddr, want in cases:
        val, p_dup, margin = _load_step(vm, info["block_names"], log, laddr)
        good = val == want
        ok &= good
        extra = ""
        if p_dup is not None:
            extra = f"  dup p={[round(x, 6) for x in p_dup]} margin={margin:.1f}"
            # the LATEST (last) same-address row must own ~all the softmax mass
            good &= p_dup[-1] > 0.999 and all(x < 1e-6 for x in p_dup[:-1])
            good &= margin >= 40.0
        ok &= good
        print(f"  {name:<58s} got={val:3d} want={want:3d} "
              f"[{'PASS' if good else 'FAIL'}]{extra}")
    print(f"\nLATEST-WINS (uncompacted duplicates): {'ALL PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
