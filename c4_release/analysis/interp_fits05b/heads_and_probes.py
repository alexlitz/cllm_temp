"""(c) Attention-head role census + (e) nibble-band linear visibility.

Head census: for every attention layer of the #923 lean machine (register CAM @
ingest+recompose, code CAM, memory CAM; 14 heads each) measure
  * structural: q/k/v/o weight nonzeros per head (a designed head has baked rows);
  * runtime: per-head pre-o_proj output norm on the STEP_END query row across a
    diverse step battery (arith / memory / branch / halt), plus pattern stability
    (does the argmax target change across inputs?).
Designed heads: register CAM heads 0..4 (one per register role), code CAM head 0,
mem CAM head 0. Everything else is unused-capacity.

Nibble probes: collect query-row FINAL state residuals over a battery of one-op
executions with varying operands and program lengths; per AX nibble position j,
fit a ridge map residual -> nibble_j on a TRAIN program set, evaluate exactness
(round to 0..15) on disjoint TEST programs. Also report where the mass sits
(is the probe weight on the constructed band dim itself?).
"""
from __future__ import annotations

import json

import torch
import torch.nn.functional as F

from common import build_lean

from c4_min import isa
from c4_min import qwen_full_vm as Q
from c4_min import _e2e_inline_bake_916 as E
from c4_min.nibble_pure_forward_complete import _decode_reg_from_nibbles

NIB = 16


def per_head_out(vm, layer, xn, q_pos):
    """Attention output per head (pre-o_proj) for the query row: [nh, hd]."""
    B, S, H = xn.shape
    nh, nkv, hd = vm.n_heads, vm.n_kv_heads, vm.head_dim
    scale = hd ** -0.5
    q = F.linear(xn, layer.q_w, layer.q_b).view(B, S, nh, hd).transpose(1, 2)
    k = F.linear(xn, layer.k_w, layer.k_b).view(B, S, nkv, hd).transpose(1, 2)
    v = F.linear(xn, layer.v_w, layer.v_b).view(B, S, nkv, hd).transpose(1, 2)
    cos_q, sin_q = vm._rope_cos_sin(q_pos)
    q = vm._apply_rope(q, cos_q, sin_q)
    k = vm._apply_rope(k, cos_q, sin_q)
    n_rep = nh // nkv
    if n_rep != 1:
        Sk = k.shape[2]
        Kr = k[:, :, None, :, :].expand(B, nkv, n_rep, Sk, hd).reshape(B, nh, Sk, hd)
        Vr = v[:, :, None, :, :].expand(B, nkv, n_rep, Sk, hd).reshape(B, nh, Sk, hd)
    else:
        Kr, Vr = k, v
    scores = torch.matmul(q, Kr.transpose(-2, -1)) * scale
    mask = (q_pos.unsqueeze(1) > q_pos.unsqueeze(2))
    scores = scores.masked_fill(mask.unsqueeze(1), float("-inf"))
    attn = torch.softmax(scores, dim=-1, dtype=torch.float32).to(vm.dtype)
    out = torch.matmul(attn, Vr).transpose(1, 2).contiguous().view(B, S, nh * hd)
    return out[0, -1].view(nh, hd), attn[0, :, -1]   # per-head out + attn rows


def full_forward(vm, x):
    B, S, H = x.shape
    q_pos = torch.arange(S).unsqueeze(0).expand(B, S)
    h = x
    for layer in vm.layers:
        xn = vm._rmsnorm(h, layer.ln1)
        if layer.has_attn:
            h = h + vm._attn(layer, xn, q_pos)
        xn2 = vm._rmsnorm(h, layer.ln2)
        xn2f = xn2.reshape(B * S, H)
        g = E._spmm(layer.gate_csr, xn2f)
        u = E._spmm(layer.up_csr, xn2f)
        act = F.silu(g) * u
        h = h + E._spmm(layer.down_csr, act).reshape(B, S, H)
    return vm._rmsnorm(h, vm.final_norm)[0, -1]


STEP_BATTERY = [
    ("arith_add", [("IMM", 3), ("PSH", 0), ("IMM", 4), ("ADD", 0), ("HALT", 0)],
     {"PC": 3, "AX": 4, "SP": 255, "BP": 255, "STACK0": 3}),
    ("load", [("IMM", 77), ("PSH", 0), ("IMM", 5), ("SI", 0), ("IMM", 5),
              ("LI", 0), ("HALT", 0)],
     {"PC": 5, "AX": 5, "SP": 255, "BP": 255, "STACK0": 77}),
    ("branch", [("IMM", 5), ("BNZ", 3), ("HALT", 0)],
     {"PC": 1, "AX": 5, "SP": 256, "BP": 256, "STACK0": 0}),
    ("halt", [("HALT", 0)], {"PC": 0, "AX": 9, "SP": 256, "BP": 256, "STACK0": 0}),
    ("mul", [("IMM", 6), ("PSH", 0), ("IMM", 7), ("MUL", 0), ("HALT", 0)],
     {"PC": 3, "AX": 7, "SP": 255, "BP": 255, "STACK0": 6}),
]


def head_census():
    vm, info = build_lean()
    attn_layers = info["attn_layers"]
    names = info["block_names"]
    DESIGN = {"ingest+recompose": {0, 1, 2, 3, 4},   # register CAM: 5 role heads
              "code-cam": {0}, "mem-cam": {0}}
    census = {}
    for li in attn_layers:
        layer = vm.layers[li]
        nm = names[li]
        nh, hd = vm.n_heads, vm.head_dim
        heads = {}
        for h in range(nh):
            q_nnz = int(layer.q_w[h * hd:(h + 1) * hd].abs().sum() > 0)
            k_nnz = int(layer.k_w[h * hd:(h + 1) * hd].abs().sum() > 0)
            v_nnz = int(layer.v_w[:, ].shape[0] and
                        layer.v_w[h * hd:(h + 1) * hd].abs().sum() > 0)
            o_nnz = int(layer.o_w[:, h * hd:(h + 1) * hd].abs().sum() > 0)
            heads[h] = {"q": q_nnz, "k": k_nnz, "v": v_nnz, "o": o_nnz,
                        "out_norms": [], "top_targets": []}
        for tag, prog, rs in STEP_BATTERY:
            code = isa.assemble(prog)
            reg_state = dict(rs)
            load_addr = reg_state["AX"] & 0xFF if tag == "load" else None
            x = Q._build_stream_and_overlay(vm, code, reg_state, [], load_addr)
            B, S, H = x.shape
            q_pos = torch.arange(S).unsqueeze(0).expand(B, S)
            # run to this attn layer
            hh = x
            for l2 in range(li + 1):
                lay = vm.layers[l2]
                xn = vm._rmsnorm(hh, lay.ln1)
                if lay.has_attn:
                    if l2 == li:
                        outs, attrows = per_head_out(vm, lay, xn, q_pos)
                        for h in range(nh):
                            heads[h]["out_norms"].append(
                                float(outs[h].norm().item()))
                            heads[h]["top_targets"].append(
                                int(attrows[h].argmax().item()))
                    hh = hh + vm._attn(lay, xn, q_pos)
                xn2 = vm._rmsnorm(hh, lay.ln2)
                xn2f = xn2.reshape(B * S, H)
                g = E._spmm(lay.gate_csr, xn2f)
                u = E._spmm(lay.up_csr, xn2f)
                act = F.silu(g) * u
                hh = hh + E._spmm(lay.down_csr, act).reshape(B, S, H)
        design = DESIGN.get(nm, set())
        lay_census = {"designed": sorted(design)}
        for h in range(nh):
            d = heads[h]
            on = d["out_norms"]
            n_targets = len(set(d["top_targets"]))
            lay_census[f"h{h}"] = {
                "has_qkv": bool(d["q"] and d["k"] and d["v"]),
                "o_nnz": d["o"],
                "out_norm_mean": sum(on) / len(on) if on else None,
                "out_norm_max": max(on) if on else None,
                "n_distinct_targets": n_targets,
                "role": ("designed" if h in design else
                         ("inert" if not (d["q"] and d["k"] and d["v"]) and not d["o"]
                          else "spurious-bake"))}
        census[nm] = lay_census
    return census


def nibble_probes():
    vm, info = build_lean()
    L = vm.QL.L
    ops = [("ADD",), ("SUB",), ("MUL",), ("IMM",), ("AND",), ("XOR",)]
    rng = torch.Generator().manual_seed(0)

    def make_set(tag):
        """One-op programs with varied operands/lengths; returns (X, Y, meta)."""
        Xs, Ys = [], []
        for i in range(60):
            op = ops[i % len(ops)][0]
            a = int(torch.randint(0, 256, (1,), generator=rng))
            b = int(torch.randint(0, 256, (1,), generator=rng))
            pad = i % 5
            code = isa.assemble([(op, 0)] + [("NOP", 0)] * pad + [("HALT", 0)])
            rs = {"PC": 0, "AX": b, "SP": Q.SP_INIT, "BP": Q.SP_INIT, "STACK0": a}
            x = Q._build_stream_and_overlay(vm, code, rs, [], None)
            state = full_forward(vm, x)
            # ground-truth next AX (32-bit ALU semantics of the nibble band)
            from c4_min import nibble_muldivmod as NM
            if op == "ADD":
                want = (a + b) & 0xFFFFFFFF
            elif op == "SUB":
                want = (a - b) & 0xFFFFFFFF
            elif op == "MUL":
                want = NM.mul32(a, b)
            elif op == "AND":
                want = a & b
            elif op == "XOR":
                want = a ^ b
            else:
                want = b
            nib = [(want >> (4 * j)) & 0xF for j in range(NIB)]
            Xs.append(state.clone())
            Ys.append(nib)
        return torch.stack(Xs), Ys

    Xtr, Ytr = make_set("train")
    Xte, Yte = make_set("test")
    # ridge per nibble
    res = {"n_train": len(Ytr), "n_test": len(Yte), "nibbles": {}}
    Xtr64, Xte64 = Xtr.double(), Xte.double()
    for j in range(NIB):
        ytr = torch.tensor([y[j] for y in Ytr], dtype=torch.float64)
        yte = [y[j] for y in Yte]
        lam = 1e-6
        A = Xtr64.T @ Xtr64 + lam * torch.eye(Xtr64.shape[1], dtype=torch.float64)
        w = torch.linalg.solve(A, Xtr64.T @ ytr)
        pred = Xte64 @ w
        exact = sum(int(round(float(p)) == t) for p, t in zip(pred, yte))
        resid = (Xtr64 @ w - ytr)
        r2 = 1 - float(resid.pow(2).mean()) / float(ytr.var() + 1e-12)
        top = int(w.abs().argmax().item())
        res["nibbles"][j] = {
            "test_exact": exact, "n_test": len(yte),
            "test_max_abs_err": float((pred - torch.tensor(yte, dtype=torch.float64)).abs().max()),
            "train_R2": r2,
            "top_dim": top,
            "is_ax_band_dim": L.AX <= top < L.AX + NIB,
            "top_weight_frac": float(w.abs()[top] / w.abs().sum())}
    return res


def main():
    print("== head census ==")
    c = head_census()
    for nm, lay in c.items():
        print(f"{nm} (designed heads {lay['designed']}):")
        for h in range(14):
            d = lay[f"h{h}"]
            print(f"  h{h:>2} {d['role']:<13} has_qkv={d['has_qkv']} o_nnz={d['o_nnz']}"
                  f" |out|={d['out_norm_mean']:.3f} (max {d['out_norm_max']:.3f})"
                  f" targets={d['n_distinct_targets']}")
    print("\n== nibble probes ==")
    p = nibble_probes()
    print(f"train/test: {p['n_train']}/{p['n_test']}")
    for j, d in p["nibbles"].items():
        print(f"  nib{j:>2}: test exact {d['test_exact']}/{d['n_test']}  "
              f"maxerr={d['test_max_abs_err']:.2e}  R2={d['train_R2']:.4f}  "
              f"top_dim={d['top_dim']} (AX band: {d['is_ax_band_dim']}, "
              f"wfrac={d['top_weight_frac']:.2f})")
    json.dump({"census": c, "probes": p},
              open("/dev/shm/fits05b_heads_probes.json", "w"), indent=1, default=float)
    print("\nwrote /dev/shm/fits05b_heads_probes.json")


if __name__ == "__main__":
    main()
