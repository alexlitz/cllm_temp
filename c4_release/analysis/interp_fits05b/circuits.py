"""(b) Cross-slice circuit traces — one ADD and one DIV through the #923 token
pipeline, per-block fast ablation (zero the block's residual delta) measuring
whether the decoded result survives, plus the residual drift.

  ADD path: reconstruction span (sparse layers 0..last_attn: ingest+recompose /
    code-cam / opcode-decode / mem-prep / mem-cam, each with its FFN) then the
    post-attention base FFN blocks TOKEN-SLICED on the compact residual
    (TPB.run_base_token_pipeline).
  DIV path: the #922 divmod token pipeline (TPD.run_packed_divmod): operand seed
    + recip seed host-side, then the compact whole-value blocks sliced at cap=23
    with kv_gather carries.
"""
from __future__ import annotations

import json

import torch
import torch.nn.functional as F

from common import build_pipeline

from c4_min import isa
from c4_min import qwen_full_vm as Q
from c4_min import _e2e_inline_bake_916 as E
from c4_min import _token_pipeline_base as TPB
from c4_min import _token_pipeline_divmod as TPD
from c4_min._measure_critpath_921 import _block_rw
from c4_min.nibble_pure_forward_complete import _decode_reg_from_nibbles


# ---------------------------------------------------------------------------
# ADD: reconstruction span + token-sliced compute span, both ablatable.
# ---------------------------------------------------------------------------
def add_baseline_and_ablations(a=2147483647 & 0xFFFF, b=98765 & 0xFFFF):
    wp = build_pipeline()
    vm = wp.vm
    L = wp.L
    code = isa.assemble([("ADD", 0)])
    reg_state = {"PC": 0, "AX": b & 0xFFFFFFFF, "SP": Q.SP_INIT,
                 "BP": Q.SP_INIT, "STACK0": a & 0xFFFFFFFF}
    x = Q._build_stream_and_overlay(vm, code, reg_state, [], None)

    def run(recon_skip_ffn=(), recon_skip_attn=False, comp_skip=()):
        B, S, H = x.shape
        q_pos = torch.arange(S).unsqueeze(0).expand(B, S)
        h = x
        names = wp.info["block_names"]
        for li in range(wp.last_attn + 1):
            layer = vm.layers[li]
            name = names[li]
            xn = vm._rmsnorm(h, layer.ln1)
            if layer.has_attn:
                att = vm._attn(layer, xn, q_pos)
                h = h + (torch.zeros_like(att) if recon_skip_attn else att)
            if TPB._is_divmod_block(name):
                continue
            xn2 = vm._rmsnorm(h, layer.ln2)
            xn2f = xn2.reshape(B * S, H)
            g = E._spmm(layer.gate_csr, xn2f)
            u = E._spmm(layer.up_csr, xn2f)
            act = F.silu(g) * u
            d = E._spmm(layer.down_csr, act).reshape(B, S, H)
            if li in recon_skip_ffn:
                d = torch.zeros_like(d)
            h = h + d
        qrow = h[0, -1].to(torch.float32)
        idx = torch.tensor(wp.cmap.dims)
        xc0 = qrow[idx].clone()
        # token-sliced compute span with optional per-block ablation
        out = token_sliced_base(wp, xc0, skip=set(comp_skip))
        full = qrow.clone()
        full[idx] = out
        state = vm._rmsnorm(full.unsqueeze(0), vm.final_norm)[0]
        ax = _decode_reg_from_nibbles(state, L, L.AX) & 0xFFFFFFFF
        return ax, state

    def token_sliced_base(wp_, xc0, skip=()):
        cmap = wp_.cmap
        compact = [wp_._compact_by_name[n] for n in wp_.post_attn_names]
        cap = wp_.cap
        tokens, cur = [], []
        for nb in compact:
            if len(cur) >= cap:
                tokens.append(cur)
                cur = []
            cur.append(nb)
        if cur:
            tokens.append(cur)
        store_rows, pos = [], [0]

        def carry_out(xx, dims):
            for d in sorted(dims):
                pos[0] += 30
                store_rows.append((pos[0], 0x2000 + d, [float(xx[d])] + [0.0] * 15))

        def carry_in(xx, dims):
            for d in sorted(dims):
                pos[0] += 1
                xx[d] = float(TPD.kv_gather(store_rows, 0x2000 + d)[0])

        xx = xc0.clone()
        written = set()
        persistent = cmap.persistent_new
        for ti, tok in enumerate(tokens):
            if ti > 0:
                live = written - persistent
                carry_out(xx, live)
                xn = xc0.clone()
                carry_in(xn, live)
                for d in persistent:
                    xn[d] = float(xx[d])
                xx = xn
            for name, spec in tok:
                _, w = _block_rw(spec)
                if name not in skip:
                    xx = TPB._ffn_forward(xx, spec)
                written |= (w - {cmap.ONE})
        return xx

    want = (a + b) & 0xFFFFFFFF
    base_ax, base_state = run()
    res = {"a": a, "b": b, "want": want, "got": base_ax,
           "exact": base_ax == want,
           "recon_layers": [], "compute_blocks": [], "attn_off": None}

    _, clean_state = run()
    for li in range(wp.last_attn + 1):
        ax, st = run(recon_skip_ffn=(li,))
        res["recon_layers"].append({
            "idx": li, "name": wp.info["block_names"][li],
            "ax": ax, "breaks": ax != want,
            "rel_drift": float((st - clean_state).norm() / clean_state.norm())})
    ax, st = run(recon_skip_attn=True)
    res["attn_off"] = {"ax": ax, "breaks": ax != want}
    for n in wp.post_attn_names:
        ax, st = run(comp_skip=(n,))
        res["compute_blocks"].append({
            "name": n, "ax": ax, "breaks": ax != want,
            "rel_drift": float((st - clean_state).norm() / clean_state.norm())})
    res["n_compute_tokens"] = (len(wp.post_attn_names) + wp.cap - 1) // wp.cap
    return res


# ---------------------------------------------------------------------------
# DIV: divmod token pipeline with per-block ablation.
# ---------------------------------------------------------------------------
def div_baseline_and_ablations(a=60000, b=7, cap=23):
    wp = build_pipeline()
    Ldiv, blocks = wp.Ldiv, wp.div_blocks

    def run(skip=()):
        ext = Ldiv.LOGSINK
        D = Ldiv.D

        def seed_ab(xx):
            for c in range(8):
                xx[Ldiv.STACK0 + c] = float((a >> (4 * c)) & 0xF)
                xx[Ldiv.AX + c] = float((b >> (4 * c)) & 0xF)
            xx[Ldiv.ONE] = 1.0
        persistent = set()
        for nm in ("PC", "AX", "SP", "BP", "STACK0", "ONE"):
            base = getattr(Ldiv, nm)
            for k in range(16 if nm != "ONE" else 1):
                persistent.add(base + k)
        tokens, cur = [], []
        for nb in blocks:
            if len(cur) >= cap:
                tokens.append(cur)
                cur = []
            cur.append(nb)
        if cur:
            tokens.append(cur)
        store_rows, pos = [], [0]

        def carry_out(xx, dims):
            for d in sorted(dims):
                pos[0] += 30
                store_rows.append((pos[0], 0x1000 + d, [float(xx[d])] + [0.0] * 15))

        def carry_in(xx, dims):
            for d in sorted(dims):
                pos[0] += 1
                xx[d] = float(TPD.kv_gather(store_rows, 0x1000 + d)[0])

        xx = torch.zeros(D, dtype=torch.float64)
        seed_ab(xx)
        xx[ext.RECIP] = 0.0 if b == 0 else 1.0 / b
        written = set()
        for ti, tok in enumerate(tokens):
            if ti > 0:
                live = written - persistent
                carry_out(xx, live)
                xn = torch.zeros(D, dtype=torch.float64)
                seed_ab(xn)
                carry_in(xn, live)
                xx = xn
            for name, spec in tok:
                r, w = _block_rw(spec)
                if name not in skip:
                    xx = TPD._ffn_forward(xx, spec)
                written |= (w - {Ldiv.ONE})
        q = r = 0
        for c in range(8):
            q |= (int(round(float(xx[ext.DIV_RES + c]))) & 0xF) << (4 * c)
            r |= (int(round(float(xx[ext.MOD_RES + c]))) & 0xF) << (4 * c)
        return q & 0xFFFFFFFF, r & 0xFFFFFFFF, xx.clone(), len(tokens)

    qw, rw = a // b, a % b
    q0, r0, clean, ntok = run()
    res = {"a": a, "b": b, "want": [qw, rw], "got": [q0, r0],
           "exact": (q0 == qw and r0 == rw), "n_tokens": ntok, "blocks": []}
    for name, spec in blocks:
        q, r, st, _ = run(skip=(name,))
        res["blocks"].append({
            "name": name, "q": q, "r": r,
            "breaks": not (q == qw and r == rw),
            "rel_drift": float((st - clean).norm() / clean.norm())})
    return res


def main():
    out = {}
    print("== ADD cross-slice circuit trace ==")
    add = add_baseline_and_ablations()
    out["add"] = add
    print(f"  ADD {add['a']}+{add['b']} -> {add['got']} (want {add['want']}) "
          f"exact={add['exact']}  compute tokens={add['n_compute_tokens']}")
    print(f"  attn-off: {add['attn_off']}")
    for e in add["recon_layers"]:
        print(f"   recon[{e['idx']:>2}] {e['name']:<18} breaks={e['breaks']} drift={e['rel_drift']:.2e}")
    for e in add["compute_blocks"]:
        print(f"   comp {e['name']:<18} breaks={e['breaks']} drift={e['rel_drift']:.2e}")

    print("\n== DIV cross-slice circuit trace ==")
    div = div_baseline_and_ablations()
    out["div"] = div
    print(f"  DIV {div['a']}/{div['b']} -> q={div['got'][0]} r={div['got'][1]} "
          f"(want q={div['want'][0]} r={div['want'][1]}) exact={div['exact']} "
          f"tokens={div['n_tokens']} blocks={len(div['blocks'])}")
    for e in div["blocks"]:
        print(f"   {e['name']:<28} breaks={e['breaks']} drift={e['rel_drift']:.2e}")

    json.dump(out, open("/dev/shm/fits05b_circuits.json", "w"), indent=1, default=float)
    print("\nwrote /dev/shm/fits05b_circuits.json")


if __name__ == "__main__":
    main()
