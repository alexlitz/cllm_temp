"""L5b (literal float forward of the 0.5B, run ON the 0.5B): how many live data words does it
need, measured on the real weights, for the smallest target (1 step)?

A c4 program that computes the Qwen2 forward literally (fp32 RMSNorm, RoPE, softmax attention,
SwiGLU, tied head) on the 0.5B's own sparse weights must hold, while it computes the token at
position t:
  * the KV cache entries of positions < t that a later query still reads (ideal eviction:
    an entry whose fp32 softmax weight is exactly 0 for every query >= t is dropped), and
  * the residual stream of the current position (its non-zero channels).
Weights cost no live word if they are streamed as code immediates (weights as prompt rows,
paged like code; docs/SELFHOST_05B.md §2): that is the best case taken here.

This script runs the real forward (the lean runner's arithmetic, compact attention, one
causal prefill over the whole target stream) and counts, on the actual values:
  kv_all     non-zero K/V floats of every position (no eviction)
  kv_live(t) non-zero K/V floats of positions < t still read (weight > 0) by a query >= t
  resid      non-zero residual channels (max over layers) of one position
Zero floats are counted as free (R_Z: a zero word needs no store frame).
The budget it is compared with: the live words the 0.5B can hold (one 35-token store frame per
live word; frame region <= 32,768 - prompt; measured peaks in SELFHOST_05B_LEVELS.md).

    python3 analysis/selfhost_05b_levels/l5b_live_words.py --npz V3B.sparse.npz --target halt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "PYTHONHASHSEED": "0"})
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np                                     # noqa: E402
import torch                                           # noqa: E402
import torch.nn.functional as F                        # noqa: E402

from c4_min import fast_qwen05b as FQ                  # noqa: E402

TARGETS = {
    "halt": [("HALT", 0)],                             # 1 step
    "imm_halt": [("IMM", 7), ("HALT", 0)],             # 2 steps
    "pshli": [("IMM", 7), ("PSH", 0), ("IMM", 65532), ("LI", 0), ("HALT", 0)],
}


@torch.no_grad()
def instrumented(vm, ids):
    """One causal prefill (B=1, S=T); the same per-layer arithmetic as LeanVM.forward
    (compact attention).  Returns per-layer residual nnz per position, K/V nnz per position
    per group, and per group the last query position that gives each key a weight > 0."""
    HD, NKV, D = FQ.HD, FQ.NKV, FQ.D
    S = len(ids)
    vm.reset(1, cap=S)
    x = vm.embed([ids])
    pos = torch.arange(0, S, dtype=torch.float32)
    freqs = pos[:, None] * vm.inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    cos, sin = emb.cos(), emb.sin()

    def rope(t):
        half = torch.cat((-t[..., HD // 2:], t[..., :HD // 2]), dim=-1)
        return (t * cos) + (half * sin)
    causal = ~torch.ones(S, S, dtype=torch.bool).tril(0)
    res_nnz = [(x != 0).sum(-1).numpy()]
    layers = []
    for L, ly in enumerate(vm.layers):
        h = vm.rms(x, ly["ln1"])
        nh, nq = len(ly["heads"]), ly["nq"]
        qkv = ly["qkv"](h)
        k = rope(qkv[:, nq:nq + NKV * HD].reshape(1, S, NKV, HD).transpose(1, 2))
        v = qkv[:, nq + NKV * HD:].reshape(1, S, NKV, HD).transpose(1, 2)
        rec = dict(layer=L, groups=[])
        a = torch.zeros(1, S, max(nh, 1), HD)
        if nh:
            q = rope(qkv[:, :nq].reshape(1, S, nh, HD).transpose(1, 2))
        for g in range(NKV):
            members = [m for (gg, m, _kd, _vd) in ly["groups"] if gg == g]
            Kg = k[:, g].index_select(-1, ly["kd"][g]) * vm.sf
            Vg = v[:, g].index_select(-1, ly["vd"][g])
            kn = (Kg[0] != 0).sum(-1).numpy()
            vn = (Vg[0] != 0).sum(-1).numpy()
            last_reader = np.full(S, -1, dtype=np.int64)   # no active reader -> never needed
            if members and len(ly["vd"][g]):
                mem = members[0]
                kd = ly["kd"][g]
                qg = q.index_select(1, mem).index_select(-1, kd) * vm.sf        # [1,m,S,nk]
                m = len(mem)
                sc = torch.bmm(qg.reshape(1, m * S, -1), Kg.transpose(1, 2))     # [1,m*S,S]
                sc = sc.masked_fill(causal.repeat(m, 1)[None], float("-inf"))
                w = torch.softmax(sc, dim=-1)
                og = torch.bmm(w, Vg).view(1, m, S, -1)
                a[:, :, mem[:, None], ly["vd"][g][None, :]] = og.transpose(1, 2)
                pos_w = (w[0].view(m, S, S) > 0).any(0)                          # [query, key]
                qi = torch.arange(S)[:, None].expand(S, S)
                last_reader = torch.where(pos_w, qi, torch.full_like(qi, -1)).max(0).values.numpy()
            rec["groups"].append(dict(k_nnz=kn, v_nnz=vn, last_reader=last_reader,
                                      active=bool(members and len(ly["vd"][g]))))
        if nh:
            x = x + ly["o"](a.reshape(S, nh * HD))
        h = vm.rms(x, ly["ln2"])
        gu = ly["gu"](h)
        x = x + ly["down"](F.silu(gu[:, :ly["nu"]]) * gu[:, ly["nu"]:])
        res_nnz.append((x != 0).sum(-1).numpy())
        layers.append(rec)
    am = vm.head(vm.rms(x, vm.norm)).argmax(-1)
    if vm.head_mode == "dedup":
        am = vm.cand_t[am]
    return layers, np.stack(res_nnz), am.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--target", default="halt", choices=sorted(TARGETS))
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    torch.set_num_threads(2)
    A, V = FQ.load_A()
    isa = V.isa
    P = [isa.Instr(getattr(isa, o), i) for o, i in TARGETS[a.target]]
    prompt, expected, ref = FQ.draft(A, V, P, 100)
    stream = prompt + expected
    vm = FQ.LeanVM(npz=a.npz, device="cpu", linear="csr")
    layers, res, am = instrumented(vm, stream[:-1])
    S = len(stream) - 1
    # the forward is exact on this stream: every generated position's argmax = next token
    n0 = len(prompt) - 1
    exact = am[n0:] == stream[n0 + 1:]
    kv_all = sum(int(gr["k_nnz"].sum() + gr["v_nnz"].sum()) for ly in layers for gr in ly["groups"])
    kv_all_active = sum(int(gr["k_nnz"].sum() + gr["v_nnz"].sum()) for ly in layers
                        for gr in ly["groups"] if gr["active"])
    # ideal eviction: at time t (computing position t's forward, all layers) the live entries are
    # keys p < t whose last reader >= t.  Position-major schedule (decode order).
    peak, peak_t, live_by_t = 0, 0, []
    for t in range(S):
        live = 0
        for ly in layers:
            for gr in ly["groups"]:
                lr = gr["last_reader"][:t]
                sel = lr >= t
                live += int(gr["k_nnz"][:t][sel].sum() + gr["v_nnz"][:t][sel].sum())
        live_by_t.append(live)
        if live > peak:
            peak, peak_t = live, t
    resid_max = int(res.max())
    rep = dict(npz=str(a.npz), weights=vm.info, target=a.target, target_steps=ref["steps"],
               prompt_tokens=len(prompt), stream_positions=S, generated_tokens=len(expected),
               forward_exact_on_stream=bool(exact),
               kv_floats_nonzero_all_positions=kv_all, kv_floats_nonzero_read_groups=kv_all_active,
               kv_floats_live_peak_ideal_eviction=peak, kv_peak_at_position=peak_t,
               kv_live_at_last_position=live_by_t[-1],
               residual_nonzero_channels_max=resid_max,
               residual_nonzero_channels_mean=float(res.mean()),
               live_words_lower_bound=peak + resid_max,
               weight_nonzeros=vm.info["nonzero"],
               note="floats = 32-bit words; zero floats counted free (R_Z); weights streamed as "
                    "code immediates cost 0 live words (best case)")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
