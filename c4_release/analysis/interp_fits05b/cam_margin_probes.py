"""(a, part 2) Three focused CAM probes the stock runs don't expose:

1. UNCOMPACTED same-address re-write margin on the memory CAM: the #923 driver
   compacts the store log (drops the older frame), so the bake's RoPE-recency
   latest-write-wins tiebreak is never exercised in a stock run.  We build the
   stream by hand with BOTH same-address store frames present and measure the
   older-vs-newer margin the bake actually delivers.

2. The recip-sink CAM ('ls-recip-attn', layer 50 of the fp64 log-sink build):
   the 8 seeded log-key rows + sink; anatomy on a real DIV step.

3. The token-slice transient CAM (kv_gather, softmax1+ALiBi): margins + gather
   error during a real token-sliced ADD (base pipeline) and DIV (divmod pipeline).
"""
from __future__ import annotations

import json

import torch
import torch.nn.functional as F

from common import build_lean, build_logsink_fp64, AttnCapture

from c4_min import isa
from c4_min import qwen_full_vm as Q


def _run_to_attn(vm, x, stop_layer):
    """Run the sparse forward through stop_layer (inclusive); return captured attn."""
    import c4_min._e2e_inline_bake_916 as E
    cap = AttnCapture(vm)
    B, S, H = x.shape
    q_pos = torch.arange(S).unsqueeze(0).expand(B, S)
    h = x
    for li in range(stop_layer + 1):
        layer = vm.layers[li]
        xn = vm._rmsnorm(h, layer.ln1)
        if layer.has_attn:
            cap.layer_idx = li
            h = h + vm._attn(layer, xn, q_pos)
        xn2 = vm._rmsnorm(h, layer.ln2)
        xn2f = xn2.reshape(B * S, H)
        g = E._spmm(layer.gate_csr, xn2f)
        u = E._spmm(layer.up_csr, xn2f)
        act = F.silu(g) * u
        h = h + E._spmm(layer.down_csr, act).reshape(B, S, H)
    cap.close()
    return cap.records


def probe_uncompacted_rewrite():
    vm, info = build_lean()
    mem_idx = info["block_names"].index("mem-cam")
    code = isa.assemble([("IMM", 3), ("LI", 0), ("HALT", 0)])
    reg_state = {"PC": 0, "AX": 3, "SP": Q.SP_INIT, "BP": Q.SP_INIT, "STACK0": 0}
    # TWO same-address stores, uncompacted: older val 9 at pos, newer val 42.
    store_log = [{"addr": 3, "val": 9}, {"addr": 3, "val": 42}]
    x = Q._build_stream_and_overlay(vm, code, reg_state, store_log, load_addr=3)
    recs = _run_to_attn(vm, x, mem_idx)
    mem = [r for r in recs if r["layer"] == mem_idx][0]
    p = mem["attn"][0]
    s = mem["scores"][0]
    # store rows are positions 1 and 2
    return {"p_newer": float(p[2]), "p_older": float(p[1]), "p_sink": float(p[0]),
            "logit_newer": float(s[2]), "logit_older": float(s[1]),
            "p_rest_max": float(max(p[i] for i in range(len(p)) if i not in (0, 1, 2)))}


def probe_recip_cam():
    vm, info = build_logsink_fp64()
    names = info["block_names"]
    recip_idx = names.index("ls-recip-attn")
    code = isa.assemble([("IMM", 100), ("PSH", 0), ("IMM", 7), ("DIV", 0),
                         ("HALT", 0)])
    reg_state = {"PC": 2, "AX": 7, "SP": Q.SP_INIT, "BP": Q.SP_INIT, "STACK0": 100}
    x = Q._build_stream_and_overlay(vm, code, reg_state, [], None)
    # note: the fp64 build seeds 9 logsink rows after BOS
    recs = _run_to_attn(vm, x, recip_idx)
    recip = [r for r in recs if r["layer"] == recip_idx][0]
    out = {}
    for h in range(recip["attn"].shape[0]):
        p = recip["attn"][h]
        s = recip["scores"][h]
        if float(p.max()) < 1e-6 and float(s.max()) <= 0:
            out[f"h{h}"] = {"role": "inert (all logits <= 0 / uniform)"}
            continue
        top = int(p.argmax())
        ent = float(-(p[p > 1e-12] * p[p > 1e-12].log()).sum())
        out[f"h{h}"] = {"p_top": float(p[top]), "top_pos": top,
                        "entropy": ent, "logit_top": float(s[top]),
                        "p_sink": float(p[0]),
                        "p_profile": [round(float(v), 4) for v in p[:10]]}
    return out


def probe_kvgather_add_div():
    """Hook kv_gather during a token-sliced ADD (base pipeline) and DIV (divmod)."""
    import c4_min._token_pipeline_base as TPB
    import c4_min._token_pipeline_divmod as TPD
    import c4_min._token_pipeline_whole_isa as TPW

    stats = {"calls": 0, "exact_minus_second": [], "exact_minus_sink": [],
             "gather_abs_err": [], "n_rows": []}
    orig = TPD.kv_gather

    def hooked(store_rows, query_addr, dtype=torch.float64):
        # replicate scoring to record margins
        qbits = TPD._addr_bits(query_addr)
        qpos = max((p for p, _, _ in store_rows), default=0) + 1
        sc = []
        for (pos, addr, nibs) in store_rows:
            kb = TPD._addr_bits(addr)
            s = sum(TPD.EFF * (2 * a - 1) * (2 * q - 1) for a, q in zip(kb, qbits))
            s -= TPD.BIAS
            s -= TPD.SLOPE * abs(qpos - pos)
            sc.append(s)
        same = [i for i, (p_, a, n) in enumerate(store_rows) if a == query_addr]
        if same:
            best = max(same, key=lambda i: sc[i])
            second = max((sc[i] for i in range(len(sc)) if i != best), default=0.0)
            stats["exact_minus_second"].append(sc[best] - second)
            stats["exact_minus_sink"].append(sc[best])
            want = float(store_rows[best][2][0])
        else:
            want = 0.0
        stats["n_rows"].append(len(store_rows))
        out = orig(store_rows, query_addr, dtype)
        stats["gather_abs_err"].append(abs(float(out[0]) - want))
        stats["calls"] += 1
        return out

    TPD.kv_gather = hooked
    TPB.kv_gather = hooked

    wp = TPW.WholeISATokenPipeline(cap=23)
    from c4_min import isa as _isa
    # ADD: base pipeline token-sliced compute span (>=2 tokens -> boundary carries)
    r_add = TPW.run_program_pipelined(
        wp, _isa.assemble([("IMM", 3), ("PSH", 0), ("IMM", 4), ("ADD", 0),
                           ("HALT", 0)]), max_steps=10)
    stats["add_exact"] = r_add["exact"]
    stats["add_base_tokens"] = r_add["base_tokens_per_step"]
    n_after_add = stats["calls"]
    # DIV: divmod token pipeline
    q, r, nt = TPD.run_packed_divmod(60000, 7, wp.Ldiv, wp.div_blocks, cap=23)
    stats["div_exact"] = (q == 60000 // 7) and (r == 60000 % 7)
    stats["div_tokens"] = nt
    TPD.kv_gather = orig
    TPB.kv_gather = orig

    def mm(v):
        return None if not v else {"min": min(v), "mean": sum(v) / len(v),
                                   "max": max(v)}
    return {"add_gathers": n_after_add, "div_gathers": stats["calls"] - n_after_add,
            "margin_vs_second": mm(stats["exact_minus_second"]),
            "margin_vs_sink": mm(stats["exact_minus_sink"]),
            "gather_abs_err_max": max(stats["gather_abs_err"], default=None),
            "rows_per_gather": mm(stats["n_rows"]),
            "add_exact": stats["add_exact"], "div_exact": stats["div_exact"]}


def main():
    res = {}
    print("== uncompacted same-address rewrite (mem CAM) ==")
    res["rewrite_uncompacted"] = probe_uncompacted_rewrite()
    print(res["rewrite_uncompacted"])
    print("\n== recip-sink CAM (fp64 log-sink build, real DIV step) ==")
    res["recip_cam"] = probe_recip_cam()
    for h, d in res["recip_cam"].items():
        print(f"  {h}: {d}")
    print("\n== token-slice transient kv_gather CAM (ADD base + DIV divmod) ==")
    res["kv_gather"] = probe_kvgather_add_div()
    print(res["kv_gather"])
    json.dump(res, open("/dev/shm/fits05b_cam_probes2.json", "w"), indent=1,
              default=float)
    print("\nwrote /dev/shm/fits05b_cam_probes2.json")


if __name__ == "__main__":
    main()
