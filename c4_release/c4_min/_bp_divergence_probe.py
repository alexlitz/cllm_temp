r"""_bp_divergence_probe.py — isolate WHICH register diverges under torch.sparse CSR
spmm vs the dense forward, and whether it is the actual op RESULT (AX) or a passthrough
boundary register (SP/BP at 0x10000).  Reports per-register agreement so we can state
honestly whether the CSR-spmm path is 'op-result byte-exact' even when a 0x10000
boundary register drifts.
"""
import os, json, traceback
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("C4_HIER_BYTESPLIT", "1")


def mark(s):
    with open("/dev/shm/bp_probe.txt", "a") as f:
        f.write(s + "\n")


mark("=== start bp probe ===")
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from c4_min import isa, qwen_vanilla_vm as VV, vanilla_specverify as SV
    from c4_min._vanilla_sparse_gate import SparseLinear, sparsify_model
    dev = "cuda:0"

    progs = {
        "add_3_5":   [("IMM", 3), ("PSH", 0), ("IMM", 5), ("ADD", 0), ("HALT", 0)],
        "countdown": [("IMM", 4), ("PSH", 0), ("IMM", 1), ("SUB", 0), ("BNZ", 1), ("HALT", 0)],
    }

    def build():
        vm = VV.build(code_size=24, subset=VV.SUBSET_BASE, device=dev)
        vm.model = vm.model.to(dev)
        return vm

    # dense reference
    vmd = build()
    mark(f"built dense HIER={os.environ.get('C4_HIER_BYTESPLIT')}")
    dense = {}
    for nm, p in progs.items():
        code = isa.assemble(p)
        tr = SV.draft_trace(code, max_steps=64)
        ins = [t["in"] for t in tr]; nxt = [t["next"] for t in tr]
        r = SV.verify_ops_batched(vmd, code, ins, nxt, mask=0xFF)
        dense[nm] = (r["decoded"], nxt)
    del vmd
    torch.cuda.empty_cache()

    for mode in ("dense_kernel", "sparse_mm"):
        vms = build()
        sparsify_model(vms.model, mode=mode, include_lm_head=True)
        mark(f"\n--- mode={mode} ---")
        for nm, p in progs.items():
            code = isa.assemble(p)
            tr = SV.draft_trace(code, max_steps=64)
            ins = [t["in"] for t in tr]; nxt = [t["next"] for t in tr]
            r = SV.verify_ops_batched(vms, code, ins, nxt, mask=0xFF)
            sd = r["decoded"]; dd, _ = dense[nm]
            # per-register agreement (sparse vs dense) and (sparse vs oracle)
            per = {k: {"vs_dense": 0, "vs_oracle": 0} for k in ("PC", "AX", "SP", "BP")}
            B = len(sd)
            for b in range(B):
                for k in ("PC", "AX", "SP", "BP"):
                    if sd[b].get(k, 0) == dd[b].get(k, 0):
                        per[k]["vs_dense"] += 1
                    if sd[b].get(k, 0) == nxt[b].get(k, 0):
                        per[k]["vs_oracle"] += 1
            mark(f"  {nm:12s} B={B}: " + "  ".join(
                f"{k}[dense {per[k]['vs_dense']}/{B}, oracle {per[k]['vs_oracle']}/{B}]"
                for k in ("PC", "AX", "SP", "BP")))
        del vms
        torch.cuda.empty_cache()
    mark("=== DONE ===")
except Exception as e:
    mark("EXC: " + repr(e))
    mark(traceback.format_exc())
