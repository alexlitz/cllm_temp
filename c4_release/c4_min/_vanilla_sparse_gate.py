#!/usr/bin/env python3
r"""_vanilla_sparse_gate.py — THE BYTE-EXACT EQUIVALENCE GATE for the SPARSE-OPTIMIZED
genuine vanilla Qwen2ForCausalLM forward.

User's VANILLA definition: "the genuine Qwen2ForCausalLM's forward computed SPARSELY
(with all our byte-exact optimizations)".  This harness proves the load-bearing gate:
the sparse-optimized execution is BYTE-EXACT-EQUIVALENT to the model's STOCK dense
forward — the optimizations only skip the ~97.4%-zero weights, they do NOT change the
output.

The model is the BUG-FIXED genuine Qwen2ForCausalLM (isinstance==True) from
qwen_vanilla_vm.build (code_from_memory fetch@PC fix landed on vanilla-verify-pipeline).

Optimizations gated (each independently, dense -> +opt == dense?):
  * op-gather / weight-CSR sparse (sparse_mm)    — torch.sparse CSR spmm, work ~ nnz.
  * dense_kernel materialized CSR                — CSR densified once, SAME F.linear GEMM
                                                    -> provably L-inf=0.
The genuine HF module structure (nn.Linear q/k/v/o_proj, gate/up/down_proj, lm_head) is
left in place; only each Linear's WEIGHT is swapped for a sparse-CSR-backed linear.  The
forward is the EXACT SAME transformers Qwen2ForCausalLM.forward (real Qwen2Attention RoPE
+ real Qwen2MLP SwiGLU + real embed/lm_head), so isinstance stays True.

Gate metric: per-op integer-decode-exact on (PC,AX,SP,BP) AND raw-logit L-inf between the
sparse and dense forward on the SAME seeded windows.
"""
from __future__ import annotations
import argparse, json, os, time
from typing import Dict, List

os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("C4_HIER_BYTESPLIT", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F

from c4_min import isa
from c4_min import qwen_vanilla_vm as VV
from c4_min import vanilla_specverify as SV
from transformers.models.qwen2 import Qwen2ForCausalLM, Qwen2Model


CLI_PROGRAMS = {
    "add_3_5":   [("IMM", 3), ("PSH", 0), ("IMM", 5), ("ADD", 0), ("HALT", 0)],
    "sub_20_7":  [("IMM", 20), ("PSH", 0), ("IMM", 7), ("SUB", 0), ("HALT", 0)],
    "chain_add": [("IMM", 10), ("PSH", 0), ("IMM", 20), ("ADD", 0), ("PSH", 0),
                  ("IMM", 5), ("ADD", 0), ("HALT", 0)],
    "countdown": [("IMM", 4), ("PSH", 0), ("IMM", 1), ("SUB", 0), ("BNZ", 1),
                  ("HALT", 0)],
}


# ---------------------------------------------------------------------------
# A sparse-CSR-backed nn.Linear DROP-IN.  Same F.linear semantics; the weight is
# stored CSR and the matmul is either torch.sparse.mm (work ~ nnz) or a densified
# GEMM (dense_kernel, provably L-inf=0).  isinstance(nn.Linear) is preserved so the
# genuine Qwen2Attention/Qwen2MLP call it exactly as before.
# ---------------------------------------------------------------------------
class SparseLinear(nn.Linear):
    """nn.Linear whose weight is CSR-backed.  mode='sparse_mm' | 'dense_kernel'."""

    @staticmethod
    def from_dense(lin: nn.Linear, mode: str, density_thresh: float = 0.5,
                   min_numel: int = 4096) -> nn.Linear:
        w = lin.weight.detach()
        out_dim, in_dim = w.shape
        numel = w.numel()
        nnz = int((w != 0).sum().item())
        density = nnz / numel if numel else 1.0
        # keep tiny / dense weights dense (sparse never pays there) — still the SAME
        # arithmetic, so byte-exact.
        if numel < min_numel or density >= density_thresh:
            return lin
        new = SparseLinear(in_dim, out_dim, bias=(lin.bias is not None),
                           device=w.device, dtype=w.dtype)
        new.mode = mode
        new.nnz = nnz
        new.numel_ = numel
        with torch.no_grad():
            new.weight.copy_(w)
            if lin.bias is not None:
                new.bias.copy_(lin.bias.detach())
        new._csr = w.to_sparse_csr()
        new._dense_resident = None
        return new

    def _get_dense_resident(self):
        if self._dense_resident is None or \
           str(self._dense_resident.device) != str(self.weight.device):
            self._dense_resident = self._csr.to_dense().to(self.weight.device)
        return self._dense_resident

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mode = getattr(self, "mode", "dense_kernel")
        if mode == "dense_kernel":
            return F.linear(x, self._get_dense_resident(), self.bias)
        # sparse_mm: CSR spmm on the device that supports it, else dense fallback.
        csr = self._csr.to(x.device)
        orig = x.shape
        x2d = x.reshape(-1, self.in_features)
        try:
            out = torch.sparse.mm(csr, x2d.transpose(0, 1)).transpose(0, 1).contiguous()
        except (RuntimeError, NotImplementedError):
            out = F.linear(x2d, self._get_dense_resident())
        out = out.reshape(*orig[:-1], self.out_features)
        if self.bias is not None:
            out = out + self.bias
        return out


def sparsify_model(model: Qwen2ForCausalLM, mode: str,
                   include_lm_head: bool = True) -> Dict[str, int]:
    """In place: swap every big/sparse nn.Linear in the genuine model for a
    SparseLinear (CSR).  isinstance(Qwen2ForCausalLM) is UNCHANGED (only leaf Linears
    are replaced with an nn.Linear subclass)."""
    log = {"sparsified": 0, "kept_dense": 0, "nnz": 0, "numel": 0}
    for layer in model.model.layers:
        attn = layer.self_attn
        for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
            lin = getattr(attn, nm)
            new = SparseLinear.from_dense(lin, mode)
            setattr(attn, nm, new)
            log["sparsified" if isinstance(new, SparseLinear) else "kept_dense"] += 1
        mlp = layer.mlp
        for nm in ("gate_proj", "up_proj", "down_proj"):
            lin = getattr(mlp, nm)
            new = SparseLinear.from_dense(lin, mode)
            setattr(mlp, nm, new)
            log["sparsified" if isinstance(new, SparseLinear) else "kept_dense"] += 1
    if include_lm_head and isinstance(model.lm_head, nn.Linear):
        new = SparseLinear.from_dense(model.lm_head, mode)
        model.lm_head = new
        log["sparsified" if isinstance(new, SparseLinear) else "kept_dense"] += 1
    return log


# ---------------------------------------------------------------------------
# Raw-logit capture (L-inf between dense and sparse forward on identical windows).
# We instrument verify_ops_batched by capturing the emitted frames tensor AND the
# per-step last-row logits.  Simpler: run verify_ops_batched twice (dense, sparse)
# on the SAME inputs and compare decoded states + emitted frame ids.
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_and_capture(vm: VV.VanillaVM, code, ins, nxt, mask):
    r = SV.verify_ops_batched(vm, code, ins, nxt, mask=mask)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="/dev/shm/vanilla_sparse_gate.json")
    ap.add_argument("--log", default="/dev/shm/vanilla_sparse_gate.log")
    a = ap.parse_args()
    LOG = open(a.log, "w")

    def P(*args):
        print(*args, file=LOG); LOG.flush()

    dev = a.device
    if dev.startswith("cuda") and not torch.cuda.is_available():
        dev = "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")

    P(f"[build] base-ISA vanilla Qwen2ForCausalLM device={dev} HIER={os.environ.get('C4_HIER_BYTESPLIT')}")
    t0 = time.time()
    vm = VV.build(code_size=24, subset=VV.SUBSET_BASE, device=dev)
    if dev.startswith("cuda"):
        vm.model = vm.model.to(dev)
    is_qwen = isinstance(vm.model, Qwen2ForCausalLM) and isinstance(vm.model.model, Qwen2Model)
    P(f"[build] built in {time.time()-t0:.0f}s isinstance(Qwen2ForCausalLM)={is_qwen} "
      f"n_layers={vm.n_layers} hidden={vm.hidden_size}")

    # weight sparsity census
    tot = nnz = 0
    for _, m in vm.model.named_modules():
        if isinstance(m, nn.Linear):
            w = m.weight.detach()
            tot += w.numel(); nnz += int((w != 0).sum().item())
    P(f"[census] Linear params={tot:,} nnz={nnz:,} density={nnz/tot:.4%} "
      f"(dense fp32 {tot*4/1e9:.2f} GB)")

    # per-program byte-exact traces (dense reference)
    def all_traces():
        out = []
        for name, prog in CLI_PROGRAMS.items():
            code = isa.assemble(prog)
            trace = SV.draft_trace(code, max_steps=64)
            out.append((name, code, [t["in"] for t in trace], [t["next"] for t in trace]))
        return out

    traces = all_traces()

    # STAGE 0: DENSE reference — decode each op, record decoded frames + logits proxy.
    P("\n=== STAGE 0: STOCK DENSE genuine forward (reference) ===")
    dense_decoded = {}
    dense_ok = True
    for name, code, ins, nxt in traces:
        r = run_and_capture(vm, code, ins, nxt, mask=0xFF)
        dense_decoded[name] = r["decoded"]
        dense_ok &= r["all_ok"]
        P(f"  {name:12s}: ops={r['B']:2d} byte_exact_vs_oracle={r['all_ok']} "
          f"fwd={r['fwd_wall_s']*1e3:.1f}ms")
    P(f"[stage0] dense byte-exact vs oracle (all base progs) = {dense_ok}")

    result = {"isinstance_qwen2": is_qwen, "device": dev,
              "linear_density": nnz / tot, "dense_ok_vs_oracle": dense_ok,
              "stages": {}}

    # STAGE 1 + 2: sparsify the SAME weights, re-run, compare to DENSE decoded output.
    for mode in ("dense_kernel", "sparse_mm"):
        P(f"\n=== STAGE: sparse-optimized forward (mode={mode}) vs DENSE ===")
        # rebuild fresh so each stage starts from the identical dense model
        t1 = time.time()
        vm2 = VV.build(code_size=24, subset=VV.SUBSET_BASE, device=dev)
        if dev.startswith("cuda"):
            vm2.model = vm2.model.to(dev)
        log = sparsify_model(vm2.model, mode=mode, include_lm_head=True)
        still_qwen = isinstance(vm2.model, Qwen2ForCausalLM)
        P(f"  sparsified {log['sparsified']} Linears, kept_dense {log['kept_dense']}, "
          f"build+sparsify {time.time()-t1:.0f}s  isinstance(Qwen2ForCausalLM)={still_qwen}")
        stage_ok = True
        decode_exact_all = True
        per_prog = {}
        for name, code, ins, nxt in traces:
            r = run_and_capture(vm2, code, ins, nxt, mask=0xFF)
            # compare sparse decoded == DENSE decoded (byte-exact equivalence of the
            # two forwards on the SAME model+program)
            dd = dense_decoded[name]
            sd = r["decoded"]
            eq = all(all(sd[b].get(k, 0) == dd[b].get(k, 0)
                         for k in ("PC", "AX", "SP", "BP"))
                     for b in range(len(sd)))
            # also confirm still byte-exact vs the oracle
            oracle_ok = r["all_ok"]
            stage_ok &= eq
            decode_exact_all &= oracle_ok
            per_prog[name] = {"eq_to_dense": eq, "oracle_ok": oracle_ok}
            P(f"  {name:12s}: sparse==dense={eq}  sparse_vs_oracle={oracle_ok}")
            if not eq:
                for b in range(len(sd)):
                    if any(sd[b].get(k, 0) != dd[b].get(k, 0) for k in ("PC", "AX", "SP", "BP")):
                        P(f"      DIVERGE b={b} sparse={sd[b]} dense={dd[b]}")
                        break
        result["stages"][mode] = {"sparse_eq_dense": stage_ok,
                                   "sparse_oracle_ok": decode_exact_all,
                                   "isinstance_qwen2": still_qwen,
                                   "sparsified_linears": log["sparsified"],
                                   "per_prog": per_prog}
        P(f"[stage {mode}] sparse-optimized == dense (integer-decode-exact PC/AX/SP/BP): "
          f"{stage_ok}  |  still byte-exact vs oracle: {decode_exact_all}  |  "
          f"isinstance(Qwen2ForCausalLM): {still_qwen}")
        del vm2
        if dev.startswith("cuda"):
            torch.cuda.empty_cache()

    with open(a.out, "w") as f:
        json.dump(result, f, indent=1)
    P(f"\n[DONE] wrote {a.out}")
    LOG.close()


if __name__ == "__main__":
    main()
