#!/usr/bin/env python3
"""The tier-2 fp64 copy (tier2_core.make_fp64 with the exact power-of-two table) vs the
SHIPPED Fp64WholeFullISAVM methods evaluated on the CPU (the canonical runtime), bit for
bit, on random 32-bit operands + an edge grid + every shift count 0..69, for SHL/SHR,
OR/AND/XOR and DIV/MOD; run on the CPU or on CUDA.  Also reports the UNPATCHED copy
(C4_T2_CUDA_POW=1: torch.pow evaluated on the device) on the same operands.

    python analysis/speculation_all/check_pow2_copy.py cpu|cuda:0
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "specdecode"))
import tier2_core as T  # noqa: E402
import run_tier2 as RT  # noqa: E402

RT.pkg("fp64")
from c4vm_minflop.fp64_whole import Fp64WholeFullISAVM, _MASK32, DT  # noqa: E402
from c4vm_minflop import isa  # noqa: E402

dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
torch.set_num_threads(2)
instrs, code, mem = RT.compile_prog("fp64", "int main() { return 1; }")
n = 200_000
g = torch.Generator().manual_seed(1234)
a = torch.randint(0, 1 << 32, (n,), generator=g, dtype=torch.int64).to(DT)
b = torch.randint(0, 1 << 32, (n,), generator=g, dtype=torch.int64).to(DT)
edges = torch.tensor([0, 1, 2, 3, 7, 255, 256, 2047, 2048, 65535, 65536, (1 << 21) - 1, 1 << 21,
                      1 << 29, (1 << 31) - 1, 0x80000000, 0xFFFFFFFE, 0xFFFFFFFF], dtype=DT)
ea, eb = torch.meshgrid(edges, edges, indexing="ij")
a = torch.cat([a, ea.reshape(-1)])
b = torch.cat([b, eb.reshape(-1)])
b[:4096] = torch.arange(4096, dtype=DT)
sh = torch.cat([torch.arange(0, 70, dtype=DT).repeat(n // 70 + 1)[:n], eb.reshape(-1)])
N = a.shape[0]
ship = Fp64WholeFullISAVM(instrs, B=N, device="cpu", mask=_MASK32, files={})
res = {"device": dev, "cases": N}
for label, env in (("exact_table", "0"), ("device_pow", "1")):
    os.environ["C4_T2_CUDA_POW"] = env
    mine = T.make_fp64(instrs, N, dev)
    for fam, x, y in (("shift", a, sh), ("bitwise", a, b), ("divmod", a, b)):
        f_s = getattr(ship, f"_{fam}_candidates")(x, y)
        f_m = getattr(mine, f"_{fam}_candidates")(x.to(dev), y.to(dev))
        for op in f_s:
            ne = int((f_s[op] != f_m[op].cpu()).sum())
            res[f"{label}/{fam}/{isa.NAMES[op]}"] = ne
            print(f"{dev} {label:12s} {fam:8s} {isa.NAMES[op]:4s}: {ne} of {N} differ from "
                  f"shipped-CPU", flush=True)
ok = all(v == 0 for k, v in res.items() if k.startswith("exact_table/"))
res["exact_table_bit_identical"] = ok
out = os.path.join(HERE, "results", f"fp64_pow2_copy_check_{dev.replace(':', '_')}.json")
json.dump(res, open(out, "w"), indent=1)
print("PROOF_RESULT:", "PROVEN" if ok else "REFUTED",
      f"tier-2 fp64 copy (exact pow2 table) == shipped CPU methods bit for bit on {N} operand "
      f"pairs per op ({dev}); device-pow copy differs on "
      f"{sum(v for k, v in res.items() if k.startswith('device_pow/'))} results")
