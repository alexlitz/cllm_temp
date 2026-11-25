"""Write (a, b, q, r) f64 quadruples: q, r from the llmvm-fp64 version-3 package's shipped
Fp64WholeFullISAVM._divmod_candidates (signed), for the edge grid x edge grid plus random
pairs; input to analysis/doom_realtime sdiv_port_check (Rust port, bit-identical gate).

    python3 sdiv_port_pairs.py OUT.f64 [--random N]
"""
import argparse, os, random, sys
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "hf_release", "c4-vm-minflop-v3"))
from c4vm_minflop import isa  # noqa: E402
from c4vm_minflop.fp64_whole import Fp64WholeFullISAVM  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--random", type=int, default=2_000_000)
a = ap.parse_args()
M = 1 << 32
base = [0, 1, 2, 3, 7, 10, 15, 16, 255, 256, 4095, 4096, 65535, 65536, 0x7FFFFF, 1 << 24, 0x7FFFFFFF]
ev = sorted({x % M for v in base for x in (v, -v, v + 1, -v - 1)} | {0x80000000, 0x80000001})
A = [x for x in ev for _ in ev]; B = [y for _ in ev for y in ev]
rng = random.Random(20261125)
for _ in range(a.random):
    A.append(rng.getrandbits(32) if rng.random() < 0.5 else rng.getrandbits(rng.randrange(1, 33)) * rng.choice([1, M - 1]) % M)
    B.append(rng.getrandbits(32) if rng.random() < 0.5 else rng.getrandbits(rng.randrange(1, 33)) * rng.choice([1, M - 1]) % M)
vm = Fp64WholeFullISAVM.__new__(Fp64WholeFullISAVM); vm.mask = 0xFFFFFFFF
v = torch.tensor(A, dtype=torch.float64); d = torch.tensor(B, dtype=torch.float64)
out = vm._divmod_candidates(v, d)
q, r = out[isa.DIV], out[isa.MOD]
for x, y, qq, rr in zip(A[:2000], B[:2000], q[:2000].tolist(), r[:2000].tolist()):
    assert int(qq) == isa.sdiv32(x, y) and int(rr) == isa.smod32(x, y)
arr = np.stack([v.numpy(), d.numpy(), q.numpy(), r.numpy()], axis=1).astype("<f8")
arr.tofile(a.out)
print(f"wrote {len(A)} pairs ({len(ev)}x{len(ev)} edge grid + {a.random} random) to {a.out}")
