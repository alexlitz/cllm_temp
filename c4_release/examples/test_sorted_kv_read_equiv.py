#!/usr/bin/env python3
"""Read-equivalence gate: the NEW sorted searchsorted read == the ORIGINAL
reverse-scan recency-CAM read, L-inf=0, over a battery of (write-log, query)
cases INCLUDING duplicate addresses (latest active wins), inactive writes
(skipped), multi-lane, and never-written (ZFOD 0) queries."""
import os, sys, random
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
import torch
from examples.clever_minflop_fp32_runtime import HalfLimbCAMMemory, FP, _MASK16

FP = torch.float32


class RefReverseScanMemory:
    """The ORIGINAL reverse-scan recency-CAM (verbatim from the pre-fix code)."""
    def __init__(self, B, device):
        self.B = B; self.device = device
        self.a_hi = []; self.a_lo = []; self.v_hi = []; self.v_lo = []; self.active = []
    def write(self, ahi, alo, vhi, vlo, active):
        self.a_hi.append(ahi.clone()); self.a_lo.append(alo.clone())
        self.v_hi.append(vhi.clone()); self.v_lo.append(vlo.clone())
        self.active.append(active.clone())
    def read(self, qhi, qlo):
        B = self.B
        ohi = torch.zeros(B, dtype=FP, device=self.device)
        olo = torch.zeros(B, dtype=FP, device=self.device)
        found = torch.zeros(B, dtype=torch.bool, device=self.device)
        for i in range(len(self.a_hi) - 1, -1, -1):
            match = (self.a_hi[i] == qhi) & (self.a_lo[i] == qlo) \
                & (self.active[i] > 0.5) & (~found)
            ohi = torch.where(match, self.v_hi[i], ohi)
            olo = torch.where(match, self.v_lo[i], olo)
            found = found | match
            if bool(found.all()):
                break
        return ohi, olo


def split(a, B, dev):
    lo = torch.full((B,), float(a & _MASK16), dtype=FP, device=dev)
    hi = torch.full((B,), float((a >> 16) & _MASK16), dtype=FP, device=dev)
    return hi, lo


def run_case(seed, B, n_writes, addr_space, dup_rate, inactive_rate, n_queries):
    dev = torch.device("cpu")
    rng = random.Random(seed)
    ref = RefReverseScanMemory(B, dev)
    new = HalfLimbCAMMemory(B, dev)
    addrs_pool = [rng.randrange(0, addr_space) for _ in range(max(4, n_writes // 2))]
    written_active = set()
    linf = 0
    # interleave writes and reads to also exercise the incremental index maintenance
    for w in range(n_writes):
        # per-lane addr/val/active (genuinely per-lane to stress the per-lane index)
        ahs = []; als = []; vhs = []; vls = []; acts = []
        for b in range(B):
            if rng.random() < dup_rate and addrs_pool:
                a = rng.choice(addrs_pool)
            else:
                a = rng.randrange(0, addr_space)
            v = rng.randrange(0, 1 << 32)
            act = 0.0 if rng.random() < inactive_rate else 1.0
            ah, al = split(a, 1, dev); vh, vl = split(v, 1, dev)
            ahs.append(ah); als.append(al); vhs.append(vh); vls.append(vl)
            acts.append(torch.full((1,), act, dtype=FP, device=dev))
            if act > 0.5:
                written_active.add(a)
        AH = torch.cat(ahs); AL = torch.cat(als); VH = torch.cat(vhs); VL = torch.cat(vls)
        ACT = torch.cat(acts)
        ref.write(AH, AL, VH, VL, ACT)
        new.write(AH.clone(), AL.clone(), VH.clone(), VL.clone(), ACT.clone())
        # a few queries after each write (mix of live + never-written addrs)
        for _ in range(n_queries):
            if written_active and rng.random() < 0.7:
                qa = rng.choice(list(written_active))
            else:
                qa = rng.randrange(0, addr_space)
            qh, ql = split(qa, B, dev)
            r_hi, r_lo = ref.read(qh, ql)
            n_hi, n_lo = new.read(qh, ql)
            linf = max(linf, float((r_hi - n_hi).abs().max()),
                       float((r_lo - n_lo).abs().max()))
    return linf


def main():
    cases = [
        # (seed, B, n_writes, addr_space, dup_rate, inactive_rate, n_queries)
        (1, 1, 200, 64, 0.6, 0.0, 4),        # heavy dup, B=1, all active
        (2, 1, 200, 64, 0.6, 0.3, 4),        # heavy dup + inactive writes
        (3, 2, 150, 128, 0.5, 0.2, 3),       # B=2 per-lane divergence
        (4, 4, 120, 256, 0.4, 0.25, 3),      # B=4
        (5, 1, 300, 1 << 20, 0.1, 0.1, 4),   # wide 32-bit addrs, sparse
        (6, 1, 100, 8, 0.9, 0.5, 5),         # tiny addr space, tons of dup+inactive
        (7, 3, 250, 4096, 0.5, 0.15, 4),     # bigger, B=3
        (8, 1, 500, 2000, 0.3, 0.2, 2),      # more writes (scaling of the index)
    ]
    worst = 0
    for c in cases:
        linf = run_case(*c)
        worst = max(worst, linf)
        tag = "OK" if linf == 0 else "FAIL"
        print(f"[{tag}] seed={c[0]} B={c[1]} writes={c[2]} addr_space={c[3]} "
              f"dup={c[4]} inactive={c[5]} -> read L-inf={linf}")
    print(f"\n>>> WORST read L-inf across all cases: {worst}  "
          f"{'BYTE-EXACT (sorted==reverse-scan)' if worst == 0 else 'MISMATCH'}")
    return 0 if worst == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
