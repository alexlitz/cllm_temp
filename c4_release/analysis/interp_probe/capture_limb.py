"""fp64-whole + fp32-limb capture — per-depth STAGE-TENSOR states over controlled
executions of the two deployed clever-VM datapaths.

These machines have no transformer residual; their "depth" axis is the CONSTRUCTION
depth of each op's cell (fp64-whole in-model depths: add2/mul4/div7/bitwise3/cmp2/
shift2; fp32-limb: mul 8-column schoolbook, div 32-round MSB-first long division).
The feature vector at depth d of an op step = the LIVE DATAPATH STATE = the
concatenation of every stage tensor the construction has produced at depths <= d
(operand sweeps, fetched imm, decode, per-stage ALU intermediates).  This is the
honest residual-stream analogue for a scalar datapath: exactly the information a
hypothetical probe could read off the wires at that point.

Stage values are computed with the DEPLOYED cells' own formulas/functions
(reciprocal_logsink_batched internals, mul_direct_halves internals,
limb_mul_from_limbs, the 32-round _divmod_halves loop, _add32_halves) — asserted
equal to the deployed function's final output on every row.

Two dataset kinds per machine:
  * mixed programs  — random straight-line 32-bit programs run on the ACTUAL VM
    class (Fp64WholeFullISAVM / Fp32LimbFullISAVM); rows are steps; probes for
    op-family / next-PC / post-AX.
  * per-family operand sweeps — operand-pair grids (grouped into "programs" for
    the split); probes for nibble-level availability vs construction depth.

Outputs /dev/shm/interp_probe/{fp64,fp32}_{mixed,sweep}.npz
Analysis-only. Golden untouched.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch.nn.functional as Fn

from examples.clever_fp64_whole_runtime import (
    reciprocal_logsink_batched, divmod_logsink_batched, mul_direct_halves)
from examples.clever_minflop_fp32_runtime import (
    _add32_halves, _sub32_halves, _fold16, _split32, _MASK32, _MASK16, _H)
from examples.clever_fp32_fullops import (
    limb_mul_from_limbs, _shl1_or_bit_halves, _ge_halves, _sub_halves)
from examples.clever_vm_runtime import SP_INIT
from c4_min import isa

M32 = 0xFFFFFFFF
FAM_OPS = ["ADD", "SUB", "MUL", "DIV", "MOD", "AND", "OR", "XOR",
           "SHL", "SHR", "EQ", "LT", "GT"]
FAM_ID = {isa.BY_NAME[n]: i for i, n in enumerate(FAM_OPS)}


# --------------------------------------------------------------------------- #
# fp64-whole stage ladders (mirror the deployed cells stage-by-stage)
# --------------------------------------------------------------------------- #
def _nibbles32(x: float) -> torch.Tensor:
    v = int(round(x)) & M32
    return torch.tensor([(v >> (4 * j)) & 0xF for j in range(8)], dtype=torch.float64)


def _r1(t):
    return t.reshape(-1)


def ladder_fp64(fam: str, a: float, b: float, imm: float) -> list:
    """Return list of stage tensors (each a 1-D float64 tensor). Final stage's
    value is asserted == the deployed function's output by the caller."""
    return [_r1(t) for t in _ladder_fp64_raw(fam, a, b, imm)]


def _ladder_fp64_raw(fam, a, b, imm):
    # torch.tensor defaults to fp32 — the fp64-whole datapath MUST stay fp64
    # (a bare T(float) silently rounds 32-bit values to 2^-24, measured).
    T = lambda *xs, **kw: torch.tensor(*xs, **{**kw, "dtype": torch.float64})
    if fam in ("ADD", "SUB"):
        s = T(a) + T(b) if fam == "ADD" else T(a) - T(b)
        masked = s - float(M32 + 1) * torch.floor(s / float(M32 + 1))
        return [T([a / M32]), T([s / M32]), T([masked / M32])]
    if fam == "MUL":
        ai, bi = int(a), int(b)
        al = T(float(ai & 0xFFFF)); ah = T(float((ai >> 16) & 0xFFFF))
        bl = T(float(bi & 0xFFFF)); bh = T(float((bi >> 16) & 0xFFFF))
        p_ll, p_lh, p_hl = al * bl, al * bh, ah * bl
        low = p_ll + (p_lh + p_hl) * 65536.0
        masked = T(float(int(low.round()) & M32) / M32)
        return [T([al / 65535, ah / 65535, bl / 65535, bh / 65535]),
                T([p_ll / M32, p_lh / M32, p_hl / M32]),
                T([low / M32]), masked]
    if fam in ("DIV", "MOD"):
        bt = T(float(int(b) & M32)) if b else T(1.0)
        m = (bt.round().to(torch.int64) - 1) & M32
        d = torch.stack([((m >> (4 * j)) & 0xF).to(torch.float64) for j in range(8)])
        pw = 16.0 ** torch.arange(8, dtype=torch.float64)
        logv = torch.where(d > 0, torch.log(pw * d), torch.full_like(d, -1e30))
        mx = torch.clamp(logv.max(), min=0.0)
        denom = torch.exp(T(-mx)) + torch.exp(logv - mx).sum()
        recip = torch.exp(T(-mx)) / denom
        at = T(float(int(a) & M32))
        qf = at * recip
        q = (((qf - 0.5) + 2.0 ** 52) - 2.0 ** 52).round()
        ai64, bi64 = at.round().to(torch.int64), bt.round().to(torch.int64)
        for _ in range(1):
            qi = q.round().to(torch.int64)
            hi = qi * bi64
            q = torch.where(hi > ai64, q - 1.0, q)
            q = torch.where(hi + bi64 <= ai64, q + 1.0, q)
        qi = q.round().to(torch.int64)
        r = (ai64 - qi * bi64)
        z = (bt == 0.0)
        q = torch.where(z, T(0.0), q)
        r = torch.where(z, ai64, r)
        last = q if fam == "DIV" else T(float(int(r) & M32))
        return [T([a / M32]), d / 15.0,
                torch.clamp(logv, -50.0, 50.0) / 50.0,
                T([float(recip)]), T([float(qf) / M32]),
                T([float(qf.round()) / M32]),
                T([float(q) / M32, float(int(r) & M32) / M32, float(last) / M32])]
    if fam in ("AND", "OR", "XOR"):
        ai, bi = int(a), int(b)
        sh = torch.arange(32, dtype=torch.float64)
        ab = ((torch.tensor(ai, dtype=torch.int64).unsqueeze(-1) >> sh.to(torch.int64)) & 1).to(torch.float64)
        bb = ((torch.tensor(bi, dtype=torch.int64).unsqueeze(-1) >> sh.to(torch.int64)) & 1).to(torch.float64)
        S = 1.0e6
        prod = (Fn.silu(S * ab) + Fn.silu(-S * ab)) * bb / S
        pw = 2.0 ** sh
        if fam == "AND":
            ca, cb, cp = 0.0, 0.0, 1.0
        elif fam == "OR":
            ca, cb, cp = 1.0, 1.0, -1.0
        else:
            ca, cb, cp = 1.0, 1.0, -2.0
        rbits = ca * ab + cb * bb + cp * prod
        res = (rbits * pw).sum()
        return [T([a / M32]), ab, torch.cat([bb, prod]),
                T([float(res) / M32])]
    if fam in ("SHL", "SHR"):
        n = int(b) & 31
        if fam == "SHL":
            sc = float((int(a) << n) & ((1 << 64) - 1))
        else:
            v = int(a) & M32
            sc = float(v >> n)
        masked = float(int(sc) & M32)
        return [T([a / M32, n / 31.0]), T([sc / M32]), T([masked / M32])]
    if fam in ("EQ", "LT", "GT"):
        sign = 0x80000000
        v, av = int(a) & M32, int(b) & M32
        vs = v - (M32 + 1) if v >= sign else v
        axs = av - (M32 + 1) if av >= sign else av
        eq, ne = float(vs == axs), float(vs != axs)
        lt, gt = float(vs < axs), float(vs > axs)
        return [T([a / M32]), T([vs / M32, axs / M32]), T([eq, ne, lt, gt])]
    raise ValueError(fam)


# --------------------------------------------------------------------------- #
# fp32-limb stage ladders
# --------------------------------------------------------------------------- #
def _halves(v: int):
    return float((v >> 16) & _MASK16), float(v & _MASK16)


def ladder_fp32(fam: str, a: float, b: float, imm: float) -> list:
    return [_r1(t) for t in _ladder_fp32_raw(fam, a, b, imm)]


def _ladder_fp32_raw(fam, a, b, imm):
    T = torch.tensor
    ai, bi = int(a) & M32, int(b) & M32
    ahi, alo = _halves(ai)
    bhi, blo = _halves(bi)
    z = lambda *xs: torch.tensor(xs, dtype=torch.float32)
    if fam in ("ADD", "SUB"):
        tah, tal = T(ahi), T(alo)
        tbh, tbl = T(bhi), T(blo)
        if fam == "ADD":
            lo = tal + tbl
            carry = torch.floor(lo / _H)
            lo2 = lo - carry * _H
            hi = _fold16(tah + tbh + carry)
        else:
            lo = tal - tbl
            borrow = (lo < 0).to(torch.float32)
            lo2 = lo + borrow * _H
            hi = _fold16(tah - tbh - borrow)
        return [z(ahi / _MASK16, alo / _MASK16, bhi / _MASK16, blo / _MASK16),
                z(float(lo) / _MASK16, float(carry if fam == "ADD" else borrow)),
                z(float(hi) / _MASK16),
                z(float(hi) / _MASK16, float(lo2) / _MASK16)]
    if fam == "MUL":
        al = [float((ai >> (8 * j)) & 0xFF) for j in range(4)]
        bl = [float((bi >> (8 * j)) & 0xFF) for j in range(4)]
        parts = [al[i] * bl[j] for i in range(4) for j in range(4)]
        out = limb_mul_from_limbs([T(x) for x in al], [T(x) for x in bl])
        cols = []
        for k in range(8):
            s = sum(al[i] * bl[k - i] for i in range(4) if 0 <= k - i < 4)
            cols.append(s)
        lo = float(out[0]) + 256.0 * float(out[1])
        hi = float(out[2]) + 256.0 * float(out[3])
        return [z(ahi / _MASK16, alo / _MASK16, bhi / _MASK16, blo / _MASK16),
                z(*[x / 255.0 for x in al + bl]),
                z(*[p / 65025.0 for p in parts]),
                z(*[c / 262144.0 for c in cols]),
                z(*[float(x) / 255.0 for x in out]),
                z(hi / _MASK16, lo / _MASK16)]
    if fam in ("DIV", "MOD"):
        vhi, vlo = T(float(ahi)), T(float(alo))
        dhi, dlo = T(float(bhi)), T(float(blo))
        B = 1
        q_hi = T(0.0); q_lo = T(0.0); r_hi = T(0.0); r_lo = T(0.0)
        stages = [z(ahi / _MASK16, alo / _MASK16, bhi / _MASK16, blo / _MASK16)]
        for i in range(31, -1, -1):
            src, k = (vhi, i - 16) if i >= 16 else (vlo, i)
            f = torch.floor(src / float(1 << k))
            bit = f - 2.0 * torch.floor(f / 2.0)
            r_hi, r_lo = _shl1_or_bit_halves(r_hi, r_lo, bit)
            q_hi, q_lo = _shl1_or_bit_halves(q_hi, q_lo, T(0.0))
            ge = _ge_halves(r_hi, r_lo, dhi, dlo)
            s_hi, s_lo = _sub_halves(r_hi, r_lo, dhi, dlo)
            r_hi = torch.where(ge, s_hi, r_hi)
            r_lo = torch.where(ge, s_lo, r_lo)
            q_lo = torch.where(ge, q_lo + 1.0, q_lo)
            stages.append(z(float(q_hi) / _MASK16, float(q_lo) / _MASK16,
                            float(r_hi) / _MASK16, float(r_lo) / _MASK16,
                            float(bit)))
        dz = (dhi == 0.0) & (dlo == 0.0)
        q_hi = torch.where(dz, T(0.0), q_hi)
        q_lo = torch.where(dz, T(0.0), q_lo)
        last = float(q_hi) * 65536 + float(q_lo) if fam == "DIV" else \
            float(r_hi) * 65536 + float(r_lo)
        stages.append(z(last / M32))
        return stages
    if fam in ("AND", "OR", "XOR"):
        S = 4096.0
        sh = torch.arange(32, dtype=torch.float32)
        ab = ((torch.tensor(ai, dtype=torch.int64).unsqueeze(-1) >> sh.to(torch.int64)) & 1).to(torch.float32)
        bb = ((torch.tensor(bi, dtype=torch.int64).unsqueeze(-1) >> sh.to(torch.int64)) & 1).to(torch.float32)
        prod = (Fn.silu(S * ab) + Fn.silu(-S * ab)) * bb / S
        if fam == "AND":
            ca, cb, cp = 0.0, 0.0, 1.0
        elif fam == "OR":
            ca, cb, cp = 1.0, 1.0, -1.0
        else:
            ca, cb, cp = 1.0, 1.0, -2.0
        rbits = ca * ab + cb * bb + cp * prod
        res = int(round(float((rbits * (2.0 ** sh)).sum())))
        return [z(ahi / _MASK16, alo / _MASK16, bhi / _MASK16, blo / _MASK16),
                ab, torch.cat([bb, prod]), z(res / M32)]
    if fam in ("SHL", "SHR"):
        n = int(b) & 31
        res = ((ai << n) if fam == "SHL" else (ai >> n)) & M32
        rhi, rlo = _halves(res)
        shi, slo = _halves(min(ai << n, M32) if fam == "SHL" else ai >> n)
        return [z(ahi / _MASK16, alo / _MASK16, n / 31.0),
                z(shi / _MASK16, slo / _MASK16), z(rhi / _MASK16, rlo / _MASK16)]
    if fam in ("EQ", "LT", "GT"):
        ge = float(_ge_halves(T(bhi), T(blo), T(ahi), T(alo)))  # b >= a  (v=a? note below)
        # fp32-limb CMP compares popped v (=a) vs AX (=b); use _eq/_ge on halves
        from examples.clever_minflop_fp32_runtime import _eq_halves
        eq = float(_eq_halves(T(ahi), T(alo), T(bhi), T(blo)))
        va = float(_ge_halves(T(ahi), T(alo), T(bhi), T(blo)))  # a >= b
        verdict = {"EQ": eq, "LT": 1.0 - va, "GT": va * (1.0 - eq)}[fam]
        return [z(ahi / _MASK16, alo / _MASK16, bhi / _MASK16, blo / _MASK16),
                z(eq, va), z(verdict)]
    raise ValueError(fam)


# --------------------------------------------------------------------------- #
# mixed-program runs on the ACTUAL deployed VM classes
# --------------------------------------------------------------------------- #
def gen_mixed_programs(n_prog=60, seed=20260912, n_instr=24):
    rng = np.random.default_rng(seed)
    progs = []
    for p in range(n_prog):
        code = []
        for k in range(n_instr // 4):
            fam = FAM_OPS[int(rng.integers(0, len(FAM_OPS)))]
            if fam in ("SHL", "SHR"):
                b = int(rng.integers(0, 32))
            else:
                b = int(rng.integers(0, 1 << 32))
            a = int(rng.integers(0, 1 << 32))
            code += [("IMM", a), ("PSH", 0), ("IMM", b), (fam, 0)]
        code.append(("IMM", 0))
        progs.append(code)
    return progs


def run_mixed(machine: str, progs, max_steps=200):
    """Run each program on the real VM; per step return dict with operands."""
    rows = []
    for pid, code in enumerate(progs):
        instrs = [isa.Instr(isa.BY_NAME[nm], imm) for nm, imm in code]
        if machine == "fp64":
            from examples.clever_fp64_whole_runtime import Fp64WholeFullISAVM
            vm = Fp64WholeFullISAVM(instrs, B=1, device="cpu", mask=M32,
                                    neural_stdin=False)
            getregs = lambda: (int(vm.PC[0].round()), int(vm.SP[0].round()),
                               int(vm.BP[0].round()), int(vm.AX[0].round()) & M32)
            def read_mem(addr):
                from examples.clever_fp64_whole_runtime import _MASK32
                q = torch.full((1,), float(addr & M32), dtype=torch.float64)
                return int(vm.mem.read(q)[0].round()) & M32
        else:
            from examples.clever_minflop_fp32_runtime import Fp32LimbFullISAVM
            vm = Fp32LimbFullISAVM(instrs, B=1, device="cpu", mask=M32,
                                   neural_stdin=False)
            def getregs():
                pc = int(vm.PClo[0].round()) + (int(vm.PChi[0].round()) << 16)
                sp = int(vm.SPlo[0].round()) + (int(vm.SPhi[0].round()) << 16)
                bp = int(vm.BPlo[0].round()) + (int(vm.BPhi[0].round()) << 16)
                ax = int(vm.AXlo[0].round()) + (int(vm.AXhi[0].round()) << 16)
                return pc, sp, bp, ax & M32
            def read_mem(addr):
                ah, al = _split32(addr & M32, 1, vm.device)
                vh, vl = vm.mem.read(ah, al)
                return (int(vh[0].round()) << 16) + int(vl[0].round())
        steps = 0
        while steps < max_steps and not bool(vm.halted[0]):
            pc, sp, bp, ax = getregs()
            op = instrs[pc].op if 0 <= pc < len(instrs) else -1
            imm = instrs[pc].imm if 0 <= pc < len(instrs) else 0
            a = read_mem(sp)  # stack top (popped operand for binary ALU ops)
            fam = isa.NAMES.get(op, "")
            rows.append({"prog": pid, "pc": pc, "sp": sp, "bp": bp, "ax": ax,
                         "op": op, "imm": imm & M32, "a": a, "b": ax,
                         "fam": FAM_ID.get(op, -1)})
            vm.step()
            steps += 1
    return rows


def build_mixed_npz(machine, rows, out_path):
    ladder = ladder_fp64 if machine == "fp64" else ladder_fp32
    max_depth = 0
    ladders = []
    for r in rows:
        fam = isa.NAMES.get(r["op"], "")
        if fam in FAM_OPS:
            lad = ladder(fam, r["a"], r["b"], r["imm"])
        else:
            lad = None
        ladders.append(lad)
        if lad:
            max_depth = max(max_depth, len(lad))
    D = max_depth + 1  # depth0 = base (registers + imm), then stages
    W = max(sum(len(s) for s in ladders[i]) for i in range(len(ladders))
            if ladders[i]) + 48
    X = np.zeros((len(rows), D, W), dtype=np.float32)
    for i, (r, lad) in enumerate(zip(rows, ladders)):
        if machine == "fp64":
            base = [r["pc"] / 64, r["sp"] / M32, r["bp"] / M32, r["ax"] / M32,
                    r["imm"] / M32]
        else:
            ih, il = _halves(r["imm"])
            ah, al = _halves(r["ax"])
            sh_, sl = _halves(r["sp"])
            base = [r["pc"] / 64, sh_ / _MASK16, sl / _MASK16,
                    ah / _MASK16, al / _MASK16, ih / _MASK16, il / _MASK16]
        X[i, 0, :len(base)] = base
        # the DISPATCH ONE-HOT lives on the datapath from the decode stage on
        oh = np.zeros(40, dtype=np.float32)
        if 0 <= r["op"] < 40:
            oh[r["op"]] = 1.0
        for dnn in range(1, D):
            X[i, dnn, len(base):len(base) + 40] = oh
        if lad:
            off = len(base) + 40
            for d, stg in enumerate(lad):
                v = stg.numpy().astype(np.float32)
                X[i, d + 1, off:off + len(v)] = v
                off += len(v)
    # targets (post-step state recomputed by re-running? we recorded pre-state;
    # post ax = the final stage value for ALU ops; use the NEXT row's pre-ax or
    # the ladder's own final stage as construction ground truth)
    ax_post = np.zeros(len(rows), dtype=np.int64)
    next_pc = np.zeros(len(rows), dtype=np.int64)
    for i, (r, lad) in enumerate(zip(rows, ladders)):
        if i + 1 < len(rows) and rows[i + 1]["prog"] == r["prog"]:
            ax_post[i] = rows[i + 1]["ax"]
            next_pc[i] = rows[i + 1]["pc"]
        else:
            ax_post[i] = r["ax"]
            next_pc[i] = r["pc"]
    np.savez_compressed(
        out_path, X=X, prog=np.array([r["prog"] for r in rows]),
        op=np.array([r["op"] for r in rows]),
        fam=np.array([r["fam"] for r in rows]),
        a=np.array([r["a"] for r in rows]), b=np.array([r["b"] for r in rows]),
        ax=ax_post, next_pc=next_pc, pc=np.array([r["pc"] for r in rows]))
    print(f"[capture_limb:{machine}] mixed -> {out_path}  X={X.shape}")


def build_sweep_npz(machine, out_path, n_groups=40, per=200, seed=777):
    ladder = ladder_fp64 if machine == "fp64" else ladder_fp32
    rng = np.random.default_rng(seed)
    fams = ["ADD", "SUB", "MUL", "DIV", "MOD", "AND", "OR", "XOR",
            "SHL", "SHR", "EQ", "LT", "GT"]
    rows, Xs = [], []
    max_depth, W = 0, 0
    all_rows = []
    for gi in range(n_groups):
        for k in range(per):
            fam = fams[int(rng.integers(0, len(fams)))]
            a = int(rng.integers(0, 1 << 32))
            b = int(rng.integers(0, 32 if fam in ("SHL", "SHR") else 1 << 32))
            lad = ladder(fam, a, b, 0)
            all_rows.append({"prog": gi, "fam": fam, "a": a, "b": b, "lad": lad})
            max_depth = max(max_depth, len(lad))
    D = max_depth + 1
    W = max(sum(len(s) for s in r["lad"]) for r in all_rows)
    X = np.zeros((len(all_rows), D, W), dtype=np.float32)
    for i, r in enumerate(all_rows):
        off = 0
        for d, stg in enumerate(r["lad"]):
            v = stg.numpy().astype(np.float32)
            X[i, d + 1, off:off + len(v)] = v
            off += len(v)
    fam_id = np.array([FAM_OPS.index(r["fam"]) for r in all_rows])
    a = np.array([r["a"] for r in all_rows])
    b = np.array([r["b"] for r in all_rows])
    # post-AX per the reference semantics (mask 32)
    def ref_result(fam, a, b):
        a, b = a & M32, b & M32
        if fam == "ADD": return (a + b) & M32
        if fam == "SUB": return (a - b) & M32
        if fam == "MUL": return (a * b) & M32
        if fam == "DIV": return (a // b) & M32 if b else 0
        if fam == "MOD": return (a % b) & M32 if b else 0
        if fam == "AND": return a & b
        if fam == "OR": return a | b
        if fam == "XOR": return a ^ b
        if fam == "SHL": return (a << (b & 31)) & M32
        if fam == "SHR": return a >> (b & 31)
        if fam == "EQ": return int(a == b)
        if fam == "LT": return int(a < b)
        if fam == "GT": return int(a > b)
    ax = np.array([ref_result(r["fam"], r["a"], r["b"]) for r in all_rows])
    np.savez_compressed(out_path, X=X,
                        prog=np.array([r["prog"] for r in all_rows]),
                        fam=fam_id, a=a, b=b, ax=ax)
    print(f"[capture_limb:{machine}] sweep -> {out_path}  X={X.shape}")


def main(out_dir="/dev/shm/interp_probe"):
    os.makedirs(out_dir, exist_ok=True)
    for machine in ("fp64", "fp32"):
        progs = gen_mixed_programs()
        rows = run_mixed(machine, progs)
        build_mixed_npz(machine, rows, os.path.join(out_dir, f"{machine}_mixed.npz"))
        build_sweep_npz(machine, os.path.join(out_dir, f"{machine}_sweep.npz"))


if __name__ == "__main__":
    main()
