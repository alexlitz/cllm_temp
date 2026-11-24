"""llmvm-fp64 / llmvm-fp32: the runtime's sorted/dict CAM read (the memory "shortcut") equals
the package's attention CAM cell, and both equal latest-write-wins memory.

Objects under test (imported from the SHIPPED packages, never retyped):
  fp64: hf_release/c4-vm-minflop/c4vm_minflop/fp64_whole.SortedWholeCAMMemory   (runtime read)
  fp32: pkg-fp32 worktree hf_release/c4-vm-minflop-fp32/.../fp32_limb.HalfLimbCAMMemory (runtime read)
  both: cells.MemoryCAMCell (the stored-weight attention CAM: nibble one-hot keys, temperature
        softmax, LAST maximal score row, gated on score == 8)  -- byte-identical file in both packages.
Spec: per lane, the value of the latest ACTIVE write whose address equals the query mod 2^32, else 0.

Parts
  Z  (Z3, BV64): with the cell's real match_lanes (extracted, asserted == 1.0 each, 8 nibbles), the
     score sum_k ml_k [nib_k(a)==nib_k(q)] equals 8 iff a == q (mod 2^32), and is <= 7 otherwise, for
     ALL int64 a, q.  (fp32 evaluation of that dot product is exact: <= 8 products 1.0*1.0.)
  E  (EXH, real code): every sequence of <= N operations over {active write, inactive write, read}
     x N address symbols, DFS with the real memory object deep-copied at every node (so the lazy
     sort index / dirty flags are exercised in every interleaving), 2 lanes (lane 1 runs a shadow
     sequence with permuted symbols and other values, to expose cross-lane state); at every read:
     runtime read == cell.read(active log of that lane, q) == spec.  Symbols map to increasing
     addresses chosen to share 7 of 8 nibbles with a neighbour, so every equality pattern AND every
     relative order of <= N distinct keys occurs.
  A  (EXH): aliasing: every sequence of <= 3 ops whose addresses are r, r + 2^32, r - 2^32
     (r from 3 representatives): runtime and cell both reduce mod 2^32 (fp64 package only; the
     fp32 package's keys are composed from 16-bit halves and cannot alias).
Generalisation E -> all addresses (stated argument, not machine-checked): the runtime class touches
keys only through round/int64/&mask, dict lookup/assignment (==), sorted() and bisect (<), so its
output depends only on the order type of the masked keys and the values; by Z the cell's selection
depends only on the equality pattern.  E enumerates all order types of <= N keys.
Domain assumptions: addresses are integer-valued floats (|a| < 2^53 fp64; halves in [0,2^16) fp32),
stored values in [0, 2^32) (the machine invariant; the cell does not mask values, the fp64 runtime does).
"""
from __future__ import annotations
import argparse, copy, hashlib, itertools, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
FP64_PKG = REPO / 'hf_release/c4-vm-minflop'
FP32_PKG = REPO.parent / 'pkg-fp32/hf_release/c4-vm-minflop-fp32'          # sibling worktree (read only)
if not FP32_PKG.exists():
    FP32_PKG = REPO / '.claude/worktrees/pkg-fp32/hf_release/c4-vm-minflop-fp32'
M32 = (1 << 32) - 1


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def part_z(cell):
    import z3
    ml = [float(x) for x in cell.match_lanes.detach().cpu().tolist()]
    assert cell.NIB == 8 and ml == [1.0] * 8, ml
    a, q = z3.BitVecs('a q', 64)
    score = z3.Sum([z3.If(z3.Extract(4 * k + 3, 4 * k, a) == z3.Extract(4 * k + 3, 4 * k, q), 1, 0) for k in range(8)])
    eq32 = z3.Extract(31, 0, a) == z3.Extract(31, 0, q)
    s = z3.Solver()
    s.add(z3.Not(z3.And(z3.Implies(eq32, score == 8), z3.Implies(z3.Not(eq32), score <= 7))))
    r = s.check()
    return dict(lemma='score==8 <=> a==q mod 2^32; else score<=7 (all int64 a,q)', z3=str(r), ok=(r == z3.unsat))


class Fp64Harness:
    name = 'fp64'

    def __init__(self):
        sys.path.insert(0, str(FP64_PKG))
        import torch
        from c4vm_minflop import fp64_whole, cells
        self.torch, self.mod, self.cells = torch, fp64_whole, cells
        self.files = {p: sha(FP64_PKG / 'c4vm_minflop' / p) for p in ('fp64_whole.py', 'cells.py')}
        self.cell = cells.MemoryCAMCell()

    def new(self):
        return self.mod.SortedWholeCAMMemory(2, 'cpu')

    def write(self, mem, addrs, vals, acts):
        t = self.torch
        mem.write(t.tensor(addrs, dtype=t.float64), t.tensor(vals, dtype=t.float64), t.tensor(acts, dtype=t.float64))

    def read(self, mem, qs):
        t = self.torch
        out = mem.read(t.tensor(qs, dtype=t.float64))
        return [int(x) for x in out.tolist()]

    def cell_read(self, log, q):
        t = self.torch
        if not log:
            return 0
        a = t.tensor([x[0] for x in log], dtype=t.float64)
        v = t.tensor([x[1] for x in log], dtype=t.int64)
        return int(self.cell.read(a, v, t.tensor([q], dtype=t.float64))[0])


class Fp32Harness:
    name = 'fp32'

    def __init__(self):
        sys.path.insert(0, str(FP32_PKG))
        import torch
        from c4vm_minflop_fp32 import fp32_limb, cells
        self.torch, self.mod, self.cells = torch, fp32_limb, cells
        self.files = {p: sha(FP32_PKG / 'c4vm_minflop_fp32' / p) for p in ('fp32_limb.py', 'cells.py')}
        self.cell = cells.MemoryCAMCell()

    def new(self):
        return self.mod.HalfLimbCAMMemory(2, 'cpu')

    def _h(self, xs):
        t = self.torch
        return (t.tensor([x >> 16 for x in xs], dtype=t.float32), t.tensor([x & 0xFFFF for x in xs], dtype=t.float32))

    def write(self, mem, addrs, vals, acts):
        t = self.torch
        ah, al = self._h(addrs); vh, vl = self._h(vals)
        mem.write(ah, al, vh, vl, t.tensor(acts, dtype=t.float32))

    def read(self, mem, qs):
        qh, ql = self._h(qs)
        hi, lo = mem.read(qh, ql)
        return [int(h) * 65536 + int(l) for h, l in zip(hi.tolist(), lo.tolist())]

    def cell_read(self, log, q):
        t = self.torch
        if not log:
            return 0
        a = t.tensor([x[0] for x in log], dtype=t.int64)
        v = t.tensor([x[1] for x in log], dtype=t.int64)
        return int(self.cell.read(a, v, t.tensor([q], dtype=t.int64))[0])


REPS = [0x00001000, 0x00001001, 0x00001011, 0x10001011, 0xF0001011, 0xFFFFFFFF]
VALS = [0xFFFFFFFF, 1, 0x80000000, 0x12345678, 0, 0x7FFFFFFF, 0xDEADBEEF]
VALS1 = [5, 0xFFFFFFFE, 0, 0x00010000, 0xFFFF, 3, 9]


def explore(H, N, reps, ops_alphabet, shadow, stats, fails):
    """DFS over all op sequences of length <= N.  node state: (mem, logs per lane, depth)"""
    def spec(log, q):
        for a, v in reversed(log):
            if (a & M32) == (q & M32):
                return v
        return 0

    def rec(mem, logs, depth, nw):
        if depth == N:
            return
        for op in ops_alphabet:
            kind, s = op
            k2, s2 = shadow(op)
            addr = [reps[s], reps[s2]]
            m = copy.deepcopy(mem)
            lg = [list(logs[0]), list(logs[1])]
            if kind == 'R':
                got = H.read(m, addr)
                for b in range(2):
                    want = spec(lg[b], addr[b])
                    cel = H.cell_read(lg[b], addr[b])
                    stats['reads'] += 1
                    if not (got[b] == want == cel):
                        fails.append(dict(lane=b, log=lg[b], q=addr[b], runtime=got[b], cell=cel, spec=want))
                rec(m, lg, depth + 1, nw)
            else:
                act = [1.0 if kind == 'W' else 0.0, 1.0 if k2 == 'W' else 0.0]
                vals = [VALS[nw % len(VALS)], VALS1[nw % len(VALS1)]]
                H.write(m, addr, vals, act)
                for b in range(2):
                    if act[b]:
                        lg[b].append((addr[b], vals[b]))
                stats['writes'] += 1
                rec(m, lg, depth + 1, nw + 1)
            stats['nodes'] += 1
            if len(fails) > 20:
                return
    rec(H.new(), ([], []), 0, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--machine', choices=['fp64', 'fp32'], required=True)
    ap.add_argument('--N', type=int, default=5)
    ap.add_argument('--alias-N', type=int, default=3)
    ap.add_argument('--negative', action='store_true', help='control: runtime made first-write-wins; must REFUTE')
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    t0 = time.time()
    H = Fp64Harness() if a.machine == 'fp64' else Fp32Harness()
    if a.negative:
        orig = H.write
        def first_wins(mem, addrs, vals, acts):
            olds = H.read(copy.deepcopy(mem), addrs)
            vals = [o if o else v for o, v in zip(olds, vals)]
            orig(mem, addrs, vals, acts)
        H.write = first_wins
    res = dict(machine=a.machine, files=H.files, N=a.N, negative=a.negative)
    res['Z'] = part_z(H.cell)
    N = a.N
    reps = REPS[:N]
    alphabet = [(k, s) for k in ('W', 'I', 'R') for s in range(N)]
    shadow = lambda op: ({'W': 'I', 'I': 'W', 'R': 'R'}[op[0]] if op[1] % 2 else op[0], (op[1] + 1) % N)
    stats, fails = dict(nodes=0, reads=0, writes=0), []
    explore(H, N, reps, alphabet, shadow, stats, fails)
    res['E'] = dict(stats=stats, fails=fails[:10], ok=not fails, sequences=sum(len(alphabet) ** k for k in range(1, N + 1)))
    if a.machine == 'fp64':
        base = [0x00001000, 0x00001001, 0xFFFFFFFF]
        al = [r + d for r in base for d in (0, 1 << 32, -(1 << 32))]
        alphabet2 = [(k, s) for k in ('W', 'R') for s in range(len(al))]
        st2, f2 = dict(nodes=0, reads=0, writes=0), []
        explore(H, a.alias_N, al, alphabet2, lambda op: (op[0], (op[1] + 3) % len(al)), st2, f2)
        res['A'] = dict(stats=st2, fails=f2[:10], ok=not f2)
    res['seconds'] = time.time() - t0
    out = HERE / f'results/cam_read_equiv_{a.machine}_N{N}.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=str))
    ok = res['Z']['ok'] and res['E']['ok'] and res.get('A', dict(ok=True))['ok']
    if ok:
        print(f"PROOF_RESULT: PROVEN {a.machine}: Z3 nibble-score lemma (all int64) + runtime CAM read == "
              f"attention cell == latest-wins at every read of every <= {N}-op sequence over 3 op kinds x {N} "
              f"symbols x 2 lanes ({stats['reads']} reads)" + (" + mod-2^32 aliasing <= 3 ops" if 'A' in res else ''))
        sys.exit(0)
    bad = (res['E']['fails'] or res.get('A', {}).get('fails') or ['Z3 lemma'])[0]
    print(f"PROOF_RESULT: REFUTED {a.machine}: {bad}")
    sys.exit(1)


if __name__ == '__main__':
    main()
