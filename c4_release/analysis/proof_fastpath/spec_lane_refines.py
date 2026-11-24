#!/usr/bin/env python3
"""Does one tier-2 LANE step equal one step of the shipped serial machine?

The tier-2 adapter (analysis/specdecode/tier2_core.Fp64Adapter.step_body) calls the
shipped ``code.fetch``, ``one_hot_opcode``, ``_step_candidates`` and ``commit_onehot``
unchanged.  It differs from ``CleverVM.step`` in exactly four places, each checked here:

 R1  memory object: DeviceLog (bounded device write log + seeded base table) instead
     of SortedWholeCAMMemory.  Exhaustive small-scope check of the REAL DeviceLog code
     against the map semantics (every write sequence over 3 addresses x 2 values x
     active/inactive, K <= 4, every base table of <= 2 rows), all lanes at once.
 R2  shift family copy (constant hoisted): both versions executed symbolically through
     the same torch shim as ownforward_tv.py; Z3 proves the two integer terms equal
     for all inputs and every node fp64-representable; torch.pow(2.0, n) checked
     exact on CPU for n = 0..64.
 R3  log-sink reciprocal copy: bit-identical to the shipped function for EVERY 32-bit
     divisor (--recip-full: all 2^32; default: a 2^26 stride sample + edges).
 R4  read memoisation keyed on id(query): instrumented run asserting every memo hit
     is for the very same live tensor object.
 R5  no host-side data-dependent control on the lane step path (needed for CUDA-graph
     replay to be the same kernel sequence as eager): AST scan.

    OMP_NUM_THREADS=6 python analysis/proof_fastpath/spec_lane_refines.py [--recip-full]
"""
import ast
import inspect
import itertools
import json
import os
import sys
import textwrap
import time

import numpy as np
import torch
import z3

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tier2_sound as TS  # noqa: E402
import ownforward_tv as TV  # noqa: E402
T = TS.T
sys.path.insert(0, T.PKG64)
import c4vm_minflop.api as api  # noqa: E402
import c4vm_minflop.vm_runtime as VR  # noqa: E402
import c4vm_minflop.vm_fullisa as VF  # noqa: E402
import c4vm_minflop.fp64_whole as FW  # noqa: E402


def r1_devicelog():
    ADDR = [0.0, 4.0, 8.0]
    VAL = [1.0, 2.0]
    K = 4
    writes = [(a, v, 1) for a in ADDR for v in VAL] + [(ADDR[0], VAL[0], 0)]   # 7 per step
    seqs = list(itertools.product(range(len(writes)), repeat=K))               # 2401
    rows = [None] + [(a, v) for a in ADDR for v in (3.0, 5.0)]
    bases = [b for b in itertools.product(rows, repeat=2)
             if not (b[0] and b[1] and b[0][0] == b[1][0])]                    # distinct keys
    B = len(seqs) * len(bases)
    log = T.DeviceLog(B, K, 2, "cpu", torch.float64)
    baddr = torch.full((2, B), -2.0, dtype=torch.float64)
    bval = torch.zeros(2, B, dtype=torch.float64)
    model = np.zeros((B, len(ADDR)))                                           # the map
    lane = 0
    wa = np.zeros((K, B)); wv = np.zeros((K, B)); wk = np.zeros((K, B))
    for b in bases:
        for sq in seqs:
            for j, row in enumerate(b):
                if row:
                    baddr[j, lane] = row[0]; bval[j, lane] = row[1]
                    model[lane, ADDR.index(row[0])] = row[1]
            for t, w in enumerate(sq):
                wa[t, lane], wv[t, lane], wk[t, lane] = writes[w]
            lane += 1
    log.reset(baddr, bval)
    checks = bad = 0
    for t in range(K + 1):
        log.begin_step()
        for ai, a in enumerate(ADDR):
            q = torch.full((B,), a, dtype=torch.float64)
            got = log.read(q).numpy()
            checks += B
            bad += int((got != model[:, ai]).sum())
        if t < K:
            log.write(torch.from_numpy(wa[t]), torch.from_numpy(wv[t]), torch.from_numpy(wk[t]))
            for ai, a in enumerate(ADDR):
                hit = (wk[t] > 0.5) & (wa[t] == a)
                model[hit, ai] = wv[t][hit]
    # capacity: the (K+1)-th write is silently dropped (documented precondition)
    log.write(torch.full((B,), 4.0, dtype=torch.float64), torch.full((B,), 9.0, dtype=torch.float64),
              torch.ones(B, dtype=torch.float64))
    log.begin_step()
    dropped = bool((log.read(torch.full((B,), 4.0, dtype=torch.float64)).numpy() == model[:, 1]).all())
    return dict(lanes=B, write_sequences=len(seqs), base_tables=len(bases), K=K,
                read_checks=checks, mismatches=bad,
                write_beyond_K_is_dropped=dropped, ok=(bad == 0))


def _trace_shift(fn, self_obj):
    del TV.NODES[:], TV.RANGE_OBL[:]
    v = TV.Sym(z3.BitVec("v", TV.W), "const")
    n = TV.Sym(z3.BitVec("n", TV.W), "const")
    out = fn(self_obj, v, n)
    return v.e, n.e, out, list(TV.NODES), list(TV.RANGE_OBL)


def r2_shift():
    instrs, _ = api.compile_c("int main() { return 1; }")
    mine = T.make_fp64(instrs, 1, "cpu")
    shim = TV.TorchShim(torch)
    fake_ship = type("S", (), dict(mask=FW._MASK32, dtype=FW.DT, device="cpu"))()
    fake_mine = type("S", (), dict(mask=FW._MASK32, dtype=FW.DT, device="cpu", _two=2.0))()
    old = (VR.torch, VF.torch, T.torch)
    VR.torch = VF.torch = T.torch = shim
    try:
        v1, n1, o_ship, nodes_s, obl_s = _trace_shift(VF.FullISACleverVM._shift_candidates, fake_ship)
        v2, n2, o_mine, nodes_m, obl_m = _trace_shift(type(mine)._shift_candidates, fake_mine)
    finally:
        VR.torch, VF.torch, T.torch = old
    dom = [v1 >= 0, v1 <= 0xFFFFFFFF, n1 >= 0, n1 <= 0xFFFFFFFF]
    res = {}
    for op in o_ship:
        nm = VF.isa.NAMES[op]
        res[f"copy_term_equals_shipped_{nm}"] = TV.prove(dom, o_ship[op].e == o_mine[op].e)[0]
        res[f"copy_term_syntactically_identical_{nm}"] = bool(z3.eq(o_ship[op].e, o_mine[op].e))
    B53 = 1 << 53
    for tag, nodes, obl in (("shipped", nodes_s, obl_s), ("copy", nodes_m, obl_m)):
        fails = [str(x.e)[:80] for x in nodes if x.kind == "int"
                 and TV.prove(dom, z3.And(x.e > -B53, x.e < B53))[0] != "PROVEN"]
        side = [TV.prove(dom, g)[0] for _, g in obl]
        res[f"fp64_exact_{tag}"] = dict(int_nodes=sum(x.kind == "int" for x in nodes),
                                        scaled_nodes=sum(x.kind in ("scaled", "pow2") for x in nodes),
                                        unproved=fails, pow_exponent_range=side)
    two = torch.tensor(2.0, dtype=torch.float64)
    ns = torch.arange(0, 65, dtype=torch.float64)
    res["cpu_pow_2_n_exact_n_0_64"] = bool(all(
        float(torch.pow(two, ns)[i]) == float(2 ** i) and
        float(torch.pow(torch.full((), 2.0, dtype=torch.float64), ns)[i]) == float(2 ** i)
        for i in range(65)))
    res["ok"] = (all(v == "PROVEN" for k, v in res.items() if k.startswith("copy_term_equals"))
                 and not res["fp64_exact_shipped"]["unproved"] and not res["fp64_exact_copy"]["unproved"]
                 and res["cpu_pow_2_n_exact_n_0_64"])
    return res


def r3_recip(full, chunk=1 << 22, lo=0, hi=1 << 32):
    """full: every divisor in [lo, hi) (default all 2^32)."""
    instrs, _ = api.compile_c("int main() { return 1; }")
    mine = T.make_fp64(instrs, 1, "cpu")
    t0 = time.time()
    bad = n = 0
    first = None
    if full:
        starts = range(lo, hi, chunk)
        gen = (torch.arange(s, min(s + chunk, hi), dtype=torch.int64) for s in starts)
    else:
        edges = torch.tensor([0, 1, 2, 3, 15, 16, 17, 255, 256, 65535, 65536, 0x7FFFFFFF,
                              0x80000000, 0xFFFFFFFE, 0xFFFFFFFF], dtype=torch.int64)
        gen = (torch.cat([torch.arange(i * 64, 1 << 32, 64 * 128, dtype=torch.int64), edges])
               for i in range(128))          # same 2^26 stride-64 sample, in 128 slices
    for b in gen:
        bf = b.to(torch.float64)
        x = FW.reciprocal_logsink_batched(bf)
        y = mine._recip(bf)
        neq = (x.view(torch.int64) != y.view(torch.int64))
        k = int(neq.sum())
        if k and first is None:
            first = int(b[neq][0])
        bad += k
        n += b.numel()
        if full and (n >> 22) % 64 == 0:
            print(f"   recip: {n} divisors, {bad} mismatches, {time.time() - t0:.0f}s", flush=True)
    return dict(divisors_checked=n, full_2p32=bool(full and lo == 0 and hi == 1 << 32),
                range=[lo, hi] if full else None, bitwise_mismatches=bad,
                first_mismatch=first, wall_s=time.time() - t0, ok=(bad == 0))


def r4_memo():
    src = ("int g; int f(int a, int b) { if (b == 0) { return a; } return f(b, a % b); } "
           "int main() { int i; g = 5; i = 0; while (i < 20) { i = i + (g << 1) / 10; } "
           "return f(1071, 462) + g; }")
    instrs, mem = api.compile_c(src)
    code = [(int(i.op), int(i.imm)) for i in instrs]
    dr = T.machine_draft(code, dict(mem or {}), K=1 << 20, sp0=api.STACK_TOP)
    ad = T.Fp64Adapter(instrs, 1, dr.nsteps, max(1, len(mem or {})), "cpu")
    stats = dict(reads=0, memo_hits=0, bad_hits=0, steps=0)
    live = {}
    orig_read, orig_begin = ad.mem.read, ad.mem.begin_step

    def begin():
        live.clear()
        stats["steps"] += 1
        orig_begin()

    def read(q):
        stats["reads"] += 1
        if id(q) in ad.mem._memo:
            stats["memo_hits"] += 1
            if live.get(id(q)) is not q:
                stats["bad_hits"] += 1
        live[id(q)] = q                      # keep the query alive: ids cannot be recycled
        return orig_read(q)
    ad.mem.read, ad.mem.begin_step = read, begin
    pack = T.SegmentPack(dr.nsteps)
    pack.add_program(dr, 0, boot=(0, api.STACK_TOP, dict(mem or {})), code=code)
    pack.finalize()
    lanes = T.Tier2Lanes(ad, mode="eager")
    acc, div, _, _ = T.verify_pack(pack, lanes)
    stats.update(accepted=acc, divergences=div, program_steps=dr.nsteps,
                 reads_per_step=stats["reads"] / max(1, stats["steps"]),
                 ok=(stats["bad_hits"] == 0 and div == 0 and acc == dr.nsteps))
    return stats


def r5_static():
    """Host-side data-dependent control on the lane step path."""
    instrs, _ = api.compile_c("int main() { return 1; }")
    mine = T.make_fp64(instrs, 1, "cpu")
    fns = {
        "Fp64Adapter.step_body": T.Fp64Adapter.step_body,
        "DeviceLog.read": T.DeviceLog.read, "DeviceLog._latest": T.DeviceLog._latest,
        "DeviceLog.write": T.DeviceLog.write,
        "CodeCAM.fetch": VR.CodeCAM.fetch, "one_hot_opcode": VR.one_hot_opcode,
        "commit_onehot": VR.commit_onehot, "fp_mask": VR.fp_mask,
        "CleverVM._step_candidates": VR.CleverVM._step_candidates,
        "FullISACleverVM._step_candidates": VF.FullISACleverVM._step_candidates,
        "Fp64Whole._bitwise_candidates": FW.Fp64WholeFullISAVM._bitwise_candidates,
        "Fp64Whole._mul_candidate": FW.Fp64WholeFullISAVM._mul_candidate,
        "mul_direct_halves": FW.mul_direct_halves,
        "GraphFp64VM._shift_candidates": type(mine)._shift_candidates,
        "GraphFp64VM._recip": type(mine)._recip,
        "GraphFp64VM._divmod_candidates": type(mine)._divmod_candidates,
    }
    SYNC = {"item", "tolist", "numpy", "cpu", "nonzero"}
    out = {}
    for name, fn in fns.items():
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        sync = sorted({n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call)
                       and isinstance(n.func, ast.Attribute) and n.func.attr in SYNC})
        hostcast = sorted({n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call)
                           and isinstance(n.func, ast.Name) and n.func.id in ("bool",)})
        ifs = [ast.unparse(n.test) for n in ast.walk(tree) if isinstance(n, (ast.If, ast.While))]
        out[name] = dict(sync_calls=sync, bool_casts=hostcast, branch_conditions=ifs)
    static_ok = {"self.mask != MASK8", "not _opt_flag('C4_OPT_MUL_LEAN')", "act is not None",
                 "hit is not None"}
    viol = {k: v for k, v in out.items()
            if v["sync_calls"] or v["bool_casts"] or any(c not in static_ok for c in v["branch_conditions"])}
    return dict(functions=out, violations=viol, ok=(not viol),
                note="branch conditions allowed: configuration constants and the memo/None tests")


def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    full = "--recip-full" in sys.argv
    res = {}
    todo = (("R1_devicelog_vs_map", r1_devicelog), ("R2_shift_copy", r2_shift),
            ("R4_memo", r4_memo), ("R5_static_step_path", r5_static),
            ("R3_recip_copy", lambda: r3_recip(full)))
    if "--recip-shard" in sys.argv:                   # i/n: divisors [i*2^32/n, (i+1)*2^32/n)
        i, nsh = map(int, sys.argv[sys.argv.index("--recip-shard") + 1].split("/"))
        lo, hi = i * (1 << 32) // nsh, (i + 1) * (1 << 32) // nsh
        r = r3_recip(True, chunk=1 << 19, lo=lo, hi=hi)
        print("R3_recip_copy", json.dumps(r), flush=True)
        if r["ok"] and r["divisors_checked"] == hi - lo:
            print(f"PROOF_RESULT: PROVEN tier-2 _recip == shipped reciprocal_logsink_batched "
                  f"bitwise for every divisor in [{lo}, {hi}) ({hi - lo} divisors)")
            return 0
        print(f"PROOF_RESULT: REFUTED first mismatch divisor {r['first_mismatch']} "
              f"({r['bitwise_mismatches']} mismatches)" if r["bitwise_mismatches"] else
              "PROOF_RESULT: INCONCLUSIVE divisor count mismatch")
        return 1
    for name, fn in (todo[-1:] if full else todo):
        res[name] = fn()
        show = {k: v for k, v in res[name].items() if k != "functions"}
        print(name, json.dumps(show, default=str)[:900], flush=True)
        json.dump(res, open(os.path.join(HERE, "results_spec_lane_refines%s.json"
                                         % ("_full" if full else "")), "w"), indent=1, default=str)
    ok = all(r["ok"] for r in res.values())
    print("LANE-REFINES:", "PASS" if ok else "FAIL")
    if not full:
        # proof part = R1 (exhaustive on its stated small scope), R2 (Z3), R5 (AST scan);
        # R4 is an instrumented run (evidence) and R3 here is the stride sample.
        pr = all(res[k]["ok"] for k in ("R1_devicelog_vs_map", "R2_shift_copy",
                                        "R5_static_step_path"))
        if pr:
            print("PROOF_RESULT: PROVEN R1 DeviceLog==map semantics on K=4, 3 addr x 2 val, "
                  "all 2401 write seqs x 37 base tables; R2 tier-2 SHL/SHR copy == shipped "
                  "(Z3, all 32-bit v,n) and fp64-exact; R5 no host data-dependent control "
                  f"on the lane step path (R4 memo battery ok={res['R4_memo']['ok']}, "
                  f"R3 stride sample ok={res['R3_recip_copy']['ok']})")
            return 0
        bad = [k for k in ("R1_devicelog_vs_map", "R2_shift_copy", "R5_static_step_path")
               if not res[k]["ok"]]
        print(f"PROOF_RESULT: REFUTED {bad}")
        return 1
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
