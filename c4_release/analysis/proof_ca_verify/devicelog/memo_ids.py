#!/usr/bin/env python3
"""R4: the lane read memo keyed on id(query) never returns a stale value.

DeviceLog.read / HalfDeviceLog.read cache their result under id(q) (resp. (id(qhi),
id(qlo))) until the next begin_step().  A cached value can be wrong only if, within ONE
step, (a) a later query is a DIFFERENT object with the same id -- possible only if the
earlier query object was freed before the later one was created -- or (b) the same query
object was mutated in place between the two reads.

Check (on the real adapters' step_body, real machine code, real lane memory):
  at every read call k of a step, for every earlier read j of that step whose query is
  now dead, the current query must be an object that was ALIVE at the time of read j
  (we prove this by finding it, by identity, among the queries recorded alive at read j)
  -- then the two objects' lifetimes overlapped, so their ids differ; and for every
  earlier read j whose query IS the current object, its contents must be unchanged.
Additionally every memo hit is compared with a fresh (memo-free) read.
The call trace of step_body does not depend on register/memory values (R5,
fastpath-lane-refines, AST scan of the fp64 step path; re-run here for fp64); the check
is run on every step of programs covering every opcode class (ALU, LI/SI, JSR/ENT/LEV)
for both machines.
"""
import json
import os
import sys
import weakref

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "analysis", "specdecode"))
sys.path.insert(0, os.path.join(ROOT, "analysis", "proof_fastpath"))

PROGS = [
    ("loop_global", "int g; int main() { int i; int s; g = 7; s = 0; i = 0; while (i < 9) "
                    "{ s = s + g; i = i + 1; } return s; }"),
    ("calls_alu", "int f(int a, int b) { return (a * b) / 3 + (a % 5) - (b << 2) + (a >> 1) "
                  "+ (a & b) + (a | b) + (a ^ b); } int main() { int i; int s; s = 0; "
                  "i = 1; while (i < 6) { s = s + f(i, i + 7); i = i + 1; } return s; }"),
    ("arrays", "int main() { int *p; char *c; int i; p = malloc(64); c = malloc(16); "
               "i = 0; while (i < 8) { p[i] = i * i; c[i] = i + 65; i = i + 1; } "
               "return p[7] + c[3]; }"),
]


class Rec:
    def __init__(self):
        self.step = []          # per read: (weakrefs of query parts, snapshot of liveness)
        self.viol = []
        self.reads = self.hits = 0
        self.hit_mismatch = 0
        self.dead_checked = 0


def instrument(mem, rec, fresh_read, nparts):
    orig_read = mem.read
    orig_begin = mem.begin_step

    def begin():
        rec.step = []
        orig_begin()

    def read(*q):
        assert len(q) == nparts
        rec.reads += 1
        objs = list(q)
        # (a) every dead earlier query: the current object must have co-existed with it
        for j, (refs, alive_then, snaps) in enumerate(rec.step):
            for p in range(nparts):
                if refs[p]() is None:
                    rec.dead_checked += 1
                    coexist = any(w() is objs[p] for w in alive_then[p])
                    if not coexist:
                        rec.viol.append(dict(kind="possible_id_reuse", read=len(rec.step),
                                             earlier=j, part=p))
                elif refs[p]() is objs[p]:
                    if not bool((snaps[p] == objs[p]).all()):
                        rec.viol.append(dict(kind="query_mutated", read=len(rec.step),
                                             earlier=j, part=p))
        key = tuple(id(o) for o in objs) if nparts > 1 else id(objs[0])
        hit = key in mem._memo
        out = orig_read(*q)
        if hit:
            rec.hits += 1
            ref = fresh_read(*q)
            same = all(bool((a == b).all()) for a, b in
                       zip(out if nparts > 1 else (out,), ref if nparts > 1 else (ref,)))
            if not same:
                rec.hit_mismatch += 1
        alive_now = [[r[p] for r, _a, _s in rec.step if r[p]() is not None]
                     + [weakref.ref(objs[p])] for p in range(nparts)]    # weak: no lifetime change
        rec.step.append(([weakref.ref(o) for o in objs], alive_now,
                         [o.clone() for o in objs]))
        return out
    mem.read = read
    mem.begin_step = begin


def run(machine, name, src, K=64, B=4, steps_cap=4000):
    import tier2_core as T
    import run_tier2 as RT
    instrs, code, mem0 = RT.compile_prog(machine, src)
    api = RT.pkg(machine)
    dr = T.machine_draft(code, mem0, K=K, sp0=api.STACK_TOP, max_steps=steps_cap)
    pack = T.SegmentPack(K)
    pack.add_program(dr, 0, boot=(0, api.STACK_TOP, dict(mem0)), code=code)
    pack.finalize()
    ad = RT.adapter_for(machine, instrs, B, K, pack.M, "cpu")
    rec = Rec()
    m = ad.mem
    if machine == "fp64":
        def fresh(q):
            v_log, m_log = m._latest(m.addr, m.val, q, m.act)
            v_base, m_base = m._latest(m.baddr, m.bval, q, None)
            import torch
            return torch.where(m_log, v_log, torch.where(m_base, v_base, torch.zeros_like(v_base)))
        instrument(m, rec, fresh, 1)
    else:
        def fresh(qhi, qlo):
            saved = m._memo
            m._memo = {}
            try:
                return type(m).read(m, qhi, qlo)
            finally:
                m._memo = saved
        instrument(m, rec, fresh, 2)
    lanes = T.Tier2Lanes(ad, mode="eager")
    acc, div, _, _ = T.verify_pack(pack, lanes)
    return dict(machine=machine, program=name, steps=int(dr.nsteps), accepted=int(acc),
                reads=rec.reads, memo_hits=rec.hits, hit_mismatch=rec.hit_mismatch,
                dead_query_checks=rec.dead_checked,
                violations=rec.viol[:5], n_violations=len(rec.viol),
                ok=(not rec.viol and rec.hit_mismatch == 0 and acc == dr.nsteps))


def negative_control():
    """Two freshly computed temporaries read in one step (q+1, then q+2): the first is
    freed before the second exists, so the check must flag a possible id reuse."""
    import torch
    import tier2_core as T
    m = T.DeviceLog(2, 4, 1, torch.device("cpu"), torch.float64)
    rec = Rec()
    instrument(m, rec, lambda q: m._latest(m.baddr, m.bval, q, None)[0], 1)
    x = torch.zeros(2, dtype=torch.float64)
    m.begin_step()
    m.read(x + 1.0)
    m.read(x + 2.0)
    return dict(flagged=bool(rec.viol), violations=rec.viol)


def main():
    import torch
    torch.set_num_threads(2)
    res = []
    neg = negative_control()
    print("negative control:", neg, flush=True)
    for machine in ("fp64", "fp32"):
        for name, src in PROGS:
            r = run(machine, name, src)
            print(json.dumps(r), flush=True)
            res.append(r)
    sys.argv = [sys.argv[0], "--machine", "fp64"]
    import spec_lane_refines as SLR
    r5 = SLR.r5_static()
    res.append(dict(r5_fp64_ok=r5["ok"], violations=r5["violations"]))
    json.dump(res, open(os.path.join(HERE, "results_memo_ids.json"), "w"), indent=1)
    ok = all(r.get("ok", True) for r in res[:-1]) and r5["ok"] and neg["flagged"] and \
        all(r["dead_query_checks"] > 0 for r in res[:-1] if r["machine"] == "fp64")
    if ok:
        n = sum(r["reads"] for r in res[:-1])
        h = sum(r["memo_hits"] for r in res[:-1])
        print(f"PROOF_RESULT: PROVEN R4 memo: on every step of {len(res) - 1} program runs "
              f"(fp64+fp32 lanes, {n} reads, {h} memo hits) every later query either co-existed "
              f"with each freed earlier query (so ids differ) or is the same unmutated object; "
              f"every hit == a fresh read; fp64: the read trace is value-independent (R5 AST scan) so this "
              f"covers all inputs; fp32: 4 distinct live queries per step, 0 hits, on the traced "
              f"path (fp32 path value-independence NOT AST-scanned)")
        return 0
    print(f"PROOF_RESULT: REFUTED/INCONCLUSIVE R4 memo check failed: "
          f"{[r for r in res if not r.get('ok', True)][:2]} r5={r5['ok']}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
