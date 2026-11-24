#!/usr/bin/env python3
"""Drive the REAL driver (c4_min.autonomous_longrun.run_longrun) with the
abstract machine standing in for the transformer, on real ISA programs.

`AbsLLM` answers every `model(input_ids=..., past_key_values=..., use_cache=True)`
call with the next token computed by absmachine from the token context it has
been shown (prefill ids, then one token at a time).  It knows nothing about
frames the driver dropped.  The emitted stream is compared with the
independent byte-memory oracle (`byte_ref_steps`).

  --mode exhaustive : every program of <= N instructions over ALPHABET (+ HALT)
  --mode random     : random longer programs (search, not proof)
  --mode corpus     : the 88-program compiled-C sample
"""
from __future__ import annotations
import argparse, itertools, json, os, random, sys, time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
import torch                                               # noqa: E402
torch.set_num_threads(1)
from c4_min import isa                                     # noqa: E402
from c4_min import autonomous_qwen05b_divmod_base as A     # noqa: E402
from c4_min import autonomous_longrun as LR                # noqa: E402
import absmachine as AM                                    # noqa: E402
import select_variants as SV                               # noqa: E402

REAL_SELECT = LR.select_frames


def frame_ids(f: AM.F):
    out = []
    for name, v in (("PC", f.pc), ("AX", f.ax), ("SP", f.sp), ("BP", f.bp), ("STK", f.stk)):
        out += [A.M_IDS[name]] + [A.T_BYTE((v >> (8 * j)) & 255) for j in range(4)]
    out.append(A.T_MST if f.mem else A.T_MNP)
    for v in (f.maddr, f.mval):
        out += [A.T_BYTE((v >> (8 * j)) & 255) for j in range(4)]
    return out + [A.T_END]


def decode(ids) -> AM.F:
    d = A.decode_frame_ids(ids)
    return AM.F(d["PC"], d["AX"], d["SP"], d["BP"], d["STK"], bool(d["MEM"]), d["MADDR"], d["MVAL"])


class _Item:
    def __init__(self, v): self.v = v
    def argmax(self): return self
    def item(self): return self.v


class _Logits:
    def __init__(self, v): self.v = v
    def __getitem__(self, key): return _Item(self.v)


class _Res:
    def __init__(self, v): self.logits = _Logits(v)


class AbsLLM:
    """The abstract machine behind the stock call signature."""
    def __init__(self, code):
        self.code = [(i.op, i.imm) for i in code]
        self.prompt = A.build_prompt(code)
        self._p = torch.zeros(1)
        self.max_ctx_frames = 0

    def parameters(self):
        yield self._p

    def __call__(self, **kw):
        return self.forward(**kw)

    def forward(self, input_ids, past_key_values, use_cache):
        ids = input_ids[0].tolist()
        c = past_key_values
        if not hasattr(c, "abs_ctx"):
            n = len(self.prompt)
            assert ids[:n] == self.prompt and (len(ids) - n) % 35 == 0
            c.abs_ctx = [AM.SEED] + [decode(ids[k:k + 35]) for k in range(n, len(ids), 35)]
            c.abs_pending = []
        else:
            assert len(ids) == 1 and c.abs_pending and ids[0] == c.abs_pending[0][0]
            tok, frame = c.abs_pending.pop(0)
            if not c.abs_pending:
                c.abs_ctx.append(frame)
        if not c.abs_pending:
            self.max_ctx_frames = max(self.max_ctx_frames, len(c.abs_ctx))
            if AM.halt_after(self.code, c.abs_ctx):
                return _Res(A.T_HALT)
            f = AM.step(self.code, c.abs_ctx)
            c.abs_pending = [(t, f) for t in frame_ids(f)]
        return _Res(c.abs_pending[0][0])


def expected(code, max_steps):
    tr = A.ref_steps(code, max_steps=max_steps)
    if not tr or not tr[-1]["halt"]:
        return None
    out = []
    for s in tr:
        f = AM.F(s["pc"], s["ax"], s["sp"], s["bp"], s["stk"], s["mrow"] is not None,
                 *(s["mrow"] or (0, 0)))
        out += frame_ids(f)
    return out + [A.T_HALT], len(tr)


def run_one(code, exp, steps, compact_every, tail, select=None):
    LR.select_frames = select or REAL_SELECT
    m = AbsLLM(code)
    try:
        r = LR.run_longrun(A, m, code, max_frames=steps + 4, compact_every=compact_every,
                           compact_tokens=10**9, tail=tail)
    except AM.Poison as e:
        return ("POISON", repr(e.args)), 0
    except AssertionError as e:
        return ("ASSERT", repr(e.args)), 0
    finally:
        LR.select_frames = REAL_SELECT
    if r.emitted != exp:
        bad = next((i for i, (x, y) in enumerate(zip(r.emitted, exp)) if x != y), min(len(r.emitted), len(exp)))
        return ("MISMATCH", dict(index=bad, step=bad // 35, offset=bad % 35)), r.compactions
    return None, r.compactions


# relative-target ops are resolved against the instruction's own index
ALPHABET = [("IMM", 0), ("IMM", 1), ("IMM", 0xFFF8), ("IMM", 0xFFFA), ("PSH", 0), ("SI", 0),
            ("SC", 0), ("LI", 0), ("LC", 0), ("ADD", 0), ("LEA", 0), ("ENT", 0), ("ENT", 1),
            ("ADJ", 1), ("LEV", 0), ("JSR", "+1"), ("BZ", "+2"), ("BNZ", "0"), ("NOP", 0)]


def materialise(body):
    code = []
    for i, (op, imm) in enumerate(body):
        if imm == "+1": imm = i + 1
        elif imm == "+2": imm = i + 2
        elif imm == "0": imm = 0
        code.append(isa.Instr(getattr(isa, op), imm))
    code.append(isa.Instr(isa.HALT, 0))
    return code


CONFIGS = [(1, 3), (1, 2), (2, 3), (3, 3)]       # (compact_every, tail)


def work(args):
    bodies, max_steps, configs, mutant = args
    select = SV.make(**json.loads(mutant)) if mutant else None
    st = dict(programs=0, halting=0, runs=0, compactions=0, frames=0)
    cex = []
    for body in bodies:
        code = materialise(body)
        st["programs"] += 1
        e = expected(code, max_steps)
        if e is None:
            continue
        exp, steps = e
        st["halting"] += 1; st["frames"] += steps
        # the abstract machine on the FULL history must be the oracle
        bad, _ = run_one(code, exp, steps, None, 3)
        assert bad is None, ("abstract machine != oracle without compaction", body, bad)
        for ce, tail in configs:
            bad, nc = run_one(code, exp, steps, ce, tail, select)
            st["runs"] += 1; st["compactions"] += nc
            if bad is not None:
                cex.append(dict(body=body, compact_every=ce, tail=tail, verdict=bad[0], detail=bad[1]))
                if len(cex) >= 3:
                    return st, cex
    return st, cex


def chunks(it, n):
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) == n:
            yield buf; buf = []
    if buf:
        yield buf


def gather(jobs, procs):
    tot = dict(programs=0, halting=0, runs=0, compactions=0, frames=0)
    cex = []
    with Pool(procs) as pool:
        for st, c in pool.imap_unordered(work, jobs):
            for k in tot: tot[k] += st[k]
            cex += c
    cex.sort(key=lambda c: len(c["body"]))
    return tot, cex[:5]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["exhaustive", "random", "corpus"], required=True)
    ap.add_argument("--max-len", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--count", type=int, default=20000)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--mutants", action="store_true")
    ap.add_argument("--shard", default="0/1", help="i/n: exhaustive bodies whose enumeration index = i mod n")
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    t0 = time.time()
    report = dict(mode=a.mode, alphabet=ALPHABET, configs=CONFIGS, runs=[])
    ok = True

    si, sn = map(int, a.shard.split("/"))

    def bodies():
        if a.mode == "exhaustive":
            k = 0
            for n in range(1, a.max_len + 1):
                for b in itertools.product(ALPHABET, repeat=n):
                    if k % sn == si:
                        yield list(b)
                    k += 1
        else:
            rng = random.Random(20261123)
            for _ in range(a.count):
                yield [rng.choice(ALPHABET) for _ in range(rng.randint(5, 16))]

    if a.mode == "corpus":
        from c4_min import validate_autonomous_corpus88 as V
        samples = json.loads(V.SAMPLE.read_text())
        tot = dict(programs=0, runs=0, compactions=0, frames=0, max_ctx_frames=0); cex = []
        for s in samples:
            code, _p, _m, row = V.compile_case(s)
            e = expected(code, 100000)
            assert e is not None, s["id"]
            exp, steps = e
            tot["programs"] += 1; tot["frames"] += steps
            for ce, tail in CONFIGS + [(4, 3), (20, 3)]:
                bad, nc = run_one(code, exp, steps, ce, tail)
                tot["runs"] += 1; tot["compactions"] += nc
                if bad: cex.append(dict(id=s["id"], compact_every=ce, tail=tail, verdict=bad))
            print(f"id {s['id']} steps {steps} ok={not cex}", flush=True)
        report["runs"].append(dict(select="real", **tot, counterexamples=cex))
        ok &= not cex
    else:
        jobs = [(b, a.max_steps, CONFIGS, None) for b in chunks(bodies(), 500)]
        tot, cex = gather(jobs, a.procs)
        print(f"real select_frames: {tot} counterexamples={cex}", flush=True)
        report["runs"].append(dict(select="real", **tot, counterexamples=cex))
        ok &= not cex
        if a.mutants:
            for label, spec, cfgs in (("tail=1", '{"tail_override":1}', [(1, 3)]),
                                      ("drop R2", '{"drop":"R2"}', [(1, 3)]),
                                      ("drop R3", '{"drop":"R3"}', [(1, 3)]),
                                      ("drop R4", '{"drop":"R4"}', [(1, 3)]),
                                      ("drop seed rule", '{"drop":"SEED"}', [(1, 3)])):
                jobs = [(b, a.max_steps, cfgs, spec) for b in chunks(bodies(), 500)]
                tot, cex = gather(jobs, a.procs)
                print(f"MUTANT {label}: {tot}\n   first counterexamples={cex[:2]}", flush=True)
                report["runs"].append(dict(select=label, **tot, counterexamples=cex))
    report["ok"] = ok; report["seconds"] = round(time.time() - t0, 1)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=1) + "\n")
    print("PASS" if ok else "FAIL", report["seconds"], "s")
    if not ok:
        first = next((r["counterexamples"][0] for r in report["runs"] if r["counterexamples"]), None)
        print(f"PROOF_RESULT: REFUTED real driver + real select_frames changed the stream: {first}"[:3000])
        return 1
    if a.mode != "exhaustive":
        print(f"PROOF_RESULT: INCONCLUSIVE {a.mode} mode is a sampled battery "
              f"({report['runs'][0].get('programs')} programs, no counterexample)")
        return 1
    r0 = report["runs"][0]
    print(f"PROOF_RESULT: PROVEN [shard {a.shard} of the enumeration order] every program of 1..{a.max_len} instructions over the {len(ALPHABET)}-symbol "
          f"alphabet (+HALT) that halts within {a.max_steps} steps ({r0['halting']} of {r0['programs']}): "
          f"real run_longrun + real select_frames with the abstract machine as the model emits exactly the "
          f"ISA-oracle stream under every config (compact_every,tail) in {CONFIGS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
