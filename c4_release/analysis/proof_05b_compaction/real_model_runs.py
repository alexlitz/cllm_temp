#!/usr/bin/env python3
"""Real-weights runs (CPU) of the adversarial candidates.  BATTERY evidence:
it tests that the abstract machine's PREDICTIONS (pass, or the exact place a
weakened rule set breaks) hold on the built llmvm-qwen2.5-0.5b model.

Each case is first run on the abstract machine (AbsLLM) through the real
driver, then on the real model through the same driver, with the same
selection function.  Reported per case: abstract verdict + first bad token,
real verdict + first bad token, and whether they agree.

--probe also checks the row-enable table E1 of head_census.py on real hidden
states, on an ordinary context and on a compacted one.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
import torch                                              # noqa: E402
from c4_min import isa                                    # noqa: E402
from c4_min import autonomous_longrun as LR               # noqa: E402
import check_programs as CP                               # noqa: E402
import select_variants as SV                              # noqa: E402

I = isa.Instr
V = 0x55667788
PROGRAMS = {
    # word store, byte overwrite inside it, loads spanning written/unwritten bytes
    "overlap": [I(isa.IMM, 0x200), I(isa.PSH), I(isa.IMM, 0x11223344), I(isa.SI),
                I(isa.IMM, 0x201), I(isa.PSH), I(isa.IMM, 0xAB), I(isa.SC),
                I(isa.NOP), I(isa.NOP), I(isa.NOP),
                I(isa.IMM, 0x200), I(isa.LI), I(isa.PSH),
                I(isa.IMM, 0x202), I(isa.LC), I(isa.PSH),
                I(isa.IMM, 0x1FE), I(isa.LI), I(isa.ADD), I(isa.ADD), I(isa.HALT)],
    # HALT directly after a compaction: needs the HALT frame's true predecessor
    "halt_tail": [I(isa.IMM, 5), I(isa.NOP), I(isa.NOP), I(isa.HALT)],
    # a live store whose predecessor R3 must keep (value has a non-zero top byte)
    "r3": [I(isa.IMM, 0x300), I(isa.PSH), I(isa.IMM, V), I(isa.SI),
           I(isa.NOP), I(isa.NOP), I(isa.NOP), I(isa.IMM, 0x300), I(isa.LI), I(isa.HALT)],
    # mem[0] = V; then PSH, PSH(stale after the ADD/PSH), so that without R4 the
    # ADD frame follows the first PSH and is read as a PSH: junk key at address 0
    "r4": [I(isa.IMM, 0), I(isa.PSH), I(isa.IMM, V), I(isa.SI),
           I(isa.IMM, 1), I(isa.PSH), I(isa.PSH), I(isa.ADD), I(isa.PSH),
           I(isa.NOP), I(isa.NOP), I(isa.IMM, 0), I(isa.LI), I(isa.HALT)],
    # call + frame: JSR, ENT 1, local store/load, LEV (reads two stack words)
    "call": [I(isa.IMM, 7), I(isa.PSH), I(isa.JSR, 5), I(isa.ADJ, 1), I(isa.HALT),
             I(isa.ENT, 1), I(isa.LEA, -1), I(isa.PSH), I(isa.LEA, 2), I(isa.LI),
             I(isa.SI), I(isa.NOP), I(isa.LEA, -1), I(isa.LI), I(isa.PSH),
             I(isa.IMM, 3), I(isa.ADD), I(isa.LEV)],
}
from frontier_check import DUPGAP                         # noqa: E402
PROGRAMS["dupgap"] = DUPGAP   # word store, >=700 tokens later SC into its low byte;
                              # compaction brings the two keys 140 tokens apart
CASES = [  # (name, program, compact_every, tail, select spec)
    ("dupgap real rules tail=3 every 3", "dupgap", 3, 3, None),
    ("halt_tail real rules tail=2", "halt_tail", 1, 2, None),
    ("halt_tail MUTANT tail=1", "halt_tail", 1, 1, "{}"),
    ("r3 real rules tail=2", "r3", 1, 2, None),
    ("r3 MUTANT drop R3", "r3", 1, 2, '{"drop":"R3"}'),
    ("r4 real rules tail=2", "r4", 1, 2, None),
    ("r4 MUTANT drop R4", "r4", 1, 2, '{"drop":"R4"}'),
    ("overlap real rules tail=2", "overlap", 1, 2, None),
    ("overlap real rules tail=3", "overlap", 1, 3, None),
    ("call real rules tail=2", "call", 1, 2, None),
]


def first_bad(emitted, exp):
    for i, (x, y) in enumerate(zip(emitted, exp)):
        if x != y:
            return i
    return None if len(emitted) == len(exp) else min(len(emitted), len(exp))


def run(model, code, exp, steps, ce, tail, spec):
    LR.select_frames = SV.make(**json.loads(spec)) if spec is not None else CP.REAL_SELECT
    kept = []
    try:
        r = LR.run_longrun(CP.A, model, code, max_frames=steps + 2, compact_every=ce,
                           compact_tokens=10**9, tail=tail)
        fb = first_bad(r.emitted, exp)
        return dict(verdict="pass" if fb is None and r.termination == "halt" else "mismatch",
                    first_bad=None if fb is None else dict(index=fb, step=fb // 35, offset=fb % 35,
                        got=r.emitted[fb] - CP.A.VBASE if fb < len(r.emitted) else None,
                        expected=exp[fb] - CP.A.VBASE if fb < len(exp) else None),
                    termination=r.termination, compactions=r.compactions,
                    kept_history=r.kept_history, emitted=len(r.emitted))
    except CP.AM.Poison as e:
        return dict(verdict="poison", detail=repr(e.args))
    finally:
        LR.select_frames = CP.REAL_SELECT


def probe(Amod, vm, report):
    """E1 on real residuals: MSEL one-hot == row offset; BYTEPOS rows;
    ARITH_ROWS confined to rows 5..8; G_INSTRE never set on a frame row."""
    B, model = vm.B, vm.model
    code = PROGRAMS["overlap"]
    exp, steps = CP.expected(code, 100)
    prompt = Amod.build_prompt(code)
    frames = [exp[k:k + 35] for k in range(0, 35 * steps, 35)]
    # a compacted context exactly as the driver would build it after frame 16
    metas, writer = [], {}
    for i, f in enumerate(frames[:16], 1):
        d = Amod.decode_frame_ids(f)
        m = LR.FrameMeta(i, f, bool(d["MEM"]))
        if m.is_store:
            w = 1 if code[i - 1].op == isa.SC else 4
            for j in range(w):
                writer[d["MADDR"] + j] = i
        metas.append(m)
    keep = CP.REAL_SELECT(metas, set(writer.values()), tail=2)
    contexts = {"ordinary (16 frames)": [t for f in frames[:16] for t in f],
                f"compacted (kept {keep})": [t for i in keep for t in frames[i - 1]]}
    BYTEPOS_ROWS = {m + r for m in (0, 5, 10, 15, 20, 25) for r in (1, 2, 3)} | {30, 31, 32}
    out = {}
    for name, body in contexts.items():
        ids = torch.tensor([prompt + body])
        with torch.no_grad():
            hs = model(input_ids=ids, output_hidden_states=True).hidden_states
        n0 = len(prompt)
        res = dict(tokens=len(prompt) + len(body), msel_bad=0, bytepos_bad=0, arith_bad=0, instre_bad=0, rows=0)
        for p in range(n0, n0 + len(body)):
            o = (p - n0) % 35
            res["rows"] += 1
            msel = hs[1][0, p, B.MSEL[0]:B.MSEL[0] + 35]
            want = torch.zeros(35); want[o] = 1.0
            res["msel_bad"] += int((msel - want).abs().max() > 0.1)
            res["bytepos_bad"] += int(abs(float(hs[3][0, p, B.BYTEPOS[0]]) - (1.0 if o in BYTEPOS_ROWS else 0.0)) > 0.1)
            ar = hs[23][0, p, B.ARITH_ROWS[0]:B.ARITH_ROWS[0] + 4]
            for b in range(4):
                if o != 5 + b and abs(float(ar[b])) > 0.1:
                    res["arith_bad"] += 1
            res["instre_bad"] += int(abs(float(hs[1][0, p, B.G_INSTRE[0]])) > 0.1)
        out[name] = res
        print("probe", name, res, flush=True)
    report["probe_E1"] = out
    return all(v["msel_bad"] == v["bytepos_bad"] == v["arith_bad"] == v["instre_bad"] == 0 for v in out.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--abstract-only", action="store_true")
    ap.add_argument("--output", type=Path, default=HERE / "results" / "real_model_runs.json")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    report = dict(cases=[], device="cpu")
    model = vm = None
    if not a.abstract_only:
        from c4_min import autonomous_qwen05b_divmod_endpark as Amod
        t0 = time.time()
        vm = Amod.build(device=None)
        model = vm.model.eval()
        print(f"built in {time.time()-t0:.0f}s", flush=True)
        if a.probe:
            report["probe_ok"] = probe(Amod, vm, report)
    ok = True
    for name, prog, ce, tail, spec in CASES:
        if a.only and not any(s in name for s in a.only):
            continue
        code = PROGRAMS[prog]
        exp, steps = CP.expected(code, 200)
        absr = run(CP.AbsLLM(code), code, exp, steps, ce, tail, spec)
        row = dict(name=name, program=[repr(i) for i in code], steps=steps, compact_every=ce,
                   tail=tail, select=spec or "real", abstract=absr)
        if model is not None:
            t0 = time.time()
            real = run(model, code, exp, steps, ce, tail, spec)
            real["seconds"] = round(time.time() - t0, 1)
            row["real"] = real
            a_bad = absr["verdict"] != "pass"; r_bad = real["verdict"] != "pass"
            # poison = the abstract machine refuses to predict the value, only that it breaks
            same_place = (absr.get("first_bad") or {}).get("index") == (real.get("first_bad") or {}).get("index")
            row["agree"] = (a_bad == r_bad) and (same_place or absr["verdict"] == "poison")
            ok &= row["agree"]
        report["cases"].append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "program"}), flush=True)
        report["ok"] = ok
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(report, indent=1) + "\n")
    print("ALL PREDICTIONS CONFIRMED" if ok else "DISAGREEMENT")
    names = [c["name"] + ":" + c.get("real", {}).get("verdict", "abstract-only") for c in report["cases"]]
    print(f"PROOF_RESULT: INCONCLUSIVE battery on real weights, predictions {'confirmed' if ok else 'NOT confirmed'}: {names}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
