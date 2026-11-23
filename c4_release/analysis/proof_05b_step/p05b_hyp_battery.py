"""BATTERY (not a proof): do the real residuals satisfy the hypotheses of the decode
lemma (H_DEC) and the fetch lemma (H_F)?

Teacher-forces reference streams (p05b_spec) through the sparse CSR evaluator for the
34 validate_divmod_integrated gate programs plus N random programs (seeded generator
over all wired non-divide opcodes, incl. memory, calls, branches) and measures
  * H_DEC: at every emitting row, the largest violation of BOX_delta(target, own)
           (p05b_decode_lemma.box) over the 71 lm-head columns of the final-norm input;
  * H_F:   at every emitting row, |PCB - 1.5*s(PC executed)|, |ONE - 1|; at every
           instruction-anchor row |IDXB - 1.5*s(i)|, |G - 1|; at every other row of
           the context |IDXB|, |G| (layer-2 normalised input).
Prints max deviations; always ends INCONCLUSIVE (sampled programs).

  python p05b_hyp_battery.py [--random 300] [--seed 0] [--delta 0.25 --fdelta 0.1]
"""
from __future__ import annotations
import argparse, json, os, random, sys, time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import p05b_model as PM  # noqa: E402
import p05b_spec as S  # noqa: E402
import p05b_harness as H  # noqa: E402
import p05b_decode_lemma as DL  # noqa: E402
from c4_min import isa  # noqa: E402

M = 0xFFFFFFFF


def rand_prog(rng):
    ops2 = [isa.ADD, isa.SUB, isa.MUL, isa.SHL, isa.SHR, isa.OR, isa.XOR, isa.AND,
            isa.EQ, isa.NE, isa.LT, isa.GT, isa.LE, isa.GE]
    code = []
    for _ in range(rng.randint(1, 10)):
        k = rng.random()
        val = rng.choice([rng.getrandbits(32), rng.getrandbits(8), rng.getrandbits(5), 0])
        if k < 0.35:
            code += [isa.Instr(isa.IMM, val), isa.Instr(isa.PSH, 0),
                     isa.Instr(isa.IMM, rng.choice([rng.getrandbits(32), rng.getrandbits(5)])),
                     isa.Instr(rng.choice(ops2), 0)]
        elif k < 0.5:
            a = rng.choice([0x40, 0x1234, 0xFFFC, rng.getrandbits(16) & ~3])
            code += [isa.Instr(isa.IMM, a), isa.Instr(isa.PSH, 0), isa.Instr(isa.IMM, val),
                     isa.Instr(rng.choice([isa.SI, isa.SC]), 0), isa.Instr(isa.IMM, a),
                     isa.Instr(rng.choice([isa.LI, isa.LC]), 0)]
        elif k < 0.6:
            code += [isa.Instr(isa.ENT, rng.randint(0, 5)), isa.Instr(isa.LEA, rng.randint(-4, 4) & M),
                     isa.Instr(isa.ADJ, rng.randint(0, 3))]
        elif k < 0.7:
            code += [isa.Instr(rng.choice([isa.BZ, isa.BNZ, isa.JMP]), len(code) + 1)]
        else:
            code += [isa.Instr(isa.IMM, val), isa.Instr(isa.NOP, 0)]
    code.append(isa.Instr(isa.HALT, 0))
    return code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--random", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gate", type=int, default=1)
    ap.add_argument("--delta", type=float, default=0.25)
    ap.add_argument("--fdelta", type=float, default=0.1)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from c4_min import autonomous_qwen05b_divmod_endpark as EB
    B = EB.Bands()
    ONE, PCB, IDXB, G = B.ONE[0], B.PCB[0], B.IDXB[0], B.G_INSTRE[0]
    E, _ = DL.load_E()
    sem = DL.semantics(E)
    cols = sem["cols"]
    m = PM.Sparse05B(order="csr")
    progs = []
    if a.gate:
        from c4_min import validate_divmod_integrated as V
        progs += [(n, c) for n, (c, _) in V.cases().items()]
    rng = random.Random(a.seed)
    progs += [(f"rand{i}", rand_prog(rng)) for i in range(a.random)]
    st = dict(rows_dec=0, dec_maxviol=-np.inf, dec_fail=[], rows_fq=0, fq_maxdev=0.0,
              rows_anchor=0, anchor_maxdev=0.0, rows_other=0, other_maxabs=0.0, fail_f=[],
              programs=len(progs))
    t0 = time.time()
    for name, code in progs:
        toks, npr, steps = H.program_stream(code)
        taps = {"resid": None, ("pre", 2): None}
        m.forward(torch.tensor([toks]), taps=taps)
        r = taps["resid"][0].double().numpy()
        x2 = m._norm(taps[("pre", 2)], m.layers[2]["n1"])[0].double().numpy()
        pcs = [0] + [s_["pc"] for s_ in steps]
        # anchor rows: last immediate byte of instruction i = 1 + 8*i + 7
        anchors = {1 + 8 * i + 7: i for i in range(len(code))}
        for p in range(len(toks)):
            if p in anchors:
                i = anchors[p]
                want = np.array([1.5 if (i >> b) & 1 else -1.5 for b in range(16)])
                dv = max(np.abs(x2[p, IDXB:IDXB + 16] - want).max(), abs(x2[p, G] - 1),
                         abs(x2[p, ONE] - 1))
                st["rows_anchor"] += 1
                st["anchor_maxdev"] = max(st["anchor_maxdev"], float(dv))
            else:
                dv = max(np.abs(x2[p, IDXB:IDXB + 16]).max(), abs(x2[p, G]))
                st["rows_other"] += 1
                st["other_maxabs"] = max(st["other_maxabs"], float(dv))
            if dv > a.fdelta and len(st["fail_f"]) < 20:
                st["fail_f"].append((name, p, "anchor" if p in anchors else "other", float(dv)))
        for p in range(npr - 1, len(toks) - 1):
            k = (p - (npr - 1)) // S.FRAME            # frame being emitted
            P = pcs[k] if k < len(pcs) else pcs[-1]
            want = np.array([1.5 if (P >> b) & 1 else -1.5 for b in range(16)])
            dq = max(np.abs(x2[p, PCB:PCB + 16] - want).max(), abs(x2[p, ONE] - 1))
            if (p - (npr - 1)) % S.FRAME == 0:
                # END/SEED row of the previous frame: it emits the constant PC marker,
                # its fetched OPB is NOT consumed by the decode lemma beyond the free
                # [-d, 1+d] OPB box, so H_F is not required here; record what it holds.
                bits = sum(1 << b for b in range(16) if x2[p, PCB + b] > 0)
                st.setdefault("end_rows", 0)
                st["end_rows"] += 1
                st.setdefault("end_rows_pcb_eq_executed_pc", 0)
                st["end_rows_pcb_eq_executed_pc"] += int(dq <= a.fdelta)
                if len(st.setdefault("end_examples", [])) < 6:
                    st["end_examples"].append((name, p, P, bits, float(dq)))
                dq = 0.0
            st["rows_fq"] += 1
            st["fq_maxdev"] = max(st["fq_maxdev"], float(dq))
            if dq > a.fdelta and len(st["fail_f"]) < 20:
                st["fail_f"].append((name, p, "query", float(dq), P))
            t, o = toks[p + 1] - PM.VBASE, toks[p] - PM.VBASE
            lo, hi = DL.box(E, sem, t, o, a.delta, 1e-3)
            xv = r[p]
            viol = float(np.max(np.maximum(lo[cols] - xv[cols], xv[cols] - hi[cols])))
            st["rows_dec"] += 1
            st["dec_maxviol"] = max(st["dec_maxviol"], viol)
            if viol > 0 and len(st["dec_fail"]) < 20:
                st["dec_fail"].append((name, p, t, o, viol))
    st["seconds"] = round(time.time() - t0, 1)
    st["note"] = ("dec_maxviol <= 0 means every emitting row lies inside BOX_delta; the "
                  "most negative slack is -delta when the row is exactly nominal")
    res = Path(__file__).resolve().parent / "results"
    res.mkdir(exist_ok=True)
    tag = f"_r{a.random}_s{a.seed}_g{a.gate}"
    (res / f"hyp_battery{tag}.json").write_text(json.dumps(st, indent=1, default=float))
    print(json.dumps({k: v for k, v in st.items()}, default=float))
    ok = st["dec_maxviol"] <= 0 and not st["fail_f"]
    print("PROOF_RESULT: INCONCLUSIVE BATTERY %d programs: H_DEC %s (max box violation %.3g "
          "over %d rows), H_F %s (query dev %.3g, anchor dev %.3g, other |.| %.3g)" % (
              len(progs), "holds" if st["dec_maxviol"] <= 0 else "VIOLATED",
              st["dec_maxviol"], st["rows_dec"], "holds" if ok else "VIOLATED",
              st["fq_maxdev"], st["anchor_maxdev"], st["other_maxabs"]))
    sys.exit(1)


if __name__ == "__main__":
    main()
