"""Teacher-forced check on a sparse export: programs' prompt + reference trace, argmax == reference at
every prediction position (CSR / COO / COO-reversed orders).  BATTERY, not a proof.

  python tf_check.py NPZ --set mul [--orders csr,coo] [--n 64]
"""
import argparse, json, random, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "proof_05b_step")); sys.path.insert(0, str(HERE.parents[1]))
import p05b_model as PM  # noqa
ap = argparse.ArgumentParser(); ap.add_argument("npz"); ap.add_argument("--set", default="mul")
ap.add_argument("--orders", default="csr"); ap.add_argument("--n", type=int, default=64)
ap.add_argument("--seed", type=int, default=20261125); ap.add_argument("--threads", type=int, default=2)
a = ap.parse_args()
npz = Path(a.npz).expanduser().resolve()
meta = json.loads(bytes(np.load(npz)["meta"]).decode())
PM.NPZ, PM.SHA, PM.NONZERO = npz, meta["state_dict_sha256"], meta["nonzero"]
import p05b_harness as H  # noqa
from c4_min import isa  # noqa
P = isa.assemble


def progs(which):
    rnd = random.Random(a.seed)
    edge = [0, 1, 2, 3, 7, 0xF, 0x10, 0xFF, 0x100, 0xFFFF, 0x10000, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFE, 0xFFFFFFFF]
    out = {}
    if which == "mul":
        for x in edge:
            for y in edge:
                out[f"mul:{x:#x}:{y:#x}"] = P([("IMM", x), ("PSH", 0), ("IMM", y), ("MUL", 0), ("HALT", 0)])
        for i in range(a.n):
            x, y = rnd.getrandbits(32), rnd.getrandbits(rnd.choice([4, 8, 16, 32]))
            out[f"mulr:{x:#x}:{y:#x}"] = P([("IMM", x), ("PSH", 0), ("IMM", y), ("MUL", 0), ("HALT", 0)])
        out["mul_chain"] = P([("IMM", 12345), ("PSH", 0), ("IMM", 6789), ("MUL", 0), ("PSH", 0), ("IMM", 0xdeadbeef), ("MUL", 0),
                             ("PSH", 0), ("IMM", 3), ("SHL", 0), ("PSH", 0), ("IMM", 2), ("SHR", 0), ("HALT", 0)])
    if which == "divgate":
        from c4_min import validate_divmod_integrated as VD
        out.update({n: c for n, (c, _) in sorted(VD.cases().items())})
    if which == "mem":
        sys.path.insert(0, str(HERE.parent / "proof_05b_h1"))
        import short_dupgap_runs as SD
        out.update(SD.programs())
        out["chained"] = P([("IMM", 0xffffffff), ("PSH", 0), ("IMM", 3), ("DIV", 0), ("PSH", 0), ("IMM", 17), ("MOD", 0), ("HALT", 0)])
    return out


tot_bad = 0
for order in a.orders.split(","):
    m = PM.Sparse05B(order=order, threads=a.threads)
    bad, npos = [], 0
    for name, code in progs(a.set).items():
        r = H.check_program(m, code)
        npos += r["positions"]
        if r["wrong"]:
            bad.append((name, r["wrong"][:4]))
    tot_bad += len(bad)
    print(f"[{order}] {PM.SHA[:8]} set {a.set}: {len(progs(a.set))} programs, {npos} positions, wrong programs {len(bad)} {bad[:6]}", flush=True)
print(("PROOF_RESULT: PROVEN TEST PASS" if not tot_bad else "PROOF_RESULT: REFUTED") + f" teacher-forced {a.set} orders {a.orders} weights {PM.SHA[:8]}")
sys.exit(0 if not tot_bad else 1)
