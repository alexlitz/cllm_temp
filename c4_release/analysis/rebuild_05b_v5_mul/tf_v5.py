"""Teacher-forced check on a v5 (bounded-KV) build: the reference stream (v5 prompt + reference trace) is
fed in frame chunks through c4_min.unbounded_qwen05b.BoundedVM with eviction on (chunks stop at frame
ends and SI/SC early-key points, as in run_spec), and the argmax at EVERY prediction position is compared
with the reference's next token.  Unlike the run_v5_gate loop, a wrong position does not change what is
fed next.  BATTERY (TEST), not a proof.

  python tf_v5.py NPZ --set mul [--n 256] [--device cpu|cuda:1] [--shard i/n]
Sets: mul (the order-gaps tf_check 'mul' set: 15x15 edge pairs, n random pairs, a MUL/SHL/SHR chain),
mem (short dup-gap memory programs + chained), divgate.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def progs(which, n, seed):
    from c4_min import isa
    P = isa.assemble
    rnd = random.Random(seed)
    edge = [0, 1, 2, 3, 7, 0xF, 0x10, 0xFF, 0x100, 0xFFFF, 0x10000, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFE, 0xFFFFFFFF]
    out = {}
    if which == "mul":
        for x in edge:
            for y in edge:
                out[f"mul:{x:#x}:{y:#x}"] = P([("IMM", x), ("PSH", 0), ("IMM", y), ("MUL", 0), ("HALT", 0)])
        for _ in range(n):
            x, y = rnd.getrandbits(32), rnd.getrandbits(rnd.choice([4, 8, 16, 32]))
            out[f"mulr:{x:#x}:{y:#x}"] = P([("IMM", x), ("PSH", 0), ("IMM", y), ("MUL", 0), ("HALT", 0)])
        out["mul_chain"] = P([("IMM", 12345), ("PSH", 0), ("IMM", 6789), ("MUL", 0), ("PSH", 0), ("IMM", 0xdeadbeef), ("MUL", 0),
                             ("PSH", 0), ("IMM", 3), ("SHL", 0), ("PSH", 0), ("IMM", 2), ("SHR", 0), ("HALT", 0)])
    if which == "divgate":
        from c4_min import validate_divmod_integrated as VD
        out.update({k: c for k, (c, _) in sorted(VD.cases().items())})
    if which == "mem":
        sys.path.insert(0, str(REPO / "analysis" / "proof_05b_h1"))
        import short_dupgap_runs as SD
        out.update(SD.programs())
        out["chained"] = P([("IMM", 0xffffffff), ("PSH", 0), ("IMM", 3), ("DIV", 0), ("PSH", 0), ("IMM", 17), ("MOD", 0), ("HALT", 0)])
    return out


def tf_one(b, A, code, prompt, expected):
    """returns (positions, wrong positions [index into expected])."""
    import numpy as np  # noqa
    FRAME = 35
    b.reset(prompt, code)
    first = b._prefill(prompt)[-1]
    wrong = [] if first == expected[0] else [0]
    k = 0                                  # expected[k] is the next row to feed
    while k < len(expected) - 1:
        t = len(b.tokens)
        g = b._gen_index(t)
        m = min(FRAME - (g % FRAME), len(expected) - 1 - k)
        for kk in range(1, m + 1):
            if b._early_point(g + kk - 1):
                m = kk
                break
        ys = b.forward(expected[k:k + m], all_positions=True)
        for j in range(m):
            if ys[j] != expected[k + j + 1]:
                wrong.append(k + j + 1)
        for r in range(t, t + m):
            b._after_row(r, 0)
        k += m
    return len(expected), wrong


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--set", default="mul")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    npz = str(Path(a.npz).expanduser().resolve())
    os.environ["LLMVM_05B_NPZ"] = npz
    import torch
    torch.set_num_threads(a.threads)
    from c4_min import fast_qwen05b as FQ
    from c4_min import unbounded_qwen05b as UB
    sys.path.insert(0, str(HERE)); import fastrows; fastrows.patch()
    from c4_min import validate_autonomous_longrun as LRV
    from c4_min import autonomous_qwen05b_v5_fixes as FX5
    A, V = FQ.load_A()
    meta = json.loads(Path(npz + ".json").read_text())
    fr = meta.get("fetch_readout") or {}
    vm = FQ.LeanVM(npz=npz, device=a.device)
    b = UB.BoundedVM(vm, A, evict=True)
    b.readout_group = (int(fr.get("layer", 1)), int(fr.get("kv_group", 0)))
    abase = FX5.anchor_base_for(meta)
    ps = list(progs(a.set, a.n, a.seed).items())
    i, n = map(int, a.shard.split("/"))
    ps = ps[i::n]
    t0 = time.time()
    npos, bad, rows = 0, [], []
    for name, code in ps:
        trace = A.ref_steps(code, max_steps=100000)
        expected = LRV.expected_tokens(A, trace, bool(trace and trace[-1]["halt"]))
        prompt = FX5.build_prompt(A, code, anchor_base=abase)
        pos, wrong = tf_one(b, A, code, prompt, expected)
        npos += pos
        rows.append(dict(name=name, positions=pos, wrong=wrong[:8]))
        if wrong:
            bad.append((name, wrong[:4]))
            print(json.dumps(rows[-1]), flush=True)
    sha = vm.info["state_dict_sha256"]
    summ = (f"teacher-forced {a.set} (n {a.n}, seed {a.seed}, shard {a.shard}) on {sha[:8]} bounded KV, device {a.device}: "
            f"{len(ps)} programs, {npos} positions, wrong programs {len(bad)} {bad[:4]}, {time.time() - t0:.0f} s")
    print(summ, flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(dict(weights_sha256=sha, set=a.set, n=a.n, seed=a.seed, shard=a.shard,
                                               device=a.device, programs=len(ps), positions=npos,
                                               wrong_programs=len(bad), rows=rows), indent=1))
    print(("PROOF_RESULT: PROVEN TEST PASS " if not bad else "PROOF_RESULT: REFUTED ") + summ)
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
