"""Corpus / operand-battery gates on the Doom variant frame builds (docs/FRAMES_DOOM.md):
build(io="tool", signed_divmod=True, unbounded=True, fetch24=True, ext_io=True), 9-token
program entries, signed reference (LLMVM_SIGNED_DIVMOD=1).  *[draft — AI-written, pending review]*

Decoding is EvictBatchRunner chunked verify (eviction on) with a draft (honest by default, or
every-97th-flipped): every emitted token is the network's own argmax and is compared with the
reference stream; plain per-token decoding is gated equal to it in batch_u_check.

    python -m c4_min.minparam_frames.doom_corpus_gate --what corpus --corpus 1096 --shard 0/8 --kind fp64 --out x.json
    python -m c4_min.minparam_frames.doom_corpus_gate --what battery --kind fp32 --out y.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0" or os.environ.get("LLMVM_SIGNED_DIVMOD") != "1":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.minparam_frames.doom_corpus_gate",
                               *sys.argv[1:]],
              {**os.environ, "PYTHONHASHSEED": "0", "LLMVM_SIGNED_DIVMOD": "1"})
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hf_release/c4-vm-minflop"))
sys.path.insert(0, str(ROOT / "tests"))


START = [0]


def decode(net, code, draft_kind, ref_tokens):
    from c4_min.minparam_frames import codec as C
    want = [t - C.VBASE for t in ref_tokens]
    draft = want if draft_kind == "honest" else \
        [(t ^ 1) if (i % 97 == 0 and t < 256) else t for i, t in enumerate(want)]
    prompt = [t - C.VBASE for t in C.build_prompt(code, fetch24=True)]
    em, _, R = _spec(net, prompt, draft, len(want) + 35)
    bad = next((i for i, (a, b) in enumerate(zip(em, want)) if a != b), None)
    if bad is None and len(em) != len(want):
        bad = min(len(em), len(want))
    return dict(exact=bad is None, first_bad=bad, tokens=len(em), cache=R.cache_rows(),
                dominated=R.n_dom)


def _spec(net, prompt, draft, n_max, chunk=35 * 32):
    from c4_min.minparam_frames import codec as C
    from c4_min.minparam_frames.batch_u import EvictBatchRunner
    R = EvictBatchRunner(net)
    R.next_pos = START[0]                   # row index of the first token (unbounded positions)
    for i in range(0, len(prompt) - 1, 4096):
        R.feed_many(prompt[i:min(i + 4096, len(prompt) - 1)]); R.commit()
    last = prompt[-1]
    em, cur = [], chunk
    emittable = set(int(t) for t in net.out_ids)
    while len(em) < n_max:
        base = R.n
        d = list(draft[len(em):len(em) + cur - 1])
        for i, t in enumerate(d):
            if t == C.L_HALT or t not in emittable:
                d = d[:i]
                break
        preds = R.feed_many([last] + d).tolist()
        j = 0
        while j < len(d) and preds[j] == d[j]:
            j += 1
        new = d[:j] + [preds[j]]
        R.truncate(base + j + 1); R.commit()
        cur = min(2 * cur, chunk) if j == len(d) else max(2, min(cur, 2 * j + 2) // 2)
        em += new
        last = new[-1]
        if last == C.L_HALT:
            break
    return em, None, R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["corpus", "battery", "negdiv"], default="corpus")
    ap.add_argument("--corpus", choices=["88", "1096"], default="88")
    ap.add_argument("--kind", choices=["fp64", "fp32", "mixed", "mixed-plan"], default="fp64")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--drafts", default="honest")
    ap.add_argument("--n", type=int, default=40, help="battery: random pairs per op")
    ap.add_argument("--start-pos", type=int, default=0, help="row index of the first token")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--moe", action="store_true", help="the MoE organisation, routed evaluation")
    a = ap.parse_args()
    START[0] = a.start_pos
    from c4_min.minparam_frames import run as RR, validate_corpus as VC
    from c4_min.minparam_frames.batch_u_check import get
    spec, net = get(a.kind, "doom-moe" if a.moe else "doom")
    si, sn = map(int, a.shard.split("/"))
    rep = dict(what=a.what, corpus=a.corpus, kind=a.kind, shard=a.shard, drafts=a.drafts,
               start_pos=a.start_pos,
               fingerprint=spec.fingerprint()[:16], rows={},
               precision="plan (fp32 cells in float32)" if getattr(net, "plan", None) else str(spec.dtype.__name__))
    if a.out.exists():
        prev = json.loads(a.out.read_text())
        if prev.get("fingerprint") == rep["fingerprint"] and prev.get("drafts") == a.drafts and \
                prev.get("precision") == rep["precision"] and \
                prev.get("start_pos", 0) == a.start_pos:
            rep["rows"] = prev["rows"]
    if a.what == "corpus":
        cases = [(str(pid), None if reasons else code, exp) for k, (pid, desc, exp, code, reasons)
                 in enumerate(VC.programs(a.corpus)) if k % sn == si]
    elif a.what == "negdiv":
        # targeted signed battery: DIV / MOD with a NEGATIVE divisor (and the mirrored cases),
        # every dividend sign; corners + seeded random (llmvm-mixed fmixed-stepcore cex triage)
        from c4_min.minparam_frames import battery as BA
        rng = random.Random(11)
        A = [0, 1, 2, 7, 0xFFFF, 0x10000, 0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFFFF,
             0xFFFFFFFE, 0xFFFF0000, 0x12345678]
        Bn = [0xFFFFFFFF, 0xFFFFFFFE, 0xFFFEFFFF, 0x80000000, 0x80000001, 0xFFFF0000, 0xFFFF8000,
              0xFFFFFFF9, 0xFFFF0001]
        pairs = [(x, y) for x in A for y in Bn]
        for _ in range(a.n):
            x = rng.getrandbits(rng.randrange(1, 33))
            y = (1 << 32) - rng.getrandbits(rng.randrange(1, 32)) - 1
            pairs.append((x, y & 0xFFFFFFFF))
        cases = [(f"{op}({x:#x},{y:#x})", BA.binprog(op, x, y), None)
                 for op in ("DIV", "MOD") for x, y in pairs]
        cases = [c for i, c in enumerate(cases) if i % sn == si]
    else:
        from c4_min.minparam_frames import battery as BA
        rng = random.Random(7)
        cases = []
        for op in BA.BINOPS:
            pairs = [(x, y) for x in BA.EDGE[::3] for y in BA.EDGE[::4]]
            for _ in range(a.n):
                k = rng.randrange(4)
                x = rng.getrandbits(32) if k else rng.getrandbits(rng.randrange(1, 33))
                y = rng.getrandbits(32) if k != 1 else rng.getrandbits(rng.randrange(1, 33))
                if op in ("SHL", "SHR") and rng.random() < 0.7:
                    y = rng.randrange(0, 40)
                pairs.append((x, y))
            if op in ("DIV", "MOD"):      # signed corners
                pairs += [(0x80000000, 0xFFFFFFFF), (0xFFFFFFF9, 2), (7, 0xFFFFFFFE),
                          (0xFFFFFFF9, 0xFFFFFFFE), (5, 0), (0xFFFFFFFB, 0), (0x80000000, 1)]
            cases += [(f"{op}({x:#x},{y:#x})", BA.binprog(op, x, y), None) for x, y in pairs]
        cases += [(k, v, None) for k, v in BA.micro().items()]
        cases = [c for i, c in enumerate(cases) if i % sn == si]
    t0 = time.time()
    for name, code, expected in cases:
        if name in rep["rows"]:
            continue
        row = dict()
        if code is None:
            row["verdict"] = "unsupported"
        else:
            ref, want = RR.reference_tokens(code)
            if ref["status"] != "halted":
                row["verdict"] = "reference_" + ref["status"]
            else:
                ok = True
                for dk in a.drafts.split(","):
                    r = decode(net, code, dk, want)
                    row[dk] = r
                    ok = ok and r["exact"]
                if expected is not None:
                    row["exit_ok"] = ref["exit"] == expected
                row.update(verdict="pass" if ok else "token_mismatch", steps=ref["steps"],
                           tokens=len(want))
        rep["rows"][name] = row
        if row["verdict"] != "pass":
            print(name, json.dumps(row), flush=True)
        if len(rep["rows"]) % 20 == 0:
            _save(rep, a.out)
    rep["seconds"] = round(time.time() - t0, 1)
    _save(rep, a.out)
    rows = rep["rows"].values()
    n_pass = sum(r["verdict"] == "pass" for r in rows)
    bad = [k for k, r in rep["rows"].items() if r["verdict"] not in ("pass", "unsupported")]
    toks = sum(r.get("tokens", 0) for r in rows if r["verdict"] == "pass")
    line = (f"Doom variant{' MoE (routed)' if a.moe else ''} {a.kind} {spec.fingerprint()[:8]} [{rep['precision']}] {a.what}"
            f"{' ' + a.corpus if a.what == 'corpus' else ''} shard {a.shard}"
            f"{' rows from ' + str(a.start_pos) if a.start_pos else ''}: {n_pass}/{len(rep['rows'])} "
            f"pass (every token == signed reference, drafts {a.drafts}), {toks} tokens")
    print(("PROOF_RESULT: PROVEN " if not bad else "PROOF_RESULT: REFUTED ") + line +
          (f" failing {bad[:5]}" if bad else ""))
    return 0 if not bad else 1


def _save(rep, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rep, indent=1))
    tmp.rename(out)


if __name__ == "__main__":
    raise SystemExit(main())
