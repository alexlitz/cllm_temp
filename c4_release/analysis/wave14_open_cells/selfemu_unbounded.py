#!/usr/bin/env python3
"""ISA self-emulation depth 2 / 3 through a frame network's UNBOUNDED build with KV eviction (CPU, chunked
causal verify: `batch_u.EvictBatchRunner`, the greedy draft -> verify rule of `batch.speculate` /
`doom_run`).  Same programs as `c4_min/minparam_frames/selfemu.py` (E1 = a C interpreter of the guest's
bytecode, E2 = the same interpreter of E1); the difference is the build (`build(unbounded=True)`, positions
through anchor readouts, (D)+(Z) eviction) and the runner, so the 46.8M-token depth-3 stream is not limited
by the bounded fp32 build's 2^24 position horizon.

Every emitted token is the network's own argmax at its row given the emitted prefix (a wrong draft only costs
time) and is compared with the reference trace's token on the fly.  Resumable (--ckpt).
*[draft -- AI-written, pending review]*

    python3 analysis/wave14_open_cells/selfemu_unbounded.py --kind fp32 --depth 3 --out x.json --ckpt ck.pkl
    kinds: fp64 | fp32 | mixed (all-fp64 evaluation of the mixed build) | mixed-plan (fp32 cells in float32)
"""
import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "PYTHONHASHSEED": "0"})
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "2")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "c4_release"))
sys.path.insert(0, str(ROOT / "hf_release/c4-vm-minflop"))
sys.path.insert(0, str(ROOT / "c4_release/tests"))


def get_net(kind):
    from c4_min.minparam_frames import run as R
    if kind == "mixed-plan":
        from c4_min.minparam_frames import mixed as M
        spec = M.build(unbounded=True)
        return spec, M.compile_plan(spec)
    return R.get_net(kind, unbounded=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp32", choices=["fp64", "fp32", "mixed", "mixed-plan"])
    ap.add_argument("--which", default="sum", help="sum | alu:<name>")
    ap.add_argument("--depth", type=int, default=3, choices=[2, 3])
    ap.add_argument("--chunk", type=int, default=35 * 32)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--ckpt-every", type=float, default=900.0)
    ap.add_argument("--max-tokens", type=int, default=None, help="smoke: stop early (INCONCLUSIVE)")
    ap.add_argument("--tamper", type=int, default=None, help="negative control: draft AND reference token at "
                    "this index flipped -- the network must emit the true token there (reported REFUTED)")
    a = ap.parse_args()
    from c4_min import validate_autonomous_corpus88 as V
    from c4_min.minparam_frames import codec as C, selfemu as SE, spec_run as S
    from c4_min.minparam_frames import run as R
    from c4_min.minparam_frames.batch_u import EvictBatchRunner
    VB = C.VBASE
    if a.which == "sum":
        guest_src, expect = SE.SRC, 15
    else:
        _, guest_src, expect = [x for x in SE.ALU if x[0] == a.which.split(":", 1)[1]][0]
    guest = SE.compile_frame_abi(guest_src)
    gref, _ = R.reference_tokens(guest)
    assert gref["status"] == "halted" and gref["exit"] == expect & 0xFFFFFFFF
    e1 = SE.compile_frame_abi(SE.emulator_source(guest))
    prog = e1 if a.depth == 2 else SE.compile_frame_abi(SE.emulator_source(e1))
    t0 = time.time()
    ref = V.reference(prog, 20_000_000, C.SP_INIT)
    assert ref["status"] == "halted", ref["status"]
    stream = S.TraceStream(ref["trace"])
    ref_s = time.time() - t0
    spec, net = get_net(a.kind)
    fpr = spec.fingerprint()
    prompt = [t - VB for t in C.build_prompt(prog)]
    Rn = EvictBatchRunner(net)
    emittable = set(int(t) for t in net.out_ids)
    st = dict(n_em=0, last=prompt[-1], rounds=0, accepted=0, fed=0, rejected=0, bad=None, wall=0.0, resumes=0,
              peak_cache=0, prefill_s=None)
    h = hashlib.sha256()
    if a.ckpt and a.ckpt.exists():
        ck = pickle.load(open(a.ckpt, "rb"))
        assert ck["key"] == (fpr, a.depth, a.which, len(prog)), "checkpoint of another run"
        Rn.load(ck["runner"])
        st = ck["st"]
        st["resumes"] += 1
        for p in range(st["n_em"]):               # the verified prefix == the reference: re-hash it
            h.update(stream.tok(p).to_bytes(4, "little"))
        print(json.dumps(dict(event="resume", tokens=st["n_em"])), flush=True)
    else:
        t1 = time.time()
        for i in range(0, len(prompt) - 1, 4096):
            Rn.feed_many(prompt[i:min(i + 4096, len(prompt) - 1)])
            Rn.commit()
        st["prefill_s"] = round(time.time() - t1, 1)
    limit = stream.n if a.max_tokens is None else min(stream.n, a.max_tokens)
    t_seg = time.time()
    w0 = st["wall"]
    last_ck = last_log = time.time()
    cur = a.chunk
    halted = False

    tamper_at = None
    if a.tamper is not None:                      # the first byte token at or after --tamper
        tamper_at = a.tamper
        while stream.tok(tamper_at) - VB >= 256:
            tamper_at += 1

    def reftok(p):
        t = stream.tok(p) - VB
        return t ^ 1 if p == tamper_at else t

    while st["bad"] is None and not halted and st["n_em"] < limit:
        base = Rn.n
        d = [reftok(p) for p in range(st["n_em"], min(stream.n, st["n_em"] + cur - 1))]
        for i, t in enumerate(d):
            if t not in emittable:
                d = d[:i]
                break
            if t == C.L_HALT:
                d = d[:i + 1]
                break
        preds = Rn.feed_many([st["last"]] + d).tolist()
        j = 0
        while j < len(d) and preds[j] == d[j]:
            j += 1
        new = d[:j] + [preds[j]]
        Rn.truncate(base + j + 1)
        Rn.commit()
        st["rounds"] += 1
        st["accepted"] += j
        st["fed"] += 1 + len(d)
        st["rejected"] += len(d) - j
        cur = min(2 * cur, a.chunk) if j == len(d) else max(2, min(cur, 2 * j + 2) // 2)
        for t in new:
            p = st["n_em"]
            if p >= stream.n or t != reftok(p):
                st["bad"] = dict(index=p, step=p // C.FRAME, offset=p % C.FRAME, got=int(t),
                                 expected=None if p >= stream.n else int(reftok(p)))
                break
            h.update((VB + t).to_bytes(4, "little"))
            st["n_em"] += 1
            if t == C.L_HALT:
                halted = True
                break
        st["last"] = new[-1]
        now = time.time()
        st["wall"] = w0 + now - t_seg
        if now - last_log >= 120:
            last_log = now
            cr = Rn.cache_rows()
            st["peak_cache"] = max(st["peak_cache"], cr)
            print(json.dumps(dict(tokens=st["n_em"], of=stream.n, steps=st["n_em"] // C.FRAME, s=round(st["wall"], 1),
                                  tok_per_s=round(st["n_em"] / max(st["wall"], 1e-9)), cache_rows=cr)), flush=True)
        if a.ckpt and now - last_ck >= a.ckpt_every and st["bad"] is None and not halted:
            last_ck = now
            tmp = a.ckpt.with_suffix(".tmp")
            with open(tmp, "wb") as fh:
                pickle.dump(dict(key=(fpr, a.depth, a.which, len(prog)), runner=Rn.state(), st=st), fh,
                            protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, a.ckpt)
    cr = Rn.cache_rows()
    st["peak_cache"] = max(st["peak_cache"], cr)
    exact = st["bad"] is None and st["n_em"] == stream.n and halted
    out = dict(kind=a.kind, unbounded=True, evict=True, which=a.which, depth=a.depth, fingerprint=fpr,
               guest_instructions=len(guest), guest_steps=gref["steps"], e1_instructions=len(e1),
               program_instructions=len(prog), program_steps=ref["steps"], exit_reference=ref["exit"],
               expected_exit=expect & 0xFFFFFFFF, reference_s=round(ref_s, 1), prompt_tokens=len(prompt),
               emitted=st["n_em"], expected=stream.n, exact=exact, halted=halted, first_bad=st["bad"],
               stream_sha256_u32le=h.hexdigest() if (halted or st["bad"]) else None, seconds=round(st["wall"], 1),
               prefill_s=st["prefill_s"], tok_per_s=round(st["n_em"] / max(st["wall"], 1e-9)),
               stats=dict(rounds=st["rounds"], accepted_draft=st["accepted"], fed_rows=st["fed"],
                          rejected_rows=st["rejected"], resumes=st["resumes"]),
               cache_rows_end=cr, cache_rows_peak_logged=st["peak_cache"], chunk=a.chunk, tamper=a.tamper,
               engine="EvictBatchRunner chunked verify (CPU)")
    out["pass"] = bool(exact and ref["exit"] == expect & 0xFFFFFFFF and a.tamper is None)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    msg = (f"{a.kind} unbounded build {fpr[:8]} with eviction, ISA depth-{a.depth} {a.which}: program "
           f"{len(prog)} instr, {ref['steps']} machine steps, {st['n_em']} of {stream.n} tokens emitted, all equal to "
           f"the reference stream: {exact}; exit {ref['exit']} (guest {expect}); first_bad {st['bad']}; "
           f"{st['wall']:.0f}s; cache rows at end {cr}")
    if out["pass"]:
        print("PROOF_RESULT: PROVEN " + msg)
        if a.ckpt and a.ckpt.exists():
            a.ckpt.unlink()
        return 0
    if st["bad"] is not None:
        print("PROOF_RESULT: REFUTED " + msg)
        return 1
    print("PROOF_RESULT: INCONCLUSIVE (stopped early) " + msg)
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
