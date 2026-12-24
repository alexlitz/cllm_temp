#!/usr/bin/env python3
"""L5a (self-simulation, mechanism form) on a FRAME NETWORK (F form), depth 1.

The frame networks' base (non-I/O) builds use the 0.5B's token interface: the same prompt
(`codec.build_prompt` == the 0.5B adapter's prompt, asserted below) and the same 35-token frames.  So the
own-step emulator written for the 0.5B (`c4_min/emulation05b/ownstep_emulator.py`: a c4 program over a TOKEN
context -- frame clock, the fetch scan over the prompt's instruction rows with exact index match, the memory
read as a scan over the emitted MST frames with latest-match-wins and the zero default, the datapath in
integer arithmetic, serialisation into the 35 frame tokens) is the mechanism form of a frame network at its
token interface as well.  It is NOT the network's cells or float operations (that is L5b, SELFSIM_L5B.md).

Gate (the same three parts as EMULATION_05B.md §A.2 / run_ownstep.py):
 1. the REAL frame network (unbounded build, eviction, plain greedy loop, one forward per token) runs the
    target P: stream S_real, compared with the reference stream;
 2. the emulator E(prompt(P)) runs ON the frame network (unbounded build with eviction, chunked causal
    verify: every emitted token is the network's own argmax, compared with E's reference trace), to HALT;
 3. E's output context is decoded from the MST rows THE NETWORK ITSELF emitted while running E (latest
    write per word), and must equal prompt(P) + S_real token for token.

*[draft -- AI-written, pending review]*
    python3 analysis/wave14_open_cells/l5a_frames.py --kind fp32 --target cnt5 --out x.json [--plan]
    targets: pshli | addsi | cnt2 | cnt3 | cnt5 (run_ownstep.TARGETS) | sum (selfemu.SRC compiled, 139 steps)
"""
import argparse
import hashlib
import json
import os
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
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp32", choices=["fp64", "fp32", "mixed", "mixed-plan"])
    ap.add_argument("--target", default="cnt5")
    ap.add_argument("--chunk", type=int, default=35 * 32)
    ap.add_argument("--max-steps", type=int, default=40_000_000)
    ap.add_argument("--plan", action="store_true", help="sizes only (reference engine), no network")
    ap.add_argument("--tamper", type=int, default=None, help="negative control: one emulator instruction's "
                    "immediate changed in E as RUN (the reference stays E's): expected REFUTED")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from c4_min import fast_qwen05b as FQ
    from c4_min import validate_autonomous_corpus88 as V88
    from c4_min.emulation05b import ownstep_emulator as O, run_isa_emulation as RI, run_ownstep as RO
    from c4_min.minparam_frames import codec as C, run as R, selfemu as SE, spec_run as S
    from c4_min.minparam_frames.batch_u import EvictBatchRunner
    from selfemu_unbounded import get_net
    A, V = FQ.load_A()
    isa = V.isa
    VB = C.VBASE
    if a.target == "sum":
        P = SE.compile_frame_abi(SE.SRC)
    else:
        P = [isa.Instr(getattr(isa, o), i) for o, i in RO.TARGETS[a.target]]
    p_prompt = C.build_prompt(P)
    p_ref, p_want = R.reference_tokens(P)
    assert p_ref["status"] == "halted"
    q_prompt, q_want, _ = FQ.draft(A, V, P, 100000)
    assert q_prompt == p_prompt and q_want == p_want, "the frame codec is not the 0.5B's on this target"
    src = O.emulator_source(p_prompt, len(P), p_ref["steps"] + 8, ops=None)
    E = RI.compile_standalone(V, src)
    assert C.build_prompt(E) == FQ.draft(A, V, E, 10)[0]
    t0 = time.time()
    e_ref = V88.reference(E, a.max_steps, C.SP_INIT)
    assert e_ref["status"] == "halted", e_ref["status"]
    stream = S.TraceStream(e_ref["trace"])
    plan = dict(kind=a.kind, target=a.target, target_instructions=len(P), target_steps=p_ref["steps"],
                target_prompt_tokens=len(p_prompt), target_stream_tokens=len(p_want),
                emulator_instructions=len(E), emulator_steps=e_ref["steps"], emulator_tokens=stream.n,
                emulator_exit=e_ref["exit"], reference_s=round(time.time() - t0, 1),
                emulator_source_sha256=hashlib.sha256(src.encode()).hexdigest())
    print(json.dumps(plan), flush=True)
    if a.plan:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(plan, indent=1))
        return 0
    spec, net = get_net(a.kind)
    fpr = spec.fingerprint()
    # ---- 1. the real network on P: plain greedy loop, eviction on
    t0 = time.time()
    g = R.generate(P, a.kind, "fast", max_tokens=len(p_want) + 35, net=(spec, net), evict=True)
    s_real = g["emitted"]
    real_s = time.time() - t0
    real_ok = s_real == p_want
    # ---- 2. E on the network: chunked causal verify with eviction, every token compared
    E_run = E
    if a.tamper is not None:
        E_run = list(E)
        tr = e_ref["trace"]                         # the IMM executed at the first reference step >= --tamper
        s = next(i for i in range(max(1, a.tamper), len(tr)) if tr[i]["op"] == 1 and int(E[tr[i - 1]["pc"]].op) == 1)
        k = tr[s - 1]["pc"]
        E_run[k] = isa.Instr(E[k].op, int(E[k].imm) + 1)
        plan["tamper_instruction"] = k
        plan["tamper_first_executed_step"] = s
    prompt = [t - VB for t in C.build_prompt(E_run)]
    Rn = EvictBatchRunner(net)
    emittable = set(int(t) for t in net.out_ids)
    t0 = time.time()
    for i in range(0, len(prompt) - 1, 4096):
        Rn.feed_many(prompt[i:min(i + 4096, len(prompt) - 1)])
        Rn.commit()
    prefill_s = time.time() - t0
    n_em, last, bad, halted, cur = 0, prompt[-1], None, False, a.chunk
    st = dict(rounds=0, accepted_draft=0, fed_rows=0, rejected_rows=0)
    h = hashlib.sha256()
    frame = []
    mem = {}
    last_frame = None
    peak = 0
    t0 = last_log = time.time()
    while bad is None and not halted:
        base = Rn.n
        d = [stream.tok(p) - VB for p in range(n_em, min(stream.n, n_em + cur - 1))]
        for i, t in enumerate(d):
            if t not in emittable:
                d = d[:i]
                break
            if t == C.L_HALT:
                d = d[:i + 1]
                break
        preds = Rn.feed_many([last] + d).tolist()
        j = 0
        while j < len(d) and preds[j] == d[j]:
            j += 1
        new = d[:j] + [preds[j]]
        Rn.truncate(base + j + 1)
        Rn.commit()
        st["rounds"] += 1
        st["accepted_draft"] += j
        st["fed_rows"] += 1 + len(d)
        st["rejected_rows"] += len(d) - j
        cur = min(2 * cur, a.chunk) if j == len(d) else max(2, min(cur, 2 * j + 2) // 2)
        for t in new:
            if n_em >= stream.n or VB + t != stream.tok(n_em):
                bad = dict(index=n_em, step=n_em // 35, offset=n_em % 35, got=int(t),
                           expected=None if n_em >= stream.n else int(stream.tok(n_em) - VB))
                break
            h.update((VB + t).to_bytes(4, "little"))
            n_em += 1
            if t == C.L_HALT:
                halted = True
                break
            frame.append(VB + t)                       # the network's own emitted token
            if len(frame) == 35:
                if frame[A.O_MEMM] == A.T_MST:         # every store of E is a word store
                    addr = sum((frame[A.O_A0 + q] - VB) << (8 * q) for q in range(4))
                    mem[addr] = sum((frame[A.O_V0 + q] - VB) << (8 * q) for q in range(4))
                last_frame = frame
                frame = []
        last = new[-1]
        if time.time() - last_log >= 120:
            last_log = time.time()
            peak = max(peak, Rn.cache_rows())
            print(json.dumps(dict(tokens=n_em, of=stream.n, s=round(time.time() - t0, 1),
                                  tok_per_s=round(n_em / (time.time() - t0)), cache_rows=Rn.cache_rows())), flush=True)
    run_s = time.time() - t0
    peak = max(peak, Rn.cache_rows())
    exact = bad is None and halted and n_em == stream.n
    # ---- 3. E's output context, from the MST rows the network emitted
    n_ctx = sum((last_frame[A.OFF["AX"] + 1 + q] - VB) << (8 * q) for q in range(4)) if (halted and last_frame) else 0
    words = [mem.get(O.CTX_BASE + 4 * i, 0) for i in range((n_ctx + 2) // 3)]
    ctx = O.unpack_tokens(words, n_ctx) if n_ctx else []
    cont = ctx[len(p_prompt):]
    prefix_ok = ctx[:len(p_prompt)] == p_prompt
    own_vs_real = FQ.first_diff(cont, s_real)
    own_vs_ref = FQ.first_diff(cont, p_want)
    ok = bool(real_ok and exact and prefix_ok and own_vs_real is None and own_vs_ref is None and a.tamper is None)
    out = dict(plan, fingerprint=fpr, unbounded=True, evict=True, tamper=a.tamper,
               real_run=dict(tokens=len(s_real), exact_vs_reference=real_ok, seconds=round(real_s, 1),
                             engine="plain greedy loop (Runner fast), one forward per token"),
               emulator_run=dict(emitted=n_em, expected=stream.n, exact=exact, halted=halted, first_bad=bad,
                                 stream_sha256_u32le=h.hexdigest(), seconds=round(run_s, 1), prefill_s=round(prefill_s, 1),
                                 tokens_per_s=round(n_em / max(run_s, 1e-9)), stats=st, cache_rows_end=Rn.cache_rows(),
                                 cache_rows_peak_logged=peak, engine="EvictBatchRunner chunked verify (CPU)"),
               emulated=dict(context_tokens=n_ctx, prompt_prefix_equal=prefix_ok, continuation_tokens=len(cont),
                             equals_real_stream=own_vs_real is None, equals_reference=own_vs_ref is None,
                             first_diff=own_vs_real, store_words=len(mem),
                             emulated_tokens_per_s=round(len(cont) / max(run_s, 1e-9), 4),
                             emulated_steps_per_s=round(p_ref["steps"] / max(run_s, 1e-9), 5),
                             machine_steps_per_emulated_step=round(e_ref["steps"] / p_ref["steps"], 1)))
    out["pass"] = ok
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    msg = (f"L5a mechanism form on the {a.kind} frame network (unbounded build {fpr[:8]}, eviction), target {a.target} "
           f"({p_ref['steps']} steps): emulator {len(E)} instr, {e_ref['steps']} machine steps, {n_em} of {stream.n} "
           f"tokens emitted, all == reference: {exact}; emulated context {n_ctx} tokens = prompt ({prefix_ok}) + "
           f"{len(cont)} tokens == the real network's own stream: {own_vs_real is None} (real == reference: {real_ok}); "
           f"first_bad {bad}; {run_s:.0f}s")
    if ok:
        print("PROOF_RESULT: PROVEN " + msg)
        return 0
    print("PROOF_RESULT: REFUTED " + msg)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
