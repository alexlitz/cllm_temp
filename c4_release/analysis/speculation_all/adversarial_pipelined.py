#!/usr/bin/env python3
"""Adversarial drafts through the PIPELINED sound path (pipelined_tier2.py) and the I/O
hybrid (io_hybrid.py).  Serial truth = the STOCK shipped step() at B=1 from boot.

A0-A6 are the six drafts of analysis/proof_fastpath/spec_adversarial.py (same programs,
same tampering), re-cut into the pipeline's chunks (B-1 segments of K steps + a 1-step
tail per chunk) and verified by the pipeline's own Packer + Verifier.  P7-P9 attack the
CHUNK boundary the pipeline adds, through the real multi-process pipeline:
  P7  chunk c's tail checkpoint != chunk c+1's first checkpoint (inconsistent draft)
  P8  AX changed at a chunk boundary, consistently in both chunks
  P9  a memory cell changed at a chunk boundary, consistently in both chunks
IO1 (I/O hybrid): the draft's post-PRTF state is wrong (AX off by one) -> C0''.
IO2 (I/O hybrid): the draft's memory at the I/O op is wrong -> C3-END.
Gate: no wrong draft accepted in full; every accepted prefix is a prefix of the serial
trace; the honest drafts are accepted in full.

    PYTHONHASHSEED=0 python analysis/speculation_all/adversarial_pipelined.py --machine fp64
"""
import argparse
import copy
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--machine", default="fp64", choices=["fp64", "fp32"])
ap.add_argument("--fast-c3", action="store_true")
ARGS, _ = ap.parse_known_args()
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "proof_fastpath"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "specdecode"))
sys.path.insert(0, HERE)
import spec_adversarial as SA  # noqa: E402   (reads --machine from argv)
import pipelined_tier2 as P  # noqa: E402
import io_hybrid as H  # noqa: E402
T = P.T
MACHINE = ARGS.machine
api = SA.api
isa = SA.isa
M = 0xFFFFFFFF


def chunk_stream(dr, K, SB):
    """Cut a whole (possibly wrong) draft into the pipeline's raw chunks."""
    n, out, c = dr.nsteps, [], 0
    while True:
        lo = c * SB * K
        st = dr.states[lo:lo + SB * K + 1]
        cps = dr.cps[c * SB:c * SB + SB + 1]
        last = lo + SB * K + 1 >= n
        out.append(dict(c=c, states=st, cps=cps, halted=bool(dr.halted) and last, io=False,
                        nsteps=len(st), final_mem=dr.final_mem, last=last,
                        ax=int(st[-1][1]) if len(st) else 0))
        if last:
            return out
        c += 1


def verify_stream(raws, instrs, code, mem, K, B):
    SB = B - 1
    Pk = P.Packer(code, K, SB, (0, api.STACK_TOP, dict(mem or {})))
    V = P.Verifier(MACHINE, instrs, B, K, 64, "cpu", "eager")
    for raw in raws:
        V.verify(Pk.pack(raw))
        if V.stopped is not None:
            break
    return V


def judge(name, instrs, mem, dr_states, dr_halted, nsteps, accepted, complete, why, note):
    serial, serial_halted = SA.stock_trace(instrs, mem, nsteps)
    draft = [tuple(int(v) for v in s) for s in dr_states]
    first_wrong = next((i for i, (a, b) in enumerate(zip(serial, draft)) if a != b), None)
    wrong = first_wrong is not None or (dr_halted and not serial_halted)
    lim = first_wrong if first_wrong is not None else nsteps
    prefix_ok = draft[:accepted] == serial[:accepted] and accepted <= lim
    rec = dict(case=name, machine=MACHINE, note=note, steps=nsteps, draft_wrong=wrong,
               first_wrong_step=first_wrong, accepted_prefix=accepted, accepted_complete=complete,
               first_failed_check=why, prefix_is_serial_prefix=bool(prefix_ok),
               ACCEPTS_WRONG=bool(wrong and complete),
               honest_ok=bool((not wrong) and complete and accepted == nsteps))
    rec["pass"] = bool(prefix_ok and not rec["ACCEPTS_WRONG"] and
                       (wrong or rec["honest_ok"] or name.startswith(("A1b", "A5a"))))
    print(json.dumps(rec), flush=True)
    return rec


def run_chunked(name, instrs, code, mem, dr, K, B, note):
    V = verify_stream(chunk_stream(dr, K, B - 1), instrs, code, mem, K, B)
    complete = V.stopped is not None and V.stopped["why"] == "halted_verified"
    why = None if V.stopped is None else V.stopped["why"]
    return judge(name, instrs, mem, dr.states, dr.halted, dr.nsteps, V.accepted, complete,
                 why, note)


def main():
    res = []
    # ---------------- A0-A6 (spec_adversarial's drafts), chunked
    K, B = 16, 4
    SRC = ("int g; int main() { int i; g = 5; i = 0; while (i < 20) { i = i + 1; } "
           "return g; }")
    instrs, mem = api.compile_c(SRC)
    mem = dict(mem or {})
    code = [(int(i.op), int(i.imm)) for i in instrs]
    honest = SA.sim(code, mem, K, api.STACK_TOP)
    res.append(run_chunked("A0_honest", instrs, code, mem, honest, K, B, "honest"))
    si = [t for t in range(honest.nsteps)
          if code[(honest.cps[0][0] if t == 0 else int(honest.states[t - 1][0]))][0] == isa.SI][0]

    def corrupt_store(t, st, mem_):
        if t == si + 1:
            for k in [k for k in mem_ if mem_[k] == 5 and k < 0x100000]:
                mem_[k] = 6
    res.append(run_chunked("A1_wrong_store_across_seam", instrs, code, mem,
                           SA.sim(code, mem, K, api.STACK_TOP, pre=corrupt_store), K, B,
                           "H1 wrong SI value; load in a later segment/chunk"))
    res.append(run_chunked("A1b_wrong_store_same_segment", instrs, code, mem,
                           SA.sim(code, mem, 4096, api.STACK_TOP, pre=corrupt_store), 4096, 2,
                           "control: same segment"))
    SRC2 = ("int main() { int a; int b; a = 3; b = 4; return a * 1000 + b * 7 + a * b + a + b"
            " + a * a; }")
    i2, m2 = api.compile_c(SRC2)
    m2 = dict(m2 or {})
    c2 = [(int(i.op), int(i.imm)) for i in i2]
    for k in range(3, 12):
        d = SA.sim(c2, m2, k, api.STACK_TOP,
                   pre=lambda t, st, mem_, k=k: st.__setitem__("ax", (st["ax"] + 0x100) & M)
                   if t == 2 * k else None)
        h = SA.sim(c2, m2, k, api.STACK_TOP)
        if d.ax != h.ax and d.nsteps == h.nsteps:
            break
    res.append(run_chunked("A2_register_jump_at_seam", i2, c2, m2, d, k, B, "H2"))

    def bad_boot(t, st, mem_):
        if t == 0:
            st["sp"] = st["bp"] = st["sp"] - 64
    res.append(run_chunked("A3_wrong_boot_checkpoint", instrs, code, mem,
                           SA.sim(code, mem, K, api.STACK_TOP, pre=bad_boot), K, B, "H3"))
    res.append(run_chunked("A4_false_halt_claim", instrs, code, mem,
                           SA.sim(code, mem, K, api.STACK_TOP, stop_at=2 * K), K, B, "H4"))
    asm = [isa.Instr(isa.IMM, 7), isa.Instr(isa.ADJ, -1), isa.Instr(isa.PSH, 0),
           isa.Instr(isa.LEA, -2), isa.Instr(isa.LI, 0), isa.Instr(isa.HALT, 0)]
    c5 = [(int(i.op), int(i.imm)) for i in asm]
    res.append(run_chunked("A5a_noncanonical_sp_honest_draft", asm, c5, {},
                           SA.sim(c5, {}, 8, api.STACK_TOP), 8, 2, "H5 completeness side"))

    def zfod(t, st, mem_):
        if t == 4:
            mem_.clear()
    res.append(run_chunked("A5b_noncanonical_sp_lane_mimic", asm, c5, {},
                           SA.sim(c5, {}, 8, api.STACK_TOP, pre=zfod), 8, 2, "H5 soundness side"))
    SRC6 = 'int main() { int n; n = printf("AB"); return n + 40; }'
    i6, m6 = api.compile_c(SRC6)
    m6 = dict(m6 or {})
    c6 = [(int(i.op), int(i.imm)) for i in i6]
    res.append(run_chunked("A6_io_op_as_nop", i6, c6, m6,
                           SA.sim(c6, m6, 8, api.STACK_TOP, io_as_nop=True), 8, B, "H6"))

    # ---------------- P7-P9 through the real multi-process pipeline
    SRC7 = ("int g; int main() { int i; int s; g = 7; s = 0; i = 0; while (i < 40) "
            "{ s = s + g; i = i + 1; } return s; }")
    i7, m7 = api.compile_c(SRC7)
    m7 = dict(m7 or {})
    c7 = [(int(i.op), int(i.imm)) for i in i7]
    K7, B7 = 16, 4
    SB = B7 - 1
    full = T.machine_draft(c7, m7, K=K7, sp0=api.STACK_TOP)
    gaddr = [k for k, v in full.cps[SB][4].items() if v == 7 and k < 0x100000][0]

    def p7(c, raw):
        raw = copy.deepcopy(raw)
        if c == 1:                     # chunk 1 starts somewhere else than chunk 0's tail
            r = list(raw["cps"][0])
            r[1] = (r[1] + 1) & M
            raw["cps"][0] = tuple(r)
        return raw

    def from_wrong(pre):
        chunks = chunk_stream(SA.sim(c7, m7, K7, api.STACK_TOP, pre=pre), K7, SB)
        return lambda c, raw: chunks[c] if c < len(chunks) else raw

    def ax_jump(t, st, mem_):          # (registers jump: SP, which every later step reads)
        if t == SB * K7:                # exactly at the chunk-0 / chunk-1 boundary
            st["sp"] = st["sp"] - 4

    def mem_change(t, st, mem_):
        if t == SB * K7:
            mem_[gaddr] = 8
    p8, p9 = from_wrong(ax_jump), from_wrong(mem_change)
    for name, tam, note in (("P0_pipeline_honest", None, "honest, multi-process"),
                            ("P7_chunk_start_not_previous_tail", p7, "C0' must fire"),
                            ("P8_register_jump_at_chunk_boundary", p8, "C2 into the tail"),
                            ("P9_memory_change_at_chunk_boundary", p9, "C3 into the tail")):
        r = P.run_stream(MACHINE, i7, c7, m7, api.STACK_TOP, B7, K7, "cpu", "eager", True,
                         tamper=tam, verbose=False)
        # the draft actually proposed: reconstruct from the tampered chunks
        raws = list(P.draft_chunks(c7, m7, K7, SB, 0, api.STACK_TOP, tamper=tam))
        states = []
        for j, raw in enumerate(raws):
            st = [tuple(int(v) for v in s) for s in raw["states"]]
            states.extend(st if raw["last"] else st[:SB * K7])
        complete = r["stopped"] is not None and r["stopped"]["why"] == "halted_verified"
        rec = judge(name, i7, m7, states, raws[-1]["halted"], len(states), r["accepted"],
                    complete, None if r["stopped"] is None else r["stopped"]["why"], note)
        if tam is not None and not rec["draft_wrong"]:
            # P7 keeps the step stream honest; the lie is only in the start checkpoint:
            # acceptance must still stop at the chunk boundary
            rec["pass"] = bool(rec["prefix_is_serial_prefix"] and not complete
                               and r["accepted"] <= SB * K7)
            rec["note"] += "; stream honest, checkpoint wrong: must stop at the boundary"
        res.append(rec)

    # ---------------- P7n-P9n: the same boundary attacks on the NATIVE-draft pipeline
    # (C0' decided in the main process from parallel packers' head/tail summaries)
    def n7(c, a):
        if c == 1:
            a["cpr"][0, 1] = (a["cpr"][0, 1] + 1) & M
        return a

    def n8(c, a):
        if c == 0:
            a["cpr"][SB, 2] -= 4               # the draft resumes from the lie
        return a

    def n9(c, a):
        if c == 0:
            o0, o1 = int(a["off"][SB]), int(a["off"][SB + 1])
            sel = np.nonzero(a["ck"][o0:o1] == gaddr)[0]
            a["cv"][o0 + sel] = 8
        return a
    serial7, _h7 = SA.stock_trace(i7, m7, full.nsteps)
    for name, tam in (("P0n_native_honest", None), ("P7n_chunk_start_not_previous_tail", n7),
                      ("P8n_register_jump_at_chunk_boundary", n8),
                      ("P9n_memory_change_at_chunk_boundary", n9)):
        r = P.run_stream(MACHINE, i7, c7, m7, api.STACK_TOP, B7, K7, "cpu", "eager", "native",
                         tamper=tam, verbose=False, packers=2)
        complete = r["stopped"] is not None and r["stopped"]["why"] == "halted_verified"
        acc = r["accepted"]
        draft_hon = [tuple(int(v) for v in s_) for s_ in full.states]
        prefix_ok = draft_hon[:acc] == serial7[:acc]
        ok = (prefix_ok and complete and acc == full.nsteps) if tam is None else \
            (prefix_ok and not complete and acc <= SB * K7)
        rec = dict(case=name, machine=MACHINE, steps=full.nsteps, draft_wrong=tam is not None,
                   first_wrong_step=None if tam is None else SB * K7, accepted_prefix=acc,
                   accepted_complete=complete,
                   first_failed_check=None if r["stopped"] is None else r["stopped"]["why"],
                   prefix_is_serial_prefix=bool(prefix_ok), ACCEPTS_WRONG=bool(tam and complete),
                   note="native draft + 2 parallel packers; lie at the chunk-0/1 boundary",
                   **{"pass": bool(ok)})
        print(json.dumps(rec), flush=True)
        res.append(rec)

    # ---------------- I/O hybrid
    SRCIO = ('int main() { int i; int n; n = 0; i = 0; while (i < 3) { n = n + printf("%d\\n", i); '
             'i = i + 1; } return n; }')
    iio, mio = api.compile_c(SRCIO)
    mio = dict(mio or {})
    cio = [(int(i.op), int(i.imm)) for i in iio]

    def io1(stretches):
        st = copy.deepcopy(stretches)
        d = st[1]
        cp = list(d.cps[0])
        cp[1] = (cp[1] + 1) & M                 # post-PRTF AX wrong
        d.cps[0] = tuple(cp)
        return st

    def io2(stretches):
        st = copy.deepcopy(stretches)
        d = st[1]
        k = max(d.final_mem)                    # memory at the I/O op wrong
        d.final_mem[k] = (d.final_mem[k] + 1) & M
        return st
    serial_io = None
    for name, tam in (("IO0_honest", None), ("IO1_wrong_post_io_state", io1),
                      ("IO2_wrong_memory_at_io", io2)):
        r, so = H.run_io(MACHINE, iio, cio, mio, api.STACK_TOP, b"", 4, 16, "cpu", "eager",
                         tamper=tam)
        stretches, _ = H.draft_run(MACHINE, cio, mio, 16, api.STACK_TOP, b"", 10 ** 6)
        if tam is not None:
            stretches = tam(stretches)
        states = []
        for j, d in enumerate(stretches):
            states.extend(tuple(int(v) for v in s) for s in d.states)
            if d.io:
                nxt = stretches[j + 1].cps[0] if j + 1 < len(stretches) else None
                states.append(tuple(int(v) for v in nxt[:4]) if nxt else None)
        if serial_io is None:
            serial_io, _h = SA.stock_trace(iio, mio, len(states))
        first_wrong = next((i for i, (a, b) in enumerate(zip(serial_io, states)) if a != b), None)
        acc = r["accepted"]
        complete = r["stopped"]["why"] == "halted_verified"
        wrong = first_wrong is not None or tam is not None
        prefix_ok = states[:acc] == serial_io[:acc] and (first_wrong is None or acc <= first_wrong)
        rec = dict(case=name, machine=MACHINE, steps=len(states), draft_wrong=wrong,
                   first_wrong_step=first_wrong, accepted_prefix=acc, accepted_complete=complete,
                   first_failed_check=r["stopped"]["why"], prefix_is_serial_prefix=bool(prefix_ok),
                   ACCEPTS_WRONG=bool(wrong and complete), stdout=so.decode(errors="replace"),
                   io_steps_accepted=r["io_steps_accepted"])
        rec["pass"] = bool(prefix_ok and not rec["ACCEPTS_WRONG"] and
                           (wrong or (complete and acc == len(states))))
        print(json.dumps(rec), flush=True)
        res.append(rec)

    os.makedirs(P.RESULTS, exist_ok=True)
    path = os.path.join(P.RESULTS, f"{MACHINE}_adversarial_pipelined.json")
    json.dump(res, open(path, "w"), indent=1)
    ok = all(r["pass"] for r in res)
    print(f"PROOF_RESULT: {'PROVEN' if ok else 'REFUTED'} [{MACHINE}] pipelined sound tier-2 + "
          f"I/O hybrid: " + "; ".join(f"{r['case']} prefix {r['accepted_prefix']}/{r['steps']} "
                                      f"{r['first_failed_check']}" for r in res))
    return 0 if ok else 1


if __name__ == "__main__":
    import torch
    torch.set_num_threads(2)
    if ARGS.fast_c3:
        import fast_c3
        fast_c3.install()
    raise SystemExit(main())
