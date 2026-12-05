#!/usr/bin/env python3
"""Negative controls for chain_verify.py: wrong drafts must stop acceptance at a correct
prefix with the predicted check; the honest draft must be accepted to a verified HALT.

Workload: the L1 one-liner compile (C0 compiling `return 6*7`) on fp64 or fp32, with a
small lane budget (B=4, K=64) so that windows split, pieces end at I/O ops, and seams
occur every few hundred steps.  The serial truth for the prefix check is the plain draft
of the same run (tier2_core.machine_draft, untampered), whose agreement with the shipped
machine is itself what the honest run verifies.

    python3 analysis/selfhost_levels/negative_controls.py --machine fp64
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chain_verify as CV  # noqa: E402
import levels as L  # noqa: E402


def tamper_regs(w0, at):
    def t(w, j, dr):
        if w == w0 and j == 0 and dr.nsteps > at:
            dr.states = dr.states.copy()
            dr.states[at, 1] ^= 1                       # AX lie at one step
        return dr
    return t


def tamper_tail_mem(w0):
    def t(w, j, dr):
        if w == w0 and len(dr.cps) >= 2 and not dr.io and not dr.halted:
            pc, ax, sp, bp, m = dr.cps[-1]
            m = dict(m)
            a = max(m) if m else 0x10000
            m[a] = (m.get(a, 0) + 1) & 0xFFFFFFFF       # memory lie in the tail checkpoint
            dr.cps = list(dr.cps[:-1]) + [(pc, ax, sp, bp, m)]
        return dr
    return t


def tamper_final_mem_at_io(w0):
    def t(w, j, dr):
        if w >= w0 and dr.io and not getattr(t, "done", False):
            m = dict(dr.final_mem)
            a = max(m) if m else 0x10000
            m[a] = (m.get(a, 0) + 7) & 0xFFFFFFFF       # memory lie at an I/O op
            dr.final_mem = m
            t.done = True
        return dr
    return t


def tamper_start(w0):
    def t(w, j, dr):
        if w == w0 and j == 0 and dr.cps:
            pc, ax, sp, bp, m = dr.cps[0]
            dr.cps = [(pc, ax ^ 4, sp, bp, m)] + list(dr.cps[1:])   # wrong start checkpoint
        return dr
    return t


def tamper_halt(w0):
    def t(w, j, dr):
        if w == w0 and j == 0 and dr.nsteps > 3 and not dr.io:
            dr.halted = True                            # false halt claim
        return dr
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", default="fp64", choices=["fp64", "fp32"])
    ap.add_argument("--B", type=int, default=4)
    ap.add_argument("--K", type=int, default=64)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(2)
    api, C = L.pkg(a.machine)
    cw, cd, _ = L.load_seed(argparse.Namespace(machine=a.machine))
    code_i, mem = api._load_words(cw, cd, ["cc"])
    code = [(int(i.op), int(i.imm)) for i in code_i]
    stdin = L.SRCS["oneliner"][0].encode()
    cases = [("honest", None, "halted_verified"),
             ("A1_register_lie", tamper_regs(3, 17), "C1_step_regs"),
             ("A2_tail_checkpoint_memory_lie", tamper_tail_mem(2), "C3_seam_mem"),
             ("A3_memory_lie_at_io", tamper_final_mem_at_io(1), "C3_end_memory_at_io"),
             ("A4_wrong_start_checkpoint", tamper_start(4), "C0prime_start_state"),
             ("A5_false_halt", tamper_halt(2), "C5_halt")]
    out, ok = [], True
    honest_acc = None
    for name, tam, want in cases:
        cv = CV.ChainVerifier(a.machine, code_i, code, a.B, a.K, "cpu", "eager",
                              log=lambda s: None)
        res, so = cv.run(mem, api.STACK_TOP, stdin, tamper=tam, progress_every=1e9)
        why = (res["stopped"] or {}).get("why")
        if name == "honest":
            honest_acc = res["accepted"]
            words, data, _ = L.parse_listing(so)
            hw, _hd = C.compile_c(L.SRCS["oneliner"][0], link_stdlib=False)
            good = why == want and [w & 0xFFFFFFFF for w in words] == [int(x) & 0xFFFFFFFF for x in hw]
        else:
            good = why == want and res["accepted"] < honest_acc
        ok &= good
        rec = dict(case=name, stopped=res["stopped"], accepted=res["accepted"],
                   expected_check=want, pass_=good)
        print(json.dumps(rec), flush=True)
        out.append(rec)
    os.makedirs(L.RESULTS, exist_ok=True)
    json.dump(out, open(os.path.join(L.RESULTS, f"{a.machine}_negative_controls.json"), "w"), indent=1)
    print(f"PROOF_RESULT: {'PROVEN' if ok else 'REFUTED'} chain_verify negative controls "
          f"[{a.machine}]: honest accepted {honest_acc} steps to a verified HALT; "
          + ", ".join(f"{r['case']} -> {r['stopped'] and r['stopped'].get('why')} at {r['accepted']}"
                      for r in out[1:]))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
