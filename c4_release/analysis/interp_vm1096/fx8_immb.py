#!/usr/bin/env python3
"""W-1096 FX-8 — the IMM-B disposition follow-up: precise corpus
characterization + 1096-verdict impact + the fix SPEC (wave FX-8, item 1).

Subject: the retired golden c4-VM (branch hf-release-consolidated @ dc59f9d6,
default build, state_dict sha256 1c04c3fd... — same anchor as tranche 1 /
phase 1; see docs/INTERP_VM1096_PROOF.md §0).  ANALYSIS-ONLY: no weight
change, no build-path modification (read-only wave per the IMM-B disposition).

What this closes (the three FX-8 item-1 questions):

  FX8-a  THE FULL 11-INSTRUCTION TABLE.  Phase 1's corpus scan counted 11
         instrs with imm >= 0x1000 but sampled only 8; enumerate ALL of them
         with their program ids, expected values, and compiled shapes.
  FX8-b  THE EXECUTION TRACE.  For each affected program: the DraftVM op
         sequence, which steps are AX-PRODUCING vs AX-CARRIED, and where the
         production runner's neural-authoritative EARLY EXIT fires
         (batched_pure_neural._dispatch_pure_neural: next-op-EXIT -> the exit
         code is the CURRENT step's emitted AX, no further frame generated).
  FX8-c  THE STEP DIFFERENTIAL (the W-1096 instrument that found IMM-B,
         P1-f's witness battery): REAL vs DSL interpreter vs DraftVM oracle on
         the compiled corpus programs — real_vs_interp expected 0
         (wiring-faithful), real_vs_oracle expected exactly the carried byte-1
         class at the post-IMM step.
  FX8-d  THE PRODUCTION VERDICTS (P1-g's criterion): the validated CPU
         FaithfulAutoregressiveRunner, criterion full_trace, on all 11
         programs — do the 1096-suite verdicts depend on the truncated
         re-emitted AX byte-1?
  FX8-e  THE FIX SPEC (static record; for a future weight-rebake wave).

Read-only, CPU-only, OMP=2, PYTHONHASHSEED=0, RSS < 6 GB.
"""

from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import time

GOLDEN_ROOT = os.environ.get("VM1096_GOLDEN_ROOT", "/tmp/vm1096_golden")
sys.path.insert(0, os.path.join(GOLDEN_ROOT, "c4_release"))
sys.path.insert(0, GOLDEN_ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("C4_SKIP_DIM_INTEGRITY", "1")
os.environ.setdefault("C4_SKIP_GATE_CHECK", "1")
os.environ.setdefault("C4_TEST_SPEC_K", "0")
os.environ.setdefault("C4_SMOKE_SPEC_K", "0")

import contextlib  # noqa: E402
import io  # noqa: E402
import warnings  # noqa: E402

warnings.filterwarnings("ignore")

import proof_tranche1 as t1  # noqa: E402  (the tranche-1 machinery)

RESULTS_DIR = os.path.join(HERE, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

GOLDEN_SHA = "1c04c3fd58f4c814ecf20811298d6b5f682dfcd7b3ca971a3da400fd18339d01"
GOLDEN_BRANCH = "hf-release-consolidated"
GOLDEN_TIP_EXPECTED = "dc59f9d610b62cf4d155f2590b2867ee458686dc"

_report: dict = {"lemmas": {}, "failures": []}


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024


def flush_report():
    out = os.path.join(RESULTS_DIR, "fx8_immb.json")
    with open(out, "w") as f:
        json.dump(_report, f, indent=1)


# ---------------------------------------------------------------------------
# FX8-a: the full corpus table (every instr with imm >= 0x1000)
# ---------------------------------------------------------------------------

def corpus_immb_table():
    """Enumerate ALL 1096-corpus instructions with imm >= 0x1000 (the IMM-B
    reachable class: byte-1 high nibble nonzero), with program ids/shapes."""
    from src.compiler import compile_c
    from tests.test_suite_1000 import generate_test_programs

    rows = []
    tests = generate_test_programs()
    for idx, (source, expected, desc) in enumerate(tests):
        try:
            code, data = compile_c(source, link_stdlib=True)
        except Exception:
            continue
        for i, instr in enumerate(code):
            op = instr & 0xFF
            imm = instr >> 8
            if imm >= 0x1000:
                rows.append({
                    "id": idx,
                    "desc": desc,
                    "source": source,
                    "expected": expected,
                    "instr_idx": i,
                    "op_byte": op,
                    "op_name": "IMM" if op == t1.opval("IMM") else str(op),
                    "imm": imm,
                    "imm_hex": f"0x{imm:04X}",
                    "byte1": (imm >> 8) & 0xFF,
                    "byte1_truncated_to": ((imm >> 8) & 0x0F),
                    "n_instrs": len(code),
                    "bytecode": [f"{c:#x}" for c in code],
                    "data": list(data),
                })
    stats = {
        "n_rows": len(rows),
        "all_op_imm": all(r["op_name"] == "IMM" for r in rows),
        "all_expected_equals_imm": all(r["expected"] == r["imm"] for r in rows),
        "all_two_instr_imm_exit": all(
            r["n_instrs"] == 2 and r["instr_idx"] == 0
            and int(r["bytecode"][1], 16) & 0xFF == t1.opval("EXIT")
            for r in rows),
        "n_distinct_programs": len({r["id"] for r in rows}),
        "max_imm": max(r["imm"] for r in rows),
        "ids": sorted({r["id"] for r in rows}),
    }
    _report["lemmas"]["FX8a_corpus_table"] = {"rows": rows, "stats": stats}
    print(f"[FX8-a] {stats['n_rows']} instrs >= 0x1000 over "
          f"{stats['n_distinct_programs']} programs; all IMM: "
          f"{stats['all_op_imm']}; all expected==imm: "
          f"{stats['all_expected_equals_imm']}; all 2-instr IMM;EXIT shape: "
          f"{stats['all_two_instr_imm_exit']}; max imm {stats['max_imm']}")
    for r in rows:
        print(f"       id={r['id']:4d} {r['desc'][:30]:32s} imm={r['imm']:5d} "
              f"byte1 {r['byte1']:#04x} -> {r['byte1_truncated_to']:#04x}")
    return rows


# ---------------------------------------------------------------------------
# FX8-b: the execution trace (producing vs carried steps; the early-exit window)
# ---------------------------------------------------------------------------

def trace_program(row):
    """DraftVM replay of one affected corpus program: per step, the executing
    op, AX before/after, and the classification (producing = op rewrites AX,
    carried = AX merely re-emitted).  Plus the early-exit annotation: the
    production runner halts at a step's STEP_END when the NEXT op is EXIT,
    reading the exit code from the CURRENT (already emitted) frame."""
    from neural_vm.speculative import DraftVM

    OPNAME = {t1.opval(n): n for n in (
        "LEA", "IMM", "JMP", "JSR", "BZ", "BNZ", "ENT", "ADJ", "LEV", "LI",
        "LC", "SI", "SC", "PSH", "OR", "XOR", "AND", "EQ", "NE", "LT", "GT",
        "LE", "GE", "SHL", "SHR", "ADD", "SUB", "MUL", "DIV", "MOD", "NOP",
        "EXIT")}
    bytecode = [int(h, 16) for h in row["bytecode"]]
    vm = DraftVM(list(bytecode))
    vm.load_data(bytes(row["data"]))
    steps = []
    n = 0
    while not vm.halted and n < 40:
        op = bytecode[vm.idx] & 0xFF if vm.idx < len(bytecode) else -1
        opn = OPNAME.get(op, str(op))
        ax_before = vm.ax
        pc_before = vm.pc
        if not vm.step():
            break
        steps.append({
            "step": n, "op": opn, "pc_before": pc_before,
            "ax_before": ax_before & 0xFFFFFFFF,
            "ax_after": vm.ax & 0xFFFFFFFF,
            "produces_ax": opn in ("IMM", "LEA", "LI", "LC", "ADD", "SUB",
                                   "MUL", "DIV", "MOD", "OR", "XOR", "AND",
                                   "EQ", "NE", "LT", "GT", "LE", "GE", "SHL",
                                   "SHR", "LEV", "JSR"),
            "halts": vm.halted,
        })
        n += 1
    exit_code = vm.ax & 0xFFFFFFFF
    # the early-exit window: _dispatch_pure_neural fires at the STEP_END of
    # step k when the model's emitted PC for step k points at an EXIT
    # instruction; the exit code is step k's OWN emitted AX (a producing step
    # here). Locate it from the DraftVM pc progression recorded per step.
    early_exit_step = None
    for k, s in enumerate(steps):
        next_pc = steps[k + 1]["pc_before"] if k + 1 < len(steps) else None
        if next_pc is not None:
            nidx = next_pc // 8
            if 0 <= nidx < len(bytecode) and \
                    (bytecode[nidx] & 0xFF) == t1.opval("EXIT"):
                early_exit_step = k
                break
    res = {
        "id": row["id"], "desc": row["desc"], "steps": steps,
        "draftvm_exit_code": exit_code, "expected": row["expected"],
        "n_steps": len(steps),
        "carried_steps_after_ge_0x1000_ax": [
            s["step"] for s in steps
            if not s["produces_ax"]
            and max(s["ax_before"], s["ax_after"]) >= 0x1000
            and ((s["ax_before"] >> 12) & 0xF) != 0],
        "early_exit_step": early_exit_step,
        "early_exit_emits_exit_frame": False,
        "note": ("production halts at the STEP_END of early_exit_step; the "
                 "EXIT frame (the first CARRIED re-emission of the >= 0x1000 "
                 "AX) is NEVER generated by the production runner"),
    }
    return res


def corpus_traces(rows):
    out = [trace_program(r) for r in rows]
    summary = {
        "all_two_step": all(t["n_steps"] == 2 for t in out),
        "all_step0_imm_producing": all(
            t["steps"][0]["op"] == "IMM" and t["steps"][0]["produces_ax"]
            for t in out),
        "all_step1_exit_carried": all(
            t["steps"][1]["op"] == "EXIT" and not t["steps"][1]["produces_ax"]
            for t in out),
        "all_early_exit_at_step0": all(
            t["early_exit_step"] == 0 for t in out),
        "all_draftvm_exit_equals_imm": all(
            t["draftvm_exit_code"] == t["expected"] for t in out),
    }
    _report["lemmas"]["FX8b_trace"] = {"traces": out, "summary": summary}
    print(f"[FX8-b] 2-step IMM;EXIT everywhere: {summary['all_two_step']}; "
          f"early-exit at step 0 everywhere: "
          f"{summary['all_early_exit_at_step0']}; oracle exit==imm: "
          f"{summary['all_draftvm_exit_equals_imm']}")
    for t in out[:3]:
        print(f"       id={t['id']}: " + " ".join(
            f"{s['op']}(ax={s['ax_after']:#x})"
            + ("[producing]" if s["produces_ax"] else "[carried]")
            for s in t["steps"]))
    return out


# ---------------------------------------------------------------------------
# FX8-c: the step differential on the compiled corpus programs
# ---------------------------------------------------------------------------

def step_differential_battery(rows):
    progs = [{"name": f"immb_corpus_{r['id']}_{r['desc'].split(':')[0]}",
              "bytecode": [int(h, 16) for h in r["bytecode"]],
              "data": bytes(r["data"])} for r in rows]
    res = t1.step_differential(model, progs)
    # aggregate: every mismatch should be the carried byte-1 class
    cls = 0
    other = []
    for r in res:
        for m in r["real_vs_oracle_pcax_mismatch_sample"]:
            if m["slice_offset"] == 7:
                cls += 1
            else:
                other.append({**m, "prog": r["name"]})
    agg = {
        "n_programs": len(res),
        "real_vs_interp_total": sum(
            r["real_vs_interp_mismatch"] for r in res),
        "n_byte1_mismatches_sampled": cls,
        "other_class_mismatches": other,
        "wiring_faithful_everywhere": all(
            r["real_vs_interp_mismatch"] == 0 for r in res),
    }
    _report["lemmas"]["FX8c_step_differential"] = {"programs": res,
                                                   "aggregate": agg}
    print(f"[FX8-c] real-vs-interp mismatches total "
          f"{agg['real_vs_interp_total']} (wiring-faithful: "
          f"{agg['wiring_faithful_everywhere']}); sampled real-vs-oracle "
          f"mismatches: {cls} byte-1 class + {len(other)} other")
    return res


# ---------------------------------------------------------------------------
# FX8-d: production full_trace verdicts (the 1096-suite criterion)
# ---------------------------------------------------------------------------

def production_verdicts(rows):
    from neural_vm.speculative import DraftVM
    from neural_vm.verification.faithful_autoregressive import (
        FaithfulAutoregressiveRunner,
    )

    def oracle_steps(bytecode, data=b""):
        vm = DraftVM(list(bytecode))
        vm.load_data(data)
        n = 0
        while not vm.halted and n < 400:
            if not vm.step():
                break
            n += 1
        return n

    battery = []
    for r in rows:
        bc = [int(h, 16) for h in r["bytecode"]]
        battery.append((f"id{r['id']}_{r['desc'].split(':')[0]}", bc,
                        bytes(r["data"]), r["expected"]))
    runner = FaithfulAutoregressiveRunner(model=model, layout=layout,
                                          disk_cache=False)
    codes = [bc for _n, bc, _d, _e in battery]
    datas = [d for _n, _bc, d, _e in battery]
    steps = [oracle_steps(bc, d) for _n, bc, d, _e in battery]
    verdicts = runner.run_batch_fail_fast(
        codes, data_list=datas, expected_steps_list=steps,
        max_steps=None, criterion="full_trace",
    )
    out = []
    for (name, _bc, _d, expected), v in zip(battery, verdicts):
        exit_code = v.get("decoded_exit", v.get("exit_code"))
        exit_code = exit_code & 0xFFFFFFFF if isinstance(exit_code, int) \
            else exit_code
        row = {
            "name": name,
            "expected": expected,
            "status": v.get("status"),
            "divergence_step": v.get("divergence_step"),
            "steps": v.get("steps"),
            "got_pc": v.get("got_pc"),
            "got_ax": v.get("got_ax"),
            "decoded_exit": exit_code,
            "exit_matches_expected": exit_code == (expected & 0xFFFFFFFF),
        }
        out.append(row)
        print(f"[FX8-d] {name:34s} -> {row['status']}  exit="
              f"{row['decoded_exit']} (expected {expected})  "
              f"divergence_step={row['divergence_step']}")
    summary = {
        "n": len(out),
        "n_pass": sum(1 for r in out if r["status"] == "pass"),
        "n_exit_matches_expected": sum(
            1 for r in out if r["exit_matches_expected"]),
        "any_divergence_step_not_none": [
            r["name"] for r in out
            if r["divergence_step"] is not None],
        "verdict": (
            "UNAFFECTED: every affected corpus program passes the production "
            "criterion with the expected exit code — the neural-authoritative "
            "early exit (next-op EXIT) reads the exit code from the IMM "
            "PRODUCING step's own frame, so the truncated carried re-emission "
            "is never entered"
        ) if all(r["status"] == "pass" and r["exit_matches_expected"]
                 for r in out) else "AFFECTED (see rows)",
    }
    _report["lemmas"]["FX8d_production_verdicts"] = {"rows": out,
                                                     "summary": summary}
    print(f"[FX8-d] {summary['n_pass']}/{summary['n']} pass; "
          f"{summary['n_exit_matches_expected']}/{summary['n']} exit==expected")
    return out


# ---------------------------------------------------------------------------
# FX8-e: the fix SPEC (static record)
# ---------------------------------------------------------------------------

FIX_SPEC = {
    "id": "IMM-B",
    "class": "AX register RE-EMISSION truncates byte-1's high nibble (and "
             "bytes 2-3 to 0) on carried steps for AX >= 0x1000",
    "mechanism": (
        "The byte-1 cross-step carry is a 16-VALUE one-hot, not a byte: "
        "the L13 carry head (cross_step_carry(_AX_BYTE1_CARRY_SPEC), "
        "l11_ops.py) V-copies the previous step's H1/H2/H3 one-hot bands "
        "(7 cells each) into H{1,2,3}_PREV_STEP; the band map "
        "(_ax_byte1_dump_band_for_value, model_ops.py) encodes ONLY v in "
        "0..15 (H1+(v+2) / H2+(v-5) / H3+(v-12)) — the value range was "
        "sized to 'the whole add/sub corpus, whose high byte is 0..7'. The "
        "L25 ax_byte1_dump_repopulate FFN copies H*_PREV_STEP -> "
        "H*_DUMP_OUT on carried rows (band-passed by the "
        "AX_CARRY_OVERFLOW kill), and the L25 b1_to_output decode writes "
        "OUTPUT_LO+(v&0xF) + OUTPUT_HI+(v>>4) — for v <= 15 that is always "
        "OUTPUT_HI+0, i.e. byte-1 re-emits with its high nibble dropped "
        "(0x27 -> 0x07). Carried bytes 2-3 route through the "
        "ax_hibyte_clear_allstep zero-default and re-emit 0 regardless of "
        "the true value. The PRODUCING step is unaffected: its byte-1 "
        "emission comes from the op's own OUTPUT nibble write (for IMM, "
        "the L9 immediate decode off the FETCH tape bytes), which is "
        "full-precision — hence witness immB_corpus_max_9999 step 0 has "
        "zero mismatches and steps >= 1 diverge."
    ),
    "corpus_characterization": (
        "All 11 corpus instructions with imm >= 0x1000 are IMM, each the "
        "whole program body of a 2-instruction 'int main() { return val; }' "
        "shape: [IMM val; EXIT], ids 1025, 1032, 1034, 1036, 1037, 1038, "
        "1040, 1042, 1043, 1044, 1045 (edge_9999 + 10 edge_literal_*), "
        "val in [5172, 9999], byte-1 in [0x14, 0x27]."
    ),
    "verdict_impact": (
        "NONE on the 1096 suite (empirically FX8-d): the production runner "
        "halts at the IMM step's STEP_END via the neural-authoritative "
        "early exit (batched_pure_neural._dispatch_pure_neural: the "
        "model-emitted PC points at the next-op EXIT -> exit_code = the "
        "CURRENT step's emitted AX = the producing step's correct emission; "
        "no EXIT frame is generated), and full_trace's per-step compare "
        "only sees the completed producing step. The truncated class IS "
        "visible on the teacher-forced oracle tape (FX8-c: exactly the "
        "carried byte-1, slice_offset 7, at the EXIT step) — the oracle-"
        "arbitrated differential diverges even though every suite verdict "
        "passes."
    ),
    "spec_for_rebake": [
        "Widen the cross-step byte-1 carry from the 16-value H-band one-hot "
        "to the FULL byte by carrying the previous byte-1 predictor row's "
        "OUTPUT nibbles instead (they are the canonical full-precision "
        "representation the producing step already writes):",
        "1. CARRY HEAD (L13, extend _AX_BYTE1_CARRY_SPEC): add V/O slots "
        "copying the previous step's byte-1-row OUTPUT_LO+0..15 and "
        "OUTPUT_HI+0..15 (32 cells) into two new declarative PREV_STEP "
        "bands (e.g. OB1_LO_PREV_STEP / OB1_HI_PREV_STEP, width 16 each), "
        "mirroring the existing multi-band V-copy blocks at V slots "
        "10/17/24 (add at 31/47). Register the bands via "
        "register_residual_band (auto-widen handles d_model).",
        "2. DUMP FFN (L25, after ax_byte1_dump_repopulate, beside "
        "b1_to_output): 32 nibble relay rules — OB1_LO_PREV_STEP+j -> "
        "OUTPUT_LO+j and OB1_HI_PREV_STEP+j -> OUTPUT_HI+j (j in 0..15), "
        "each with the SAME gate signature as b1_to_output_v{v} (IS_BYTE + "
        "ADDR_B1_HI+8 AX-register + ADDR_B0_LO+5 byte-1 row + the lit "
        "one-hot as the hard discriminator + the 7 marker blockers + the "
        "AX_CARRY_OVERFLOW kill), threshold above the signature-only sum. "
        "This generalizes _b1_to_output_rules from 16 to 256 values with "
        "32 units instead of a 256-row table (the writes are already "
        "nibble-shaped).",
        "3. The existing 16 b1_to_output_v{v} rules become redundant for "
        "the sub-0x100 path once (2) covers it — retire them in the same "
        "rebake rather than stacking (single-wave coordinated sweep).",
        "4. BYTES 2-3 (optional second wave): the same class re-emits "
        "carried bytes 2-3 as 0 (ax_hibyte_clear_allstep zero-default). A "
        "full fix carries OB2/OB3 the same way; the IMM corpus class "
        "(max 9999 < 0x10000) does not need it — scope it separately.",
        "5. NOT off-golden: the change adds L13 head slots + L25 FFN units "
        "+ residual bands -> new state_dict hash. It must go through the "
        "fix-fleet process (flag-gated first, tools/lint_cross_op_ffn.py "
        "for the shared OUTPUT band, tools/flag_regression_gate.py, golden "
        "re-pin, full-1096 re-sweep). The AX_CARRY band-pass kill units "
        "gating the dump must be re-probed at the widened value domain "
        "(the SHL/JMP/LEV over-fire margins were measured on the 0..15 "
        "carry band).",
    ],
    "expected_effect_on_suite": (
        "Zero verdict flips on the current corpus (FX8-d: the 11 affected "
        "programs already pass); the fix closes the oracle-arbitrated "
        "differential class (hand-written programs that carry a >= 0x1000 "
        "AX across steps — e.g. any IMM val >= 0x1000 followed by a NOP "
        "before consumption, the immB_* witness family)."
    ),
}


def record_fix_spec():
    _report["lemmas"]["FX8e_fix_spec"] = FIX_SPEC
    print("[FX8-e] fix spec recorded (analysis-only; no weight change)")
    return FIX_SPEC


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

model = None
layout = None


def main():
    global model, layout
    t0 = time.time()
    repo = subprocess.run(
        ["git", "-C", os.path.abspath(os.path.join(HERE, "..", "..", "..")),
         "rev-parse", GOLDEN_BRANCH],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    _report["golden_provenance"] = {
        "branch": GOLDEN_BRANCH, "tip_sha": repo,
        "tip_matches_phase1_pin": repo == GOLDEN_TIP_EXPECTED,
        "extraction_root": os.path.abspath(
            os.path.join(GOLDEN_ROOT, "c4_release")),
    }
    print(f"[FX8-0] golden tip {repo[:8]} "
          f"(pin match: {repo == GOLDEN_TIP_EXPECTED})")
    model, layout = t1.anchor()
    ok = t1._report.get("subject", {}).get("hash_matches_golden", False)
    _report["subject"] = t1._report.get("subject", {})
    if repo != GOLDEN_TIP_EXPECTED or not ok:
        _report["failures"].append(
            {"kind": "anchor", "tip_ok": repo == GOLDEN_TIP_EXPECTED,
             "hash_ok": ok})
    flush_report()

    rows = corpus_immb_table()
    flush_report()
    corpus_traces(rows)
    flush_report()
    step_differential_battery(rows)
    flush_report()
    production_verdicts(rows)
    flush_report()
    record_fix_spec()
    _report["wall_s"] = round(time.time() - t0, 1)
    _report["peak_rss_gb"] = round(rss_gb(), 2)
    flush_report()
    print(f"\nwrote {os.path.join(RESULTS_DIR, 'fx8_immb.json')}  "
          f"wall={_report['wall_s']}s rss={_report['peak_rss_gb']}GB")


if __name__ == "__main__":
    main()
