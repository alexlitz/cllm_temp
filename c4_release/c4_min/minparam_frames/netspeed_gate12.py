"""Gate for evaluator v12 (v11's kernels + the device-resident memory store) against v2.  *[draft -- AI-written,
pending review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.24

netspeed_gate11's gate unchanged in what it compares (every prediction == reference == v2; on v12 rows every recorded
lane bit-identical to v2, every proven-zero lane +0 in v2; every other row bit-identical; per-class coverage, zero
coverage fails) with V12Runner, and:
  * the caches after every chunk: the memory store's state is mapped to v2's cache state by htstore (every slot's
    entries -- the latest, the one before -- sorted by (hash, position): what c.pos / c.K / c.V read on an HTCache whose
    table is current) and compared byte for byte with v2's, as every other cache;
  * the store is current after every v12 chunk (the gate checks the table, not a stale LSM copy): the record notes the
    store's mode after each chunk and counts the chunks whose comparison read the table;
  * new controls, each run over the shard's programs until caught: a stale slot (one group's commit dropped per chunk),
    a wrong step tag (one store entry's position moved a step later), and the round-9 set (a byte-row cell removed, a
    memory-key cell removed from P, an IMM-class cell removed, a memory head pruned on LI, an overlay entry dropped, a
    stale committed-cache descriptor, a wrong draft token, a weight flip).

    python -m c4_min.minparam_frames.netspeed_gate12 --what both --shard 0/4 --dev cuda:1 --out x.json [--controls]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0" or os.environ.get("LLMVM_SIGNED_DIVMOD") != "1":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.minparam_frames.netspeed_gate12", *sys.argv[1:]],
              {**os.environ, "PYTHONHASHSEED": "0", "LLMVM_SIGNED_DIVMOD": "1"})
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "2")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hf_release/c4-vm-minflop"))
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np  # noqa: E402

from c4_min.minparam_frames import netspeed_gate8 as G8M  # noqa: E402
from c4_min.minparam_frames import netspeed_gate11 as G11  # noqa: E402


def run_one(G, G2, spec, P, seq, first, chunk, cov, tamper=None):
    """gate11.run_one, also noting per chunk whether the memory store's table was the state compared"""
    modes = []
    orig = G11.G9M.caches_state

    def caches_state(GG):
        if GG is G:
            modes.append(getattr(G._p11.memcache, "_mode", None))
        return orig(GG)
    G11.G9M.caches_state = caches_state
    try:
        p, ok, info = G11.run_one(G, G2, spec, P, seq, first, chunk, cov, tamper=tamper)
    finally:
        G11.G9M.caches_state = orig
    info["store_table_states"] = sum(1 for m in modes if m == "ht")
    info["v12_chunks"] = info.get("v11_chunks", 0)
    return p, ok, info


def control_list(G, spec, net):
    """the negative controls of this build: [(tag, how)] (also read by analysis/doom_netspeed/r13/precompile13.py)"""
    from c4_min.minparam_frames.core import Head
    from c4_min.minparam_frames.proofs import check_roles as CR
    P = G._p11
    imm = next(m for m in P.classes10 if m["name"] == "IMM")
    cells = {x.name: x for L in spec.sub for x in L if not isinstance(x, Head)}
    # (the IMM dispatch cell: writes the next AX -- lane AXN_lo on fp32 / mixed, AXN on fp64 -- and reads OPC_1)
    imm_cell = next(n for n in sorted(P.MT_step[imm["id"]]["incM"]) if n in cells
                    and ("AXN_lo" in CR.writes(cells[n]) or "AXN" in CR.writes(cells[n])) and "OPC_1" in CR.reads(cells[n]))
    li = next(m for m in P.classes10 if m["name"] == "LI")
    mem_head = next(n for n in sorted(P.MT_step[li["id"]]["incM"]) if n.startswith("memory"))
    sel = next(n for n in sorted(P.M_rows[6]["inc"]) if n.startswith("emit_select"))
    front = next(n for n in sorted(P.P_rows[31]["inc"]) if n in cells and not n.startswith(("role#", "distdet")))
    ctls = [("stale_store_slot", dict(ctl12=dict(stale=1))),
            ("wrong_step_tag", dict(ctl12=dict(tag=1))),
            ("overlay_entry_dropped", dict(env=dict(NS11_CTL_DROPOV="1"))),
            ("byte_row_cell_removed_M", dict(ctl=dict(dropcell=("M:6", sel)))),
            ("memory_key_cell_removed_P", dict(ctl=dict(dropcell=("P:31", front)))),
            ("imm_class_cell_removed", dict(ctl=dict(dropcell=("step:IMM", imm_cell)))),
            ("li_memory_head_pruned", dict(ctl=dict(drophead=("M:LI", 0, mem_head)))),
            ("stale_cache_descriptor", dict(env=dict(NS11_CTL_STALE=P.emis))),      # (fp32: emit#1983)
            ("wrong_draft_token", dict(tamper=True)),
            ("weight_flip_emission_value", dict(flip=True))]
    if getattr(G, "_v14", False):            # (round 12) the fetch value carried P -> M with its weight halved
        ctls.append(("fetch_carry_weight_halved", dict(ctl=dict(fc_bad=1))))
        ctls.append(("fetch_carry_imm_plus_one", dict(ctl=dict(fc_imm=1))))
    sinks = [x.name for L in spec.sub for x in L if not isinstance(x, Head) and x.kind == "sink"]
    if sinks:                                # (round 13, fp64 / mixed) the sink cell of the log-sink reciprocal
        dv = next(m for m in P.classes10 if m["name"] == "DIVMOD")
        assert sinks[0] in P.MT_step[dv["id"]]["incM"], "the sink cell is not evaluated on the DIVMOD class"
        ctls.append(("sink_cell_removed_divmod", dict(ctl=dict(dropcell=("step:DIVMOD", sinks[0])))))
        ctls.append(("sink_sum_left_to_right", dict(ctl=dict(sink_order="seq"))))
    plan = getattr(net, "plan", None)
    if plan is not None:                     # (round 13, mixed) a float32 cell of a CTRL class / of a byte row removed
        f32m = next((n for n in sorted(P.MT_step[imm["id"]]["incM"]) if plan.get(n) == "fp32" and cells[n].step), None)
        if f32m is not None:
            ctls.append(("fp32_part_cell_removed_imm", dict(ctl=dict(dropcell=("step:IMM", f32m)))))
        ctls.append(("fp32_part_round_constant_doubled", dict(ctl=dict(c32_bad=1))))
    only = os.environ.get("NS12_GATE_CTLS")
    if only:
        ctls = [c for c in ctls if c[0] in only.split(",")]
    return ctls


def controls(G, G2, spec, net, todo, chunk, RR, C, dev):
    P = G._p11
    ctls = control_list(G, spec, net)
    out = {}
    prog = [(n, c) for n, c in todo if not n.startswith("c88:")] + [(n, c) for n, c in todo if n.startswith("c88:")]
    for tag, how in ctls:
        caught, used, by = False, [], None
        for k, v in how.get("env", {}).items():
            os.environ[k] = v
        saved = None
        try:
            if "ctl" in how:
                G.ctl11 = how["ctl"]
            if "ctl12" in how:
                G.ctl12 = how["ctl12"]
            if how.get("flip"):
                hd = P.heads[P.emis][1]
                saved = hd["V4"].w.clone()
                hd["V4"].w.view(-1)[0] = hd["V4"].w.view(-1)[0] * 3.0
                G._mods11 = {}
                G._mods12 = {}
            for name, code in prog:
                if name.startswith("mic:"):
                    want, _ = G11.v2_stream(G2, [t - C.VBASE for t in C.build_prompt(code, fetch24=True)], C)
                else:
                    ref, want = RR.reference_tokens(code)
                    if ref["status"] != "halted":
                        continue
                    want = [t - C.VBASE for t in want]
                prompt = [t - C.VBASE for t in C.build_prompt(code, fetch24=True)]
                seq = prompt + want[:-1]
                tam = None
                if how.get("tamper"):
                    tam = len(prompt) + min(40, len(seq) - len(prompt) - 2)
                cov = dict(layout={}, opcode={})
                p, ok, info = run_one(G, G2, spec, P, seq, len(prompt), chunk, cov, tamper=tam)
                used.append(name)
                if tam is not None:
                    fed = np.asarray(seq, np.int64).copy()
                    fed[tam] = (fed[tam] + 1) % 256
                    if int(p[tam - 1]) != int(fed[tam]):
                        caught, by = True, f"prediction of row {tam - 1} != the fed (wrong) draft token"
                        break
                if not ok or not np.array_equal(p[len(prompt) - 1:], np.array(want)):
                    caught, by = True, "gate comparison: " + (info["diff"][0] if info["diff"] else "tokens")
                    break
                if info["safe_stream_chunks"] > 0:
                    caught, by = True, f"run-time premise ({info['safe_stream_chunks']} stream chunks re-run in safe mode)"
                    break
        finally:
            for k in how.get("env", {}):
                os.environ.pop(k, None)
            G.ctl11 = None
            G.ctl12 = None
            if saved is not None:
                P.heads[P.emis][1]["V4"].w.copy_(saved)
                G._mods11 = {}
                G._mods12 = {}
        out[tag] = dict(programs=used, n_programs=len(used), caught=caught, by=by)
        print("control", tag, out[tag], flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["fp32", "fp64", "mixed-plan"], default="fp32")
    ap.add_argument("--what", choices=["corpus", "battery", "both"], default="both")
    ap.add_argument("--n-battery", type=int, default=2)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--chunk", type=int, default=280)
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--controls", action="store_true")
    ap.add_argument("--controls-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ev", choices=["v12", "v13", "v14"], default="v12",
                    help="(round 11) v13: V13Runner (v12 + loop scheduling); (round 12) v14: V14Runner (kernel options)")
    a = ap.parse_args()
    from c4_min.minparam_frames import codec as C, run as RR
    from c4_min.minparam_frames.batch_u_check import get
    from c4_min.minparam_frames.doom_gpu import make_runner
    from c4_min.minparam_frames.gpu_frames12 import V12Runner
    from c4_min.minparam_frames.netspeed_gate import cases
    spec, net = get(a.kind, "doom")
    G2 = make_runner(net, a.dev, check=True, ev="v2")
    if a.ev == "v14":
        from c4_min.minparam_frames.gpu_frames14 import V14Runner
        from c4_min.minparam_frames import gen14
        G = V14Runner(net, dev=a.dev, evict=True, check=False)
        assert gen14.kopts(), "v14 gate: no kernel option is on"
    elif a.ev == "v13":
        from c4_min.minparam_frames.gpu_frames13 import V13Runner
        G = V13Runner(net, dev=a.dev, evict=True, check=False)
    else:
        G = V12Runner(net, dev=a.dev, evict=True, check=False)
    assert G._p11 is not None and G._v12on
    P = G._p11
    rep = dict(kind=a.kind, what=a.what, shard=a.shard, fingerprint=spec.fingerprint()[:16], dev=a.dev, chunk=a.chunk,
               msplit=G.msplit, ev=a.ev + (("+" + "+".join(__import__("c4_min.minparam_frames.gen14", fromlist=["x"]).kopts()))
                                           if a.ev == "v14" else "")
               + ("+retry" if os.environ.get("NS5_FORCE_RETRY") == "1" else "")
               + ("+poison" if os.environ.get("NS7_POISON") == "1" else ""), rows={})
    if a.out.exists():
        prev = json.loads(a.out.read_text())
        if all(prev.get(k) == rep[k] for k in ("kind", "what", "shard", "ev", "fingerprint", "msplit")):
            rep["rows"] = prev["rows"]
            rep["coverage"] = prev.get("coverage")
    cov = rep.get("coverage") or dict(layout={}, opcode={})
    t0 = time.time()
    todo = cases(a.what, a.shard, a.n_battery) + G11.char_micro()
    if a.only:
        todo = [x for x in todo if a.only in x[0]]
    if a.limit:
        todo = todo[:a.limit]
    for name, code in ([] if a.controls_only else todo):
        if name in rep["rows"]:
            continue
        prompt = [t - C.VBASE for t in C.build_prompt(code, fetch24=True)]
        extra = {}
        if name.startswith("mic:"):
            want, ax = G11.v2_stream(G2, prompt, C)
            extra = dict(reference="v2 greedy decode (no 0.5B reference for byte ops)", final_ax=ax,
                         final_ax_expected=G11.MICRO_AX.get(name), final_ax_ok=ax == G11.MICRO_AX.get(name))
        else:
            ref, want = RR.reference_tokens(code)
            if ref["status"] != "halted":
                rep["rows"][name] = dict(verdict="reference_" + ref["status"])
                continue
            want = [t - C.VBASE for t in want]
        seq = prompt + want[:-1]
        p, ok, info = run_one(G, G2, spec, P, seq, len(prompt), a.chunk, cov)
        info.update(extra)
        if extra and not extra["final_ax_ok"]:
            ok = False
            info["diff"].append(f"final AX {extra['final_ax']} != {extra['final_ax_expected']}")
        got = p[len(prompt) - 1:]
        row = dict(tokens=len(want), tokens_equal=bool(len(got) == len(want) and np.array_equal(got, np.array(want))),
                   v12_eq_v2=ok, **info)
        row["verdict"] = "pass" if (row["tokens_equal"] and ok) else "fail"
        rep["rows"][name] = row
        rep["coverage"] = cov
        print(name, json.dumps({k: v for k, v in row.items() if k != "diff"}), row["diff"][:2], flush=True)
        G8M._save(rep, a.out)
    retry = os.environ.get("NS5_FORCE_RETRY") == "1"
    need_layout = set(P.lay)
    need_opc = {m["name"] for m in P.classes10}
    zero_layout = sorted(need_layout - {k for k, v in cov["layout"].items() if v})
    zero_opc = sorted(need_opc - {k for k, v in cov["opcode"].items() if v})
    rep["coverage_zero"] = dict(layout=zero_layout, opcode=zero_opc)
    if a.controls:
        rep["controls"] = controls(G, G2, spec, net, todo, a.chunk, RR, C, a.dev)
    rep["seconds"] = round(time.time() - t0, 1)
    rep["stats"] = {k: v for k, v in G.stats.items() if isinstance(v, (int, float))}
    rep["store_stats"] = dict(P.memcache.stats_ht)
    rows = list(rep["rows"].values())
    keys = ("rows", "v11_rows", "v11_steps", "lanes_compared", "lanes_zero_checked", "other_rows_lanes", "cache_states",
            "v11_chunks", "safe_chunks", "store_table_states", "v9_rows_classified", "sink_order_values",
            "sink_order_values_differing_in_v2")
    tot = {k: sum(r.get(k, 0) for r in rows) for k in keys}
    rep["totals"] = tot
    G8M._save(rep, a.out)
    n_ok = sum(r.get("verdict") == "pass" for r in rows)
    bad = [k for k, r in rep["rows"].items() if r.get("verdict") != "pass"]
    ctl_ok = all(v.get("caught") for v in rep.get("controls", {}).values())
    cov_ok = retry or a.controls_only or (not zero_layout and not zero_opc)
    store_ok = retry or a.controls_only or tot["store_table_states"] > 0
    line = (f"{rep['ev']} evaluator (store; M split {G.msplit}), {a.kind} {spec.fingerprint()[:8]} ({a.what} shard {a.shard}, {a.dev}"
            f"{', every chunk re-run in safe mode' if retry else ''}): {n_ok}/{len(rows)} programs, {tot['rows']} rows "
            f"({tot['v11_rows']} through v12's kernels, {tot['v11_steps']} steps, {tot['v11_chunks']} v12 chunks, "
            f"{tot['safe_chunks']} re-run in safe mode): every prediction == reference == v2; {tot['lanes_compared']} "
            f"recorded (row, lane) values bit-identical to v2; {tot['lanes_zero_checked']} proven-zero values exactly +0 in "
            f"v2; {tot['other_rows_lanes']} values of non-v12 rows bit-identical; {tot['cache_states']} cache states == "
            f"v2's ({tot['store_table_states']} read from the store's table); coverage: layout classes "
            f"{len(need_layout) - len(zero_layout)}/{len(need_layout)}, opcode classes {len(need_opc) - len(zero_opc)}/"
            f"{len(need_opc)} {json.dumps(cov['opcode'], sort_keys=True)}; store {json.dumps(rep['store_stats'])}"
            + ("" if a.kind == "fp32" else f"; non-kernel chunks on v9's fast path ({tot['v9_rows_classified']} role- / "
               f"class-specialised rows compared on their live lanes); sink-order lanes of single-step-row chunks: "
               f"{tot['sink_order_values']} values referenced to v2 with a multi-step chunk "
               f"({tot['sink_order_values_differing_in_v2']} of them differ between v2's two chunkings)")
            + ("" if not a.controls else f"; negative controls caught: {ctl_ok}"))
    ok = not bad and ctl_ok and cov_ok and store_ok
    print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ") + line + (f"; failing {bad[:5]}" if bad else "")
          + ("" if cov_ok else f"; ZERO COVERAGE {zero_layout} {zero_opc}") + ("" if store_ok else "; STORE NEVER COMPARED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
