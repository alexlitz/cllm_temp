"""Gate for evaluator v11 (one thread per VM step, gen11's P / M / T kernels) against v2.  *[draft -- AI-written,
pending review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.23

Per program (corpus88 / battery / micro, the Doom variant build), the prompt and the reference stream teacher-forced
through v2 and through v11 with the chunk boundaries [0, len(prompt), len(prompt) + chunk, ...] (the prompt its own
chunk, so every stream chunk runs v11's kernels -- round 8's lesson).  v11 runs its INSTRUMENTED build: every kernel
writes, per row, every lane whose final value it holds (P: RECP, M and T: RECM; NaN elsewhere).  Pass =
  * every v11 prediction == the reference token == v2's;
  * v11 rows: every recorded lane (RECP and RECM separately) bit-identical to v2's final residual; every lane proven
    zero on the row's class (check_roles' zero lanes; step rows: END's) exactly +0 in v2; the class's role lanes in v2
    exactly the one-hot M / T use as literals;
  * every other row (the prompt chunk; a chunk re-run in safe mode): every lane bit-identical to v2;
  * the caches' canonical entries == v2's after every chunk;
  * COVERAGE: rows of every layout class (34 byte roles + the step row) and steps of every v11 opcode class (GENERIC
    excepted) ran through v11's kernels in this shard -- zero coverage of a class fails the gate.
Lanes v11 does not record are covered by proofs/check_v11.py (S5: nothing on the row reads them).  NS7_POISON=1: the
carry / HALT / overlay buffers NaN-filled before every chunk.  Negative controls (--controls; each over the shard's
programs until caught or the programs are exhausted): a byte-row cell removed (M), a front cell removed (P), an
opcode-class cell removed (IMM step), a memory head pruned (LI step), an overlay entry dropped, a stale committed-cache
descriptor, a wrong draft token, a weight flip (every kernel rebuilt).

    python -m c4_min.minparam_frames.netspeed_gate11 --what both --shard 0/4 --dev cuda:1 --out x.json [--controls]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0" or os.environ.get("LLMVM_SIGNED_DIVMOD") != "1":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.minparam_frames.netspeed_gate11", *sys.argv[1:]],
              {**os.environ, "PYTHONHASHSEED": "0", "LLMVM_SIGNED_DIVMOD": "1"})
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "2")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hf_release/c4-vm-minflop"))
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np  # noqa: E402

from c4_min.minparam_frames import netspeed_gate8 as G8M  # noqa: E402
from c4_min.minparam_frames import netspeed_gate9 as G9M  # noqa: E402


def char_micro():
    """(round 9) byte loads / stores: the corpus and the operand battery never execute LC, so every shard also runs these
    (v11's LC opcode class must be covered by the gate)"""
    from c4_min.minparam_frames.battery import I
    return [("mic:sc_lc", [I("IMM", 0x2001), I("PSH"), I("IMM", 0x41), I("SC"), I("IMM", 0x2001), I("LC"), I("HALT")]),
            ("mic:si_sc_lc_li", [I("IMM", 0x2000), I("PSH"), I("IMM", 0xCAFEBABE), I("SI"), I("IMM", 0x2002), I("PSH"),
                                 I("IMM", 0x7F), I("SC"), I("IMM", 0x2000), I("LI"), I("IMM", 0x2002), I("LC"),
                                 I("IMM", 0x2003), I("LC"), I("HALT")]),
            ("mic:lc_miss", [I("IMM", 0x5555), I("LC"), I("PSH"), I("IMM", 0x5556), I("LC"), I("ADD"), I("HALT")])]


def v2_stream(G2, prompt, C, max_tokens=4000):
    """(byte-op micro programs: the 0.5B reference VM has no LC / SC) v2's own greedy decode from the prompt -> the
    emitted tokens (ending at HALT) and the final AX (from the last frame)"""
    G2.reset()
    p = G2.feed_chunk(np.asarray(prompt, np.int64)).cpu().numpy()
    out = [int(p[-1])]
    while out[-1] != C.L_HALT and len(out) < max_tokens:
        out.append(int(G2.feed_chunk(np.asarray([out[-1]], np.int64)).cpu().numpy()[-1]))
    fr = out[-36:-1] if out[-1] == C.L_HALT else out[-35:]
    ax = sum(int(fr[6 + j]) << (8 * j) for j in range(4)) if len(fr) == 35 else None
    return out, ax


MICRO_AX = {"mic:sc_lc": 0x41, "mic:si_sc_lc_li": 0xFFFFFFCA,  # (C4 char is signed: LC sign-extends 0xCA)
            "mic:lc_miss": 0}


def run_seq(G, seq, first, chunk, cache_log=None, tamper=None):
    """seq through runner G with the boundaries [0, first, first + chunk, ...]; per chunk (preds, X or None, v11 info)"""
    G.reset()
    out = []
    bounds = [0, first] + list(range(first + chunk, len(seq), chunk)) + [len(seq)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b <= a:
            continue
        G.last_v11 = None
        G.last_cls = None
        G.last_dense_opc = None
        part = np.asarray(seq[a:b], np.int64)
        if tamper is not None and a <= tamper < b:
            part = part.copy()
            part[tamper - a] = (part[tamper - a] + 1) % 256
        r0 = G.stats.get("safe_retries", 0)
        p = G.feed_chunk(part, record=True).cpu().numpy().astype(np.int64)
        v = getattr(G, "last_v11", None)
        safe = G.stats.get("safe_retries", 0) != r0
        if v is not None and not safe:
            info = dict(recP=v["recP"].T.cpu().numpy(), recM=v["recM"].T.cpu().numpy(), c0=v["c0"], NT=v["NT"],
                        cls=v["cls"].cpu().numpy())
            X = None
        else:
            info = None
            X = G.last_X.T.cpu().numpy()
            # (round 13, fp64 / mixed: v10 is off, a non-v11 chunk runs v9's FAST path -- role-classified rows hold only
            #  their live lanes, class-sorted step rows their class's; fp32: such a chunk is re-run in safe mode, no classes)
            c = getattr(G, "last_cls", None)
            if c is not None and not safe:
                c = c.cpu().numpy()
                o = np.full(len(p), 255, np.uint8)
                do = getattr(G, "last_dense_opc", None)
                if do is not None:
                    o[np.nonzero(c == 255)[0]] = do.cpu().numpy()
                info = dict(v9=(c, o))
        out.append((a, b, p, X, info, safe))
        if cache_log is not None:
            cache_log.append(G9M.caches_state(G))
    return out


def _bits(a):
    """the array's values as unsigned integers of the same width (float32 -> uint32, float64 -> uint64)"""
    return a.view(np.uint64 if a.dtype == np.float64 else np.uint32)


def order_lanes(spec):
    """(fp64 / mixed) the lanes whose bits depend on the summation ORDER of the sink cell (the log-sink reciprocal).
    The divide is  RECIP (sink) -> QY = A * RECIP -> Q0 = round(QY - 0.5) -> the +-1 corrector (C1, OVER, C1P, Q1,
    UNDER) -> QV, RV.  proofs/check_recip.py proves Q0 in floor(a/b) + {-1, 0, 1} for ANY order and check_alu the
    corrector's results QV / RV exact given that; so every lane from the sink's output up to, not including, QV and RV
    can differ between two orders (Q0 by 1 when QY falls within the rounding error of a half-integer), and QV, RV and
    everything after them cannot.  Returned: the transitive closure of the sink's output lanes through every cell,
    stopped at the lanes QV and RV.  v2 itself has two orders: torch's CUDA reduction over the 8 keys differs between
    a chunk with ONE step row and a chunk with more (analysis/doom_netspeed/r13/sink_order.py)."""
    from c4_min.minparam_frames.core import Head
    from c4_min.minparam_frames.proofs import check_roles as CR
    S = set()
    for L in spec.sub:
        for x in L:
            if not isinstance(x, Head) and x.kind == "sink":
                S |= set(CR.writes(x))
    if not S:
        return S
    exact = {"QV", "RV"}
    assert exact <= set(spec.lanes), "the corrector's result lanes QV / RV are not in this build"
    changed = True
    while changed:
        changed = False
        for L in spec.sub:
            for x in L:
                if isinstance(x, Head):
                    assert not (set(CR.reads(x)) & S), f"head {x.name} reads an order-sensitive lane"
                    continue
                if x.kind != "sink" and (set(CR.reads(x)) & S):
                    w = set(CR.writes(x)) - exact
                    if not w <= S:
                        S |= w
                        changed = True
    return S


def compare(spec, P, r11, r2, cov, alt=None):
    """-> (ok, info).  alt: () -> v2's residual of every row with the whole stream as ONE chunk (the reference of the
    order-sensitive lanes on a kernel chunk that holds a single step row, see order_lanes)"""
    lanes = spec.lanes
    S_idx = sorted(lanes[l] for l in order_lanes(spec))
    inv = {v: k for k, v in lanes.items()}
    roles = sorted(l for l in lanes if l.startswith("ROLE_"))
    info = dict(rows=0, v11_rows=0, v11_steps=0, lanes_compared=0, lanes_zero_checked=0, other_rows_lanes=0, diff=[])
    ok = True
    for (a, b, p11, X11, inf, safe), (_, _, p2, X2, _, _) in zip(r11, r2):
        info["rows"] += b - a
        if not np.array_equal(p11, p2):
            j = int(np.argmax(p11 != p2))
            info["diff"].append(f"prediction differs at row {a + j}: v11 {int(p11[j])} v2 {int(p2[j])}")
            ok = False
        if inf is not None and "v9" in inf:
            # v9's fast path: netspeed_gate9's comparison (dense rows: every lane; role-classified rows: the class's live
            # lanes + its proven-zero lanes +0 in v2; class-sorted step rows: the opcode class's live lanes)
            cls9, opc9 = inf["v9"]
            ok9, i9 = G9M.compare(spec, P.R._P8, P.R._opc[2], X11, X2, cls9, opc9, p11, p2)
            info["other_rows_lanes"] += int(((cls9 == 255) & (opc9 == 255)).sum()) * X2.shape[1] + i9["lanes_compared"] \
                + i9["step_lanes_compared"]
            info["v9_rows_classified"] = info.get("v9_rows_classified", 0) + i9["classified"] + i9["step_rows_classed"]
            info["lanes_zero_checked"] += i9["lanes_zero_checked"]
            if not ok9:
                info["diff"].append(f"rows {a}..{b} (v9 fast path): " + "; ".join(i9["diff"][:2]))
                ok = False
            continue
        if inf is None:
            A, B = np.ascontiguousarray(X11), np.ascontiguousarray(X2)
            info["other_rows_lanes"] += int(A.size)
            if A.dtype != B.dtype or not np.array_equal(_bits(A), _bits(B)):
                info["diff"].append(f"rows {a}..{b} (non-v11 path): lanes differ")
                ok = False
            continue
        c0 = inf["c0"]
        N = b - a
        if S_idx and sum(1 for r in range(N) if (r - c0) % 35 == 0) == 1:
            # one step row in this chunk: v2's torch reduction of the sink sum takes its single-output order here; the
            # kernels implement the order of every chunk with >= 2 step rows.  Reference for the order-sensitive lanes
            # of these rows: v2 with the whole stream as one chunk (>= 2 step rows, asserted in run_one).
            X2a = alt()[a:b]
            info["sink_order_values"] = info.get("sink_order_values", 0) + N * len(S_idx)
            info["sink_order_values_differing_in_v2"] = info.get("sink_order_values_differing_in_v2", 0) + int(
                (_bits(np.ascontiguousarray(X2[:, S_idx])) != _bits(np.ascontiguousarray(X2a[:, S_idx]))).sum())
            oth = [j for j in range(X2.shape[1]) if j not in set(S_idx)]
            if not np.array_equal(_bits(np.ascontiguousarray(X2[:, oth])), _bits(np.ascontiguousarray(X2a[:, oth]))):
                info["diff"].append(f"rows {a}..{b}: v2 differs between two chunkings on an order-robust lane")
                ok = False
            X2 = X2.copy()
            X2[:, S_idx] = X2a[:, S_idx]
        for rec, nm in ((inf["recP"], "P"), (inf["recM"], "M")):
            m = ~np.isnan(rec)
            info["lanes_compared"] += int(m.sum())
            assert rec.dtype == X2.dtype, (rec.dtype, X2.dtype)
            d = m & (_bits(np.ascontiguousarray(rec)) != _bits(np.ascontiguousarray(X2)))
            if d.any():
                r = int(np.nonzero(d.any(axis=1))[0][0])
                ls = [inv[j] for j in np.nonzero(d[r])[0][:5]]
                info["diff"].append(f"{nm} row {a + r} (local {(r - c0) % 35}): lanes {ls} differ from v2")
                ok = False
        for r in range(N):
            L = (r - c0) % 35
            k = (r - c0) // 35
            c = P.lcls[L]
            info["v11_rows"] += 1
            cov["layout"][P.lay[L]] = cov["layout"].get(P.lay[L], 0) + 1
            if L == 0:
                info["v11_steps"] += 1
                oc = int(inf["cls"][k])
                nmc = "GENERIC" if oc == 255 else P.classes10[oc]["name"]
                cov["opcode"][nmc] = cov["opcode"].get(nmc, 0) + 1
            zl = [lanes[l] for l in c["zero_lanes"]]
            z = X2[r, zl]
            info["lanes_zero_checked"] += int(z.size)
            if not (np.all(z == 0) and not np.any(np.signbit(z))):
                info["diff"].append(f"row {a + r}: a lane proven zero on {c['role_lane']} is not +0 in v2")
                ok = False
            rv = X2[r, [lanes[l] for l in roles]]
            want = np.array([1.0 if l == c["role_lane"] else 0.0 for l in roles], np.float32)
            if not np.array_equal(rv, want):
                info["diff"].append(f"row {a + r}: v2's role lanes are not the one-hot of {c['role_lane']}")
                ok = False
    return ok, info


def run_one(G, G2, spec, P, seq, first, chunk, cov, tamper=None):
    c11, c2 = [], []
    r11 = run_seq(G, seq, first, chunk, c11, tamper=tamper)
    r2 = run_seq(G2, seq, first, chunk, c2)
    altm = {}

    def alt():
        if "X" not in altm:
            ra = run_seq(G2, seq, first, len(seq))
            stp = set(int(t) for t in P.end["tokens"])
            assert sum(1 for t in seq[first:] if int(t) in stp) >= 2, "the stream holds fewer than two step rows"
            altm["X"] = np.concatenate([x[3] for x in ra])
        return altm["X"]
    ok, info = compare(spec, P, r11, r2, cov, alt=alt)
    csame = len(c11) == len(c2) and all(len(x) == len(y) and all(u.shape == v.shape and np.array_equal(
        u.view(np.uint8), v.view(np.uint8)) for s, t in zip(x, y) for u, v in zip(s, t)) for x, y in zip(c11, c2))
    info["cache_states"] = len(c11)
    info["v11_chunks"] = sum(1 for x in r11 if x[4] is not None and "v9" not in x[4])
    info["safe_chunks"] = sum(1 for x in r11 if x[5])
    # (the prompt chunk -- chunk 0 -- is always re-run in safe mode: v10's role check rejects prompt rows by design;
    #  a control is caught by a run-time premise only if a STREAM chunk was re-run)
    info["safe_stream_chunks"] = sum(1 for x in r11[1:] if x[5])
    if not csame:
        info["diff"].append("cache states differ from v2's")
        ok = False
    p11 = np.concatenate([x[2] for x in r11])
    return p11, ok, info


def controls(G, G2, spec, net, todo, chunk, RR, C, dev):
    """each must make the gate fail (a comparison) or a run-time premise reject the chunk (an extra safe retry)"""
    from c4_min.minparam_frames.core import Head
    from c4_min.minparam_frames.gpu_frames11 import V11Runner
    P = G._p11
    imm = next(m for m in P.classes10 if m["name"] == "IMM")
    cells = {x.name: x for L in spec.sub for x in L if not isinstance(x, Head)}
    from c4_min.minparam_frames.proofs import check_roles as CR
    imm_cell = next(n for n in sorted(P.MT_step[imm["id"]]["incM"]) if n in cells and "AXN_lo" in CR.writes(cells[n])
                    and "OPC_1" in CR.reads(cells[n]))
    li = next(m for m in P.classes10 if m["name"] == "LI")
    mem_head = next(n for n in sorted(P.MT_step[li["id"]]["incM"]) if n.startswith("memory"))
    sel = next(n for n in sorted(P.M_rows[6]["inc"]) if n.startswith("emit_select"))   # (AX marker row: AX byte 0 varies; PC byte 1 is 0 in every gate program)
    # a P cell of a memory-key row (MEM_5: local 31) -- the overlay entries of store frames go wrong
    front = next(n for n in sorted(P.P_rows[31]["inc"]) if n in cells and not n.startswith(("role#", "distdet")))
    ctls = [("byte_row_cell_removed_M", dict(ctl=dict(dropcell=("M:6", sel)))),
            ("memory_key_cell_removed_P", dict(ctl=dict(dropcell=("P:31", front)))),
            ("imm_class_cell_removed", dict(ctl=dict(dropcell=("step:IMM", imm_cell)))),
            ("li_memory_head_pruned", dict(ctl=dict(drophead=("M:LI", 0, mem_head)))),
            ("overlay_entry_dropped", dict(env=dict(NS11_CTL_DROPOV="1"))),
            ("stale_cache_descriptor", dict(env=dict(NS11_CTL_STALE="emit#1983"))),
            ("wrong_draft_token", dict(tamper=True)),
            ("weight_flip_emission_value", dict(flip=True))]
    out = {}
    prog = [(n, c) for n, c in todo if not n.startswith("c88:")] + [(n, c) for n, c in todo if n.startswith("c88:")]
    for tag, how in ctls:
        caught, used, by = False, [], None
        for k, v in how.get("env", {}).items():
            os.environ[k] = v
        Gx = G
        saved = None
        try:
            if "ctl" in how:
                G.ctl11 = how["ctl"]
            if how.get("flip"):
                hd = P.heads[P.emis][1]
                saved = hd["V4"].w.clone()
                hd["V4"].w.view(-1)[0] = hd["V4"].w.view(-1)[0] * 3.0
                G._mods11 = {}
            for name, code in prog:
                ref, want = RR.reference_tokens(code)
                if ref["status"] != "halted":
                    continue
                want = [t - C.VBASE for t in want]
                prompt = [t - C.VBASE for t in C.build_prompt(code, fetch24=True)]
                seq = prompt + want[:-1]
                tam = None
                if how.get("tamper"):
                    tam = len(prompt) + min(40, len(seq) - len(prompt) - 2)
                r0 = Gx.stats.get("safe_retries", 0)
                cov = dict(layout={}, opcode={})
                p, ok, info = run_one(Gx, G2, spec, P, seq, len(prompt), chunk, cov, tamper=tam)
                used.append(name)
                if tam is not None:
                    # the draft check: v11's prediction of the tampered row must differ from the fed token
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
            if saved is not None:
                P.heads[P.emis][1]["V4"].w.copy_(saved)
                G._mods11 = {}
        out[tag] = dict(programs=used, n_programs=len(used), caught=caught, by=by)
        print("control", tag, out[tag], flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["fp32"], default="fp32")
    ap.add_argument("--what", choices=["corpus", "battery", "both"], default="both")
    ap.add_argument("--n-battery", type=int, default=2)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--chunk", type=int, default=280)
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--controls", action="store_true")
    ap.add_argument("--controls-only", action="store_true", help="skip the comparison pass (the controls only)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default=None, help="(development) programs whose name contains this")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from c4_min.minparam_frames import codec as C, run as RR
    from c4_min.minparam_frames.batch_u_check import get
    from c4_min.minparam_frames.doom_gpu import make_runner
    from c4_min.minparam_frames.gpu_frames11 import V11Runner
    from c4_min.minparam_frames.netspeed_gate import cases
    spec, net = get(a.kind, "doom")
    G2 = make_runner(net, a.dev, check=True, ev="v2")
    G = V11Runner(net, dev=a.dev, evict=True, check=False)
    assert G._p11 is not None
    P = G._p11
    rep = dict(kind=a.kind, what=a.what, shard=a.shard, fingerprint=spec.fingerprint()[:16], dev=a.dev, chunk=a.chunk,
               ev="v11" + ("+retry" if os.environ.get("NS5_FORCE_RETRY") == "1" else "")
               + ("+poison" if os.environ.get("NS7_POISON") == "1" else ""), rows={})
    if a.out.exists():
        prev = json.loads(a.out.read_text())
        if all(prev.get(k) == rep[k] for k in ("kind", "what", "shard", "ev", "fingerprint")):
            rep["rows"] = prev["rows"]
            rep["coverage"] = prev.get("coverage")
    cov = rep.get("coverage") or dict(layout={}, opcode={})
    t0 = time.time()
    todo = cases(a.what, a.shard, a.n_battery) + char_micro()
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
            want, ax = v2_stream(G2, prompt, C)
            extra = dict(reference="v2 greedy decode (no 0.5B reference for byte ops)", final_ax=ax,
                         final_ax_expected=MICRO_AX.get(name), final_ax_ok=ax == MICRO_AX.get(name))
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
                   v11_eq_v2=ok, **info)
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
    rows = list(rep["rows"].values())
    keys = ("rows", "v11_rows", "v11_steps", "lanes_compared", "lanes_zero_checked", "other_rows_lanes", "cache_states",
            "v11_chunks", "safe_chunks")
    tot = {k: sum(r.get(k, 0) for r in rows) for k in keys}
    rep["totals"] = tot
    G8M._save(rep, a.out)
    n_ok = sum(r.get("verdict") == "pass" for r in rows)
    bad = [k for k, r in rep["rows"].items() if r.get("verdict") != "pass"]
    ctl_ok = all(v.get("caught") for v in rep.get("controls", {}).values())
    cov_ok = retry or a.controls_only or (not zero_layout and not zero_opc)
    line = (f"v11 evaluator, {a.kind} {spec.fingerprint()[:8]} ({a.what} shard {a.shard}, {a.dev}{', every chunk re-run in safe mode' if retry else ''}): "
            f"{n_ok}/{len(rows)} programs, {tot['rows']} rows ({tot['v11_rows']} through v11's kernels, {tot['v11_steps']} steps, "
            f"{tot['v11_chunks']} v11 chunks, {tot['safe_chunks']} re-run in safe mode): every prediction == reference == v2; "
            f"{tot['lanes_compared']} recorded (row, lane) values bit-identical to v2; {tot['lanes_zero_checked']} proven-zero "
            f"values exactly +0 in v2; {tot['other_rows_lanes']} values of non-v11 rows bit-identical; {tot['cache_states']} "
            f"cache states == v2's; coverage: layout classes {len(need_layout) - len(zero_layout)}/{len(need_layout)}, opcode "
            f"classes {len(need_opc) - len(zero_opc)}/{len(need_opc)} {json.dumps(cov['opcode'], sort_keys=True)}"
            + ("" if not a.controls else f"; negative controls caught: {ctl_ok}"))
    ok = not bad and ctl_ok and cov_ok
    print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ") + line + (f"; failing {bad[:5]}" if bad else "")
          + ("" if cov_ok else f"; ZERO COVERAGE {zero_layout} {zero_opc}"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
