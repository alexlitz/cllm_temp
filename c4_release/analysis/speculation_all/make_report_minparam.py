#!/usr/bin/env python3
"""Markdown tables for the fp64/fp32 part of docs/SPECULATION_ALL_MODELS.md, generated
from results/fp*_*.json (no hand-copied numbers)."""
import glob
import json
import os

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def load(pat):
    out = []
    for f in sorted(glob.glob(os.path.join(R, pat))):
        if any(x in f for x in ("smoke", "dbg", "_try")):
            continue
        d = json.load(open(f))
        out.extend((os.path.basename(f), r) for r in (d if isinstance(d, list) else [d]))
    return out


def cont(r):
    h = r.get("host_start") or r.get("host") or {}
    s = f"load {h.get('loadavg', [0])[0]:.0f}"
    g = h.get("gpus")
    if isinstance(g, list) and r.get("device", "cpu") != "cpu" and len(g) > 1:
        _i, mem, util = [x.strip() for x in g[1].split(",")]
        s += f"; GPU1 {mem} MiB used, {util}% util at start; {h.get('gpu_compute_procs', '?')} GPU procs"
    return s


def mode_name(r):
    p = r.get("pipelined")
    return {False: "sound, serial chunks", True: "sound, pipelined (py draft)",
            "native": f"sound, pipelined (native draft + {r.get('packers', '?')} packers)"}[p]


def long_table():
    rows = ["| machine | program | device | mode | B | K | rule / path | accepted steps | halted verified | e2e accepted steps/s | verify s / wait s | contention |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    plain = {}
    for f, r in load("fp*_long_*.json"):
        if r.get("kind", "").startswith("plain"):
            plain[(r["machine"], r["program"])] = r
            continue
        rows.append(f"| {r['machine']} | {r['program']} | {r['device']} | {r['mode']} | {r['B']} | "
                    f"{r['K']} | {mode_name(r)} | {r['accepted']:,} | "
                    f"{'yes' if (r['stopped'] or {}).get('why') == 'halted_verified' else (r['stopped'] or {}).get('why', 'window')} | "
                    f"**{r['accepted_per_s_e2e']:,.0f}** | {r['t_verify_s']:.1f} / {r['t_wait_for_pack_s']:.1f} | {cont(r)} |")
    for (m, p), r in sorted(plain.items()):
        rows.append(f"| {m} | {p} | cpu | plain shipped step(), B=1 | 1 | - | plain (no speculation) | "
                    f"{r['steps']:,} in {r['seconds']:.0f} s | no (window) | **{r['steps_per_s']:,.1f}** | - | {cont(r)} |")
    return "\n".join(rows)


def corpus_table():
    rows = ["| machine | device | mode | B | K | draft workers | C3 impl | programs accepted | steps accepted | exits | compile / draft / pack / verify s | e2e acc/s | verify acc/s | contention |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for f, d in load("fp*_corpus_*.json"):
        s = d["summary"]
        rows.append(f"| {s['machine']} | {s['device']} | {s['mode']} | {s['B']} | {s['K']} | {s['workers']} | {'all-pairs' if 'origc3' in f else 'sorted'} | "
                    f"{s['programs_accepted']}/{s['programs']} | {s['steps_accepted']:,}/{s['steps_total']:,} | "
                    f"{s['draft_exit_ok']}/{s['programs']} | {s['t_compile_s']:.2f} / {s['t_draft_s']:.2f} / "
                    f"{s['t_pack_s']:.2f} / {s['t_verify_s']:.2f} | **{s['accepted_per_s_e2e']:,.0f}** | "
                    f"{s['accepted_per_s_verify']:,.0f} | {cont(s)} |")
    return "\n".join(rows)


def selfhost_table():
    rows = ["| machine | src | device | mode | B | K | steps accepted (I/O steps) | bytecode == host | compiled exit ok | wall s (compile run) | e2e acc/s | contention |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for f, r in load("fp*_selfhost_*.json"):
        if r.get("kind", "").startswith("plain"):
            rows.append(f"| {r['machine']} | oneliner | cpu | plain shipped step(), B=1 | 1 | - | "
                        f"{r['steps']:,} in {r['seconds']:.0f} s, halted {r['halted']} | - | - | - | "
                        f"**{r['steps_per_s']:,.1f}** | {cont(r)} |")
            continue
        c = r["compile_run"]
        rows.append(f"| {r['machine']} | {r['src']} | {c['device']} | {c['mode']} | {c['B']} | {c['K']} | "
                    f"{c['accepted']:,}/{c['draft_steps']:,} ({c['io_steps_accepted']}) | {r['bytecode_equals_host']} | "
                    f"{r['compiled_exit_ok']} | {c['wall_s']:.1f} | **{c['accepted_per_s_e2e']:,.0f}** | {cont(r)} |")
    return "\n".join(rows)


def selfemu_table():
    rows = ["| machine | program | device | mode | B | K | path | accepted steps | exit ok | wall s | e2e acc/s | contention |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for f, r in load("fp*_selfemu_*.json"):
        if r.get("kind", "").startswith("plain"):
            rows.append(f"| {r['machine']} | {r['program']} | cpu | plain | 1 | - | plain shipped step(), B=1 | "
                        f"{r['steps']:,} in {r['seconds']:.0f} s | - | - | **{r['steps_per_s']:,.1f}** | {cont(r)} |")
            continue
        rows.append(f"| {r['machine']} | {r['program']} | {r['device']} | {r['mode']} | {r['B']} | {r['K']} | "
                    f"{mode_name(r)} | {r['accepted']:,} | {r['exit_ok']} | {r['wall_s']:.1f} | "
                    f"**{r['accepted_per_s_e2e']:,.0f}** | {cont(r)} |")
    return "\n".join(rows)


def adversarial_table():
    rows = ["| machine | case | draft wrong | first wrong step | accepted prefix / steps | first failed check | pass |",
            "|---|---|---|---|---|---|---|"]
    for f, r in load("fp*_adversarial_pipelined.json"):
        rows.append(f"| {r['machine']} | {r['case']} | {r['draft_wrong']} | {r['first_wrong_step']} | "
                    f"{r['accepted_prefix']}/{r['steps']} | {r['first_failed_check']} | {r['pass']} |")
    return "\n".join(rows)


def ab_table():
    """Interleaved A/B (serial chunks / native pipeline / python pipeline, 3 rounds)."""
    import statistics as st
    g = {}
    for f, r in load("fp64_long_gpu_graph_b4096_k250_ab*_*.json"):
        g.setdefault((r["program"], mode_name(r)), []).append(r)
    rows = ["| program | path | runs | e2e acc/s min / median / max | verify-only acc/s median | load avg at start |",
            "|---|---|---|---|---|---|"]
    for (prog, m), rs in sorted(g.items()):
        e = sorted(r["accepted_per_s_e2e"] for r in rs)
        v = st.median(r["accepted"] / r["t_verify_s"] for r in rs)
        loads = sorted(round(r["host_start"]["loadavg"][0]) for r in rs)
        rows.append(f"| {prog} | {m} | {len(rs)} | {e[0]:,.0f} / **{st.median(e):,.0f}** / {e[-1]:,.0f} | "
                    f"{v:,.0f} | {loads} |")
    return "\n".join(rows)


def pow2_table():
    rows = ["| device | copy | SHL | SHR | OR | AND | XOR | DIV | MOD | (results differing from shipped-CPU, of N) |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for f, r in load("fp64_pow2_copy_check_*.json"):
        for lab in ("exact_table", "device_pow"):
            vals = [r[f"{lab}/{fam}/{op}"] for fam, op in (("shift", "SHL"), ("shift", "SHR"),
                    ("bitwise", "OR"), ("bitwise", "AND"), ("bitwise", "XOR"), ("divmod", "DIV"),
                    ("divmod", "MOD"))]
            rows.append(f"| {r['device']} | {lab} | " + " | ".join(str(v) for v in vals) + f" | N={r['cases']:,} |")
    return "\n".join(rows)


if __name__ == "__main__":
    for t, fn in (("Long battery", long_table), ("1,096 corpus", corpus_table),
                  ("Self-host", selfhost_table), ("Self-emulation", selfemu_table),
                  ("Adversarial drafts", adversarial_table),
                  ("Interleaved A/B, fp64 GPU graph B=4096 K=250", ab_table),
                  ("fp64 power-of-two ladder: tier-2 copy vs shipped CPU", pow2_table)):
        print(f"\n### {t}\n")
        print(fn())
