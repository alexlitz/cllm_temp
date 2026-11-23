#!/usr/bin/env python3
"""collect_straddle.py — check and summarise the runs started by
launch_straddle.py.  fp64: every segment ok, boundaries contiguous, machine
end-state digest of segment i == seed digest of segment i+1.  Writes one
summary JSON with a thinned memory/RSS-versus-step curve per run."""
import argparse
import glob
import json
import os


def thin(samples, n=40):
    if len(samples) <= n:
        return samples
    step = len(samples) / n
    out = [samples[int(i * step)] for i in range(n)]
    if out[-1] is not samples[-1]:
        out.append(samples[-1])
    return out


def brief(d):
    s = d.get("samples", [])
    return dict(
        machine=d["machine"], ok=d.get("ok"), stopped=d.get("stopped"),
        divergence=d.get("divergence"),
        seed_doom_step=d["seed_doom_step"], seed_translated_step=d["seed_translated_step"],
        end_doom_step=d.get("doom_step_abs"), end_translated_step=d.get("translated_step_abs"),
        translated_steps_verified=d.get("translated_steps_verified"),
        doom_steps_verified=d.get("doom_steps_verified"),
        verified_steps_per_s=d.get("verified_steps_per_s"), wall_s=d.get("wall_s"),
        mem_checks=d.get("mem_checks"), mem_checks_equal=d.get("mem_checks_equal"),
        final_check=d.get("final_check"), frames=d.get("frames"),
        stdin_reads=d.get("stdin_reads"),
        seed_state_sha256=d.get("seed_state_sha256"),
        end_state_sha256_machine=d.get("end_state_sha256_machine"),
        end_state_sha256_reference=d.get("end_state_sha256_reference"),
        peak_rss_mib=d.get("peak_rss_mib"),
        memory_rows_first=s[0]["memory_rows"] if s else None,
        memory_rows_last=s[-1]["memory_rows"] if s else None,
        memory_rows_max=max(x["memory_rows"] for x in s) if s else None,
        rss_mib_first=s[0]["rss_mib"] if s else None,
        rss_mib_last=s[-1]["rss_mib"] if s else None,
        stdout_buffer_max=max(x["stdout_buffer_bytes"] for x in s) if s else None,
        curve=[dict(step=x["translated_step"], rows=x["memory_rows"], rss_mib=x["rss_mib"],
                    stdout_buf=x["stdout_buffer_bytes"], frames=x["frames"])
               for x in thin(s)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.expanduser("~/c4_runs/doom_indef/straddle"))
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    segs = sorted((json.load(open(f)) for f in glob.glob(os.path.join(a.dir, "fp64_seg_*.json"))),
                  key=lambda d: d["seed_doom_step"])
    rows, chain_ok = [], True
    first = last = None
    tot_t = tot_d = 0
    for i, d in enumerate(segs):
        done = d.get("stopped") == "doom-step boundary" and d.get("ok")
        link = True if i == 0 else (
            segs[i - 1].get("doom_step_abs") == d["seed_doom_step"]
            and segs[i - 1].get("translated_step_abs") == d["seed_translated_step"]
            and segs[i - 1].get("end_state_sha256_machine") == d["seed_state_sha256"])
        b = brief(d)
        b.update(reached_boundary=bool(done), links_to_previous=link)
        rows.append(b)
        if chain_ok and done and link:
            first = d["seed_doom_step"] if first is None else first
            last = d["doom_step_abs"]
            tot_t += d["translated_steps_verified"]
            tot_d += d["doom_steps_verified"]
        else:
            chain_ok = False
    out = dict(
        fp64_chain=dict(segments=len(segs), all_ok_and_linked=chain_ok and bool(segs),
                        linked_prefix_from_doom_step=first, linked_prefix_to_doom_step=last,
                        linked_translated_steps=tot_t, linked_doom_steps=tot_d,
                        any_divergence=any(r["divergence"] for r in rows),
                        verified_translated_steps_all_segments=sum(
                            r["translated_steps_verified"] or 0 for r in rows),
                        rows=rows),
        other={os.path.basename(f)[:-5]: brief(json.load(open(f)))
               for f in sorted(glob.glob(os.path.join(a.dir, "*_window_*.json")))})
    for r in rows:
        print(f"fp64 {r['seed_doom_step']}->{r['end_doom_step']} T={r['translated_steps_verified']} "
              f"{r['verified_steps_per_s']}/s ok={r['ok']} boundary={r['reached_boundary']} "
              f"link={r['links_to_previous']} rows {r['memory_rows_first']}->{r['memory_rows_last']} "
              f"rss {r['rss_mib_first']}->{r['rss_mib_last']} div={r['divergence']}")
    for k, r in out["other"].items():
        print(f"{k}: T={r['translated_steps_verified']} {r['verified_steps_per_s']}/s ok={r['ok']} "
              f"stopped={r['stopped']} rows {r['memory_rows_first']}->{r['memory_rows_last']} "
              f"rss {r['rss_mib_first']}->{r['rss_mib_last']} frames={[f['frame'] for f in r['frames'] or []]} "
              f"div={r['divergence']}")
    print(json.dumps({k: v for k, v in out["fp64_chain"].items() if k != "rows"}, indent=1))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
