"""wave 15: the one-GPU milestone table of `matrix.sh TAG` (baseline, busy / slow player at lead 1 / 2 / 3, baseline) from
the session directories' records: verified fps, input latency p50 / p95 / max, exactness, and who else was on the box
(the machine snapshots base.sh / live.sh take before and after each run).  usage: table.py TAG [--md]"""
import json
import sys
from pathlib import Path

IM = {"e": "e8d9b910", "f": "ff751b71"}
PL = {"250": "busy 250 ms", "1000": "slow 1000 ms"}


def load(name):
    o = dict(name=name)
    rp = Path(f"/dev/shm/w15live/{name}/result.json")
    if rp.exists():
        r = json.loads(rp.read_text())
        o["exact"] = r.get("exact")
        o["tokens"] = r.get("tokens")
        o["lazy"] = r.get("lazy_redone")
        o["startup_s"] = None
        if r.get("phase_s"):
            o["startup_s"] = r["phase_s"].get("seed", 0) + r["phase_s"].get("pre_seed", 0)
    sp = Path(f"/dev/shm/llmvm_live/w15/{name}/summary.json")
    if sp.exists():
        s = json.loads(sp.read_text())
        o.update(kind="live", frames=s["frames"], fps=s["fps_decode_span"], fps_startup=s["fps_with_startup"],
                 gap=s["frame_gap_ms"], hangs=s["hangs"], lead=s["lead"], seconds=s["seconds"],
                 lat=s["latency_ms"], live_exact=s["exact"], lazy=s.get("rejected_draft_tokens"))
    elif rp.exists():
        fr = r.get("frames_verified") or []
        o.update(kind="base", frames=len(fr), equal=r.get("frames_equal"), fps=r.get("verified_fps_frames_after_first"),
                 lazy=r.get("lazy_redone"))
    ms, me = Path(f"/dev/shm/w15live/{name}/machine_start.json"), Path(f"/dev/shm/w15live/{name}/machine_end.json")
    for key, p in (("mstart", ms), ("mend", me)):
        if p.exists() and p.stat().st_size:
            try:
                o[key] = json.loads(p.read_text())
            except ValueError:
                pass
    return o


def mach(o, at):
    m = o.get(at)
    if not m:
        return "?"
    apps = [a for a in m.get("gpu_apps", []) if "nvidia-smi" not in (a.get("cmd") or "")]
    return f"load {m['loadavg'][0]:.1f}/{m['loadavg'][1]:.1f}; mem avail {m['mem'].get('MemAvailable_kb', 0) // 1048576} GB; GPU apps {len(apps)}"


def main():
    tag = sys.argv[1]
    names = [p.name for p in Path("/dev/shm/w15live").glob(f"{tag}_*") if (p / "result.json").exists()]
    def key(n):
        im = n.split("_")[1]
        order = ["base0", "p250_l1", "p250_l2", "p250_l3", "p1000_l1", "p1000_l2", "p1000_l3", "base1"]
        return (im, order.index(n.split("_", 2)[2]) if n.split("_", 2)[2] in order else 99)
    rows = []
    print(f"| image | session | frames | verified fps (decode span) | fps with start-up | gap p50 / max ms | hangs | exact | "
          f"latency p50 / p95 / max ms | redone draft tokens | machine at start -> at end |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for n in sorted(names, key=key):
        o = load(n)
        parts = n.split("_", 2)
        im = IM.get(parts[1], parts[1])
        what = parts[2]
        if o.get("kind") == "live":
            pl, lead = what.split("_l")
            lat = o["lat"]
            lat_s = " / ".join(f"{lat[s]['p50']:.0f} / {lat[s]['p95']:.0f} / {lat[s]['max']:.0f}" for s in lat) or "-"
            desc = f"{PL.get(pl, pl)}, lead {lead}"
            print(f"| {im} | {desc} | {o['frames']} | {o['fps']} | {o['fps_startup']} | {o['gap']['p50']} / {o['gap']['max']} | "
                  f"{o['hangs']} | {o['exact']} | {lat_s} | {o['lazy']} | {mach(o, 'mstart')} -> {mach(o, 'mend')} |")
        else:
            print(f"| {im} | non-live baseline walk_7 ({what}) | {o['frames']} | {o['fps']} | - | - | - | {o['exact']} "
                  f"({o.get('equal')}/{o['frames']} = reference) | - | {o.get('lazy')} | {mach(o, 'mstart')} -> {mach(o, 'mend')} |")
        rows.append(o)
    out = Path.home() / "c4_runs/wave15_live_input/logs" / f"table_{tag}.json"
    out.write_text(json.dumps(rows, indent=1, default=str))


if __name__ == "__main__":
    main()
