"""Collect the rebuild/05b-v5-mul results (GPU gate JSONs, queue verdicts, CIF per-program JSONs) into
markdown tables.  python summarize.py [> summary.md]"""
import glob, json, os
from pathlib import Path
R = Path.home() / "c4_runs/v5_mul"
Q = Path.home() / "c4_runs/proof_queue/done"


def gates():
    print("| gate | build | programs exact | tokens |\n|---|---|---|---|")
    groups = {}
    for f in sorted(glob.glob(str(R / "gates/*.json"))):
        name = Path(f).stem
        d = json.loads(Path(f).read_text())
        if "rows" not in d or "programs" not in d:
            continue
        if "exact" not in d:          # teacher-forced: positions / wrong programs
            d = dict(d, exact=d["programs"] - d.get("wrong_programs", 0),
                     rows=[dict(tokens=sum(r["positions"] for r in d["rows"]))])
        key = name.split("_s")[0] if "_c1096_" in name or "_jump" in name else name
        key = key.replace("q_v5mul-", "")
        g = groups.setdefault(key, [0, 0, 0, set()])
        g[0] += d["exact"]; g[1] += d["programs"]
        g[2] += sum(r.get("tokens", 0) for r in d["rows"] if "tokens" in r)
        g[3].add(d.get("weights_sha256", "")[:8])
    for k, (e, n, t, s) in sorted(groups.items()):
        print(f"| {k} | {','.join(sorted(s))} | {e}/{n} | {t:,} |")


def queue(prefix="v5mul-"):
    print("\n| job | verdict | wall s | detail |\n|---|---|---|---|")
    for f in sorted(Q.glob(f"{prefix}*.json")):
        d = json.loads(f.read_text())
        if d["id"].startswith("v5mul-cif-c88-"):
            continue
        print(f"| `{d['id']}` | {d['verdict']} | {d.get('wall_s')} | {d.get('detail', '')[:160]} |")


def c88():
    progs = json.load(open(R / "cif/corpus88_programs.json"))
    short = [p for p in progs if p["tokens"] <= 5033]
    ok, bad, pend = [], [], []
    for p in short:
        f = Q / f"v5mul-cif-c88-{p['id']}.json"
        if not f.exists():
            pend.append(p["id"]); continue
        d = json.loads(f.read_text())
        r = R / f"cif/c88_{p['id']}.json"
        row = json.loads(r.read_text())["rows"][0] if r.exists() and json.loads(r.read_text()).get("rows") else {}
        (ok if d["verdict"] == "PROVEN" else bad).append((p["id"], p["desc"], p["tokens"], d["verdict"], row.get("bad", [])[:8], row.get("min_margin"), d.get("wall_s")))
    print(f"\ncorpus88 short (<= 5,033 v5 tokens): {len(short)} programs; PROVEN {len(ok)}, not proven {len(bad)}, pending {len(pend)}")
    print(f"positions certified in PROVEN programs: {sum(p['tokens'] - p['prompt'] for p in short if p['id'] in {o[0] for o in ok})}")
    for b in bad:
        print("  ", b)
    if pend:
        print("  pending:", pend)


if __name__ == "__main__":
    gates(); queue(); c88()
