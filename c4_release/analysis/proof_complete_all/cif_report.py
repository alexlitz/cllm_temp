"""Aggregate CIF queue verdicts and per-program results into a markdown table (for the doc)."""
import glob
import json
import os
from pathlib import Path

Q = Path.home() / "c4_runs/proof_queue"
HERE = Path(__file__).resolve().parent


def jobs():
    out = []
    for st in ("done", "running", "pending"):
        for f in sorted(glob.glob(str(Q / st / "ca-cif-*.json"))):
            d = json.load(open(f))
            v = d.get("verdict", st.upper()) if st == "done" else st.upper()
            out.append((d["id"], v, d.get("wall_s", ""), (d.get("detail") or "")[:150].replace("|", "/")))
    return out


def programs():
    """Per-program rows from every queue log (latest run of each program wins)."""
    rows = {}
    for f in sorted(glob.glob(str(Q / "logs" / "ca-cif-*.log")), key=os.path.getmtime):
        tag = os.path.basename(f)[:-4]
        for line in open(f, errors="ignore"):
            if line.startswith('{"id"'):
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                rows[(tag.split("-")[2], d["id"])] = (tag, d)
    return rows


if __name__ == "__main__":
    print("| job | verdict | wall s | detail |\n|---|---|---|---|")
    for j in jobs():
        print(f"| `{j[0]}` | **{j[1]}** | {j[2]} | {j[3]} |")
    print()
    rows = programs()
    tot = dict(cert=0, fail=0, pos=0, pos_ok=0)
    print("| set | program | tokens | prediction positions | certified | min logit margin | job |\n|---|---|---|---|---|---|---|")
    for (s, pid), (tag, d) in sorted(rows.items()):
        ok = d["n_bad"] == 0
        tot["cert" if ok else "fail"] += 1
        tot["pos"] += d["positions"]
        tot["pos_ok"] += d["positions"] - d["n_bad"]
        mm = d["min_margin"]
        print(f"| {s} | {pid} | {d['tokens']} | {d['positions']} | {'all' if ok else 'fails at ' + str(d['n_bad']) + ' (first ' + str(d['bad'][:1]) + ')'} | "
              f"{mm if mm == mm else 'nan'} | `{tag}` |")
    print(f"\nprograms fully certified {tot['cert']}, not fully certified {tot['fail']}; positions certified {tot['pos_ok']}/{tot['pos']}")
