import json, sys
d = json.load(open(sys.argv[1]))
parts = d["parts"]; incM = d["incM"]; fire = d["fire"]; first = d["first"]
steps = {'CTRL_O': 286, 'IMM': 229, 'PSH': 355, 'LEA': 292, 'LI': 211, 'CMP': 86, 'ADDSUB': 104, 'LEV': 27, 'GENERIC': 93, 'SI': 85, 'MUL': 11, 'DIVMOD': 15, 'BIT': 20, 'LC': 5}
classes = sorted(steps, key=lambda c: -steps[c])
print("step rows per class:", steps)
print("=== per fp32 part (sublayer), per class: fp32 STEP cells in incM / firing / first firing (row, program, cell)")
for li in sorted(parts, key=int):
    names = parts[li]["all"]; ns = set(parts[li]["ns"])
    f = fire.get(li, {}).get("all", {})
    stepc = [n for n in names if n not in ns]
    print(f"sub {li:>2}: {len(names):3d} fp32 units ({len(stepc)} step, {len(ns)} non-step)")
    for cls in classes:
        inc = set(incM[cls])
        cands = [i for i, n in enumerate(names) if n in inc and n not in ns]
        if not cands:
            continue
        fc = f.get(f"step:{cls}", {})
        firing = [(i, fc[str(i)]) for i in cands if fc.get(str(i), 0) > 0]
        totf = sum(c for _, c in firing)
        ff = sorted(((first[f"{li}|all|step|{cls}|{i}"][1], first[f"{li}|all|step|{cls}|{i}"][0], names[i]) for i, _ in firing))
        sf = sorted(names[i] for i, _ in firing)[0] if firing else None
        print(f"     {cls:7s} inc {len(cands):3d} fire {len(firing):3d} fires {totf:5d}  first {ff[0] if ff else None}  sorted-first firing cell: {sf}")
