"""final per-part choice: step-row parts -> step:CLASS with the most fires among the part's fp32 STEP cells in the class's
M closure; sub 43 -> tail:CLASS; sub 41 -> M:L; plus one P:L control (most fires over all parts)."""
import json, sys, re, ast
d = json.load(open(sys.argv[1]))
log = open(sys.argv[2]).read()
order = ast.literal_eval(re.search(r"control fp32_part_cell_removed_imm \{'programs': (\[.*?\]), 'n_programs'", log).group(1))
rank = {n: i for i, n in enumerate(order)}
parts = d["parts"]; fire = d["fire"]; first = d["first"]; incM = d["incM"]; incT = d["incT"]; M_rows = d["M_rows"]; P_rows = d["P_rows"]
steps = ['CTRL_O', 'IMM', 'PSH', 'LEA', 'LI', 'CMP', 'ADDSUB', 'LEV', 'SI', 'MUL', 'DIVMOD', 'BIT', 'LC']
Be = d["Be"]
out = {}
for li in sorted(parts, key=int):
    names = parts[li]["all"]; ns = set(parts[li]["ns"])
    stepc = [n for n in names if n not in ns]
    cands = []
    if stepc and int(li) < Be:
        for cls in steps:
            for u, n in enumerate(names):
                if n in ns or n not in set(incM[cls]):
                    continue
                c = fire.get(li, {}).get("all", {}).get(f"step:{cls}", {}).get(str(u), 0)
                if c:
                    prog, row = first[f"{li}|all|step|{cls}|{u}"]
                    cands.append(dict(tag=f"step:{cls}", cell=n, fires=c, first_prog=prog, first_row=row, prog_rank=rank[prog]))
    elif stepc and int(li) >= Be:
        for cls in steps:
            for u, n in enumerate(names):
                if n not in set(incT[cls]):
                    continue
                c = fire.get(li, {}).get("all", {}).get(f"step:{cls}", {}).get(str(u), 0)
                if c:
                    prog, row = first[f"{li}|all|step|{cls}|{u}"]
                    cands.append(dict(tag=f"tail:{cls}", cell=n, fires=c, first_prog=prog, first_row=row, prog_rank=rank[prog]))
    if not cands:                                   # a part without step cells: its non-step cells on M byte rows
        for u, n in enumerate(names):
            if n not in ns:
                continue
            for L in range(1, 35):
                if n not in set(M_rows[str(L)]):
                    continue
                c = fire.get(li, {}).get("ns", {}).get(f"byte:{L}", {}).get(str(u), 0)
                if c:
                    prog, row = first[f"{li}|ns|byte|{L}|{u}"]
                    cands.append(dict(tag=f"M:{L}", cell=n, fires=c, first_prog=prog, first_row=row, prog_rank=rank[prog]))
        if not cands:                               # ... or on T's step rows through the "all" pack
            for cls in steps:
                for u, n in enumerate(names):
                    if n not in set(incT[cls]):
                        continue
                    c = fire.get(li, {}).get("all", {}).get(f"step:{cls}", {}).get(str(u), 0)
                    if c:
                        prog, row = first[f"{li}|all|step|{cls}|{u}"]
                        cands.append(dict(tag=f"tail:{cls}", cell=n, fires=c, first_prog=prog, first_row=row, prog_rank=rank[prog]))
    if not cands:
        out[li] = None
        print(f"sub {li:>2}: no candidate")
        continue
    best = sorted(cands, key=lambda c: (-c["fires"], c["prog_rank"], c["cell"]))[0]
    out[li] = best
    print(f"sub {li:>2}: {best['tag']:12s} {best['cell']:16s} fires {best['fires']:5d} first (prog #{best['prog_rank']+1} {best['first_prog']}, row {best['first_row']})")
# one P byte-row control (the ns + cast path on P's memory-key rows): most fires over all parts
pc = []
for li in sorted(parts, key=int):
    ns = parts[li]["ns"]
    for u, n in enumerate(ns):
        for L in range(1, 35):
            if n not in set(P_rows[str(L)]):
                continue
            c = fire.get(li, {}).get("ns", {}).get(f"byte:{L}", {}).get(str(u), 0)
            if c:
                prog, row = first[f"{li}|ns|byte|{L}|{u}"]
                pc.append(dict(li=int(li), tag=f"P:{L}", cell=n, fires=c, first_prog=prog, first_row=row, prog_rank=rank[prog]))
pc.sort(key=lambda c: (-c["fires"], c["prog_rank"], c["cell"]))
print("P byte-row candidates (top 5):", [(c["li"], c["tag"], c["cell"], c["fires"], c["first_prog"], c["first_row"]) for c in pc[:5]])
out["_P"] = pc[0]
json.dump(out, open(sys.argv[3], "w"), indent=1)
