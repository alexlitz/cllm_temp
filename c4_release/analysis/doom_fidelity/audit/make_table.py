#!/usr/bin/env python3
"""make_table.py CLASSIFIED_FIDELITY.json AUDIT_COMMITTED.json -- write sites.json / sites.tsv:
vanilla line <-> committed-port line <-> fidelity-port line, with status.  *[draft -- AI-written, pending review]*"""
import json, sys
fin = json.load(open(sys.argv[1])); orig = json.load(open(sys.argv[2]))
k = lambda s: (s["file"], s["line"], s["class"], s["detail"], s["func"])
om = {k(s): s for s in orig}
rows = []
for s in fin:
    o = om.get(k(s), {})
    rows.append({"vanilla": f"{s['file']}:{s['line']}", "func": s["func"], "class": s["class"], "detail": s["detail"],
                 "vanilla_text": s["vanilla"], "port_line_committed": o.get("port_line"), "port_text_committed": o.get("port"),
                 "port_line_fidelity": s.get("port_line"), "port_text_fidelity": s.get("port"),
                 "reached": s["reached"], "status": s["status"]})
json.dump(rows, open("sites.json", "w"), indent=1)
with open("sites.tsv", "w") as f:
    f.write("vanilla\tfunction\tclass\tstatus\treached\tport_line_committed\tport_line_fidelity\tvanilla_text\tport_text_fidelity\n")
    for r in rows:
        f.write("\t".join(str(x).replace("\t", " ") for x in [r["vanilla"], r["func"], r["class"], r["status"], r["reached"],
                r["port_line_committed"], r["port_line_fidelity"], r["vanilla_text"], r["port_text_fidelity"]]) + "\n")
print(len(rows), "sites")
