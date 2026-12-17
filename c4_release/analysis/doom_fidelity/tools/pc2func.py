#!/usr/bin/env python3
"""pc2func.py SYMS.json < lines with pc_idx=N -- annotate with the containing function.
*[draft -- AI-written, pending review]*"""
import bisect, json, re, sys
f = sorted((v, k) for k, v in json.load(open(sys.argv[1])).items())
starts = [v for v, _ in f]
for line in sys.stdin:
    m = re.search(r"pc_idx=(\d+)", line)
    if m:
        i = bisect.bisect_right(starts, int(m.group(1))) - 1
        line = line.rstrip() + f"  in {f[i][1]}+{int(m.group(1)) - f[i][0]}\n"
    sys.stdout.write(line)
