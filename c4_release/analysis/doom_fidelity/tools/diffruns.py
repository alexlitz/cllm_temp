#!/usr/bin/env python3
"""diffruns.py A.json B.json -- list runs of differing frames.  *[draft -- AI-written, pending review]*"""
import json, sys
a = json.load(open(sys.argv[1]))["frames"]; b = json.load(open(sys.argv[2]))["frames"]
n = min(len(a), len(b)); d = [i for i in range(n) if a[i]["sha256"] != b[i]["sha256"]]
runs = []
for i in d:
    if runs and runs[-1][1] == i - 1: runs[-1][1] = i
    else: runs.append([i, i])
print(f"{n - len(d)}/{n} equal; runs: " + " ".join(f"{s}-{e}" if s != e else f"{s}" for s, e in runs[:40]))
