#!/usr/bin/env python3
"""cmp_hashes.py A.json B.json -- frames equal, first differing frame.  *[draft -- AI-written, pending review]*"""
import json, sys
a = json.load(open(sys.argv[1]))["frames"]; b = json.load(open(sys.argv[2]))["frames"]
n = min(len(a), len(b)); eq = sum(1 for i in range(n) if a[i]["sha256"] == b[i]["sha256"])
first = next((i for i in range(n) if a[i]["sha256"] != b[i]["sha256"]), None)
print(f"{eq}/{n} equal; first differing frame: {first}; lens {len(a)} {len(b)}")
