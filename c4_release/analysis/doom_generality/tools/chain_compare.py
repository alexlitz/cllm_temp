#!/usr/bin/env python3
"""The Doom host rule's stdout hash chain over a native build's frame lines (tools/native/*: one 128,000-char line
per frame) against the frame reference's chain (tools/vm_ref.py: `tool_hash_chain`, the chain E1M1Tool keeps over every
drained line): equal chains = the same stdout for the whole run.  *[draft -- AI-written, pending review]*

    python analysis/doom_generality/tools/chain_compare.py --reference REF.json --native native_out.txt|- [--lines N] --out X.json
"""
import argparse
import hashlib
import json
from pathlib import Path


def chain(lines):
    h = ""
    for ln in lines:
        h = hashlib.sha256(h.encode() + ln + b"\n").hexdigest()
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True)
    ap.add_argument("--native", required=True)
    ap.add_argument("--lines", type=int, default=None, help="compare the first N lines only")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ref = json.loads(Path(a.reference).read_text())
    if a.native == "-":
        # streamed (a 12,001-frame run is 1.5 GB of text: never stored)
        import sys
        c, n, lens = "", 0, set()
        for ln in sys.stdin.buffer:
            if a.lines and n >= a.lines:
                break
            assert ln.endswith(b"\n"), "the native output must end with a newline"
            c = hashlib.sha256(c.encode() + ln).hexdigest()
            n += 1
            lens.add(len(ln) - 1)
        lens = sorted(lens)
    else:
        data = Path(a.native).read_bytes()
        lines = data.split(b"\n")
        assert lines[-1] == b"", "the native output must end with a newline"
        lines = lines[:-1]
        if a.lines:
            lines = lines[:a.lines]
        lens = sorted(set(len(x) for x in lines))
        c = chain(lines)
        n = len(lines)
    out = dict(reference=a.reference, native=a.native, lines=n, line_lengths=lens, native_chain=c,
               reference_chain=ref.get("tool_hash_chain"), equal=(c == ref.get("tool_hash_chain")),
               reference_frames=ref.get("n_frames"))
    print(json.dumps(out))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1))
    return 0 if out["equal"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
