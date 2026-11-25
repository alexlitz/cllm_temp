"""Can the framed fp64/fp32 machines (base or I/O builds) take the Doom bytecode?  Measured probe.
*[draft — AI-written, pending review]*

Loads the Doom bytecode used by test/doom-on-minparam (c4_min/doom_nameeq_work/_doom_bytecode.pkl,
not committed; pass --pkl), translates it to the 4-byte-slot frame ABI with that branch's
translate.py (pass --translate-dir), then tries to build the frame prompt and checks every
opcode against the frame networks' opcode embedding.

    python -m c4_min.minparam_frames.doom_probe --pkl .../_doom_bytecode.pkl \
        --translate-dir .../c4_min/doom_minparam --out analysis/spec_frames/doom_probe.json
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "c4_release"))


class _Ins:
    def __init__(self, op, imm):
        self.op, self.imm = op, imm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", type=Path, required=True)
    ap.add_argument("--translate-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from c4_min.minparam_frames import codec as C, frame as F
    d = pickle.load(open(a.pkl, "rb"))
    spec = importlib.util.spec_from_file_location("doom_translate", a.translate_dir / "translate.py")
    T = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(T)
    tr, src_of = T.translate_doom(d["code"], d["argc_at"])
    ops = collections.Counter(int(op) for op, _ in tr)
    out = dict(doom_instructions=len(d["code"]), translated_instructions=len(tr), data_bytes=len(d["data"]),
               opcodes={str(k): v for k, v in sorted(ops.items())},
               frame_opcode_onehots=F.NOPS, prompt_index_bytes=2, prompt_max_instructions=65536)
    out["opcodes_outside_frame_vocab"] = {str(k): v for k, v in sorted(ops.items()) if k >= F.NOPS}
    try:
        p = C.build_prompt([_Ins(op, imm) for op, imm in tr])
        out["prompt"] = dict(built=True, tokens=len(p))
    except ValueError as e:
        out["prompt"] = dict(built=False, error=str(e))
    out["instructions_beyond_fetch_range"] = max(0, len(tr) - 65536)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
