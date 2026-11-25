"""The Doom program image as a 0.5B program (docs/SELFHOST_05B.md).

Same image and start state the fp64 runs use (analysis/speculation_all/doom/vendor:
translate_doom of c4_min/doom_nameeq_work/_doom_bytecode.pkl; data segment at 0x10000;
PC 0, SP = BP = 0x10000000, no arguments), built with the 0.5B self-host machinery:
start stub (SP = BP -> 0x10000000), initial-memory section (one IMM/PSH/IMM/SI group per
non-zero data word), then the relocated translated code.  The 0.5B has no I/O opcodes, so
the reference (and the run) can only go as far as the first OPEN/READ/CLOS/PRTF/... step.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

from . import isa
from . import selfhost_05b as SH

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "analysis" / "speculation_all" / "doom" / "vendor"
PKL = Path("/home/alexlitz/Documents/misc/c4_release/c4_release/c4_min/doom_nameeq_work/_doom_bytecode.pkl")
STACK = 0x10000000


def load(pkl: Path = PKL):
    sys.path.insert(0, str(VENDOR))
    from translate import translate_doom
    d = pickle.load(open(pkl, "rb"))
    tcode, _src = translate_doom(d["code"], d["argc_at"])
    mem = {SH.DATA_BASE + i: b & 0xFF for i, b in enumerate(d["data"])}
    stub = [isa.Instr(isa.ADJ, ((STACK + 4 - SH.SEED_SP) // 4) & SH.M32), isa.Instr(isa.ENT, 0)]
    init = SH.init_section(mem)
    pre = stub + init
    body = [isa.Instr(int(op), (int(imm) + len(pre)) & SH.M32 if int(op) in SH.BRANCH_OPS
                      else int(imm) & SH.M32) for op, imm in tcode]
    info = dict(doom_instructions=len(d["code"]), translated=len(tcode), stub=len(stub),
                init=len(init), init_words=len(init) // 4, data_bytes=len(d["data"]),
                program_instructions=len(pre) + len(body))
    return pre + body, info
