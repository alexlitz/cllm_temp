"""Minimal reproducer (teacher-forced = the literal AR loop up to the first error):
the canonical 0.5B emits STK' = 0 instead of 0x19c613ba at step 6 of a 9-instruction
program.  Found by p05b_hyp_battery (random program rand106, seed 0)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p05b_harness as H
from c4_min import isa

P = isa.assemble
FAIL = P([("IMM", 0), ("PSH", 0), ("IMM", 0xE9AFA682), ("OR", 0), ("IMM", 0x19C613BA),
          ("PSH", 0), ("IMM", 0x15), ("ADD", 0), ("HALT", 0)])
PASS_NO_POP = P([("IMM", 0), ("PSH", 0), ("IMM", 0xE9AFA682), ("OR", 0), ("IMM", 0x19C613BA),
                 ("PSH", 0), ("IMM", 0x15), ("HALT", 0)])
PASS_OTHER_A = P([("IMM", 0), ("PSH", 0), ("IMM", 5), ("OR", 0), ("IMM", 0x19C613BA),
                  ("PSH", 0), ("IMM", 0x15), ("NE", 0), ("HALT", 0)])
m = H.model()
for name, code in (("FAIL", FAIL), ("PASS_NO_POP", PASS_NO_POP), ("PASS_OTHER_A", PASS_OTHER_A)):
    r = H.check_program(m, code)
    print(name, "wrong positions", r["wrong"])
