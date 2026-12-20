"""count the gate's cases (corpus88 programs without adapter/io reasons, battery programs)"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hf_release/c4-vm-minflop"))
sys.path.insert(0, str(ROOT / "tests"))
os.environ["LLMVM_SIGNED_DIVMOD"] = "1"
from c4_min.minparam_frames import netspeed_gate as G  # noqa: E402

c = G.cases("both", "0/1", 2)
print(len(c), sum(1 for n, _ in c if n.startswith("c88:")), sum(1 for n, _ in c if n.startswith("bat:")))
