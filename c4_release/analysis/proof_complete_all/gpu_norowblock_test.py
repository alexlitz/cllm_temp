"""TEST (not a proof): v2 speculative lanes on GPU WITHOUT --rowblock (B=64, S=140, CUDA graph),
corpus1096 programs <= 9,000 trace tokens, every emitted token vs the reference trace.
On v1 this configuration flipped DIV/MOD bytes on 189/1,053 programs (SPECULATION_ALL_MODELS §2)."""
import json, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
C4 = HERE.parents[1] / "c4_min"
out = HERE / "results" / "gpu_norowblock_v2.json"
cmd = [sys.executable, "spec_qwen05b.py", "--stage", "gate", "--set", "corpus1096", "--device", "cuda:0",
       "--graph", "--batch", "64", "--S", "140", "--rowblock", "0", "--max-tokens", "9000", "--output", str(out)]
rc = subprocess.call(cmd, cwd=C4, env={**__import__("os").environ, "PYTHONHASHSEED": "0"})
rep = json.loads(out.read_text())
n, ex = rep["programs"], rep["exact"]
if rc == 0 and n and ex == n:
    print(f"PROOF_RESULT: PROVEN TEST v2 GPU spec lanes without rowblock (B=64,S=140,graph): {ex}/{n} programs exact, {rep['tokens']} tokens")
else:
    print(f"PROOF_RESULT: REFUTED TEST v2 GPU without rowblock: {ex}/{n} exact; first {rep['not_exact'][:3]}")
    sys.exit(1)
