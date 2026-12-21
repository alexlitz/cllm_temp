"""(round 9) v11's opcode-class coverage per gate shard (v11 alone, the gate's chunking).  *[draft -- AI-written, pending
review]*"""
import json
import os
import sys

if os.environ.get("PYTHONHASHSEED") != "0" or os.environ.get("LLMVM_SIGNED_DIVMOD") != "1":
    os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0", "LLMVM_SIGNED_DIVMOD": "1",
                                                            "NS11_CLASSCOUNT": "1"})
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "tests"))
import numpy as np  # noqa: E402

from c4_min.minparam_frames import codec as C, run as RR  # noqa: E402
from c4_min.minparam_frames.batch_u_check import get  # noqa: E402
from c4_min.minparam_frames.doom_gpu import make_runner  # noqa: E402
from c4_min.minparam_frames.netspeed_gate import cases  # noqa: E402

spec, net = get("fp32", "doom")
G = make_runner(net, os.environ.get("DEV", "cuda:1"), ev="v11")
out = {}
for sh in range(4):
    G.stats = {k: v for k, v in G.stats.items() if not k.startswith("v11_opc_")}
    progs = {}
    for name, code in cases("both", f"{sh}/4", 2):
        ref, want = RR.reference_tokens(code)
        if ref["status"] != "halted":
            continue
        want = [t - C.VBASE for t in want]
        prompt = [t - C.VBASE for t in C.build_prompt(code, fetch24=True)]
        seq = prompt + want[:-1]
        G.reset()
        b = [0, len(prompt)] + list(range(len(prompt) + 280, len(seq), 280)) + [len(seq)]
        before = {k: v for k, v in G.stats.items() if k.startswith("v11_opc_")}
        for x, y in zip(b[:-1], b[1:]):
            if y > x:
                G.feed_chunk(np.asarray(seq[x:y], np.int64))
        for k, v in G.stats.items():
            if k.startswith("v11_opc_") and v != before.get(k, 0):
                progs.setdefault(k[8:], []).append(name)
    out[sh] = {k[8:]: v for k, v in G.stats.items() if k.startswith("v11_opc_")}
    print(sh, json.dumps(out[sh]), {k: v[:3] for k, v in progs.items() if k in ("LC", "SI", "DIVMOD", "MUL", "BIT")}, flush=True)
