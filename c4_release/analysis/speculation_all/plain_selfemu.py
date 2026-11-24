"""Plain shipped runtime (stock step(), B=1, CPU) rate on the depth-3 self-emulation
program for a fixed time window (the serial baseline for the speculation table)."""
import json, os, sys
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "specdecode"))
import pipelined_tier2 as P  # noqa: E402
import run_tier2 as RT  # noqa: E402
machine, seconds = sys.argv[1], float(sys.argv[2])
torch.set_num_threads(1)
srcs = dict((n, s) for n, s, _ in P.selfemu_sources())
instrs, code, mem = RT.compile_prog(machine, srcs["selfemu_depth3"])
hs = P.host_state()
r = P.plain_rate(machine, instrs, mem, 10 ** 9, seconds)
r.update(kind="plain_stock_step_B1", machine=machine, program="selfemu_depth3", threads=1, host=hs)
print(json.dumps(r))
json.dump(r, open(os.path.join(P.RESULTS, f"{machine}_selfemu_plain_cpu_t1.json"), "w"), indent=1)
