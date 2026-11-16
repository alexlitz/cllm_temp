"""Plan the 1096 corpus verdict sample: stratified ids -> declarative step
counts -> N lanes balanced by estimated O(steps^2) cost, short-first.

    python corpus_sample_plan.py <root> <ids_csv_file> <n_lanes> <cap> <out_dir>

Writes <out_dir>/lane_<k>.txt (one id per line, ascending cost) and
<out_dir>/plan.json (id, category, decl_steps, lane).
"""

import json
import os
import sys


def main(root, ids_file, n_lanes, cap, out_dir):
    sys.path.insert(0, os.path.join(root, "c4_release"))
    from neural_vm.speculative import DraftVM
    from src.compiler import compile_c
    from tests.test_suite_1000 import generate_test_programs

    ids = [int(x) for x in open(ids_file).read().strip().split(",")]
    tests = generate_test_programs()
    plan = []
    for i in ids:
        src, expected, desc = tests[i]
        code, data = compile_c(src, link_stdlib=True)
        vm = DraftVM(list(code))
        vm.load_data(data)
        n = 0
        while not vm.halted and n < 100000:
            if not vm.step():
                break
            n += 1
        plan.append({"id": i, "desc": desc,
                     "category": desc.split(":")[0].split("_")[0],
                     "decl_steps": n, "expected": expected})
    run = sorted([p for p in plan if p["decl_steps"] <= cap],
                 key=lambda p: p["decl_steps"])
    loads = [0] * n_lanes
    lanes = [[] for _ in range(n_lanes)]
    for p in run:
        k = min(range(n_lanes), key=lambda j: loads[j])
        lanes[k].append(p["id"])
        p["lane"] = k
        loads[k] += p["decl_steps"] ** 2
    os.makedirs(out_dir, exist_ok=True)
    for k, ln in enumerate(lanes):
        with open(os.path.join(out_dir, f"lane_{k}.txt"), "w") as f:
            f.write("\n".join(map(str, ln)) + "\n")
    with open(os.path.join(out_dir, "plan.json"), "w") as f:
        json.dump({"cap": cap, "n_selected": len(plan), "n_run": len(run),
                   "skipped_over_cap": [p for p in plan
                                        if p["decl_steps"] > cap],
                   "plan": plan}, f, indent=1)
    print(f"selected {len(plan)}; running {len(run)} (<= {cap} steps) "
          f"in {n_lanes} lanes; skipped {len(plan) - len(run)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]),
         sys.argv[5])
