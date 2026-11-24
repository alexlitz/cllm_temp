"""The 0.5B package's slow gates (tests/test_slow.py) re-run as shardable queue jobs on CPU,
against the SHIPPED sparse weights (build hash checked against build_manifest.json).

    python3 q05b_pkg_gate.py --pkg <llmvm-qwen2.5-0.5b dir> --gate battery
    python3 q05b_pkg_gate.py --pkg <dir> --gate corpus88 --shard i/n [--limit k]

Same pass rule as test_slow.py: every emitted frame equals the reference (r["exact"]) and,
for the corpus, exit == expected mod 2^32.  Programs the adapter refuses (ValueError) are
counted as skipped, never as passes.  Final line PROOF_RESULT: PROVEN (all selected pass, no
skips, full selection) / REFUTED (first failure) / INCONCLUSIVE (skips or a partial slice).
"""
import argparse
import json
import os
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--gate", choices=["battery", "corpus88"], required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=900)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--min-free-gb", type=float, default=4.0)
    a = ap.parse_args()
    pkg = os.path.abspath(a.pkg)
    sys.path.insert(0, pkg)
    device = a.device
    if device == "cuda":                     # wait for a GPU with enough free memory
        import subprocess
        while True:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout.split()
            free = [float(x) / 1024 for x in out]
            best = max(range(len(free)), key=lambda k: free[k])
            if free[best] >= a.min_free_gb:
                device = f"cuda:{best}"
                print(f"using {device} ({free[best]:.1f} GB free)", flush=True)
                break
            print(f"waiting for {a.min_free_gb} GB free GPU memory (have {free})", flush=True)
            time.sleep(60)
    from llmvm_qwen05b import api, sparse_io
    man = json.load(open(os.path.join(pkg, "build_manifest.json")))
    t0 = time.time()
    model = api.load_sparse(os.path.join(pkg, "weights", "llmvm_qwen05b.sparse.npz"), device=device)
    sha = sparse_io.state_dict_sha256(model)
    print(f"loaded {time.time() - t0:.0f}s state_dict_sha256 {sha[:12]} manifest {man['state_dict_sha256'][:12]}",
          flush=True)
    if sha != man["state_dict_sha256"]:
        print("PROOF_RESULT: REFUTED loaded weights do not match the build manifest hash")
        sys.exit(1)
    i, n = (int(x) for x in a.shard.split("/"))
    if a.gate == "battery":
        items = [(k, code, None) for k, code in api._M._programs().items()]
    else:
        sample = json.load(open(os.path.join(pkg, "tests", "corpus_sample.json")))
        items = [(p["id"], p["src"], p["expected"] & 0xFFFFFFFF) for p in sample]
    total = len(items)
    items = [it for j, it in enumerate(items) if j % n == i]
    if a.limit:
        items = items[:a.limit]
    print(f"{a.gate}: {len(items)} of {total} selected (shard {a.shard}, limit {a.limit})", flush=True)
    passed, skipped, tokens = 0, [], 0
    for name, prog, want in items:
        t = time.time()
        if a.gate == "battery":
            code, ms = prog, 64
        else:
            try:
                code = api.compile_c(prog)
            except ValueError as exc:
                skipped.append(name); print(f"SKIP {name}: {exc}", flush=True); continue
            ms = a.max_steps
        try:
            r = api.check(model, code, max_steps=ms)
        except ValueError as exc:
            skipped.append(name); print(f"SKIP {name}: {exc}", flush=True); continue
        ok = r["exact"] and (want is None or r["exit_code"] == want)
        tokens += 35 * r["steps"]
        print(f"{'PASS' if ok else 'FAIL'} {name}: steps {r['steps']} exit {r.get('exit_code')} "
              f"{time.time() - t:.0f}s", flush=True)
        if not ok:
            print(f"PROOF_RESULT: REFUTED {a.gate} {name}: exact={r['exact']} exit={r.get('exit_code')} "
                  f"want={want} first_bad={str(r.get('first_bad'))[:200]}")
            sys.exit(1)
        passed += 1
    wall = time.time() - t0
    msg = f"{a.gate} shard {a.shard}: {passed} passed, {len(skipped)} skipped of {len(items)} ({tokens} frame tokens, {wall:.0f}s)"
    if skipped or a.limit:
        print(f"PROOF_RESULT: INCONCLUSIVE {msg}; skipped={skipped}")
        sys.exit(3)
    print(f"PROOF_RESULT: PROVEN {msg} on weights {sha[:12]}")


if __name__ == "__main__":
    main()
