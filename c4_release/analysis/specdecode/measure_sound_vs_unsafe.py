#!/usr/bin/env python3
"""Throughput of the tier-2 fast path under the SOUND default acceptance rule vs the
old UNSAFE register-only rule, on the configurations of docs/SPECDECODE_E2E_THROUGHPUT.md.

Each configuration runs ``run_tier2.py`` in a subprocess (so at most ONE GPU process
exists at a time), with the sound rule and the unsafe rule back to back in the same
process (bench: ``--measure-unsafe-baseline``) or in two consecutive processes (corpus),
so both see the same contention.  Before every GPU subprocess the driver waits until a
GPU has ``--need-mib`` free and pins the subprocess to it; an nvidia-smi snapshot is
stored with every row.  Results: results_sound_vs_unsafe_<tag>.json.

    python analysis/specdecode/measure_sound_vs_unsafe.py --part gpu   # queue job, gpu: true
    python analysis/specdecode/measure_sound_vs_unsafe.py --part cpu   # queue job
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

GPU_CONFIGS = [
    # (tag, run_tier2 args) -- the doc's rows
    ("fp64_loop300k_graph_b4096_k250",
     "bench --machine fp64 --only loop300k --device cuda:0 --mode graph --B 4096 --K 250 "
     "--max-rounds 2 --measure-unsafe-baseline"),
    ("fp64_loop300k_eager_b4096_k250",
     "bench --machine fp64 --only loop300k --device cuda:0 --mode eager --B 4096 --K 250 "
     "--max-rounds 2 --measure-unsafe-baseline"),
    ("fp32_shiftmix_graph_b4096_k100",
     "bench --machine fp32 --only shiftmix --device cuda:0 --mode graph --B 4096 --K 100 "
     "--max-rounds 1 --measure-unsafe-baseline"),
    ("corpus_fp64_gpu_graph_sound", "corpus --machine fp64 --device cuda:0 --mode graph "
     "--B 4096 --K 64 --gate"),
    ("corpus_fp64_gpu_graph_unsafe", "corpus --machine fp64 --device cuda:0 --mode graph "
     "--B 4096 --K 64 --unsafe-register-only-acceptance"),
    ("corpus_fp32_gpu_graph_sound", "corpus --machine fp32 --device cuda:0 --mode graph "
     "--B 4096 --K 64 --gate"),
    ("corpus_fp32_gpu_graph_unsafe", "corpus --machine fp32 --device cuda:0 --mode graph "
     "--B 4096 --K 64 --unsafe-register-only-acceptance"),
]
CPU_CONFIGS = [
    ("corpus_fp64_cpu_sound", "corpus --machine fp64 --B 512 --K 64 --gate"),
    ("corpus_fp64_cpu_unsafe", "corpus --machine fp64 --B 512 --K 64 "
     "--unsafe-register-only-acceptance"),
    ("corpus_fp32_cpu_sound", "corpus --machine fp32 --B 512 --K 64 --gate"),
    ("corpus_fp32_cpu_unsafe", "corpus --machine fp32 --B 512 --K 64 "
     "--unsafe-register-only-acceptance"),
]


def smi():
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,"
                            "memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20).stdout
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                               "--format=csv,noheader,nounits"], capture_output=True,
                              text=True, timeout=20).stdout
        gpus = [[int(x) for x in l.split(",")] for l in q.strip().splitlines()]
        return dict(time=time.strftime("%H:%M:%S"),
                    gpus=[dict(index=g[0], util=g[1], used_mib=g[2], total_mib=g[3])
                          for g in gpus],
                    compute_apps=len([a for a in apps.splitlines() if a.strip()]),
                    loadavg=os.getloadavg()[0])
    except Exception as e:
        return dict(error=str(e)[:100], loadavg=os.getloadavg()[0])


def wait_gpu(need_mib, max_wait_s):
    t0 = time.time()
    while True:
        s = smi()
        free = [(g["total_mib"] - g["used_mib"], g["index"]) for g in s.get("gpus", [])]
        if free and max(free)[0] >= need_mib:
            return max(free)[1], s, time.time() - t0
        if time.time() - t0 > max_wait_s:
            return None, s, time.time() - t0
        time.sleep(30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["gpu", "cpu"], required=True)
    ap.add_argument("--need-mib", type=int, default=3000)
    ap.add_argument("--max-wait-s", type=int, default=5400)
    ap.add_argument("--only", nargs="*", help="config tag prefixes to run")
    ap.add_argument("--name", default=None, help="output suffix (default: --part)")
    args = ap.parse_args()
    cfgs = GPU_CONFIGS if args.part == "gpu" else CPU_CONFIGS
    if args.only:
        cfgs = [c for c in cfgs if any(c[0].startswith(o) for o in args.only)]
    name = args.name or args.part
    out = []
    fails = []
    for tag, a in cfgs:
        env = dict(os.environ, PYTHONHASHSEED="0")
        row = dict(tag=tag, args=a)
        if args.part == "gpu":
            idx, snap, waited = wait_gpu(args.need_mib, args.max_wait_s)
            row.update(nvidia_smi_before=snap, waited_for_gpu_s=round(waited))
            if idx is None:
                row["skipped"] = f"no GPU with {args.need_mib} MiB free in {args.max_wait_s}s"
                out.append(row)
                fails.append(tag)
                print(tag, row["skipped"], flush=True)
                continue
            env["CUDA_VISIBLE_DEVICES"] = str(idx)
            row["physical_gpu"] = idx
        else:
            row["loadavg_before"] = os.getloadavg()[0]
        cmd = [PY, os.path.join(HERE, "run_tier2.py")] + a.split() + ["--tag", "sv_" + tag]
        t0 = time.time()
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
        row.update(exit=p.returncode, wall_s=round(time.time() - t0, 1),
                   stdout_tail=p.stdout.splitlines()[-6:], stderr_tail=p.stderr[-800:])
        if args.part == "gpu":
            row["nvidia_smi_after"] = smi()
        else:
            row["loadavg_after"] = os.getloadavg()[0]
        kind = "bench" if a.startswith("bench") else "corpus"
        path = os.path.join(HERE, f"results_tier2_{kind}_sv_{tag}.json")
        if p.returncode == 0 and os.path.exists(path):
            d = json.load(open(path))
            row["results"] = d if kind == "bench" else d["summary"]
        else:
            fails.append(tag)
        out.append(row)
        print(tag, "exit", p.returncode, row["wall_s"], "s |", " ".join(row["stdout_tail"][-2:]),
              flush=True)
        json.dump(out, open(os.path.join(HERE, f"results_sound_vs_unsafe_{name}.json"),
                            "w"), indent=1)
    # summary table
    print("\nconfig | rule | accepted | rejected | verify acc/s | e2e acc/s")
    for r in out:
        res = r.get("results")
        if res is None:
            continue
        rows = res if isinstance(res, list) else [res]
        for x in rows:
            print(f"{r['tag']} | {x.get('acceptance_rule')} | "
                  f"{x.get('accepted', x.get('accepted_steps'))} | "
                  f"{x.get('divergences', x.get('divergent_steps'))} | "
                  f"{x['accepted_per_s_verify']:.0f} | {x['accepted_per_s_e2e']:.0f}")
    if fails:
        print(f"PROOF_RESULT: REFUTED [{args.part}] configs failed or skipped: {fails}")
        return 1
    print(f"PROOF_RESULT: PROVEN [{args.part}] {len(out)} throughput configs measured "
          f"(sound default vs UNSAFE register-only), results_sound_vs_unsafe_{name}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
