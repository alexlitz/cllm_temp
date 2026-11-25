"""Write the v4-divide proof / test jobs into ~/c4_runs/proof_queue/pending (temp name + rename)."""
import json, os, sys
from pathlib import Path
Q = Path.home() / "c4_runs/proof_queue/pending"
WT = Path(__file__).resolve().parents[3]          # worktree root
C4 = WT / "c4_release"; HERE = C4 / "analysis/rebuild_05b_v4_divide"; R16 = C4 / "analysis/proof_05b_radix16"
VAR = os.environ.get("V4_VARIANT", "v4")          # v4 | v4b | v3v4b
NPZ = Path.home() / {"v4": "c4_runs/v4_divide/v4a.sparse.npz", "v4b": "c4_runs/v4_divide/v4b.sparse.npz",
                     "v3v4b": "c4_runs/v4_divide/v3v4b.sparse.npz"}[VAR]
UNITS = HERE / ("units_v4.json" if VAR == "v4" else "units_v4b.json")
SHA = {"v4": "54cb882d", "v4b": "eb37ad3c", "v3v4b": "3528187f"}[VAR]
DIV = "v4" if VAR == "v4" else "v4b"
PFX = {"v4": "v4div", "v4b": "v4bdiv", "v3v4b": "v3v4bdiv"}[VAR]
G = Path.home() / "c4_runs/v4_divide/gates"
AUTH = "rebuild/05b-v4-divide"
jobs = []


def job(id_, claim, method, domain, cwd, cmd, threads=2, timeout=3600, mem=4, **kw):
    id_ = id_.replace("v4div", PFX, 1) + os.environ.get("JOB_SUFFIX", "")
    jobs.append(dict(id=id_, target="0.5B v4 divide (order-free exact radix-16)", claim=claim, method=method,
                     domain=domain, cwd=str(cwd), cmd=cmd, threads=threads, timeout_s=timeout, mem_gb=mem,
                     author=AUTH, **kw))


env16 = f"RADIX16_UNITS={UNITS} RADIX16_SES_OUT={HERE}/ses_z3_result_{VAR}.json OMP_NUM_THREADS=2"
which = sys.argv[1] if len(sys.argv) > 1 else "proofs"
if which == "proofs":
    job("v4div-npz-provenance", f"{NPZ.name} is array-for-array the sparse export of a fresh build(divide='v4') (sha {SHA}...)",
        "other", "whole artifact", HERE, f"PYTHONPATH={C4} python3 npz_provenance.py {NPZ} --divide {DIV} --version {3 if VAR == 'v3v4b' else 2}", mem=6, timeout=1800)
    job("v4div-units-provenance", "units_v4.json is byte-identical to a fresh extraction of the div units from build(divide='v4')",
        "other", "whole artifact", R16, f"RADIX16_DIVIDE={DIV} {env16} python3 extract.py --verify", mem=6, timeout=1800)
    job("v4div-order-free", "every DIV/MOD accumulator of L2..L23 (gate/up dot products, silu regimes, ON products, down rows, "
        "residual adds) of the v4 build is exact in every fp32 summation order incl. FMA, for all 32-bit a, b (big/small/b=0, DIV/MOD)",
        "Z3+EXH(symbolic interval/grid)", "all a, b in [0,2^32), all reachable digit states", HERE,
        f"RADIX16_UNITS={UNITS} python3 order_free.py --layers 2:24 --json {HERE}/order_free_{VAR}_result.json", timeout=1800)
    job("v4div-ses-z3", "v4 digit-step lemmas B1/B2(clamped NH)/B3/BA, S1/S2 and the radix-16 invariant under exact semantics",
        "Z3", "full integer limb domains", R16, f"{env16} python3 ses_z3.py", timeout=3000)
    job("v4div-l2-setup", "v4 L2 setup: any-order exact gate/up (incl. FMA), flags for every b class incl. b=0, operand packing",
        "EXH", "all b classes, all pack values", R16, f"{env16} python3 l2_setup.py", timeout=1800)
    job("v4div-decoders", "v4 MOD decoders (small, big, byte 2) bit-exact on exact limb inputs; write nothing under DIV",
        "EXH", "small all b<=255 r<b; big all limbs; byte2 all v<256", R16, f"{env16} python3 decoders.py", timeout=1800)
    job("v4div-fp32-small", "v4 small-divisor digit steps 0..7 bit-exact in SEQ32 fp32",
        "EXH", "all 1<=b<=255, u<16b, a nibble, DIV/MOD, digits 0..7", R16,
        f"for d in 0 1 2 3 4 5 6 7; do {env16} python3 fp32_small.py --digit $d | tee /tmp/v4small_$d.log | tail -1; "
        f"grep -q 'PROOF_RESULT: PROVEN' /tmp/v4small_$d.log || {{ echo 'PROOF_RESULT: REFUTED digit '$d; exit 1; }}; done; "
        f"echo 'PROOF_RESULT: PROVEN v4 small-divisor digit steps 0..7 (all eight fp32_small digit jobs PROVEN)'", timeout=7200)
    for o in ("posfirst", "negfirst"):
        job(f"v4div-ordercex-divgate-{o}", f"no emitted token of the 34-program divmod gate changes when every linear map of the v4 "
            f"0.5B is summed sequentially in '{o}' order (the order that REFUTED v2: mod_below pos 111)",
            "TEST", "divgate 34 programs, one adversarial order", HERE,
            f"python3 on_weights.py {NPZ} order_cex.py --set divgate --order {o} --where all; rc=$?; "
            f"if [ $rc = 2 ]; then echo 'PROOF_RESULT: PROVEN TEST PASS no token changed under {o} on all 108 matrices (34 divgate programs, v4 {SHA})'; exit 0; fi; exit $rc",
            timeout=5400)
    job("v4div-a5-coo", "teacher-forced 34-program divmod gate on v4: 0 wrong positions under CSR, COO and reversed-COO orders",
        "TEST", "divgate 34 programs x 3 orders", HERE, f"python3 a5_test.py {NPZ}", timeout=3600)
    for i in range(4):
        job(f"v4div-cif-divgate-{i}of4", f"CIF certification of divgate shard {i}/4 on v4: every fp32 execution in F emits the reference trace",
            "other", f"divgate shard {i}/4", HERE,
            f"python3 on_weights.py {NPZ} cif_run.py --set divgate --shard {i}/4 --out {HERE}/results/cif_divgate_{i}of4_{VAR}.json",
            timeout=10800, mem=6)
    for i in range(8):
        job(f"v4div-cif-divmod-{i}of8", f"CIF certification of the 128-program divmod edge grid shard {i}/8 on v4",
            "other", f"divmod edge grid shard {i}/8", HERE,
            f"python3 on_weights.py {NPZ} cif_run.py --set divmod --shard {i}/8 --out {HERE}/results/cif_divmod_{i}of8_{VAR}.json",
            timeout=10800, mem=6)
    job("v4div-chain-orders", "BATTERY: div-unit chain L2..L23 under 6 summation orders equals exact arithmetic value-for-value",
        "TEST", "10,018 pairs x DIV/MOD x 6 orders (sampled)", HERE,
        f"RADIX16_UNITS={UNITS} OMP_NUM_THREADS=2 python3 chain_orders.py --n 10000 --json {HERE}/results/chain_orders_{VAR}.json",
        timeout=14400, mem=5)
elif which == "v3v4b-proofs":
    # the v3+v4b export: provenance in the merged tree, then the token-level order checks and the CIF
    WT3 = Path.home() / "c4_wt/v4-on-v3/c4_release/analysis/rebuild_05b_v4_divide"
    job("v4div-npz-provenance", f"{NPZ.name} is array-for-array the sparse export of a fresh build(version=3, divide='v4b') ({SHA}...)",
        "other", "whole artifact", WT3, f"PYTHONPATH={WT3.parents[1]} python3 npz_provenance.py {NPZ} --divide v4b --version 3", mem=6, timeout=1800)
    for o in ("posfirst", "negfirst"):
        job(f"v4div-ordercex-divgate-{o}", f"no emitted token of the 34-program divmod gate changes when every linear map of v3+v4b is summed in '{o}' order",
            "TEST", "divgate 34 programs, one adversarial order", HERE,
            f"python3 on_weights.py {NPZ} order_cex.py --set divgate --order {o} --where all; rc=$?; "
            f"if [ $rc = 2 ]; then echo 'PROOF_RESULT: PROVEN TEST PASS no token changed under {o} on all 108 matrices (34 divgate programs, {VAR} {SHA})'; exit 0; fi; exit $rc",
            timeout=5400)
    job("v4div-a5-coo", "teacher-forced 34-program divmod gate on v3+v4b: 0 wrong positions under CSR, COO and reversed-COO orders",
        "TEST", "divgate 34 programs x 3 orders", HERE, f"python3 a5_test.py {NPZ}", timeout=3600)
    for i in range(4):
        job(f"v4div-cif-divgate-{i}of4", f"CIF certification of divgate shard {i}/4 on {VAR}", "other", f"divgate shard {i}/4", HERE,
            f"python3 on_weights.py {NPZ} cif_run.py --set divgate --shard {i}/4 --out {HERE}/results/cif_divgate_{i}of4_{VAR}.json",
            timeout=10800, mem=6)
    for i in range(8):
        job(f"v4div-cif-divmod-{i}of8", f"CIF certification of the 128-program divmod edge grid shard {i}/8 on {VAR}", "other",
            f"divmod edge grid shard {i}/8", HERE,
            f"python3 on_weights.py {NPZ} cif_run.py --set divmod --shard {i}/8 --out {HERE}/results/cif_divmod_{i}of8_{VAR}.json",
            timeout=10800, mem=6)
elif which == "units-proofs":
    pass
elif which == "cpu-batteries":
    if VAR == "v3v4b":   # the v3+v4b build exists only in the v3-merged tree
        HERE = Path.home() / "c4_wt/v4-on-v3/c4_release/analysis/rebuild_05b_v4_divide"
    bt = f"python3 battery_test.py --expect-sha {SHA} --"
    pre = f"LLMVM_05B_DIVIDE={DIV}" + (" LLMVM_05B_VERSION=3" if VAR == "v3v4b" else "")
    job("v4div-cpu-battery-464", "TEST: the 464 former step-2 failures (232 pairs x DIV/MOD) exact on v4, CPU", "TEST",
        "232 pairs", HERE, f"{pre} {bt} --set battery --pairs-json {Path.home()}/c4_runs/rebuild_05b_v2/gates4/failing_pairs.json "
        f"--device cpu --threads 3 --batch-size 64 --out {G}/{VAR}_cpu_battery_failing464.jsonl", threads=3, mem=6, timeout=7200)
    for i in range(8):
        s, e = i * 325, (i + 1) * 325
        job(f"v4div-cpu-battery5200-{i}of8", f"TEST: fresh battery seed 20261125 pairs [{s},{e}) x DIV/MOD exact on v4, CPU", "TEST",
            f"pairs [{s},{e})", HERE, f"{pre} {bt} --set battery --n-uniform 2000 --n-log 600 --seed 20261125 --start {s} --stop {e} "
            f"--device cpu --threads 3 --batch-size 64 --out {G}/{VAR}_cpu_battery5200_{i}of8.jsonl", threads=3, mem=6, timeout=14400)
    n = 10201; k = 16
    for i in range(k):
        s, e = i * n // k, (i + 1) * n // k
        job(f"v4div-cpu-edge-{i}of{k}", f"TEST: edge set pairs [{s},{e}) x DIV/MOD exact on v4, CPU", "TEST", f"edge pairs [{s},{e})", HERE,
            f"{pre} {bt} --set edge --start {s} --stop {e} --device cpu --threads 3 --batch-size 64 --out {G}/{VAR}_cpu_edge_{i}of{k}.jsonl",
            threads=3, mem=6, timeout=28800)
if which == "proofs" and VAR != "v4":     # token-level order checks / CIF run on the v3-composed export instead
    jobs = [j for j in jobs if not any(t in j["id"] for t in ("ordercex", "a5-coo", "cif-"))]
for j in jobs:
    p = Q / (j["id"] + ".json"); t = Q / ("." + j["id"] + ".tmp")
    if (Path.home() / "c4_runs/proof_queue/done" / (j["id"] + ".json")).exists():
        print("skip (done)", j["id"]); continue
    t.write_text(json.dumps(j, indent=1)); os.rename(t, p); print("queued", j["id"])
