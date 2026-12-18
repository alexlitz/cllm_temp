"""Submit the rebuild/05b-v5-mul queue jobs (proofs + CPU gate shards).
  python submit_jobs.py GROUP [--dry]
GROUP: proofs | proofs_v5i | cpu_gates | cif_chained | cif_c88 | cif_mem"""
import json, os, sys
from pathlib import Path
Q = Path.home() / "c4_runs/proof_queue/pending"
WT = "/home/alexlitz/c4_wt/v5-mul/c4_release"
PY = "/home/alexlitz/.pyenv/versions/3.12.6/bin/python3"
R = "/home/alexlitz/c4_runs/v5_mul"
C, I, H = f"{R}/v5c_mul.sparse.npz", f"{R}/v5i_mul.sparse.npz", f"{R}/v5h_mul.sparse.npz"
M = f"{R}/v5c_mulcmp.sparse.npz"
N, HN = f"{R}/v5i_mulcmp.sparse.npz", f"{R}/v5h_mulcmp.sparse.npz"
SHA = {C: "78075c1e", I: "380633b4", H: "45e9377d", M: "33e904b6", N: "7621d7b1"}
ENV = "PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2"
jobs = []


def job(id_, claim, method, domain, cmd, timeout, mem=4, threads=2, cwd=WT, target="0.5B v5+mul candidate (rebuild/05b-v5-mul)"):
    jobs.append(dict(id=id_, target=target, claim=claim, method=method, domain=domain, cwd=cwd, cmd=f"{ENV} {cmd}",
                     threads=threads, timeout_s=timeout, mem_gb=mem, author="rebuild/05b-v5-mul"))


def proofs(npz, tag, sel_shards, variant):
    s = SHA[npz]
    job(f"v5mul-{tag}-npz-provenance", f"{Path(npz).name} == sparse export of a fresh {variant} build from {WT} [weights {s}]",
        "EXH", "all arrays of the export", f"PYTHONPATH={WT} {PY} analysis/rebuild_05b_v5_mul/npz_provenance_v5.py {npz} --variant {variant}", 2400, 6)
    job(f"v5mul-{tag}-mul-order-free", f"every MUL accumulator exact in every fp32 summation order incl. FMA and a*b mod 2^32 correct for all 32-bit a, b, on the real weights {s} (G', N, NI' as in REBUILD_05B_ORDER_GAPS 1.3)",
        "EXH+Z3", "all 32-bit a, b; all MUL units", f"{PY} mul_order_free.py {npz}", 2400, 4,
        cwd=f"{WT}/analysis/rebuild_05b_order_gaps")
    for which in ("fetch", "memory"):
        for k in range(4):
            lo = max(33, k * (1 << 22)); hi = (k + 1) * (1 << 22)
            job(f"v5mul-{tag}-readout-{which}-{k}of4", f"{which} anchor readout residual <= 1e-3 (robust tier) for every query position N in [{lo}, {hi}) and non-anchor rows of age <= 900,000 suppressed, weights {s}",
                "EXH", f"N in [{lo}, {hi})", f"{PY} analysis/rebuild_05b_v5/prove_readout.py --npz {npz} --which {which} --range {lo}:{hi} --out {R}/proofs/v5mul-{tag}-readout-{which}-{k}of4.json", 3600, 4)
    job(f"v5mul-{tag}-memcam", f"memory CAM without recency: hit and zero sink win at every N < 2^24, every key age, every cache satisfying the eviction invariant, weights {s} (E_comp <= 1e-3 from the readout jobs)",
        "other", "all N < 2^24, all ages", f"{PY} analysis/rebuild_05b_v5/prove_memcam_v5.py --npz {npz} --e-comp 1e-3", 300, 2, 1)
    for k in sel_shards:
        lo, hi = k * (1 << 20), (k + 1) * (1 << 20)
        job(f"v5mul-{tag}-selbank-{k:02d}of16", f"FIXED selector bank keeps >= 0.0968 G^2 design margin for every absolute query position N in [{lo}, {hi}), every d <= 68, every tail competitor <= 104, weights {s}",
            "EXH", f"N in [{lo}, {hi})", f"{PY} analysis/rebuild_05b_v5/prove_selector_bank.py --npz {npz} --range {lo}:{hi} --out {R}/proofs/v5mul-{tag}-selbank-{k:02d}of16.json", 1800, 2)


def gate(id_, npz, args, signed, timeout, desc):
    s = SHA[npz]
    out = f"{R}/gates/q_{id_}.json"
    job(f"v5mul-{id_}", f"TEST: {desc}: every emitted token equals the reference VM's ({'signed' if signed else 'unsigned'} DIV/MOD), bounded KV with eviction + speculation, no compaction, weights {s}",
        "TEST", desc, f"LLMVM_SIGNED_DIVMOD={int(signed)} PYTHONPATH={WT} {PY} analysis/rebuild_05b_v5_mul/gate_job.py {out} --npz {npz} --spec --max-steps 100000 {args}",
        timeout, 3)


grp = sys.argv[1]
if grp == "proofs":
    os.makedirs(f"{R}/proofs", exist_ok=True)
    proofs(C, "v5c", range(12), "v5c_mul")
if grp == "proofs_v5i":
    os.makedirs(f"{R}/proofs", exist_ok=True)
    proofs(I, "v5i", range(16), "v5i_mul")
    job("v5mul-v5i-l0g0-veto", f"v5i+mul ({SHA[I]}) differs from v5h+mul ({SHA[H]}) only by the L0 g0 selector veto, and the veto keeps every live role-head target >= M above every far BOS/input row at any distance, every N < 2^24 (prove_l0g0_veto.py, from rebuild/05b-v5c-input cf5742cf)",
        "other", "all N < 2^24, all far rows", f"{PY} analysis/rebuild_05b_v5_mul/prove_l0g0_veto.py --npz {I} --base {H}", 1800, 4)
if grp == "cpu_gates":
    F464 = "/home/alexlitz/c4_runs/rebuild_05b_v2/gates4/failing_pairs.json"
    for k in range(4):
        lo, hi = k * 650, (k + 1) * 650
        gate(f"i-fresh5200-{k}of4", I, f"--div battery --seed 20261125 --slice {lo} {hi}", True, 14400, f"fresh DIV/MOD battery seed 20261125 pairs [{lo},{hi}) of 2,600 x DIV/MOD on v5i+mul")
    for k in range(8):
        lo, hi = k * 1276, min(10201, (k + 1) * 1276)
        gate(f"i-edge-{k}of8", I, f"--div edge --slice {lo} {hi}", True, 14400, f"DIV/MOD edge pairs [{lo},{hi}) of 10,201 x DIV/MOD on v5i+mul")
    for tag, npz, sg in (("c", C, False), ("i", I, True)):
        job(f"v5mul-{tag}-tf-mul", f"TEST: teacher-forced MUL battery (225 edge pairs, 256 random, a MUL/SHL/SHR chain) on bounded KV, every prediction position == reference, weights {SHA[npz]}",
            "TEST", "482 programs", f"LLMVM_SIGNED_DIVMOD={int(sg)} {PY} analysis/rebuild_05b_v5_mul/tf_v5.py {npz} --set mul --n 256 --out {R}/gates/tf_mul_{tag}.json", 7200, 3)
        job(f"v5mul-{tag}-tf-mem", f"TEST: teacher-forced memory battery (short dup-gap programs + chained) on bounded KV, weights {SHA[npz]}",
            "TEST", "mem set", f"LLMVM_SIGNED_DIVMOD={int(sg)} {PY} analysis/rebuild_05b_v5_mul/tf_v5.py {npz} --set mem --out {R}/gates/tf_mem_{tag}.json", 7200, 3)
if grp == "io_stdin_split":
    # the whole-set job was KILLED_MEMORY at mem_gb 4; one job per program at mem_gb 6
    for nm in ("echo", "upper", "read_buffer", "sum_numbers", "count_lines", "interactive"):
        job(f"v5mul-i-io-stdin-{nm}", f"TEST: I/O stdin program '{nm}' on v5i+mul (neural I/O, mid-run input appended without re-prefill): token-exact vs the I/O reference (signed), stdout == reference == gcc, weights {SHA[I]}",
            "TEST", f"io05b stdin {nm}", f"FASTROWS_PREFILL_CHUNK=2048 LLMVM_SIGNED_DIVMOD=1 PYTHONPATH={WT} {PY} analysis/rebuild_05b_v5_mul/io_job.py {R}/gates/io_stdin_{nm}.json --npz {I} --set stdin --names {nm} --spec --appends --gcc",
            14400, 6)
if grp == "io_print_split":
    # the whole-set job was KILLED_MEMORY (one-shot prefill of the libc prompt: m x P x P scores);
    # one job per program, prefill in 2,048-row chunks without eviction (fastrows.patch_prefill)
    for nm in ("hello", "print_ints", "print_chars", "print_loop_sum", "print_strings", "print_widths"):
        job(f"v5mul-i-io-print-{nm}", f"TEST: I/O print program '{nm}' on v5i+mul: token-exact vs the I/O reference (signed), stdout == reference == gcc, weights {SHA[I]}",
            "TEST", f"io05b print {nm}", f"FASTROWS_PREFILL_CHUNK=2048 LLMVM_SIGNED_DIVMOD=1 PYTHONPATH={WT} {PY} analysis/rebuild_05b_v5_mul/io_job.py {R}/gates/io_print_{nm}.json --npz {I} --set print --names {nm} --spec --gcc",
            14400, 6)
if grp == "cmp_c88_long":
    progs = {p["id"]: p for p in json.load(open(f"{R}/cif/corpus88_programs.json"))}
    for pid in os.environ.get("IDS", "725 525 901 476 726 775 751").split():
        p = progs[pid]
        job(f"v5mul-v5cc-cif-c88-{pid}", f"CIF certification (bounded KV + lemma RDO from PROVEN v5mul-v5cc-readout-*) of corpus88 program {pid} ({p['desc']}, {p['tokens']} tokens) on the cmp build {SHA[M]}",
            "other", f"corpus88 program {pid}", f"{PY} cif_v5_run.py {M} --set corpus88 --ids {pid} --rdo queue:v5cc --out {R}/cif/v5cc_c88_{pid}.json",
            max(1800, int(5 * 1.6 * p["tokens"])), 6, cwd=f"{WT}/analysis/rebuild_05b_v5_mul")
if grp == "icmp_proofs":
    os.makedirs(f"{R}/proofs", exist_ok=True)
    SHA[HN] = json.load(open(HN + ".json"))["sha256"][:8]
    proofs(N, "v5ic", range(16), "v5i_mulcmp")
    job("v5mul-v5ic-cmp-enable", f"NFLG exact in every fp32 order incl. FMA, from the real weights {SHA[N]} (G': exact one-hot OPB/MID)",
        "EXH", "6 units x {0,1}^2", f"{PY} analysis/rebuild_05b_v5_mul/prove_cmp_enable.py {N}", 600, 2)
    job("v5mul-v5ic-l0g0-veto", f"v5i+mul+cmp ({SHA[N]}) differs from v5h+mul+cmp ({SHA[HN]}) only by the L0 g0 selector veto, and the veto keeps every live role-head target above every far BOS/input row (prove_l0g0_veto.py)",
        "other", "all N < 2^24, all far rows", f"{PY} analysis/rebuild_05b_v5_mul/prove_l0g0_veto.py --npz {N} --base {HN}", 1800, 4)
if grp == "cmp_proofs":
    os.makedirs(f"{R}/proofs", exist_ok=True)
    proofs(M, "v5cc", range(12), "v5c_mulcmp")
    job("v5mul-v5cc-cmp-enable", f"NFLG exact (1 on CMP-op AX rows, 0 otherwise) in every fp32 order incl. FMA, from the real weights {SHA[M]} (G': exact one-hot OPB/MID)",
        "EXH", "6 units x {0,1}^2", f"{PY} analysis/rebuild_05b_v5_mul/prove_cmp_enable.py {M}", 600, 2)
if grp == "cmp_cif":
    for ids, tag in (("376 700 701 675 676", "c88fail"),):
        job(f"v5mul-v5cc-cif-{tag}", f"CIF certification (bounded KV + lemma RDO from PROVEN v5mul-v5cc-readout-*) of corpus88 programs {ids} (those that fail on 78075c1e at the comparison flag) on the cmp build {SHA[M]}",
            "other", f"corpus88 {ids}", f"{PY} cif_v5_run.py {M} --set corpus88 --ids {ids} --rdo queue:v5cc --out {R}/cif/v5cc_c88fail.json", 14400, 6, cwd=f"{WT}/analysis/rebuild_05b_v5_mul")
    job("v5mul-v5cc-cif-divgate", f"CIF certification (bounded KV + RDO) of the 34-program divide gate on {SHA[M]}", "other", "divgate",
        f"{PY} cif_v5_run.py {M} --set divgate --rdo queue:v5cc --out {R}/cif/v5cc_divgate.json", 14400, 6, cwd=f"{WT}/analysis/rebuild_05b_v5_mul")
    for tag, npz, sg in (("cc", M, False),):
        job(f"v5mul-{tag}-tf-mul", f"TEST: teacher-forced MUL battery (482 programs) on bounded KV, weights {SHA[npz]}",
            "TEST", "482 programs", f"LLMVM_SIGNED_DIVMOD={int(sg)} {PY} analysis/rebuild_05b_v5_mul/tf_v5.py {npz} --set mul --n 256 --out {R}/gates/tf_mul_{tag}.json", 7200, 3)
if grp == "io":
    for st in ("asm", "print", "stdin", "argv"):
        job(f"v5mul-i-io-{st}", f"TEST: I/O set '{st}' on v5i+mul (neural I/O, mid-run input appended without re-prefill): every emitted token == the I/O reference VM (signed DIV/MOD), stdout == reference (and gcc for C programs), bounded KV + speculation, weights {SHA[I]}",
            "TEST", f"io05b set {st}", f"LLMVM_SIGNED_DIVMOD=1 PYTHONPATH={WT} {PY} analysis/rebuild_05b_v5_mul/io_job.py {R}/gates/io_{st}.json --npz {I} --set {st} --spec --appends --gcc",
            14400, 4)
if grp.startswith("cif_c88"):
    # one job per program (rebuild/05b-v5-mul): a shard of interleaved programs is INCONCLUSIVE as soon as
    # any one program has a failing position, which hid every certified program of the v4 shards.
    k_on = int(os.environ.get("K_ONLINE", "0"))
    suf = os.environ.get("SUFFIX", "")
    progs = [p for p in json.load(open(f"{R}/cif/corpus88_programs.json")) if p["tokens"] <= 5033]
    for p in progs:
        to = max(1800, int(5 * 1.6 * p["tokens"]))
        job(f"v5mul-cif-c88-{p['id']}{suf}", f"CIF certification with bounded KV (v5 eviction replayed on the reference stream) and lemma RDO "
            f"(readout bound from the PROVEN queue jobs v5mul-v5c-readout-*; A4 online-rescale count {k_on} on the readout heads) of corpus88 program "
            f"{p['id']} ({p['desc']}, {p['tokens']} tokens): every emitted token certified for every execution in F, weights {SHA[C]}",
            "other", f"corpus88 program {p['id']}", f"{PY} cif_v5_run.py {C} --set corpus88 --ids {p['id']} --rdo queue:v5c --rdo-online {k_on} "
            f"--out {R}/cif/c88_{p['id']}{suf}.json", to, 6, cwd=f"{WT}/analysis/rebuild_05b_v5_mul")
if grp == "cif_mem":
    job("v5mul-cif-mem", f"CIF certification with bounded KV and lemma RDO (readout bound from PROVEN v5mul-v5c-readout-*; exact-max softmax on the two readout heads) of the memory set (short dup-gap store/load programs + chained): every emitted token certified for every execution in F, weights {SHA[C]}",
        "other", "mem set", f"{PY} cif_v5_run.py {C} --set mem --rdo queue:v5c --out {R}/cif/mem.json", 14400, 6, cwd=f"{WT}/analysis/rebuild_05b_v5_mul")
if grp == "cif_divgate":
    for k in range(4):
        job(f"v5mul-cif-divgate-{k}of4", f"CIF certification (bounded KV) of the 34-program divide gate, shard {k}/4, weights {SHA[C]}", "other", f"divgate shard {k}/4",
            f"{PY} cif_v5_run.py {C} --set divgate --shard {k}/4 --rdo queue:v5c --out {R}/cif/divgate_{k}of4.json", 14400, 6, cwd=f"{WT}/analysis/rebuild_05b_v5_mul")
dry = "--dry" in sys.argv
for j in jobs:
    p = Q / f"{j['id']}.json"
    if dry:
        print(json.dumps(j)[:300]); continue
    tmp = Q / f".{j['id']}.tmp"
    tmp.write_text(json.dumps(j, indent=1)); tmp.rename(p)
    print("submitted", j["id"])
