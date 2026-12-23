"""round 13: submit the gates and proofs of evaluator v14 on the fp64 / mixed frame networks (and the fp32 re-checks the
shared-source changes call for) to the proof queue.  *[draft -- AI-written, pending review]*

Per build K (fp64 cc937c27, mixed-plan 1b63ba67):
  * static, CPU, real weights: check_v11 (S1-S5 with the opcode classes built without forced sublayers), check_front11,
    check_in14, check_store12 --kind K (8 shards: the store's model in the build's float type, the build's memory head);
    check_lazy13 once (sources);
  * netspeed_gate12 --ev v14 --kind K (NS7_POISON=1, the prompt its own chunk, then 280-row chunks): 4 shards on cuda:1
    and on cuda:0, every chunk through the safe retry on cuda:1; controls on both devices (round 12's set + the sink
    cell removed / its summation order changed; mixed: a float32-part cell removed, the float32 round constant doubled);
  * merge_gate --ev v14 (head, across a request, controls: byte, boundary, three alterations of the input-row kernel);
  * cmp14 (record-mode paths == v13's token-mode serial feeds; with the prediction array; 5 controls);
  * guard13_test through V14Runner; loop_controls14 (Doom scripted frames 1-3).
fp32 (the store's CUDA source and gen11.py changed, the fp32 instantiations and source text did not): src_identity
(the generated source of every fp32 module byte-identical to the base commit's), netspeed_gate12 --ev v14 on cuda:1
(4 shards) + controls, merge-head, check_store12 (shard 0), check_v11 / check_front11 / check_in14.
usage: submit13.py FROZEN_ROOT COMMIT TAG [ONLY-substring ...]"""
import json
import os
import sys
from pathlib import Path

root, commit, tag = sys.argv[1], sys.argv[2], sys.argv[3]
only = sys.argv[4:]
cr = f"{root}/c4_release"
q = Path.home() / "c4_runs/proof_queue/pending"
out_dir = "analysis/doom_netspeed/results13/gates"
(Path(cr) / out_dir).mkdir(parents=True, exist_ok=True)
PY = "/home/alexlitz/.pyenv/versions/3.12.6/bin/python3"
LOCK = "/home/alexlitz/c4_runs/gpu_bench.lock"
S = os.environ.get("S", "/dev/shm/w14f")
IMG = "/home/alexlitz/c4_runs/steps_opt/r2_e_o2.c4img"
FPR = {"fp32": "8b5d4fe1", "fp64": "cc937c27", "mixed-plan": "1b63ba67"}
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from names13 import in_names  # noqa: E402
jobs = []
T = f"w14ns{tag}"
ENVP = "PYTHONHASHSEED=0 LLMVM_SIGNED_DIVMOD=1 "


def add(jid, target, claim, cmd, gpu=True, timeout=1150, domain="sampled", method="TEST", mem=6):
    jobs.append(dict(id=jid, target=target, claim=claim, method=method, domain=domain, cwd=cr, cmd=cmd, threads=2,
                     timeout_s=timeout, mem_gb=mem, gpu=gpu, author="wave14-netspeed-fp64-mixed agent"))


def static(kind, full=True):
    k = kind.replace("-plan", "")
    w = f"real built weights, {kind} {FPR[kind]}"
    add(f"{T}-v11static-{k}", f"v11's static claims on {kind} (commit {commit})",
        f"STATIC ({w}; opcode classes "
        + ("as rounds 9-12" if kind == "fp32" else "built with no forced sublayer: gen11 emits sink cells and any pack size, "
           "class_mask / verify_class with the same empty list") + "): S1 support flags, S2 winners, S3 one surviving entry "
        "(dominance gap in the build's float type), S4 token recomputation, S5 reads / writers / captures for P, M (34 byte "
        "rows + every opcode class + GENERIC) and T; negative controls refuted",
        f"{ENVP}{PY} c4_min/minparam_frames/proofs/check_v11.py --kind {kind} --negative --out {out_dir}/v11static_{k}.json",
        gpu=False, timeout=900, domain="every row type, class and structural head of the frame layout", method="other", mem=4)
    add(f"{T}-front11-{k}", f"v11's reduced role check on {kind} (commit {commit})",
        f"STATIC ({w}, every summation order): the reduced role check implies the class premise; controls refuted",
        f"{ENVP}{PY} c4_min/minparam_frames/proofs/check_front11.py --kind {kind} --negative --out {out_dir}/front11_{k}.json",
        gpu=False, timeout=600, domain="every layout class, both distance wraps", method="EXH", mem=4)
    add(f"{T}-in14-static-{k}", f"v14's static claims on {kind} (commit {commit})",
        f"STATIC ({w}): I1-I4 the input-row kernel's closure / no other support flag / head kinds / step and role lanes; "
        "I5 no -0.0 embedding entry on input tokens and the kernel's far bound against v2's skip threshold in the build's "
        "float type (float32: 100 vs Uflow > 103.9; float64: 700 vs Uflow > 740); T1 static record fields; T2 / T3 the "
        "options not adopted; F1 the fetch head and its query lanes in P's step row and in every M step class; "
        "negative controls N1-N10 refuted",
        f"{ENVP}{PY} c4_min/minparam_frames/proofs/check_in14.py --kind {kind} --negative --out {out_dir}/in14_static_{k}.json",
        gpu=False, timeout=900, domain="the input-row class (256 tokens), every head, the bounded index domains named in "
        "the script", method="EXH", mem=4)
    ns = 16 if kind != "fp32" else 8          # (g = 24: chunks of 48 positions, 1.6x the lookups per case)
    for i in (range(ns) if full else range(1)):
        add(f"{T}-store12-{k}-s{i}of{ns}", f"the memory store's model in {kind}'s float type (commit {commit})",
            f"EXH (shard {i}/{ns} of the domain of check_store12; {w}: its memory head's cam dims, dominance gap g and rule "
            "(Z), keys / values in the build's float type; entry offsets {0, g/2, g-1, g, 2g-1}, chunks of 2g positions): "
            "C1 the table's canonical state == v2's Cache.evict_merge (the real code) bit for bit after every accepted "
            "chunk, C2 a refused chunk writes nothing, C3 the store's lookup selection == lsm10's; negative controls N1-N5 "
            "refuted",
            f"{ENVP}{PY} c4_min/minparam_frames/proofs/check_store12.py --kind {kind} --shard {i}/{ns} --negative "
            f"--out {out_dir}/store12_{k}_s{i}of{ns}.json", gpu=False, timeout=1150,
            domain=f"shard {i}/{ns}: one hash group, two chunks of 2g positions, <= 3 entries per chunk at 5 offsets, 2 "
            "keys, 2 values, every query row", method="EXH", mem=4)


GCLAIM = ("TEST (shard {i}/4 of corpus88 + operand battery (2 random pairs per op) + micro programs incl. byte ops, on {dev};"
          " the prompt its own chunk, then 280-row chunks; buffers NaN-filled before every chunk; evaluator v14, kernel "
          "options tok + fcarry; build {kind} {fp}): every prediction == the reference token == v2's; on kernel rows every "
          "lane the instrumented kernels record bit-identical to v2's final residual (the sink cell's lanes included: v2's "
          "torch reduction order with at least two step rows per chunk), every proven-zero lane exactly +0 in v2; every "
          "other row bit-identical on every lane; the caches' canonical entries == v2's after every chunk; every layout "
          "class and every opcode class covered in the shard")


def gates(kind, devs=("cuda:1", "cuda:0"), retry=True, ctl_devs=("cuda:1", "cuda:0")):
    k = kind.replace("-plan", "")
    for dev in devs:
        d = dev.replace(":", "")
        for i in range(4):
            for mode in ([""] + (["retry"] if (dev == "cuda:1" and retry) else [])):
                env = "NS7_POISON=1 " + ("NS5_FORCE_RETRY=1 " if mode == "retry" else "")
                out = f"{out_dir}/gate_v14_{k}_{d}{'_' + mode if mode else ''}_s{i}of4.json"
                add(f"{T}-gate-{k}-{d}{'-' + mode if mode else ''}-s{i}of4",
                    f"frames GPU evaluator v14 (commit {commit}) on the Doom {kind} build, {dev}"
                    + (" (every chunk re-evaluated in safe mode)" if mode else ""),
                    GCLAIM.format(i=i, dev=dev, kind=kind, fp=FPR[kind])
                    + ("; mode: every chunk evaluated fast, discarded, evaluated again in safe mode" if mode else ""),
                    f"{env}flock {LOCK} {PY} -m c4_min.minparam_frames.netspeed_gate12 --ev v14 --kind {kind} --what both "
                    f"--n-battery 2 --shard {i}/4 --chunk 280 --dev {dev} --out {out}")
    for dev in ctl_devs:
        d = dev.replace(":", "")
        add(f"{T}-controls-{k}-{d}", f"negative controls through v14's kernels on {dev}, {kind} (commit {commit})",
            "TEST (negative controls, each run over shard 0's programs until caught; the list is netspeed_gate12.control_list "
            "for the build): round 12's twelve (stale store slot, wrong step tag, overlay entry dropped, byte-row cell "
            "removed, memory-key cell removed from P, IMM-class cell removed, memory head pruned on LI, stale cache "
            "descriptor, wrong draft token, weight flip, carried fetch weight halved, carried fetch immediate + 1)"
            + ("" if kind == "fp32" else "; the sink cell removed from the DIVMOD class; the sink sum left to right instead "
               "of torch's order") + ("; a float32-part cell removed from the IMM class; the float32 part's round constant "
                                      "doubled" if kind == "mixed-plan" else "") + " -- every one caught",
            f"NS7_POISON=1 flock {LOCK} {PY} -m c4_min.minparam_frames.netspeed_gate12 --ev v14 --kind {kind} --what both "
            f"--n-battery 2 --shard 0/4 --chunk 280 --dev {dev} --controls --controls-only "
            f"--out {out_dir}/controls_v14_{k}_{d}.json", timeout=1800)


def merges(kind, which=("head", "cross", "ctl")):
    k = kind.replace("-plan", "")
    NM = in_names(kind)
    base = (f"NS7_POISON=1 MERGE_V10_LANES=1 MERGE_V14_IN=1 flock {LOCK} {PY} -m c4_min.minparam_frames.merge_gate --kind {kind} "
            f"--seed {S}/seed_e_{k} --img {IMG} --compact --wordhex --k 70000 --dev cuda:1 --ev v14")
    if "head" in which:
        add(f"{T}-merge-head-{k}", f"v14 merged input rows (head of the next chunk; input rows through k14_in), {kind}, Doom e8d9b910",
            "TEST (6 tool requests from the frame-0 seed): one chunk = a request's input rows + the next stream rows == the "
            "serial feeds: on the input rows every lane the input-row kernel records bit-identical to the dense path's "
            "residual; on the stream rows every lane both record, every prediction; the caches and next_pos",
            f"{base} --requests 6 --out {out_dir}/merge_head_{k}.json")
    if "cross" in which:
        add(f"{T}-merge-cross-{k}", f"v14 merged chunk ACROSS a request, {kind}",
            "TEST (6 tool requests): one chunk = the input rows (k14_in) + the stream rows before the request + the rows "
            "after it == the serial feeds on every recorded lane and every stream prediction, next_pos, one further chunk",
            f"{base} --cross --requests 6 --out {out_dir}/merge_cross_{k}.json")
    if "ctl" in which:
        add(f"{T}-merge-ctl-byte-{k}", f"control: one input byte changed in a merged chunk, {kind}",
            "TEST (negative control): a merged chunk with one input byte changed differs from the serial feeds (caught)",
            f"{base} --requests 1 --tamper --out {out_dir}/merge_ctl_byte_{k}.json")
        add(f"{T}-merge-ctl-boundary-{k}", f"control: a chunk spanning a request with a visibility violation, {kind}",
            "TEST (negative control): the request's boundary declared at the chunk end -> the in-kernel visibility check raises",
            f"{base} --cross --tamper-boundary --requests 1 --out {out_dir}/merge_ctl_boundary_{k}.json")
        for nm, ctl in (("inw", "in_w=" + NM["instart"]), ("indrop", "in_drophead=" + NM["instart"]),
                        ("incell", "dropcell=IN:" + NM["square"])):
            add(f"{T}-merge-ctl-{nm}-{k}", f"control: the input-row kernel with {ctl}, {kind}",
                f"TEST (negative control {ctl}): the merged chunk (input rows through the altered k14_in) differs from the "
                "serial feeds (caught by the recorded lanes / the caches)",
                f"NS14_IN_CTL='{ctl}' {base} --requests 1 --expect-fail --out {out_dir}/merge_ctl_{nm}_{k}.json")


def loops(kind):
    k = kind.replace("-plan", "")
    c14 = (f"flock {LOCK} {PY} analysis/doom_netspeed/r12/cmp14.py --kind {kind} --seed {S}/seed_e_{k} --img {IMG} --dev cuda:1")
    add(f"{T}-cmp14-{k}", f"v14 record-mode paths == v13 token-mode serial feeds, {kind} (commit {commit})",
        "TEST (the Doom stream from the frame-0 seed through 6 tool requests, 2.1M-row chunks, cuda:1): every plain chunk as "
        "a lazy records chunk (static record fields, fetch carried, no prediction array), every request as a merged lazy "
        "records chunk: premise flags clear, no mismatch against the reference tokens, every cache byte-identical to v13's "
        "(eager token chunks, input rows fed serially through the dense path) after every commit, next_pos equal",
        f"{c14} --requests 6 --out {out_dir}/cmp14_{k}.json", timeout=2400)
    add(f"{T}-cmp14-preds-{k}", f"the same with the prediction array kept, {kind} (commit {commit})",
        "TEST (as cmp14, 4 requests, NS14_NOPRED=0): additionally every stream prediction of v14's record-mode kernels == v13's",
        f"{c14} --requests 4 --preds --out {out_dir}/cmp14_preds_{k}.json", timeout=2400)
    for ctl in ("tok_bad", "byte", "boundary", "in_w", "in_drop"):
        add(f"{T}-cmp14-ctl-{ctl}-{k}", f"control {ctl} of the record-mode comparison, {kind}",
            f"TEST (negative control {ctl}): caught (a mismatch, a failed premise or differing caches)",
            f"{c14} --requests 2 --ctl {ctl} --out {out_dir}/cmp14_ctl_{ctl}_{k}.json", timeout=1800)
    add(f"{T}-guard13-{k}", f"lazy acceptance on the real store through V14Runner, {kind} (commit {commit})",
        "TEST (4 x 2.1M-row chunks of the Doom stream from the frame-0 seed, cuda:1, v14's kernels): a lazy chunk whose "
        "premise flag is set writes nothing to the store; the rollback restores next_pos, n and every structural cache; the "
        "redo == the all-eager reference; a lazy chunk with the premise clear == eager; control: the guard removed -> caught",
        f"GUARD_EV=v14 flock {LOCK} {PY} analysis/doom_netspeed/r11/guard13_test.py --kind {kind} --seed {S}/seed_e_{k} "
        f"--dev cuda:1 --out {out_dir}/guard13_{k}.json", timeout=2400)
    add(f"{T}-loopctl14-{k}", f"v14 loop mechanisms on Doom frames 1-3, {kind} (commit {commit})",
        "TEST (Doom e8d9b910 scripted frames 1-3 from the frame-0 reference checkpoint, cuda:1, production settings): v14 == "
        "v13 stream hash and frames; the same hash with v12's kernels (no option) and with the synchronous stream hash; an "
        "injected premise failure in a records chunk and in a MERGED lazy chunk -> rollback, exact, same hash; the input-row "
        "kernel's premise forced to fail on every feed -> the dense fallback, exact, same hash; the piecewise safe retry -> "
        "exact; controls caught: the input-row kernel with a weight halved / a head dropped, a shifted static record field, "
        "a retry piece's commit dropped, a flipped record bit, a wrong READ answer; the two alterations of the input-row "
        "kernel the token stream cannot show, recorded as such",
        f"flock {LOCK} {PY} analysis/doom_netspeed/r12/loop_controls14.py --kind {kind} --dev cuda:1 "
        f"--out {out_dir}/loop_controls14_{k}.json", timeout=5400)


add(f"{T}-lazy13-static", f"v13's store-write guard on commit {commit} (ht12.cu instantiated for float and double)",
    "STATIC (the real sources ht12.cu, gpu_frames12.py, gpu_frames13.py): G1-G4 -- a chunk whose sticky abort flag is set "
    "writes nothing to the store; negative controls refuted",
    f"{PY} c4_min/minparam_frames/proofs/check_lazy13.py --negative --out {out_dir}/lazy13_static.json",
    gpu=False, timeout=600, domain="the guard's code path (every chunk)", method="other", mem=2)
add(f"{T}-srcid-fp32", f"fp32 generated kernel source unchanged by round 13 (commit {commit})",
    "STATIC: the generated source of every fp32 module (v11 / v12 / v14 P-M-T with and without the record build, the "
    "input-row kernel, one control build) is byte-identical between this commit's gen11.py and the base commit's "
    "(ce8a9c65c) on the same runner",
    f"{PY} analysis/doom_netspeed/r13/src_identity.py --base ce8a9c65c --base-file {root}/gen11_base_ce8a9c65c.py --dev cuda:0 "
    f"--out {out_dir}/src_identity_fp32.json", timeout=900, domain="9 generated modules", method="other")
for kind in ("fp64", "mixed-plan"):
    static(kind)
    gates(kind)
    merges(kind)
    loops(kind)
static("fp32", full=False)
gates("fp32", devs=("cuda:1",), retry=False, ctl_devs=("cuda:1",))
merges("fp32", which=("head",))
n = 0
for j in jobs:
    if only and not any(o in j["id"] for o in only):
        continue
    tmp = q / (j["id"] + ".json.tmp")
    tmp.write_text(json.dumps(j, indent=1))
    os.rename(tmp, q / (j["id"] + ".json"))
    n += 1
    print("submitted", j["id"])
print(n, "jobs")
