"""Submit the wave-14 ONNX corpus gates to the proof queue (24 TEST jobs).
*[draft — AI-written, pending review]*

(a) single graph: the streaming-KV graph of the Doom-variant frame networks on EVERY corpus stream
    (short ones too), kinds fp64 / fp32 / mixed-plan, 4 shards each;
(b) the same for the MoE builds, with the top-1 routing in the graph.

    python3 analysis/w14_onnx/submit.py [--suffix -r2] [--only <substring>]
    python3 analysis/w14_onnx/submit.py --controls      # the 3 route-mutant negative controls instead
"""
import argparse
import json
import os
from pathlib import Path

W = str(Path(__file__).resolve().parents[2])
Q = os.path.expanduser("~/c4_runs/proof_queue/pending")
FP = {"fp64": ("cc937c27", "68fc2cb9"), "fp32": ("8b5d4fe1", "3adb06f6"),
      "mixed-plan": ("1b63ba67", "d9005919")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--controls", action="store_true",
                    help="submit the 3 route-mutant negative controls (every 100th program) instead of the gates")
    ap.add_argument("--timeout", type=int, default=5400)
    a = ap.parse_args()
    n = 0
    if a.controls:
        # Negative control of the (b) gates: the same command with --route-mutant.  The tool must print
        # REFUTED (>= 1 of the 11 programs emits a token != reference); PROVEN would mean the corpus gate
        # cannot see the top-1 routing.  The model directory has to exist before the job starts.
        os.makedirs("/dev/shm/w14onnx_ctl", exist_ok=True)
        for kind, (f0, f1) in FP.items():
            jid = f"w14-onnx-ctl-routemutant-{kind.replace('-', '')}-c1096-every100"
            if a.only not in jid:
                continue
            job = dict(
                id=jid, target=f"llmvm-frames-{kind}-doom-moe-{f1}",
                claim=f"NEGATIVE CONTROL of w14-onnx-moe-{kind.replace('-', '')}-c1096-* (REFUTED is the wanted "
                      f"outcome, PROVEN would refute the gate): frame network {kind} doom-moe {f1} exported to "
                      f"ONNX with --route-mutant, i.e. the gated streaming-KV graph with the top-1 routing in the "
                      f"graph except that the router's choice is rotated by one expert on step rows; onnxruntime "
                      f"ORT_DISABLE_ALL CPU, teacher-forced; the corpus gate must FAIL: at least one of the 11 "
                      f"programs (every 100th of corpus 1096) emits a token != reference",
                method="TEST", domain="corpus 1096, every 100th program (11 programs), one job per kind", cwd=W,
                cmd=f"python3 -m c4_min.minparam_frames.onnx_export --kind {kind} --variant doom-moe "
                    f"--every 100 --shard 0/1 --max-tokens 100000000 --stream --chunk 512 --route-mutant "
                    f"--model /dev/shm/w14onnx_ctl/q_{jid}.onnx --out analysis/w14_onnx/gates/{jid}.json",
                threads=2, timeout_s=900, mem_gb=4, author="wave14-onnx-single-moe")
            t = f"{Q}/.{jid}.tmp"
            with open(t, "w") as fh:
                json.dump(job, fh, indent=1)
            os.rename(t, f"{Q}/{jid}.json")
            n += 1
        print("submitted", n, "controls")
        return
    for kind, (f0, f1) in FP.items():
        for var, f, tag in (("doom", f0, "single"), ("doom-moe", f1, "moe")):
            for i in range(4):
                jid = f"w14-onnx-{tag}-{kind.replace('-', '')}-c1096-{i}of4{a.suffix}"
                if a.only not in jid:
                    continue
                what = ("streaming-KV graph with the top-1 MoE routing in the graph (router MatMul+Add, "
                        "ArgMax, mask Gather, Where)" if tag == "moe" else
                        "ONE streaming-KV graph for short and long streams alike (no dense graph)")
                job = dict(
                    id=jid, target=f"llmvm-frames-{kind}-{var}-{f}",
                    claim=f"frame network {kind} {var} {f} exported to ONNX (opset 17, standard operators "
                          f"only), onnxruntime ORT_DISABLE_ALL CPU: {what}; host keeps support rows minus "
                          f"proven-exact evictions and computes nothing; every emitted token == reference, "
                          f"teacher-forced, corpus 1096 ALL streams (no length cap), shard {i}/4",
                    method="TEST", domain=f"corpus 1096, every program, shard {i}/4", cwd=W,
                    cmd=f"python3 -m c4_min.minparam_frames.onnx_export --kind {kind} --variant {var} "
                        f"--every 1 --shard {i}/4 --max-tokens 100000000 --stream --chunk 512 "
                        f"--model /dev/shm/w14onnx/q_{jid}.onnx --out analysis/w14_onnx/gates/{jid}.json",
                    threads=2, timeout_s=a.timeout, mem_gb=4, author="wave14-onnx-single-moe")
                t = f"{Q}/.{jid}.tmp"
                with open(t, "w") as fh:
                    json.dump(job, fh, indent=1)
                os.rename(t, f"{Q}/{jid}.json")
                n += 1
    print("submitted", n)


if __name__ == "__main__":
    main()
