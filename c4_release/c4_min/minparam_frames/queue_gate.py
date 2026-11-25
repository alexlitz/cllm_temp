"""Queue wrapper: run one corpus/battery gate shard and print PROOF_RESULT (TEST job)."""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]


def main():
    args = sys.argv[1:]
    out = Path(args[args.index("--out") + 1])
    mod = "c4_min.minparam_frames.battery" if "--battery" in args else \
        "c4_min.minparam_frames.validate_corpus"
    args = [a for a in args if a != "--battery"]
    r = subprocess.run([sys.executable, "-m", mod] + args, cwd=ROOT,
                       env={**__import__("os").environ, "PYTHONHASHSEED": "0",
                            "OMP_NUM_THREADS": "1"})
    rep = json.loads(out.read_text())
    if "programs" in rep:
        rows = list(rep["programs"].values())
        npass = sum(r_["verdict"] == "pass" for r_ in rows)
        unsup = sum(r_["verdict"] == "unsupported" for r_ in rows)
        bad = [r_ for r_ in rows if r_["verdict"] not in ("pass", "unsupported")]
        eqn = sum(1 for r_ in rows if r_.get("fast_equal", {}).get("equal"))
        msg = (f"{rep['kind']}{' io-' + rep['io'] if rep.get('io') else ''} corpus{rep['corpus']} shard {rep['shard']} mode {rep['mode']}: "
               f"{npass} pass, {unsup} unsupported, {len(bad)} fail; tokens {rep['checked_tokens']}; "
               f"fast==dense residuals {eqn}; build {rep['fingerprint'][:12]}")
    else:
        bad = rep["fails"]
        msg = f"{rep['kind']} battery: {rep['passed']}/{rep['n_cases']}; build {rep['fingerprint'][:12]}"
    if r.returncode == 0 and not bad:
        print("PROOF_RESULT: PROVEN " + msg)
        return 0
    print("PROOF_RESULT: REFUTED " + msg + " first: " + json.dumps(bad[:1])[:300])
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
