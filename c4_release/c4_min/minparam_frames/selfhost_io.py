"""Self-host through the frame path with the shared I/O protocol (docs/IO_05B.md).

Phase 1: the system-prompt compiler (hf_release/c4-vm-minflop/handwritten/system_prompt.c,
the original READ/PRTF compiler, linked by io05b_link.compile_io in neural mode) runs on the
framed machine.  Input section = the compiler's data-segment rows + the C source as stdin rows
+ EOF.  Its printf listing (NCODE, words, NDATA, data) leaves through `</think> BYTE <think>`
frames.  Every emitted token is compared with the reference stream (io05b_oracle); the
listing parsed from the MODEL's stdout must equal the host compiler's words and data.
Phase 2: the compiled program (from the model's own listing) runs on the framed machine,
every token vs the reference, exit code checked.

    python -m c4_min.minparam_frames.selfhost_io --kind fp64 --src oneliner --out x.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.minparam_frames.selfhost_io", *sys.argv[1:]],
              {**os.environ, "PYTHONHASHSEED": "0"})
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "1")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "c4_release"))
sys.path.insert(0, str(ROOT / "hf_release/c4-vm-minflop"))

from c4_min import io05b_link as LK, io05b_oracle as O, io05b_run as R  # noqa: E402
from c4_min import autonomous_qwen05b_io as IO  # noqa: E402
from c4_min.minparam_frames.io_gate import FrameEngine  # noqa: E402
from c4vm_minflop import compiler32 as C32, abi as ABI, api as PKG  # noqa: E402

SRCS = {
    "oneliner": ("int main(){ return 6*7; }", 42),
    "ifelse": ("int main(){ int a; a = 5; if (a > 3) { a = a * 2; } else { a = a - 1; } return a; }", 10),
    "loop": ("int main(){ int i; int s; s = 0; i = 0; while (i < 10) { s = s + i; i = i + 1; } return s; }", 45),
}
COMPILER = ROOT / "hf_release/c4-vm-minflop/handwritten/system_prompt.c"


def build_prompt_any(code, input_tokens):
    """io05b build_prompt_io without its N_MAX=1024 assert (same token layout; the frame
    machines resolve any number of rows below 2^21)."""
    base = IO.EP.build_prompt(code)
    cut = len(base) - IO.EP.FRAME - 1
    assert base[cut] == IO.EP.T_SEED
    return base[:cut] + list(input_tokens) + base[cut:]


def run_frames(eng, code, mode, inp, max_tokens):
    old = IO.build_prompt_io
    IO.build_prompt_io = build_prompt_any
    try:
        return R.run_io(eng, code, mode, inp, max_tokens=max_tokens, compact_tokens=10 ** 9,
                        window=10 ** 9)
    finally:
        IO.build_prompt_io = old


def compare(got, exp):
    bad = next((i for i, (x, y) in enumerate(zip(got, exp)) if x != y), None)
    if bad is None and len(got) != len(exp):
        bad = min(len(got), len(exp))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp64", choices=["fp64", "fp32", "mixed"])
    ap.add_argument("--src", default="oneliner", choices=list(SRCS))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--engine", default="plain", choices=["plain", "spec"],
                    help="spec: batched prefill + chunked verify with the reference stream as draft "
                         "(spec_run.SpecFrameEngine); same tokens as plain by construction, gated")
    ap.add_argument("--draft", default="honest")
    a = ap.parse_args()
    src, want_exit = SRCS[a.src]
    lk = LK.compile_io(COMPILER.read_text(), "neural")
    stdin = PKG.link_stdlib(src).encode() + b"\0"          # as the package's chat() feeds it
    inp = lk["input_tokens"] + LK.stdin_tokens(stdin, eof=True)
    ref = O.run(lk["code"], "neural", inp, None, max_steps=10_000_000)
    assert ref["status"] == "halted"
    if a.engine == "spec":
        from c4_min.minparam_frames import spec_run as S
        eng = S.SpecFrameEngine(a.kind, "neural", S.TokenDrafter(ref["tokens"], a.draft))
    else:
        eng = FrameEngine(a.kind, "neural")
    t0 = time.time()
    run = run_frames(eng, lk["code"], "neural", inp, len(ref["tokens"]) + 70)
    t1 = time.time()
    bad = compare(run["emitted"], ref["tokens"])
    nums = [int(t) for t in run["stdout"].split()]
    nc = nums[0]
    words, data = nums[1:1 + nc], nums[2 + nc:2 + nc + nums[1 + nc]]
    hw, hd = C32.compile_c(src, link_stdlib=True)
    host_words = [int(w) & 0xFFFFFFFF for w in hw]
    host_data = list(hd or [])
    # the on-machine compiler also lists 4 zero data bytes the host compiler omits (known,
    # FEATURE_MATRIX); data are compared with trailing zero bytes stripped
    strip = lambda d: list(d)[:max([i + 1 for i, b in enumerate(d) if b] or [0])]
    bytecode_equal = [w & 0xFFFFFFFF for w in words] == host_words and strip(data) == strip(host_data)
    # phase 2: run the compiled program (from the model's listing) on the frame machine
    code2 = ABI.tag_syscalls([w & 255 for w in words], [w >> 8 for w in words], len(words))
    ref2 = O.run(code2, "neural", [IO.T_IB(b) for b in data], None, max_steps=1_000_000)
    stats1 = dict(getattr(eng, "stats", None) or {})
    if a.engine == "spec":
        eng = S.SpecFrameEngine(a.kind, "neural", S.TokenDrafter(ref2["tokens"], a.draft))
    t2 = time.time()
    run2 = run_frames(eng, code2, "neural", [IO.T_IB(b) for b in data], len(ref2["tokens"]) + 70)
    bad2 = compare(run2["emitted"], ref2["tokens"])
    t3 = time.time()
    rep = dict(kind=a.kind, src=a.src, source=src, engine=a.engine, draft=a.draft,
               engine_stats=stats1 or None, fingerprint=eng.spec.fingerprint(),
               compiler_instructions=len(lk["code"]), input_rows=len(inp), steps=ref["steps"],
               tokens=len(ref["tokens"]), emitted=len(run["emitted"]), exact=bad is None, first_bad=bad,
               stream_sha256=hashlib.sha256(json.dumps(run["emitted"]).encode()).hexdigest(),
               stdout=run["stdout"].decode("latin-1"), stdout_equals_reference=run["stdout"] == ref["stdout"],
               words=words, host_words=host_words, data=data, bytecode_equal_host=bytecode_equal,
               termination=run["termination"], replay_inconsistent=run["replay_inconsistent"][:5],
               seconds=round(t1 - t0, 1), ms_per_token=round(1000 * (t1 - t0) / max(1, len(run["emitted"])), 3),
               phase2=dict(steps=ref2["steps"], tokens=len(ref2["tokens"]), exact=bad2 is None,
                           seconds=round(t3 - t2, 1),
                           exit=ref2["exit"], expected_exit=want_exit))
    ok = (bad is None and bytecode_equal and rep["stdout_equals_reference"] and bad2 is None
          and ref2["exit"] == want_exit and not run["replay_inconsistent"])
    rep["pass"] = ok
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1))
    msg = (f"{a.kind} frames self-host {a.src}: on-machine compiler (READ/PRTF via the shared I/O "
           f"protocol) {len(run['emitted'])} tokens == reference: {bad is None}; bytecode from the "
           f"model's stdout == host compiler ({len(words)} words): {bytecode_equal}; compiled program "
           f"{len(run2['emitted'])} tokens exact: {bad2 is None}, exit {ref2['exit']} (want {want_exit}); "
           f"{rep['seconds']} s")
    print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ") + msg)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
