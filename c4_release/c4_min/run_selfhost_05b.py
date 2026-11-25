"""Run programs on the 0.5B VM with code paging + compaction; compare every token.

    python3 c4_min/run_selfhost_05b.py --task compile --src oneliner --device cuda:0 --spec
    python3 c4_min/run_selfhost_05b.py --task corpus88 --ids 425 1046 --code-tokens 400
    python3 c4_min/run_selfhost_05b.py --task doom --max-seconds 3600 --device cuda:0 --spec

Tasks
  compile   the memory-I/O system-prompt compiler (c4_min/selfhost_05b.py) compiles --src on
            the machine; the bytecode is decoded from the model's own emitted store frames and
            compared with the host compiler; then the compiled program runs on the machine
            (same paged driver) and its exit (AX at HALT) is compared with the expected value.
  corpus88  corpus programs through the paged driver (paging gate on real weights).
  doom      the Doom image (start state built from the image) until a limit.
Every emitted token is compared with the independent byte-memory reference (selfhost_05b.ref_stream
-- same semantics as byte_memory_oracle_divmod.byte_ref_steps).  With --spec the reference is
also the (untrusted) draft; acceptance is the model's own argmax (spec_qwen05b rule).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "PYTHONHASHSEED": "0"})
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import torch                                                     # noqa: E402

from c4_min import autonomous_qwen05b_divmod_base as A           # noqa: E402
from c4_min import isa                                           # noqa: E402
from c4_min import paged_longrun as PL                           # noqa: E402
from c4_min import selfhost_05b as SH                            # noqa: E402

SRCS = {
    "oneliner": ("int main(){ return 6*7; }", 42),
    "ifelse": ("int main(){ int a; a = 5; if (a > 3) { a = a * 2; } else { a = a - 1; } return a; }", 10),
    "loop": ("int main(){ int i; int s; s = 0; i = 0; while (i < 10) { s = s + i; i = i + 1; } return s; }", 45),
}


def frame_tokens(st) -> list:
    out = []
    for name, v in (("PC", st["pc"]), ("AX", st["ax"]), ("SP", st["sp"]), ("BP", st["bp"]),
                    ("STK", st["stk"])):
        out += [A.M_IDS[name]] + [A.T_BYTE((v >> (8 * j)) & 255) for j in range(4)]
    if st["mrow"] is not None:
        out.append(A.T_MST)
        for v in st["mrow"]:
            out += [A.T_BYTE((v >> (8 * j)) & 255) for j in range(4)]
    else:
        out += [A.T_MNP] + [A.T_BYTE(0)] * 8
    return out + [A.T_END]


class Expected:
    """The reference token stream, generated lazily (bounded memory for very long runs)."""

    def __init__(self, code, max_steps, sp0=SH.SEED_SP, keep=1 << 24):
        # keep: tokens held for the post-run compare (run_code re-reads from token 0).  Was
        # 1 << 20: runs past 2 * keep tokens (e.g. own-step addsi, 2.6M) failed the compare
        # with "draft request behind the buffer" after a complete run.  16M tokens ~ 0.6 GB.
        self.gen = SH.ref_stream(code, max_steps, sp0)
        self.buf, self.base, self.done, self.keep = [], 0, False, keep
        self.last = None
        self.steps = 0
        self.unwired = None

    def _fill(self, upto):
        while not self.done and self.base + len(self.buf) < upto:
            try:
                st = next(self.gen)
            except StopIteration:
                self.done = True
                break
            except NotImplementedError as e:        # first op the 0.5B does not wire (I/O)
                self.done, self.unwired = True, str(e)
                break
            self.steps += 1
            self.last = st
            self.buf += frame_tokens(st)
            if st["halt"]:
                self.buf.append(A.T_HALT)
                self.done = True
        if len(self.buf) > 2 * self.keep and upto - self.base > self.keep:
            drop = min(len(self.buf) - self.keep, upto - self.base - self.keep)
            if drop > 0:
                del self.buf[:drop]
                self.base += drop

    def get(self, n, k):
        self._fill(n + k)
        a = n - self.base
        assert a >= 0, "draft request behind the buffer"
        return self.buf[a:a + k]


def run_code(code, engine, cfg, *, spec, S, max_frames, max_seconds, log, label, sp0=SH.SEED_SP):
    exp = Expected(code, max_frames + 1, sp0)
    draft = (lambda n, k: exp.get(n, k)) if spec else None
    t0 = time.monotonic()
    r = PL.run_paged(A, engine, code, cfg, max_frames=max_frames, draft=draft, S=S,
                     max_seconds=max_seconds, log_every=log, logf=lambda d: print(label, json.dumps(d), flush=True))
    # every emitted token vs the reference
    bad = None
    n = len(r.emitted)
    for a in range(0, n, 4096):
        got = r.emitted[a:a + 4096]
        want = exp.get(a, len(got))
        if got != want:
            i = next((j for j, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))
            bad = a + i
            break
    exp._fill(n + 1)
    ref_halted = exp.done and exp.buf and exp.buf[-1] == A.T_HALT
    wall = time.monotonic() - t0
    row = dict(label=label, program_instructions=len(code), tokens=n, frames=r.frames,
               halted=r.halted, termination=r.termination, first_mismatch=bad,
               exact=bad is None, reference_halted=bool(ref_halted),
               halt_matches=(bad is None and r.halted and bool(ref_halted)),
               rebuilds=r.rebuilds, page_misses=r.page_misses, compactions=r.compactions,
               prefill_tokens=r.prefill_tokens, max_context=r.max_context,
               max_kept_frames=r.max_kept_frames, max_resident=r.max_resident,
               discarded_tokens=r.discarded_tokens, rounds=r.rounds,
               wall_seconds=round(wall, 1), prefill_seconds=round(r.prefill_seconds, 1),
               tokens_per_second=round(n / max(wall, 1e-9), 1),
               steps_per_second=round(r.frames / max(wall, 1e-9), 2))
    if bad is not None:
        row["mismatch"] = dict(step=bad // 35, offset=bad % 35, got=r.emitted[bad],
                               want=exp.get(bad, 1)[:1])
    return row, r, exp


def last_ax(emitted):
    """AX of the last complete frame before HALT (the exit value), from emitted tokens."""
    k = len(emitted) - 1 if emitted and emitted[-1] == A.T_HALT else len(emitted)
    k -= k % 35
    f = emitted[k - 35:k]
    return sum((f[A.OFF["AX"] + 1 + j] - A.VBASE) << (8 * j) for j in range(4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["compile", "corpus88", "doom", "image", "agegap"], required=True)
    ap.add_argument("--gap-iters", type=int, default=120)
    ap.add_argument("--src", default="oneliner")
    ap.add_argument("--ids", nargs="*", type=int, default=[])
    ap.add_argument("--npz", type=Path, default=None, help="sparse export (default: package v2)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--spec", action="store_true")
    ap.add_argument("--S", type=int, default=140)
    ap.add_argument("--frame-tokens", type=int, default=9000)
    ap.add_argument("--code-tokens", type=int, default=8000)
    ap.add_argument("--page", type=int, default=32)
    ap.add_argument("--max-positions", type=int, default=32768)
    ap.add_argument("--compact-every", type=int, default=0)
    ap.add_argument("--rsp", action="store_true", help="R_SP: drop popped-stack writers")
    ap.add_argument("--rz", action="store_true", help="R_Z: drop zero-valued writers")
    ap.add_argument("--prefetch", type=int, default=2)
    ap.add_argument("--max-frames", type=int, default=5_000_000)
    ap.add_argument("--max-seconds", type=float, default=1e12)
    ap.add_argument("--min-free-gib", type=float, default=4.0)
    ap.add_argument("--log", type=int, default=50)
    ap.add_argument("--image-json", type=Path, default=None)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    if a.device.startswith("cuda"):
        while torch.cuda.mem_get_info(torch.device(a.device))[0] < a.min_free_gib * 2 ** 30:
            print("waiting for GPU memory", flush=True)
            time.sleep(60)
    from c4_min import fast_qwen05b as FQ
    npz = a.npz or FQ.NPZ
    vm = FQ.LeanVM(npz=npz, device=a.device, linear="dense" if a.device.startswith("cuda") else "csr")
    engine = PL.LeanEngine(vm, cap=a.max_positions + a.S + 64)
    cfg = PL.PagedConfig(frame_tokens=a.frame_tokens, code_tokens=a.code_tokens, page=a.page,
                         compact_every=a.compact_every or None, max_positions=a.max_positions,
                         drop_popped_stack=a.rsp, drop_zero_bytes=a.rz,
                         prefetch=a.prefetch)
    rep = dict(task=a.task, weights=vm.info, npz=str(npz), config=vars(cfg), device=a.device,
               spec=a.spec, S=a.S, rows=[])
    common = dict(spec=a.spec, S=a.S, max_frames=a.max_frames, max_seconds=a.max_seconds, log=a.log)

    def save():
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(rep, indent=1, default=str))

    if a.task == "compile":
        src, want_exit = SRCS[a.src]
        code, mem, info = SH.compiler_image(src)
        rep["image"] = info
        row, r, _ = run_code(code, engine, cfg, label=f"cc:{a.src}", **common)
        words, data = SH.read_result(r.memory)
        host_words, host_data = SH.host_compile(src)
        row.update(ncode=len(words), bytecode_equals_host=(words == host_words and data == host_data))
        rep["rows"].append(row)
        print(json.dumps(row), flush=True)
        save()
        if row["exact"] and r.halted and row["bytecode_equals_host"]:
            code2, _m, info2 = SH.image(words, data, argv=(b"a.out",))
            row2, r2, _ = run_code(code2, engine, cfg, label=f"run:{a.src}", **common)
            row2.update(exit=last_ax(r2.emitted) if r2.halted else None, want_exit=want_exit)
            row2["exit_ok"] = row2["exit"] == want_exit
            rep["rows"].append(row2)
            print(json.dumps(row2), flush=True)
    elif a.task == "corpus88":
        from c4_min import validate_autonomous_corpus88 as V
        samples = json.loads(V.SAMPLE.read_text())
        for s in samples:
            if a.ids and s["id"] not in a.ids:
                continue
            code, _p, _m, _row = V.compile_case(s)
            row, r, _ = run_code(code, engine, cfg, label=f"c88:{s['id']}", **common)
            rep["rows"].append(row)
            print(json.dumps(row), flush=True)
            save()
    elif a.task == "image":
        d = json.load(open(a.image_json))
        code = [isa.Instr(int(o), int(i) & 0xFFFFFFFF) for o, i in d["code"]]
        row, r, _ = run_code(code, engine, cfg, label=str(a.image_json.name), **common)
        rep["rows"].append(row)
    elif a.task == "agegap":
        # a word stored once, then a store-bearing countdown loop of 4 frames per iteration,
        # then the word is loaded: the load's key age is ~140 * iters tokens (no compaction).
        P = isa.assemble
        code = P([("IMM", 0x5000), ("PSH", 0), ("IMM", 0xABCDEF12), ("SI", 0),
                  ("IMM", a.gap_iters),
                  ("PSH", 0), ("IMM", 1), ("SUB", 0), ("BNZ", 5),
                  ("IMM", 0x5000), ("LI", 0), ("HALT", 0)])
        row, r, _ = run_code(code, engine, cfg, label=f"agegap:{a.gap_iters}", **common)
        rep["rows"].append(row)
        print(json.dumps(row), flush=True)
    elif a.task == "doom":
        from c4_min import doom_image_05b as DI
        code, info = DI.load()
        rep["image"] = info
        row, r, _ = run_code(code, engine, cfg, label="doom", **common)
        rep["rows"].append(row)
        print(json.dumps(row), flush=True)
    rep["all_exact"] = all(r["exact"] for r in rep["rows"])
    save()
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, default=str))


if __name__ == "__main__":
    main()
