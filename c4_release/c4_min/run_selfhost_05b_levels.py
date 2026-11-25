"""0.5B self-hosting levels (docs/SELFHOST_05B_LEVELS.md): the ORIGINAL system-prompt compiler
(hf_release/c4-vm-minflop/handwritten/system_prompt.c, READ/PRTF) through the 0.5B neural I/O
build (docs/IO_05B.md) under code paging + compaction + sound speculation
(c4_min/paged_longrun.py, docs/SELFHOST_05B.md).

    python3 c4_min/run_selfhost_05b_levels.py --task l1 --src oneliner --npz IO_NEURAL.sparse.npz \
        --device cuda:0 --spec --output out.json
    python3 c4_min/run_selfhost_05b_levels.py --task sim --src self --frame-tokens 22000 ...

Input section = the compiler's data rows + the C source as stdin rows (+ T_IEOF, or split in
``--blocks`` deliveries: T_IE then a READ request frame -> the host appends the next block).
The compiler's listing leaves through `</think> BYTE <think>` frames; the listing parsed from
the MODEL's stdout must equal the host compiler's (compiler32) words and data.  Then the
compiled program (built from the model's listing) runs on the machine through the same driver.
Every emitted token is compared with the I/O reference VM (io05b_oracle.Machine), streamed.
With --spec the reference is the (untrusted) draft; acceptance is the model's own argmax.

``--task sim``: the same driver with a perfect stand-in model (RefEngine, no weights): where
the schedule stops (live set / code set / positions) for a given budget.  ``--src self`` is
L2 (the compiler's own source); the input section is not capped at N_MAX in sim (reported).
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
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "PYTHONHASHSEED": "0"})
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ROOT / "hf_release/c4-vm-minflop"))

from c4_min import autonomous_qwen05b_io as IO                  # noqa: E402
from c4_min import io05b_link as LK                              # noqa: E402
from c4_min import io05b_oracle as O                             # noqa: E402
from c4_min import paged_longrun as PL                           # noqa: E402
from c4vm_minflop import compiler32 as C32, abi as ABI           # noqa: E402

A = IO.EP
COMPILER = ROOT / "hf_release/c4-vm-minflop/handwritten/system_prompt.c"
SRCS = {
    "oneliner": ("int main(){ return 6*7; }", 42),
    "ifelse": ("int main(){ int a; a = 5; if (a > 3) { a = a * 2; } else { a = a - 1; } return a; }", 10),
    "loop": ("int main(){ int i; int s; s = 0; i = 0; while (i < 10) { s = s + i; i = i + 1; } return s; }", 45),
}


class Expected:
    """The I/O reference token stream, generated lazily.  Requests answered from ``blocks``
    (neural mode: the next stdin block, or [T_IEOF] when none remain)."""

    def __init__(self, code, input_tokens, blocks, max_steps):
        self.m = O.Machine(code, "neural", input_tokens)
        self.blocks = [list(b) for b in blocks]
        self.max_steps = max_steps
        self.buf, self.done, self.steps = [], False, 0
        self.unwired = None
        self.peak_live_bytes = 0

    def _fill(self, upto):
        while not self.done and len(self.buf) < upto:
            if self.steps >= self.max_steps:
                self.done = True
                break
            try:
                st = self.m.step()
            except NotImplementedError as e:
                self.done, self.unwired = True, str(e)
                break
            self.steps += 1
            self.buf += O.frame_tokens(st)
            if st["halt"]:
                self.buf.append(A.T_HALT)
                self.done = True
            elif st["event"] and st["event"][0] == "request":
                add = self.blocks.pop(0) if self.blocks else [IO.T_IEOF]
                self.m.rows = O.apply_input(self.m.mem, add, self.m.rows)

    def get(self, n, k):
        self._fill(n + k)
        return self.buf[n:n + k]


def parse_listing(stdout: bytes):
    nums = [int(t) for t in stdout.split()]
    nc = nums[0]
    words = nums[1:1 + nc]
    nd = nums[1 + nc]
    data = nums[2 + nc:2 + nc + nd]
    return [w & 0xFFFFFFFF for w in words], data


def host_compile(src):
    hw, hd = C32.compile_c(src, link_stdlib=True)
    return [int(w) & 0xFFFFFFFF for w in hw], list(hd or [])


def strip0(d):
    d = list(d)
    return d[:max([i + 1 for i, b in enumerate(d) if b] or [0])]


def stdout_of(tokens):
    return bytes(tokens[i + 1] - A.VBASE for i in range(len(tokens) - 1) if tokens[i] == IO.T_THINK_END)


def run_code(code, input_tokens, blocks, engine, cfg, *, spec, S, max_frames, max_seconds, log,
             label, cap_rows=True):
    exp = Expected(code, input_tokens, blocks, max_frames + 1)
    inp = list(input_tokens)
    imem = {}
    O.apply_input(imem, inp, 0)
    pend = [list(b) for b in blocks]

    def on_request(k):
        add = pend.pop(0) if pend else [IO.T_IEOF]
        O.apply_input(imem, add, len(inp))
        if cap_rows:
            assert len(inp) + len(add) <= IO.N_MAX, "input section beyond N_MAX rows"
        return add

    if cap_rows:
        assert len(inp) <= IO.N_MAX, f"input section {len(inp)} rows > N_MAX {IO.N_MAX}"
    draft = (lambda n, k: exp.get(n, k)) if spec else None
    t0 = time.monotonic()
    r = PL.run_paged(A, engine, code, cfg, max_frames=max_frames, draft=draft, S=S,
                     max_seconds=max_seconds, log_every=log,
                     logf=lambda d: print(label, json.dumps(d), flush=True),
                     input_tokens=inp, input_mem=imem, request_token=IO.T_TOOL_CALL,
                     on_request=on_request)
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
    out = stdout_of(r.emitted)
    row = dict(label=label, program_instructions=len(code), input_rows=len(inp),
               requests=getattr(r, "requests", 0), tokens=n, frames=r.frames,
               halted=r.halted, termination=r.termination, first_mismatch=bad,
               exact=bad is None, reference_halted=bool(ref_halted),
               reference_steps=exp.steps, reference_unwired=exp.unwired,
               halt_matches=(bad is None and r.halted and bool(ref_halted)),
               stdout_bytes=len(out), stdout_equals_reference=(out == bytes(exp.m.stdout)) if r.halted else None,
               stream_sha256=hashlib.sha256(json.dumps(r.emitted).encode()).hexdigest(),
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
    return row, r, exp, out


def last_ax(emitted):
    k = len(emitted) - 1 if emitted and emitted[-1] == A.T_HALT else len(emitted)
    k -= k % 35
    f = emitted[k - 35:k]
    return sum((f[A.OFF["AX"] + 1 + j] - A.VBASE) << (8 * j) for j in range(4))


def compiler_inputs(src_text, nblocks):
    lk = LK.compile_io(COMPILER.read_text(), "neural")
    stdin = src_text.encode() + b"\0"
    if nblocks <= 1:
        return lk, lk["input_tokens"] + LK.stdin_tokens(stdin, eof=True), []
    cut = [len(stdin) * i // nblocks for i in range(nblocks + 1)]
    parts = [stdin[cut[i]:cut[i + 1]] for i in range(nblocks)]
    first = LK.stdin_tokens(parts[0], eof=False)
    rest = [LK.stdin_tokens(p, eof=(i == len(parts) - 2)) for i, p in enumerate(parts[1:])]
    return lk, lk["input_tokens"] + first, rest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["l1", "sim"], required=True)
    ap.add_argument("--src", default="oneliner", help="oneliner|ifelse|loop|self|@file.c")
    ap.add_argument("--blocks", type=int, default=1, help="stdin deliveries (READ requests = blocks-1)")
    ap.add_argument("--npz", type=Path, default=None, help="sparse export of the I/O neural build")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--spec", action="store_true")
    ap.add_argument("--S", type=int, default=140)
    ap.add_argument("--frame-tokens", type=int, default=22000)
    ap.add_argument("--code-tokens", type=int, default=8400)
    ap.add_argument("--page", type=int, default=4)
    ap.add_argument("--max-positions", type=int, default=32768)
    ap.add_argument("--rz", action="store_true")
    ap.add_argument("--prefetch", type=int, default=2)
    ap.add_argument("--max-frames", type=int, default=50_000_000)
    ap.add_argument("--max-seconds", type=float, default=1e12)
    ap.add_argument("--min-free-gib", type=float, default=5.0)
    ap.add_argument("--log", type=int, default=50)
    ap.add_argument("--no-phase2", action="store_true")
    ap.add_argument("--compact-every", type=int, default=0,
                    help="sim: force a (compacting) rebuild every N frames; with huge budgets this "
                         "measures the minimal kept-frame set over time (the working set)")
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    if a.src in SRCS:
        src, want_exit = SRCS[a.src]
    elif a.src == "self":
        src, want_exit = COMPILER.read_text(), None
    else:
        src, want_exit = Path(a.src.lstrip("@")).read_text(), None
    cfg = PL.PagedConfig(frame_tokens=a.frame_tokens, code_tokens=a.code_tokens, page=a.page,
                         max_positions=a.max_positions, drop_zero_bytes=a.rz, prefetch=a.prefetch,
                         compact_every=a.compact_every or None)
    lk, inp, blocks = compiler_inputs(src, a.blocks)
    rep = dict(task=a.task, src=a.src, source_bytes=len(src), config=vars(cfg), device=a.device,
               spec=a.spec, S=a.S, compiler=str(COMPILER.relative_to(ROOT)),
               compiler_sha256=hashlib.sha256(COMPILER.read_bytes()).hexdigest(),
               compiler_instructions=len(lk["code"]), data_rows=len(lk["input_tokens"]),
               input_rows=len(inp) + sum(len(b) for b in blocks), n_max=IO.N_MAX, rows=[])

    def save():
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(rep, indent=1, default=str))

    common = dict(S=a.S, max_frames=a.max_frames, max_seconds=a.max_seconds, log=a.log)
    if a.task == "sim":
        exp = Expected(lk["code"], inp, blocks, a.max_frames + 1)
        imem = {}
        O.apply_input(imem, inp, 0)
        pend = list(blocks)
        inp2 = list(inp)

        def on_req(k):
            add = pend.pop(0) if pend else [IO.T_IEOF]
            O.apply_input(imem, add, len(inp2))
            return add
        t0 = time.time()
        trace = []

        def logf(d):
            trace.append(d)
            print(json.dumps(d), flush=True)
        r = PL.run_paged(A, PL.RefEngine(exp.get), lk["code"], cfg, max_frames=a.max_frames,
                         max_seconds=a.max_seconds, input_tokens=inp2, input_mem=imem,
                         request_token=IO.T_TOOL_CALL, on_request=on_req,
                         log_every=a.log if a.compact_every else 0, logf=logf)
        rep["kept_trace"] = trace
        exp._fill(len(r.emitted) + 1)
        rep["rows"].append(dict(frames=r.frames, halted=r.halted, termination=r.termination,
                                reference_steps_total=exp.steps if exp.done else None,
                                rebuilds=r.rebuilds, page_misses=r.page_misses,
                                compactions=r.compactions, prefill_tokens=r.prefill_tokens,
                                max_context=r.max_context, max_kept_frames=r.max_kept_frames,
                                max_resident=r.max_resident, sim_seconds=round(time.time() - t0, 1)))
        save()
        print(json.dumps(rep, default=str))
        return

    import torch
    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    if a.device.startswith("cuda"):
        while torch.cuda.mem_get_info(torch.device(a.device))[0] < a.min_free_gib * 2 ** 30:
            print("waiting for GPU memory", flush=True)
            time.sleep(60)
    from c4_min import fast_qwen05b as FQ
    vm = FQ.LeanVM(npz=a.npz, device=a.device, linear="dense" if a.device.startswith("cuda") else "csr")
    engine = PL.LeanEngine(vm, cap=a.max_positions + a.S + 64)
    rep.update(weights=vm.info, npz=str(a.npz))
    row, r, exp, out = run_code(lk["code"], inp, blocks, engine, cfg, spec=a.spec,
                                label=f"cc:{a.src}", **common)
    if row["exact"] and r.halted:
        words, data = parse_listing(out)
        hw, hd = host_compile(src)
        row.update(ncode=len(words), ndata=len(data), host_ncode=len(hw),
                   bytecode_equals_host=(words == hw and strip0(data) == strip0(hd)))
    rep["rows"].append(row)
    print(json.dumps(row), flush=True)
    save()
    if row.get("bytecode_equals_host") and not a.no_phase2:
        code2 = ABI.tag_syscalls([w & 255 for w in words], [w >> 8 for w in words], len(words))
        row2, r2, exp2, _o = run_code(code2, [IO.T_IB(b) for b in data], [], engine, cfg,
                                      spec=a.spec, label=f"run:{a.src}", **common)
        row2.update(exit=last_ax(r2.emitted) if r2.halted else None, want_exit=want_exit,
                    reference_exit=exp2.m.ax)
        row2["exit_ok"] = row2["exit"] == want_exit
        rep["rows"].append(row2)
        print(json.dumps(row2), flush=True)
    rep["all_exact"] = all(x["exact"] for x in rep["rows"])
    rep["pass"] = bool(rep["all_exact"] and rep["rows"][0].get("bytecode_equals_host")
                       and len(rep["rows"]) == 2 and rep["rows"][1].get("exit_ok"))
    save()
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, default=str))


if __name__ == "__main__":
    main()
