"""I/O gate for the Doom frame variant (fetch24 + ext_io): small C programs compiled with the
Doom compiler/ABI (c4vm32, DoomCompiler) that use open/read/lseek/fstat/close/printf/getchar/
putchar, run three ways:  *[draft — AI-written, pending review]*

  1. the native c4vm32 oracle (id_port/c4vm32.py) -> stdout, exit code;
  2. doom_frames.Ref (the frame protocol's reference: translated stream + result stubs, tool
     results as mid-run input rows) -> must equal the oracle's stdout and exit code;
  3. the frame network (doom_run.run: speculation + eviction + mid-run input rows) -> every token
     == Ref's stream, stdout == the oracle's.
Optionally (--residuals) the same token stream through EvictBatchRunner with eviction on and
off (full position-causal cache): every residual lane of every row must be bit-identical.

    python -m c4_min.minparam_frames.doom_io_gate --kind fp64 --out analysis/frames_doom/io_gate_fp64.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ID_PORT = Path("/home/alexlitz/Documents/misc/c4_doom/id_port")

PROBE = bytes([0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18,
               0x99, 0xA0, 0xB1, 0xC2, 0xD3, 0xE4, 0xF5, 0x06,
               0x21, 0x43, 0x65, 0x87, 0xA9, 0xCB, 0xED, 0x0F]) + bytes(range(7, 250, 3))

# bytecam gate program (doom-on-minparam) + lseek variants, a long read (word/16-byte copy
# paths of the READ stub), a missing file, getchar/putchar
PROGRAMS = {
    "bytecam_io": r'''
int main() {
    char *buf; int *p; char *q; int fd; int n; int s; int i; int *st; int c; int fd2;
    buf = malloc(256);
    fd = open("probe.bin", 0);
    n = read(fd, buf, 16);
    p = buf;      printf("n=%d w0=%x\n", n, *p);
    p = buf + 1;  printf("u1=%x\n", *p);
    q = buf + 9;  *q = 171;
    p = buf + 8;  printf("patched w2=%x\n", *p);
    p = buf + 6;  *p = 287454020;
    p = buf + 4;  printf("after SI@6 w1=%x\n", *p);
    q = buf + 7;  printf("c7=%d\n", *q);
    n = lseek(fd, 2, 0);
    printf("seek=%d\n", n);
    n = read(fd, buf + 3, 5);
    p = buf;      printf("reread n=%d w0=%x\n", n, *p);
    n = read(fd, buf + 16, 17);
    p = buf + 16; printf("tail n=%d w4=%x\n", n, *p);
    n = lseek(fd, 0 - 10, 2);
    printf("seek_end=%d\n", n);
    n = read(fd, buf + 40, 64);
    printf("short n=%d\n", n);
    n = lseek(fd, 1, 0);
    n = read(fd, buf + 64, 101);
    s = 0; i = 0;
    while (i < 101) { q = buf + 64 + i; s = s * 7 + *q; i = i + 1; }
    printf("long n=%d s=%x\n", n, s);
    st = malloc(64);
    n = fstat(fd, st);
    printf("fstat=%d size=%d\n", n, *st);
    close(fd);
    fd2 = open("missing.bin", 0);
    printf("missing=%d\n", fd2);
    n = fstat(fd2, st);
    printf("fstat_bad=%d size=%d\n", n, *st);
    s = 0; i = 0;
    while (i < 29) { p = buf + i; s = s * 31 + *p; i = i + 1; }
    printf("sum=%x\n", s);
    c = getchar();
    while (c >= 0) { putchar(c + 1); c = getchar(); }
    n = putchar(10);
    printf("putchar_ret=%d\n", n);
    return s;
}
''',
}
STDIN = b"HAL 9000\x00\xff!"


def compile_program(src):
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ID_PORT))
    from src.compiler import Compiler, Symbol, INT
    import c4vm32 as O

    # this checkout's Op enum has no 40/41: the two syscalls are compiled as the (otherwise
    # unused) raw opcodes MSET/MCMP and renumbered to LSEEK/FSTAT (asserted unused first)
    class DoomCompiler(Compiler):
        def __init__(self):
            super().__init__()
            self.symbols['lseek'] = Symbol('lseek', 'Sys', INT, 36)
            self.symbols['fstat'] = Symbol('fstat', 'Sys', INT, 37)
    stdlib = (ROOT / "src" / "stdlib" / "memory.c4").read_text()
    plain, _ = Compiler().compile(src.replace("lseek(", "open(").replace("fstat(", "open(")
                                  + "\n" + stdlib)
    assert not any((w & 0xFF) in (36, 37) for w in plain)
    bc, data = DoomCompiler().compile(src + "\n" + stdlib)
    code = []
    for w in bc:
        op, imm = w & 0xFF, w >> 8
        if imm >= (1 << 55):
            imm -= 1 << 56
        code.append(({36: 40, 37: 41}.get(op, op), imm))
    sysops = {30, 31, 32, 33, 40, 41, 64, 65}
    argc_at = {i: code[i + 1][1] // 8 for i, (op, _) in enumerate(code)
               if op in sysops and i + 1 < len(code) and code[i + 1][0] == 7}
    return code, bytes(data), argc_at, O


def native(code, data, argc_at, O, files, stdin):
    cwd = os.getcwd()
    work = tempfile.mkdtemp(prefix="fdoom_io_")
    try:
        os.chdir(work)
        for k, v in files.items():
            Path(k).write_bytes(v)
        m = O.C4VM32(list(code), data, stdin=stdin)
        m.run(max_cycles=5_000_000, syscall_argc=argc_at)
        return dict(halted=m.halted, stdout=bytes(m.stdout), exit=m.exit_code & 0xFFFFFFFF,
                    cycles=m.cycle)
    finally:
        os.chdir(cwd)


def residual_check(kind, prog, files, stdin, gap_rows):
    """the same token stream (prompt, the reference's emitted tokens, the delivered input rows)
    through EvictBatchRunner with eviction on and off, in the decode's chunking; compares every
    residual lane of every row."""
    from . import codec as C
    from . import doom_frames as D
    from . import doom_run as DR
    from .batch_u import EvictBatchRunner
    spec, net = DR.build_net(kind)
    lay = D.prompt_layout(prog, gap_rows)
    pin = D.entry_len_rows(prog)
    ref = D.make_ref(prog, tool=D.DoomTool(files=files, stdin=stdin))
    toks, reqs = [], []
    while not ref.halted:
        f, ev = ref.step()
        toks += f
        if ev is not None and ev[0] == "req":
            reqs.append((len(toks) - 1, ev[1]))
    toks.append(C.L_HALT)
    # both runners in lock step, compared chunk by chunk; compared rows are released (None)
    # so memory stays O(chunk) (the stored-whole-run version was KILLED_MEMORY at 8 GB on the
    # 1,076-lane mixed build)
    Rs = []
    for evict in (True, False):
        R = EvictBatchRunner(net, record=True, evict=evict)
        R.feed_many(lay["head"]); R.commit()
        R.next_pos = lay["seed_pos"]
        R.feed_many(lay["seed"][:-1]); R.commit()
        Rs.append(R)
    state = dict(done=0, equal=True, first_bad=None)

    def compare():
        A, B = Rs[0].residuals, Rs[1].residuals
        if len(A) != len(B):
            state["equal"] = False
            return
        for k in range(state["done"], len(A)):
            if state["equal"] and not np.array_equal(A[k], B[k]):
                state["equal"], state["first_bad"] = False, k
            A[k] = B[k] = None
        state["done"] = len(A)

    compare()
    last = lay["seed"][-1]
    i, n_in = 0, len(prog["data"])
    req = dict(reqs)
    while True:
        j = i
        while j < len(toks) - 1 and j - i < 300 and j not in req:
            j += 1
        for R in Rs:
            R.feed_many([last] + toks[i:j]); R.commit()
        last = toks[j]
        if j in req:          # toks[j] is a TOOL_CALL: its input rows go in before it is fed
            add = req[j]
            for R in Rs:
                R.feed_gap([C.L_IS0 + b for b in add], [pin + 1 + n_in + k for k in range(len(add))])
            n_in += len(add)
        compare()
        i = j + 1
        if j >= len(toks) - 1:
            break
    compare()
    return dict(rows=state["done"], equal=state["equal"], first_bad_row=state["first_bad"],
                compared="lock-step per chunk")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("fp64", "fp32", "mixed", "mixed-plan"), default="fp64")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--residuals", action="store_true")
    a = ap.parse_args()
    from . import doom_frames as D
    from . import doom_run as DR
    files = {"probe.bin": PROBE}
    rows = []
    ok = True
    for name, src in PROGRAMS.items():
        code, data, argc_at, O = compile_program(src)
        nat = native(code, data, argc_at, O, files, STDIN)
        prog = D.prepare(code, data, argc_at)
        ref = D.make_ref(prog, tool=D.DoomTool(files=files, stdin=STDIN))
        while not ref.halted:
            ref.step()
        r_ok = bytes(ref.stdout) == nat["stdout"] and ref.ax == nat["exit"] and nat["halted"]
        gap = len(data) + 8192
        with tempfile.TemporaryDirectory() as td:
            t0 = time.time()
            res = DR.run(a.kind, Path(td), prog=prog, files=files, stdin=STDIN, gap_rows=gap,
                         ckpt_every=1e9, log_every=1e9, label=name, verbose=False)
        n_ok = res["halted"] and res["first_bad"] is None and \
            res["stdout_sha256"] == hashlib.sha256(nat["stdout"]).hexdigest()
        row = dict(program=name, native_steps=nat["cycles"], ref_steps=ref.steps,
                   native_stdout=nat["stdout"].decode("latin-1"), native_exit=nat["exit"],
                   ref_equals_native=r_ok, network_exact=n_ok, tokens=res["tokens"],
                   requests=res["requests"], input_rows=res["input_rows"],
                   seconds=round(time.time() - t0, 1), first_bad=res["first_bad"],
                   opcodes=sorted({op for op, _ in code}))
        if a.residuals:
            row["residuals"] = residual_check(a.kind, prog, files, STDIN, gap)
            n_ok = n_ok and row["residuals"]["equal"]
        ok = ok and r_ok and n_ok
        rows.append(row)
        print(json.dumps(row), flush=True)
    out = dict(kind=a.kind, ok=ok, programs=rows)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1))
    print(f"PROOF_RESULT: {'PROVEN' if ok else 'REFUTED'} doom-variant I/O gate {a.kind}: "
          f"{sum(r['network_exact'] for r in rows)}/{len(rows)} programs exact, ref==native "
          f"{sum(r['ref_equals_native'] for r in rows)}/{len(rows)}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
