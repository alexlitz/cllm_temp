"""The quine's printer bytecode (c4_min/onnx_c4/qprint.c) run by llmvm-qwen2.5-0.5b, plain autoregressive loop,
on a REDUCED data section.  *[draft — AI-written, pending review]*  docs/CHECKLIST_ONNX_BUNDLER_QUINE.md §9.

What runs: qprint.c (compiler32, no libc, PRTF imm 0 = the neural one-byte output primitive), the same
bytecode quine.py puts in every quine, on the 0.5B neural-I/O build (default v5i+mul+cmp 7621d7b1) with the
data rows (u32 nT, u32 nP, T', P') as the prompt's input section (T_IB rows at 0x10000 + i; the 0.5B
input section holds at most N_MAX = 1,024 rows, so T' and P' are short: T' is a two-hole text in the
quine's shape, P' the first bytes of the 0.5B quine payload P = c4onnx payload(0.5B graph, printer)).
Loop: unbounded_qwen05b.BoundedVM.run (one stock-shaped sparse forward per token, v5 eviction), CPU.
Pass = every emitted token == the I/O reference (io05b_run.reference) AND the printed bytes (the
</think> BYTE <think> tokens) == T' with byte 1 -> escape(T'), byte 2 -> escape(P') (bundler.c_literal).
--max-tokens N: stop after N tokens (a measured prefix for the rate; prints INCONCLUSIVE).

    python analysis/w8_05b_obq/quine05b_reduced.py --npz V.sparse.npz --model M.onnx --out x.json
"""
import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, 'PYTHONHASHSEED': '0'})
os.environ.setdefault('LLMVM_SIGNED_DIVMOD', '1')
for _k, _v in [('USE_TF', '0'), ('USE_FLAX', '0'), ('HF_HUB_OFFLINE', '1')]:
    os.environ.setdefault(_k, _v)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / 'hf_release/c4-vm-minflop'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--model', required=True, help='the 0.5B step graph whose payload head is P\'')
    ap.add_argument('--np', type=int, default=24, help="bytes of P' (payload head)")
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--max-tokens', type=int, default=0)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    os.environ['LLMVM_05B_NPZ'] = a.npz
    from c4_min import fast_qwen05b as FQ
    from c4_min import unbounded_qwen05b as UB
    from c4_min import autonomous_qwen05b_io as IO
    from c4_min import io05b_run as R
    from c4_min.onnx_c4 import build as B, bundler as BD, quine as QQ
    EP = IO.EP
    code = QQ.printer_code()
    T = 'char *QT = "\x01";\nchar *QP = "\x02";\n'
    P = B.payload(Path(a.model).read_bytes(), code, B.F_TOKENS, 0x7FFFFFFF)[:a.np]
    data = struct.pack('<II', len(T), len(P)) + T.encode('latin-1') + P
    lit = lambda b: BD.c_literal(b)[1:-1]  # noqa: E731
    want_text = T.replace('\x01', lit(T.encode('latin-1'))).replace('\x02', lit(P)).encode('latin-1')
    inp = IO.data_tokens(list(data))
    assert len(inp) <= IO.N_MAX
    ref = R.reference(code, 'neural', inp, stdin_blocks=[], tool_runner=None)
    exp = ref['tokens']
    vm = FQ.LeanVM(npz=a.npz)
    b = UB.BoundedVM(vm, EP, evict=True)
    b.io = IO
    meta = json.loads(open(a.npz + '.json').read())
    fr = meta.get('fetch_readout') or {}
    b.readout_group = (int(fr.get('layer', 1)), int(fr.get('kv_group', 0)))
    b.blocks, b.tool_runner, b.keep_input_rows, b.requests = None, None, True, 0
    prompt = IO.build_prompt_io(code, inp, v5=True)
    n = min(len(exp) + 70, a.max_tokens) if a.max_tokens else len(exp) + 70
    t0 = time.perf_counter()
    got = b.run(prompt, code, n, EP.T_HALT)
    dt = time.perf_counter() - t0
    bad = FQ.first_diff(got, exp)
    out = bytes(got[i + 1] - EP.VBASE for i in range(len(got) - 1) if got[i] == IO.T_THINK_END)
    prefix_ok = got == exp[:len(got)]
    full = len(got) >= len(exp)
    rep = dict(weights_sha256=vm.info['state_dict_sha256'], loop='BoundedVM.run (plain, one forward per token), CPU lean sparse',
               threads=a.threads, printer_instructions=len(code), data_rows=len(data), T_bytes=len(T), P_bytes=len(P),
               reference_tokens=len(exp), reference_steps=ref['steps'], emitted=len(got), seconds=round(dt, 1),
               tok_s=round(len(got) / max(dt, 1e-9), 2), exact=bad is None, first_bad=bad, prefix_exact=prefix_ok,
               printed=out.decode('latin-1'), printed_equals_quine_text=out == want_text,
               reference_stdout_equals_quine_text=bytes(ref['stdout']) == want_text, max_cached_rows=b.max_cached)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != 'printed'}))
    if not full:
        print(f"PROOF_RESULT: INCONCLUSIVE measured prefix only: {len(got)} of {len(exp)} tokens, prefix exact {prefix_ok}, "
              f"{rep['tok_s']} tok/s plain loop")
        return 2
    ok = bad is None and out == want_text
    print(('PROOF_RESULT: PROVEN ' if ok else 'PROOF_RESULT: REFUTED ') +
          f"quine printer (qprint.c bytecode, {len(code)} instructions) on llmvm-qwen2.5-0.5b {rep['weights_sha256'][:8]}, plain AR loop: "
          f"{len(exp)} emitted tokens == I/O reference: {bad is None}; printed {len(out)} bytes == T' with holes filled "
          f"(T' {len(T)} B, P' {len(P)} B of the 0.5B quine payload): {out == want_text}; {rep['tok_s']} tok/s")
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
