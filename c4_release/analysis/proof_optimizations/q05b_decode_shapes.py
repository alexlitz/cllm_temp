"""Claim under test (llmvm-qwen2.5-0.5b, fp32, CPU):

  INCREMENTAL KV-cache decode (one token per forward, the plain generate() inner loop)
  emits, at every position, the same token as a FULL RECOMPUTE of that position
  (the same token prefix fed as one or more multi-token causal forwards with a KV cache:
  chunk = whole sequence, 2048, 512), and the same token across lane batching
  (B lanes in one forward, the validator's equal-length batching) and across the
  linear-map kernel (CSR non-zero support vs dense sub-matrix).

All forwards use the SAME stored non-zero weights (sparse npz, never densified), through
the pinned lean runner snapshot (analysis/proof_optimizations/fq.py).  The only thing that
varies between the compared runs is the SHAPE of the forward (how many positions / lanes
go through one call) or the linear kernel, i.e. the floating-point summation order.

The incremental stream is generated autoregressively (the model's own argmax is fed
back).  The other configurations are teacher-forced on THAT stream (so they see exactly
the prefix the incremental run saw) and their per-position argmax is compared with the
token the incremental run emitted at that position.  The reference VM trace is consulted
only after the fact, to say which side is right.

Prints PROOF_RESULT: REFUTED <first counterexample> if any configuration disagrees at any
position (that refutes "shape-invariant decoding" as a theorem), else INCONCLUSIVE (a finite
battery can never prove the invariance).  Never prints PROVEN.
"""
from __future__ import annotations
import argparse, inspect, json, sys, textwrap, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fq  # noqa: E402

NPZ_SHA = '5937e1cb8dde'          # prefix of sha256 of the sparse npz used by the canonical package


def make_forward_all(M, vm):
    """The runner's own LeanVM.forward, with the single change that the head is applied to
    EVERY position of the call (not only the last).  Text-patched from the pinned source so
    every other line is the shipped arithmetic."""
    src = textwrap.dedent(inspect.getsource(M.LeanVM.forward))
    old = "last = x.view(B, S, D)[:, -1]"
    assert src.count(old) == 1
    src = src.replace(old, "last = x.view(B * S, D)").replace("def forward(", "def forward_all(")
    ns = dict(M.__dict__)
    exec(src, ns)
    return ns['forward_all'].__get__(vm)


def teacher_forced(vm, fwd_all, seqs, chunk):
    """Feed seqs (B equal-length token lists) through the cache in chunks; return per-lane
    list of argmax at every position."""
    B, n = len(seqs), len(seqs[0])
    vm.reset(B, cap=n + 8)
    out = [[] for _ in range(B)]
    for i in range(0, n, chunk):
        am = fwd_all([s[i:i + chunk] for s in seqs])
        S = min(chunk, n - i)
        for b in range(B):
            out[b].extend(am[b * S:(b + 1) * S])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ids', nargs='*', default=['150', '151', '1007', '850', '851', '875', '876', '901', '900'])
    ap.add_argument('--chunks', type=int, nargs='*', default=[0, 2048, 512])
    ap.add_argument('--lanes', type=int, nargs='*', default=[4])
    ap.add_argument('--dense', action='store_true', help='also compare the dense sub-matrix kernel')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--all', action='store_true', help='every corpus88 program (overrides --ids)')
    ap.add_argument('--shard', default='0/1', help='i/n: programs i, i+n, ... of the selection')
    ap.add_argument('--max-chunk', type=int, default=2048, help='cap on positions per forward (memory)')
    ap.add_argument('--lanes-max-tokens', type=int, default=4096)
    ap.add_argument('--out', default=str(HERE / 'results/q05b_decode_shapes.json'))
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    M = fq.load()
    assert fq.sha256(fq.NPZ).startswith(NPZ_SHA)
    A, V = M.load_A()
    ents = {str(e['id']): e for e in M.entries_for(V, 'corpus88', A)}
    if a.device.startswith('cuda'):
        M.wait_gpu(a.device, 3000, minutes=50)
    first = 'dense' if a.device.startswith('cuda') else 'csr'      # sparse CUDA kernels: the runner uses dense on GPU
    vms = {first: M.LeanVM(npz=fq.NPZ, linear=first, device=a.device)}
    if a.dense and first != 'dense':
        vms['dense'] = M.LeanVM(npz=fq.NPZ, linear='dense', device=a.device)
    fwd = {k: make_forward_all(M, v) for k, v in vms.items()}
    rows, cex = [], []
    t0 = time.time()
    ids = list(ents) if a.all else a.ids
    si, sn = map(int, a.shard.split('/'))
    ids = ids[si::sn]
    for pid in ids:
        e = ents[pid]
        prompt, expected, ref = M.draft(A, V, e['code'], 10000)
        inc = vms[first].run_ar(prompt, len(expected) + 70, A.T_HALT)       # incremental, S=1
        inc_ok = inc == expected
        P = len(prompt)
        seq = prompt + inc[:-1]                                               # what the AR run saw
        configs = []
        for kern, vm in vms.items():
            for ch in a.chunks:
                configs.append((kern, min(ch or len(seq), a.max_chunk), 1))
            if len(seq) <= a.lanes_max_tokens:
                for L in a.lanes:
                    configs.append((kern, min(len(seq), a.max_chunk), L))
        for kern, ch, L in configs:
            per = teacher_forced(vms[kern], fwd[kern], [seq] * L, ch)
            diffs = []
            for b in range(L):
                got = per[b][P - 1:]                                           # predictions for inc[0..]
                for i, (g, w) in enumerate(zip(got, inc)):
                    if g != w:
                        diffs.append(dict(lane=b, token_index=i, step=i // 35, slot=i % 35,
                                          incremental=w, recompute=g,
                                          reference=expected[i] if i < len(expected) else None))
            row = dict(id=pid, desc=e['desc'], kernel=kern, chunk=ch, lanes=L, positions=len(inc),
                       incremental_equals_reference=inc_ok, n_diff=len(diffs), diffs=diffs[:12])
            if diffs:
                d = diffs[0]
                op = ref['trace'][d['step']] if d['step'] < len(ref['trace']) else None
                row['first_diff_state'] = str(op)[:200]
                cex.append(row)
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != 'diffs'}), flush=True)
    res = dict(device=a.device, shard=a.shard, ids=ids, npz_sha256=fq.sha256(fq.NPZ), snapshot=fq.SNAP_SHA, threads=a.threads, rows=rows,
               counterexamples=len(cex), seconds=time.time() - t0, torch=torch.__version__)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    if cex:
        c = cex[0]
        d = c['diffs'][0]
        print(f"PROOF_RESULT: REFUTED program {c['id']} ({c['desc']}), kernel {c['kernel']}, chunk {c['chunk']}, "
              f"lanes {c['lanes']}: token {d['token_index']} (step {d['step']} slot {d['slot']}) incremental "
              f"{d['incremental']} vs recompute {d['recompute']} (reference {d['reference']}); "
              f"{len(cex)} disagreeing configurations")
        sys.exit(1)
    print(f"PROOF_RESULT: INCONCLUSIVE no disagreement on {len(rows)} configurations (a battery, not a proof)")
    sys.exit(2)


if __name__ == '__main__':
    main()
