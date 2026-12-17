"""Self-host L1 on v5 + I/O (docs/REBUILD_05B_V5_UNBOUNDED.md §10): the ORIGINAL READ/PRTF compiler
(hf_release/c4-vm-minflop/handwritten/system_prompt.c, linked with the neural libc) runs on the machine
with the source as stdin rows; the listing leaves through PRTF frames.  The WHOLE compiler is the prompt
(no code paging), no compaction, no re-prefill: chunked prefill + bounded-KV eviction + speculation.
Every emitted token vs the I/O reference; the listing parsed from the model's stdout vs the host compiler.

  python -m c4_min.run_v5_selfhost --npz V5IO.sparse.npz --src oneliner|ifelse|loop
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path

if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, '-m', 'c4_min.run_v5_selfhost', *sys.argv[1:]],
              {**os.environ, 'PYTHONHASHSEED': '0'})
for _k, _v in [('USE_TF', '0'), ('USE_FLAX', '0'), ('HF_HUB_OFFLINE', '1')]:
    os.environ.setdefault(_k, _v)
import torch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--src', default='oneliner')
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--chunk', type=int, default=1024)
    ap.add_argument('--blocks', type=int, default=1, help='stdin deliveries; >1 = READ requests answered by appending input rows')
    ap.add_argument('--max-steps', type=int, default=2_000_000)
    ap.add_argument('--log-every', type=int, default=2000)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--checkpoint', help='resumable state file (pickle); resumed if present')
    ap.add_argument('--checkpoint-every', type=float, default=900.0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.environ['LLMVM_05B_NPZ'] = a.npz
    from c4_min import fast_qwen05b as FQ
    from c4_min import unbounded_qwen05b as UB
    from c4_min import autonomous_qwen05b_io as IO
    from c4_min import run_selfhost_05b_levels as SL
    EP = IO.EP
    src, want_exit = SL.SRCS[a.src]
    lk, inp, rest = SL.compiler_inputs(src, a.blocks)
    code = lk['code']
    exp = SL.Expected(code, inp, rest, a.max_steps)
    exp._fill(10 ** 9)
    expected = exp.buf
    prompt = IO.build_prompt_io(code, inp, v5=True)
    print(json.dumps(dict(src=a.src, instructions=len(code), input_rows=len(inp), prompt_tokens=len(prompt),
                          expected_tokens=len(expected), steps=exp.steps, unwired=exp.unwired)), flush=True)
    vm = FQ.LeanVM(npz=a.npz)
    b = UB.BoundedVM(vm, EP, evict=True)
    b.io = IO
    meta = json.loads(open(a.npz + '.json').read())
    fr = meta.get('fetch_readout') or {}
    b.readout_group = (int(fr.get('layer', 1)), int(fr.get('kv_group', 0)))
    b.prefill_chunk = a.chunk
    b.blocks = [list(x) for x in rest] if a.blocks > 1 else None
    b.keep_input_rows = a.blocks > 1
    b.progress = True
    b.checkpoint = a.checkpoint
    b.checkpoint_every = a.checkpoint_every
    t0 = time.perf_counter()
    got = b.run_spec(prompt, code, expected, len(expected) + 70, EP.T_HALT, log_every=a.log_every)
    dt = time.perf_counter() - t0
    bad = FQ.first_diff(got, expected)
    out = SL.stdout_of(got)
    listing = None
    try:
        words, data = SL.parse_listing(out)
        hw, hd = SL.host_compile(src)
        listing = dict(words_equal=words == hw, data_equal=SL.strip0(data) == SL.strip0(hd), ncode=len(words))
    except Exception as e:  # noqa: BLE001
        listing = dict(error=str(e)[:200])
    rep = dict(src=a.src, npz=a.npz, weights=vm.info['state_dict_sha256'], instructions=len(code),
               input_rows=len(inp), prompt_tokens=len(prompt), tokens=len(expected), emitted=len(got),
               steps=exp.steps, exact=bad is None, first_bad=bad, stdout_equals_reference=out == SL.stdout_of(expected),
               listing=listing, max_cached_rows=b.max_cached, live_bytes=len(b.latest), blocks=a.blocks, requests=getattr(b, 'requests', 0),
               timeline=b.timeline, seconds=round(dt, 1), resumed_from=getattr(b, 'resumed_from', None), tok_s=round(len(got) / max(dt, 1e-9), 1))
    print(json.dumps({k: v for k, v in rep.items() if k != 'timeline'}), flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
