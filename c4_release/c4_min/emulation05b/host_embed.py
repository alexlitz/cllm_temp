"""Emulation kind D for llmvm-qwen2.5-0.5b: the VM as a sub-network of a larger real LLM.

Host: the real Qwen2.5-1.5B checkpoint (hidden 1,536, 28 layers, 12q/2kv heads of 128, FFN 8,960,
tied embeddings, theta 1e6).  Guest: the v2 0.5B VM (sha 8306321d; hidden 896, 24 layers, 14q/2kv
heads of 64, FFN 4,864, no q/k/v biases).

Combined model = ONE stock Qwen2 config (novel shape, every layer the stock Qwen2DecoderLayer):
    hidden 3,584 (= 4 x 896), 52 layers, 14 q / 2 kv heads, head_dim 128, FFN 8,960,
    vocab 151,936 + 308, tied embeddings, theta 1e6, eps 1e-6.
  residual dims    : host 0..1535, VM 1536..2431, zero 2432..3583
  layers 0..23     : the VM's layers (host weights zero there)
  layers 24..51    : the host's layers (VM weights zero there)
  vocabulary       : ids 0..151,935 = the host's rows (VM dims 0); ids 151,936 + k = the VM's token
                     VBASE + k (host dims 0).  The VM's prompt/frames use only the new ids, so the
                     host's tokenizer never produces a VM id.

Why it is exact for the VM and (nearly) transparent for the host:
  * VM sequences: embeddings have host dims 0; VM layers write only VM dims and never read host
    dims; the host layers run AFTER the VM is done and write only host dims.  RMSNorm averages over
    3,584 = 4 x 896 dims, so every VM norm weight is halved (power-of-two: exact, provided the VM
    mean square dwarfs eps -- checked by the gate).  The VM's 64-dim heads sit in 128-dim heads with
    VM dim i -> 2i and i+32 -> 2i+64, which carries the identical RoPE frequency; the 1/sqrt(128)
    vs 1/sqrt(64) score scale is folded into q_proj as x sqrt(2) (NOT exact: fp32 rounding of each q
    weight; the gate decides).  The final logits are VM-row . VM-dims over a positive common
    normaliser; the host's text rows compete only through the host dims (measured margin).
  * Text sequences: VM dims are 0 at every position (no VM bias: v = 0, MLP(0) = 0), so the VM
    layers add exact zeros; host norm weights are scaled by sqrt(1536/3584) to undo the wider mean
    (NOT exact: rounding + eps).  Measured as perplexity / top-1 agreement vs the unmodified host.

The forward is literally transformers' Qwen2DecoderLayer / Qwen2RMSNorm / Qwen2RotaryEmbedding with
the combined config and DENSE combined weights; layers are materialised one at a time on the GPU
(52 x 0.45 GB would not fit), every sequence is pushed through layer L before layer L+1 is built.
Teacher-forced: the argmax at every position of prompt + reference trace must equal the next
reference token, which is the statement that greedy generation emits the reference stream (the
same full-chunk verify rule as spec_qwen05b; float-shape caveat identical).
"""
from __future__ import annotations
import argparse, glob, json, math, os, sys, time
from pathlib import Path

if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, *sys.argv],
              {**os.environ, 'PYTHONHASHSEED': '0'})
for _k, _v in [('USE_TF', '0'), ('USE_FLAX', '0'), ('HF_HUB_OFFLINE', '1'),
               ('TRANSFORMERS_OFFLINE', '1')]:
    os.environ.setdefault(_k, _v)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

import numpy as np                                   # noqa: E402
import torch                                         # noqa: E402

HOST_DIR = Path(glob.glob(os.path.expanduser(
    '~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots/*'))[0])
VM_NPZ = HERE.parents[2] / 'hf_release/llmvm-qwen2.5-0.5b/weights/llmvm_qwen05b.sparse.npz'
V2_SHA = '8306321db10eae869dd5949cd1482ee8e5a7c337b8c014b584edd81c8bcec6e4'

H_D, H_L, H_NQ, H_NKV, H_HD, H_FF, H_V = 1536, 28, 12, 2, 128, 8960, 151936
G_D, G_L, G_NQ, G_NKV, G_HD, G_FF = 896, 24, 14, 2, 64, 4864
VBASE, G_NV = 100_000, 308
D, NQ, NKV, HD, FF = 3584, 14, 2, 128, 8960
L_TOT = G_L + H_L
VOCAB = H_V + G_NV
G_OFF = H_D                                          # VM residual dims start here
assert D == 4 * G_D and G_OFF + G_D <= D and NQ % NKV == 0 and NQ // NKV == 7


def vm_id(t):
    """0.5B token id -> combined id (VM ids only)."""
    assert VBASE <= t < VBASE + G_NV, t
    return H_V + (t - VBASE)


def config():
    from transformers import Qwen2Config
    c = Qwen2Config(vocab_size=VOCAB, hidden_size=D, intermediate_size=FF,
                    num_hidden_layers=L_TOT, num_attention_heads=NQ, num_key_value_heads=NKV,
                    head_dim=HD, hidden_act='silu', max_position_embeddings=131072,
                    rms_norm_eps=1e-6, rope_theta=1000000.0, tie_word_embeddings=True,
                    use_sliding_window=False, attention_dropout=0.0, torch_dtype='float32')
    c._attn_implementation = 'sdpa'
    return c


class Sources:
    """Lazy readers: host safetensors (bf16 -> fp32 exactly) and the VM sparse export."""

    def __init__(self, device):
        from safetensors import safe_open
        self.device = device
        ix = HOST_DIR / 'model.safetensors.index.json'
        if ix.exists():
            idx = json.loads(ix.read_text())['weight_map']
            self.h_files = {k: HOST_DIR / f for k, f in idx.items()}
        else:
            with safe_open(str(HOST_DIR / 'model.safetensors'), framework='pt') as f:
                self.h_files = {k: HOST_DIR / 'model.safetensors' for k in f.keys()}
        self._open = {}
        self.safe_open = safe_open
        z = np.load(VM_NPZ)
        self.z = z
        self.meta = json.loads(bytes(z['meta']).decode())
        assert self.meta['state_dict_sha256'] == V2_SHA, self.meta['state_dict_sha256']
        self.T = self.meta['tensors']

    def host(self, name):
        f = self.h_files[name]
        if f not in self._open:
            self._open[f] = self.safe_open(str(f), framework='pt', device='cpu')
        return self._open[f].get_tensor(name).to(torch.float32).to(self.device)

    def vm(self, name):
        m = self.T[name]
        w = torch.zeros(int(np.prod(m['shape'])), dtype=torch.float32)
        w[torch.from_numpy(self.z[f"i{m['slot']}"].astype(np.int64))] = \
            torch.from_numpy(self.z[f"v{m['slot']}"].astype(np.float32))
        return w.view(*m['shape']).to(self.device)

    def vm_embed_rows(self):
        m = self.T['model.embed_tokens.weight']
        idx = self.z[f"i{m['slot']}"].astype(np.int64)
        val = self.z[f"v{m['slot']}"].astype(np.float32)
        r, c = idx // G_D, idx % G_D
        sel = (r >= VBASE) & (r < VBASE + G_NV)
        out = torch.zeros(G_NV, G_D)
        out[torch.from_numpy(r[sel] - VBASE), torch.from_numpy(c[sel])] = torch.from_numpy(val[sel])
        return out.to(self.device)


# VM head dim d (0..63) -> combined head dim: RoPE pair (i, i+32) -> (2i, 2i+64), same frequency
_VM_HDIM = torch.tensor([2 * d if d < 32 else 2 * (d - 32) + 64 for d in range(G_HD)])
# host q head h (0..11, kv h//6) -> combined q head (kv group of 7): 0..5 -> 0..5, 6..11 -> 7..12
_HOST_QHEAD = [h if h < 6 else h + 1 for h in range(H_NQ)]
# negative controls (EMU05B_ABLATE=no_qscale | no_normhalf): the gate must catch each
ABLATE = os.environ.get('EMU05B_ABLATE', '')
Q_SCALE = 1.0 if ABLATE == 'no_qscale' else math.sqrt(2.0)
VM_NORM = 1.0 if ABLATE == 'no_normhalf' else 0.5


def vm_rows_q(nheads):
    """combined output-row indices for VM (head, dim) in a q/k/v projection."""
    h = torch.arange(nheads)[:, None]
    return (h * HD + _VM_HDIM[None, :]).reshape(-1)


def build_layer(src, L, layer):
    """Write the combined weights of decoder layer L into `layer` (a Qwen2DecoderLayer)."""
    dev = src.device
    sd = {k: torch.zeros_like(v) for k, v in layer.state_dict().items()}
    gs = slice(G_OFF, G_OFF + G_D)
    if L < G_L:                                          # ---------------- VM layer
        p = f'model.layers.{L}.'
        sd['input_layernorm.weight'][gs] = src.vm(p + 'input_layernorm.weight') * VM_NORM
        sd['post_attention_layernorm.weight'][gs] = src.vm(p + 'post_attention_layernorm.weight') * VM_NORM
        rq, rk = vm_rows_q(G_NQ).to(dev), vm_rows_q(G_NKV).to(dev)
        sd['self_attn.q_proj.weight'][rq, gs] = src.vm(p + 'self_attn.q_proj.weight') * Q_SCALE
        sd['self_attn.k_proj.weight'][rk, gs] = src.vm(p + 'self_attn.k_proj.weight')
        sd['self_attn.v_proj.weight'][rk, gs] = src.vm(p + 'self_attn.v_proj.weight')
        for b in ('q_proj', 'k_proj', 'v_proj'):
            assert not src.vm(p + f'self_attn.{b}.bias').any()
        o = src.vm(p + 'self_attn.o_proj.weight')                   # [896, 14*64]
        tmp = sd['self_attn.o_proj.weight'][gs, :].clone()
        tmp[:, rq] = o
        sd['self_attn.o_proj.weight'][gs, :] = tmp
        sd['mlp.gate_proj.weight'][:G_FF, gs] = src.vm(p + 'mlp.gate_proj.weight')
        sd['mlp.up_proj.weight'][:G_FF, gs] = src.vm(p + 'mlp.up_proj.weight')
        sd['mlp.down_proj.weight'][gs, :G_FF] = src.vm(p + 'mlp.down_proj.weight')
    else:                                                # ---------------- host layer
        p = f'model.layers.{L - G_L}.'
        hs = slice(0, H_D)
        ns = math.sqrt(H_D / D)
        sd['input_layernorm.weight'][hs] = src.host(p + 'input_layernorm.weight') * ns
        sd['post_attention_layernorm.weight'][hs] = src.host(p + 'post_attention_layernorm.weight') * ns
        rq = torch.tensor([_HOST_QHEAD[h] * HD + d for h in range(H_NQ) for d in range(HD)], device=dev)
        rkv = torch.arange(H_NKV * HD, device=dev)
        q = src.host(p + 'self_attn.q_proj.weight')
        tmp = sd['self_attn.q_proj.weight'][:, hs].clone(); tmp[rq] = q
        sd['self_attn.q_proj.weight'][:, hs] = tmp
        sd['self_attn.q_proj.bias'][rq] = src.host(p + 'self_attn.q_proj.bias')
        for b in ('k_proj', 'v_proj'):
            tmp = sd[f'self_attn.{b}.weight'][:, hs].clone()
            tmp[rkv] = src.host(p + f'self_attn.{b}.weight')
            sd[f'self_attn.{b}.weight'][:, hs] = tmp
            sd[f'self_attn.{b}.bias'][rkv] = src.host(p + f'self_attn.{b}.bias')
        tmp = sd['self_attn.o_proj.weight'][hs, :].clone()
        tmp[:, rq] = src.host(p + 'self_attn.o_proj.weight')
        sd['self_attn.o_proj.weight'][hs, :] = tmp
        sd['mlp.gate_proj.weight'][:, hs] = src.host(p + 'mlp.gate_proj.weight')
        sd['mlp.up_proj.weight'][:, hs] = src.host(p + 'mlp.up_proj.weight')
        sd['mlp.down_proj.weight'][hs, :] = src.host(p + 'mlp.down_proj.weight')
    layer.load_state_dict(sd)
    return layer


def build_embed_and_norm(src):
    """Combined tied embedding [VOCAB, D] and final-norm weight [D] (device tensors)."""
    E = torch.zeros(VOCAB, D, device=src.device)
    E[:H_V, :H_D] = src.host('model.embed_tokens.weight')
    E[H_V:, G_OFF:G_OFF + G_D] = src.vm_embed_rows()
    nw = torch.zeros(D, device=src.device)
    nw[:H_D] = src.host('model.norm.weight') * math.sqrt(H_D / D)
    nw[G_OFF:G_OFF + G_D] = src.vm('model.norm.weight') * VM_NORM
    return E, nw


class Combined:
    """Layer-streamed stock forward of the combined model over a list of sequences."""

    def __init__(self, device):
        from transformers.models.qwen2 import modeling_qwen2 as M
        self.M, self.device = M, device
        self.cfg = config()
        self.src = Sources(device)
        self.E, self.nw = build_embed_and_norm(self.src)
        self.rot = M.Qwen2RotaryEmbedding(self.cfg).to(device)
        self.layer = M.Qwen2DecoderLayer(self.cfg, 0).to(device).eval()
        self.norm = M.Qwen2RMSNorm(D, eps=self.cfg.rms_norm_eps).to(device)
        with torch.no_grad():
            self.norm.weight.copy_(self.nw)

    @torch.no_grad()
    def hidden(self, seqs, layers=range(L_TOT), log=None):
        hs = [self.E[torch.tensor(s, device=self.device)][None] for s in seqs]
        pos = {}
        for L in layers:
            t0 = time.time()
            self.layer.self_attn.layer_idx = L
            build_layer(self.src, L, self.layer)
            for i, h in enumerate(hs):
                n = h.shape[1]
                if n not in pos:
                    pid = torch.arange(n, device=self.device)[None]
                    # the default causal mask, written out (additive 0 / -inf) so that SDPA can
                    # use its memory-efficient kernel on long sequences
                    mask = torch.full((n, n), float('-inf'), device=self.device).triu(1)[None, None]
                    pos = {n: (pid, self.rot(h, pid), mask)}
                pid, pe, mask = pos[n]
                from torch.nn.attention import sdpa_kernel, SDPBackend
                with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
                    out = self.layer(h, attention_mask=mask, position_ids=pid,
                                     position_embeddings=pe, use_cache=False)
                hs[i] = out[0] if isinstance(out, tuple) else out
            if log:
                log(f'layer {L} {time.time() - t0:.1f}s')
        return hs

    @torch.no_grad()
    def logits_stats(self, h, chunk=2048):
        """argmax over the combined vocab + the VM-vs-text margins, in position chunks."""
        x = self.norm(h)[0]
        am, vm_margin, vm_gap = [], [], []
        for s in range(0, x.shape[0], chunk):
            lg = x[s:s + chunk] @ self.E.T
            am.append(lg.argmax(-1))
            top_vm = lg[:, H_V:].max(-1).values
            top_text = lg[:, :H_V].max(-1).values
            v2 = lg[:, H_V:].topk(2, dim=-1).values
            vm_margin.append(top_vm - top_text)
            vm_gap.append(v2[:, 0] - v2[:, 1])
        return torch.cat(am), torch.cat(vm_margin), torch.cat(vm_gap), x


def vm_programs(which, max_tokens):
    from c4_min import fast_qwen05b as FQ
    A, V = FQ.load_A()
    items = []
    for e in FQ.entries_for(V, which, A):
        prompt, expected, ref = FQ.draft(A, V, e['code'], 100000)
        if ref['status'] != 'halted' or len(prompt) + len(expected) > max_tokens:
            continue
        items.append(dict(id=e['id'], desc=e.get('desc'), prompt=prompt, expected=expected))
    return A, items


def stage_vm(a):
    comb = Combined(a.device)
    A, items = vm_programs(a.set, a.max_tokens)
    items = items[a.shard[0]::a.shard[1]]
    if a.limit:
        items = items[:a.limit]
    print(f'{len(items)} programs, {sum(len(w["prompt"]) + len(w["expected"]) for w in items)} tokens',
          flush=True)
    rows, t0 = [], time.time()
    part = a.output.with_suffix('.partial.jsonl') if a.output else None
    done = set()
    if part and part.exists():
        for l in part.read_text().splitlines():
            r = json.loads(l); rows.append(r); done.add(str(r['id']))
        items = [w for w in items if str(w['id']) not in done]
        print(f'resume: {len(done)} done', flush=True)
    for b0 in range(0, len(items), a.batch_programs):
        bt = items[b0:b0 + a.batch_programs]
        while str(a.device).startswith('cuda') and torch.cuda.mem_get_info(torch.device(a.device))[0] < 6 * 2**30:
            print('waiting for GPU memory', flush=True); time.sleep(60)
        seqs = [[vm_id(t) for t in w['prompt'] + w['expected'][:-1]] for w in bt]
        hs = comb.hidden(seqs, log=print if a.verbose else None)
        for w, s, h in zip(bt, seqs, hs):
            am, marg, gap, _ = comb.logits_stats(h)
            P = len(w['prompt'])
            pred = am[P - 1:].tolist()
            want = [vm_id(t) for t in w['expected']]
            bad = next((i for i, (x, y) in enumerate(zip(pred, want)) if x != y), None)
            rows.append(dict(id=w['id'], desc=w['desc'], tokens=len(want), exact=bad is None,
                             first_bad=bad, got=None if bad is None else pred[bad],
                             want=None if bad is None else want[bad],
                             min_vm_over_text_margin=float(marg[P - 1:].min()),
                             min_vm_top2_gap=float(gap[P - 1:].min())))
            print(json.dumps(rows[-1]), flush=True)
            if part:
                with part.open('a') as fh:
                    fh.write(json.dumps(rows[-1]) + '\n')
        del hs
        torch.cuda.empty_cache()
    return dict(programs=len(rows), exact=sum(r['exact'] for r in rows),
                tokens=sum(r['tokens'] for r in rows), seconds=time.time() - t0,
                min_vm_over_text_margin=min(r['min_vm_over_text_margin'] for r in rows),
                min_vm_top2_gap=min(r['min_vm_top2_gap'] for r in rows), rows=rows)


def wikitext_windows(tok, n, length):
    import pandas as pd
    f = glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/'
                                     'snapshots/*/wikitext-2-raw-v1/test-00000-of-00001.parquet'))[0]
    text = ''.join(pd.read_parquet(f)['text'].tolist())
    ids = tok(text)['input_ids']
    return [ids[i * length:(i + 1) * length] for i in range(n)], len(ids)


def stage_host(a):
    from transformers import AutoTokenizer, Qwen2ForCausalLM
    tok = AutoTokenizer.from_pretrained(str(HOST_DIR))
    wins, ntok = wikitext_windows(tok, a.windows, a.window_len)
    # unmodified host, fp32, stock HF
    host = Qwen2ForCausalLM.from_pretrained(str(HOST_DIR), torch_dtype=torch.float32).to(a.device).eval()
    ref = []
    with torch.no_grad():
        for w in wins:
            lg = host(torch.tensor([w], device=a.device)).logits[0].float()
            ref.append(lg.log_softmax(-1).cpu())
    del host
    torch.cuda.empty_cache()
    comb = Combined(a.device)
    hs = comb.hidden(wins, log=print if a.verbose else None)
    agree = total = 0
    nll_h = nll_c = 0.0
    max_abs = 0.0
    kl = 0.0
    vm_text_max = -1e30
    for w, h, lr in zip(wins, hs, ref):
        x = comb.norm(h)[0]
        lg = (x @ comb.E.T).float()
        vm_text_max = max(vm_text_max, float((lg[:, H_V:].max(-1).values - lg[:, :H_V].max(-1).values).max()))
        lc = lg[:, :H_V].log_softmax(-1).cpu()          # host vocabulary (VM ids reported separately)
        lfull = lg.log_softmax(-1)[:, :H_V].cpu()
        tgt = torch.tensor(w[1:])
        nll_h += float(-lr[:-1].gather(1, tgt[:, None]).sum())
        nll_c += float(-lfull[:-1].gather(1, tgt[:, None]).sum())
        agree += int((lr.argmax(-1) == lfull.argmax(-1)).sum())
        total += len(w)
        max_abs = max(max_abs, float((lr - lc).abs().max()))
        kl += float((lr.exp() * (lr - lfull)).sum())
    n = sum(len(w) - 1 for w in wins)
    return dict(windows=len(wins), window_len=a.window_len, tokens_scored=n, corpus_tokens=ntok,
                ppl_host=math.exp(nll_h / n), ppl_combined=math.exp(nll_c / n),
                top1_agreement=agree / total, positions=total,
                max_abs_logprob_diff_host_vocab=max_abs, mean_kl_host_to_combined=kl / total,
                max_vm_id_minus_text_top_on_text=vm_text_max)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['vm', 'host', 'config'], default='vm')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--set', default='battery', choices=['battery', 'corpus88', 'corpus1096'])
    ap.add_argument('--max-tokens', type=int, default=16384)
    ap.add_argument('--batch-programs', type=int, default=32)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--shard', type=int, nargs=2, default=[0, 1])
    ap.add_argument('--windows', type=int, default=32)
    ap.add_argument('--window-len', type=int, default=1024)
    ap.add_argument('--verbose', action='store_true')
    ap.add_argument('--output', type=Path)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    if a.stage == 'config':
        rep = dict(config=config().to_dict())
    else:
        rep = dict(vm=stage_vm, host=stage_host)[a.stage](a)
    rep.update(ablate=ABLATE, stage=a.stage, device=a.device, host_checkpoint=str(HOST_DIR), vm_sha=V2_SHA,
               combined=dict(hidden=D, layers=L_TOT, q_heads=NQ, kv_heads=NKV, head_dim=HD,
                             ffn=FF, vocab=VOCAB, vm_layers='0..23', host_layers='24..51',
                             vm_dims=f'{G_OFF}..{G_OFF + G_D - 1}', host_dims=f'0..{H_D - 1}'),
               wall_seconds=time.time() - t0,
               gpu_peak_mib=(torch.cuda.max_memory_allocated() / 2**20
                             if str(a.device).startswith('cuda') else None))
    print(json.dumps({k: v for k, v in rep.items() if k != 'rows'}, indent=1, default=str))
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(rep, indent=1, default=str))


if __name__ == '__main__':
    main()
