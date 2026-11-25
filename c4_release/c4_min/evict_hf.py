"""OPT-IN KV eviction for the package's literal generate loop (stock Qwen2ForCausalLM + DynamicCache).

`run_ar_evict(model, prompt, max_new)` is `autonomous_qwen05b_divmod_base.run_ar` with one change: the
cache object is an `EvictingCache`.  Every forward is still
`model(input_ids=..., past_key_values=cache, use_cache=True)` (input_ids only, no mask, no
position ids).  The cache reports the true number of positions seen (`get_seq_length`), so the stock
forward rotates every new token at its true position although dropped entries are gone; cached
keys are already rotated, so kept entries keep theirs.  Decoding (one query token) runs sdpa with no
mask, so each layer attends over exactly the entries it still holds.

A stock cache holds both kv groups of a layer in one tensor, so a row is removed from a layer only if
every kv group of that layer that feeds an output head may drop it (proof tables of
c4_min.evict_qwen05b); layers without any output head attend into a zero o_proj block and keep only
the current row.  The same runtime monitors as the lean runner check the proof's hypotheses on the
model's own pre-RoPE keys/queries (forward hooks on k_proj / q_proj).
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import torch
from transformers import DynamicCache

from c4_min import evict_qwen05b as E

HD, HALF, FRAME = 64, 32, 35


class EvictingCache(DynamicCache):
    def __init__(self, model, policy=None, every=120, monitor=True):
        policy = policy or E.DEFAULT_POLICY_TOL
        super().__init__()
        cfg = model.config
        assert cfg._attn_implementation == 'sdpa', 'eviction path needs sdpa (no materialised mask)'
        self.nl, self.nkv = cfg.num_hidden_layers, cfg.num_key_value_heads
        self.group = cfg.num_attention_heads // self.nkv
        self.every, self.monitor = every, monitor
        P = json.loads(Path(policy).read_text())
        self.pol = {}
        for key, d in P['groups'].items():
            pair = P.get('pair_L22g1') if key == '22,1' else None
            self.pol[tuple(map(int, key.split(',')))] = E.GroupPolicy(key, d, P['T_REQ'], P['A_MIN'], P['HMAX'], pair,
                                                                      P.get('EPS_REL', 0.0), P.get('EPS_ABS', 0.0))
        # heads that write output: o_proj column block non-zero
        self.out_heads = []
        for L, layer in enumerate(model.model.layers):
            o = layer.self_attn.o_proj.weight
            self.out_heads.append([h for h in range(cfg.num_attention_heads)
                                   if bool(o[:, h * HD:(h + 1) * HD].abs().sum() > 0)])
        self.seen = 0
        self.plen = None
        self.pos = [np.zeros(0, np.int64) for _ in range(self.nl)]
        self.cls = {k: np.zeros(0, np.int64) for k in self.pol}
        self._kpre, self._qpre = {}, {}
        self.hooks = []
        for L, layer in enumerate(model.model.layers):
            self.hooks.append(layer.self_attn.k_proj.register_forward_hook(self._hook(self._kpre, L)))
            self.hooks.append(layer.self_attn.q_proj.register_forward_hook(self._hook(self._qpre, L)))
        self.model = model
        self.stats = dict(evictions=0, dropped_rows=0, monitor_checks=0)

    @staticmethod
    def _hook(store, L):
        def f(_mod, _inp, out):
            store[L] = out.detach()
        return f

    def close(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    # the forward derives cache_position from this: the true count of positions processed
    def get_seq_length(self, layer_idx=0):
        return self.seen

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        S = key_states.shape[-2]
        t0 = self.seen
        if self.plen is None:
            self.plen = S                                      # the prompt is the first forward
        self.pos[layer_idx] = np.concatenate([self.pos[layer_idx], np.arange(t0, t0 + S)])
        kpre = self._kpre[layer_idx][0].view(S, self.nkv, HD).float().cpu().numpy()
        for g in range(self.nkv):
            gp = self.pol.get((layer_idx, g))
            if gp is None:
                continue
            cl = np.empty(S, np.int64)
            for i in range(S):
                p = t0 + i
                c = gp.kclass(kpre[i, g])
                if p >= self.plen:
                    o = (p - self.plen) % FRAME
                    if self.monitor and (c < 0 or c not in gp.koff.get(o, ())):
                        raise E.EvictionMonitorError(f'key L{layer_idx}g{g} pos {p}: class {c} not in table')
                    if self.monitor:
                        cn = E._pair_norms(np.where(E.CMASK, kpre[i, g], 0).astype(np.float64))
                        if np.any(cn > gp.kcn[c]):
                            raise E.EvictionMonitorError(f'key L{layer_idx}g{g} pos {p}: content norm out of table')
                    cl[i] = c
                else:
                    cl[i] = -2
            self.cls[(layer_idx, g)] = np.concatenate([self.cls[(layer_idx, g)], cl])
        if S == 1 and t0 >= self.plen and self.monitor:
            self._check_queries(layer_idx, t0, key_states)
        out = super().update(key_states, value_states, layer_idx, cache_kwargs)
        if layer_idx == self.nl - 1:
            self.seen = t0 + S
        return out

    def _check_queries(self, L, t, key_states):
        off = (t - self.plen) % FRAME
        q = self._qpre[L][0, 0].view(-1, HD).float().cpu().numpy()
        for h in self.out_heads[L]:
            gp = self.pol.get((L, h // self.group))
            if gp is None:
                continue
            ci = gp.qclass(h, q[h]) if h in gp.qmat else -1
            if ci < 0 or ci not in gp.qoff[h].get(off, ()):
                raise E.EvictionMonitorError(f'query L{L}h{h} pos {t}: class {ci} not in table')
            cn = E._pair_norms(np.where(E.CMASK, q[h], 0).astype(np.float64))
            if np.any(cn > gp.qcn[h][ci]):
                raise E.EvictionMonitorError(f'query L{L}h{h} pos {t}: content norm out of table')
            if h in gp.prompt_heads:
                # H_P: the best prompt (instruction-key) score of a fetch head >= prompt_lb (+1 nat for the
                # rounding difference between this recomputation and the kernel's)
                layer = self.model.model.layers[L].self_attn
                cos, sin = self.model.model.rotary_emb(key_states, torch.tensor([[t]], device=key_states.device))
                qh = self._qpre[L][0, 0].view(-1, HD)[h][None, None, None]
                from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
                qr, _ = apply_rotary_pos_emb(qh, qh, cos, sin)
                K = self.layers[L].keys[0, h // self.group, :self.plen]      # prompt rows, post-RoPE
                best = float((K @ qr[0, 0, 0]).max()) * layer.scaling
                if best < gp.prompt_lb + 1.0:
                    raise E.EvictionMonitorError(f'fetch L{L}h{h} pos {t}: best prompt score {best:.1f}')
            self.stats['monitor_checks'] += 1

    def evict(self):
        t = self.seen
        self.stats['evictions'] += 1
        for L in range(self.nl):
            n = len(self.pos[L])
            pos = self.pos[L]
            groups_out = sorted({h // self.group for h in self.out_heads[L]})
            if not groups_out:
                keep = np.zeros(n, bool)
                keep[-1:] = True                              # o_proj is zero: nothing here is read
            else:
                drop = np.ones(n, bool)
                for g in groups_out:
                    gp = self.pol.get((L, g))
                    if gp is None:
                        drop[:] = False
                        break
                    cls = self.cls[(L, g)]
                    alive = np.ones(n, bool)

                    def content(L=L, g=g, gp=gp):
                        lanes = np.array([l for l in range(HD) if E.CMASK[l]])
                        Kc = self.layers[L].keys[0, g][:, lanes].float().cpu().numpy()
                        return Kc, lanes
                    drop &= E.group_drops(gp, pos, cls, alive, t, content)
                keep = ~drop
            if keep.all():
                continue
            idx = torch.from_numpy(np.nonzero(keep)[0]).to(self.layers[L].keys.device)
            self.layers[L].keys = self.layers[L].keys.index_select(2, idx).contiguous()
            self.layers[L].values = self.layers[L].values.index_select(2, idx).contiguous()
            self.stats['dropped_rows'] += int((~keep).sum())
            self.pos[L] = pos[keep]
            for g in range(self.nkv):
                if (L, g) in self.cls:
                    self.cls[(L, g)] = self.cls[(L, g)][keep]

    def rows(self):
        return [int(l.keys.shape[2]) if l.is_initialized else 0 for l in self.layers]


def run_ar_evict(model, prompt_ids, max_new_tokens, halt, policy=None, every=120, monitor=True):
    """The literal greedy loop with an EvictingCache.  Returns (emitted, cache)."""
    cache = EvictingCache(model, policy=policy, every=every, monitor=monitor)
    dev = next(model.parameters()).device
    try:
        with torch.no_grad():
            out = model(input_ids=torch.tensor([prompt_ids], dtype=torch.long, device=dev),
                        past_key_values=cache, use_cache=True)
            nxt = int(out.logits[0, -1].argmax().item())
            emitted = [nxt]
            since = 0
            while len(emitted) < max_new_tokens and nxt != halt:
                out = model(input_ids=torch.tensor([[nxt]], dtype=torch.long, device=dev),
                            past_key_values=cache, use_cache=True)
                nxt = int(out.logits[0, -1].argmax().item())
                emitted.append(nxt)
                since += 1
                if since >= every:
                    cache.evict()
                    since = 0
    finally:
        cache.close()
    return emitted, cache
