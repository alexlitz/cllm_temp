"""v5 bounded-KV decode through the STOCK transformers Qwen2ForCausalLM (docs/REBUILD_05B_V5_UNBOUNDED.md).

The literal greedy loop: ``model(input_ids=[[t]], position_ids=[[pos]], past_key_values=cache)`` and an
argmax, one token per forward.  The cache is transformers' own DynamicCache; between tokens the host
keeps, per layer, the rows the eviction policy of c4_min/unbounded_qwen05b.py names (union of the
layer's two kv groups, since a DynamicCache layer holds both groups at one length).  Positions are
passed explicitly, so they keep counting after rows are evicted; HF rotates every new token at its
own position (Qwen2RotaryEmbedding, rope_type 'default': fl32(inv_freq * fl32(position)), no limit).
"""
from __future__ import annotations

import numpy as np
import torch

from . import unbounded_qwen05b as UB

FRAME, N_ANCHORS = UB.FRAME, UB.N_ANCHORS


class HFBounded(UB.BoundedVM):
    """Reuses BoundedVM's bookkeeping (latest-writer map, early-key points, policy) with HF's forward."""

    def __init__(self, model, A, evict=True, jump=0, w_tail=UB.W_TAIL):
        self.model, self.A = model, A
        self.evict_on, self.jump, self.w_tail = evict, jump, w_tail
        self.T_MST = A.T_MST
        self.record = None
        self.bos_early = False
        self.readout_layer = 1
        self.rebase_above, self.rebase_to = 0, 0
        self.device = next(model.parameters()).device

    def reset(self, prompt, code):
        from transformers import DynamicCache
        self.code = code
        self.P = len(prompt)
        self.seed0 = self.P - (FRAME + 1)
        self.entry_rows = np.array([1 + N_ANCHORS + 8 * i + 7 for i in range(len(code))], dtype=np.int64)
        self.cache = DynamicCache()
        self.rows = [np.zeros(0, np.int64) for _ in range(self.model.config.num_hidden_layers)]
        self.tokens, self.latest, self.dead_keys, self.key_addr = [], {}, set(), {}
        self.frames_done, self.max_cached, self.timeline = 0, 0, []
        self.base, self.rebases = 0, 0

    @torch.no_grad()
    def forward(self, ids, all_positions=False):
        """S > 1 only into an empty cache (the prefill, where HF's causal mask is exact).  With rows
        already cached the layers hold different numbers of rows, and HF builds ONE mask for all layers
        (sized by layer 0) -- so a multi-token chunk is fed one token at a time (exact, no speed-up)."""
        if len(ids) > 1 and self.tokens:
            outs = [self.forward([t]) for t in ids]
            return outs if all_positions else outs[-1]
        t0 = len(self.tokens)
        pos = torch.tensor([[self.position(t) for t in range(t0, t0 + len(ids))]], device=self.device)
        out = self.model(input_ids=torch.tensor([ids], device=self.device), position_ids=pos,
                         past_key_values=self.cache, use_cache=True)
        new = np.arange(t0, t0 + len(ids))
        self.rows = [np.concatenate([r, new]) for r in self.rows]
        self.tokens.extend(int(i) for i in ids)
        am = out.logits[0].argmax(-1).tolist()
        return am if all_positions else am[-1]

    def _keep_layer(self, L, mask):
        lay = self.cache.layers[L]
        if mask.all():
            return 0
        idx = torch.from_numpy(np.nonzero(mask)[0]).to(self.device)
        lay.keys = lay.keys.index_select(-2, idx)
        lay.values = lay.values.index_select(-2, idx)
        dropped = len(mask) - len(idx)
        self.rows[L] = self.rows[L][mask]
        return dropped

    def evict(self, late=False):
        now = len(self.tokens) - 1 + (10 ** 12 if late else 0)
        live = np.fromiter(self.latest.values(), dtype=np.int64) if self.latest else np.zeros(0, np.int64)
        dead = self._dead_array()
        dropped = 0
        for L in range(len(self.rows)):
            r = self.rows[L]
            keep = now - r <= self.w_tail
            if not self.bos_early and now <= self.P + 2 * FRAME:
                keep |= r == 0
            anchors = (r >= 1) & (r <= N_ANCHORS)
            if L == 9:
                keep = anchors
            elif L == self.readout_layer:
                keep |= anchors
            elif L == 2:
                keep |= np.isin(r, self.entry_rows)
            elif L == 22:
                keep = (keep & ~np.isin(r, dead)) | np.isin(r, live)
            dropped += self._keep_layer(L, keep)
        return dropped

    def _dead_array(self):
        if self.dead_keys:
            self.dead_keys &= set(self.rows[22].tolist())
        return np.fromiter(self.dead_keys, dtype=np.int64) if self.dead_keys else np.zeros(0, np.int64)

    def _account_early(self, f):
        op = self._frame_op(f)
        width = 1 if op == UB.isa.SC else 4
        prev = self._frame_tokens(f - 1) if f > 1 else self.tokens[self.seed0 + 1:self.seed0 + 1 + FRAME]
        stk = sum((prev[self.A.OFF['STK'] + 1 + j] - self.A.VBASE) << (8 * j) for j in range(4))
        base = self.P + (f - 1) * FRAME
        for k in range(width):
            a = (stk + k) & 0xFFFFFFFF
            old = self.latest.get(a)
            if old is not None:
                self.dead_keys.add(old)
            self.latest[a] = base + 6 + k
        r = self.rows[22]
        now = len(self.tokens) - 1
        live = np.fromiter(self.latest.values(), dtype=np.int64)
        self._keep_layer(22, ((now - r <= self.w_tail) & ~np.isin(r, self._dead_array())) | np.isin(r, live))

    def cached_rows(self):
        return int(sum(len(r) for r in self.rows))

    def cached_floats(self):
        return int(sum(lay.keys.numel() + lay.values.numel() for lay in self.cache.layers))

    def truncate(self, n_rows):
        for L, r in enumerate(self.rows):
            if len(r) and r[-1] >= n_rows:
                self._keep_layer(L, r < n_rows)
        del self.tokens[n_rows:]
