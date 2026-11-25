"""KV eviction (c4_min/evict_qwen05b.py) composed with sound greedy speculation (spec_qwen05b.py).

OPT-IN.  No stored weight changes.  Same rule as SpecDecoder: one causal forward over
[last emitted token, draft d_n .. d_{n+S-2}] on the (evicted) cache; emit the model's argmaxes up to
and including the first one that differs from the draft.  What is specific to eviction:

* Causal mask on an evicted cache.  Cache slots are no longer positions, so the chunk's own rows
  are hidden by POSITION (slot position > query position), the evicted slots stay hidden (mask
  mode) or absent (drop mode), and every pre-chunk slot is visible, exactly as for a one-token
  decode at that position.
* Roll-back.  Only the rows of the accepted chunk positions are kept (n_slot = n0 + m), so the
  cache after a round holds exactly the rows the plain loop would hold.
* Eviction points.  The plain loop evicts after every `every` decode forwards, i.e. at
  t = plen + k*every.  A round is capped so that it never crosses the next such point, and the
  eviction runs exactly there, on the same set of rows.  (The policy is a function of the cached
  rows' classes, positions and content lanes only.)
* Monitors (H_K, H_Q, H_P) run on the accepted rows only, after acceptance, with the same
  arguments the plain loop uses for those rows.  Rejected draft rows are never classified, so a
  wrong draft cannot trip (or satisfy) a monitor.

The output equals plain evicting greedy decoding in exact arithmetic; in fp32 the chunk forward
has other GEMM shapes than one-token decoding, so equality is MEASURED (run_evict_gate --spec
--bench-plain compares token for token with the plain evicting loop).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from c4_min import evict_qwen05b as E

HD, NKV, GROUP, FRAME = E.HD, E.NKV, E.GROUP, E.FRAME


class SpecEvictVM(E.EvictVM):

    @torch.no_grad()
    def chunk_forward(self, ids):
        """Decode chunk at positions t..t+S-1 (t >= plen).  Writes the S rows to the cache
        provisionally and returns (argmax at every chunk position, pending monitor data)."""
        vm = self.vm
        S = len(ids)
        t0 = self.t
        assert t0 >= self.plen
        x = vm.embed([ids])
        pos = torch.arange(t0, t0 + S, device=vm.device, dtype=torch.float32)
        freqs = pos[:, None] * vm.inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos().to(vm.dtype), emb.sin().to(vm.dtype)

        def rope(tt):
            half = torch.cat((-tt[..., HD // 2:], tt[..., :HD // 2]), dim=-1)
            return (tt * cos) + (half * sin)

        pend = dict(n0={}, kp={}, qp={}, pmax={})
        ar = torch.arange(S, device=vm.device)
        for L, ly in enumerate(vm.layers):
            h = vm.rms(x, ly['ln1'])
            nh, nq = len(ly['heads']), ly['nq']
            qkv = ly['qkv'](h)
            kpre = qkv[:, nq:nq + NKV * HD].reshape(1, S, NKV, HD).transpose(1, 2)
            k = rope(kpre)
            v = qkv[:, nq + NKV * HD:].reshape(1, S, NKV, HD).transpose(1, 2)
            for g in range(NKV):
                key = (L, g)
                if key not in self.K:
                    continue
                self._ensure(key, S)
                n = self.n[key]
                pend['n0'][key] = n
                self.K[key][:, n:n + S] = k[:, g].index_select(-1, ly['kd'][g]) * vm.sf
                self.V[key][:, n:n + S] = v[:, g].index_select(-1, ly['vd'][g])
                self.pos[key][n:n + S] = np.arange(t0, t0 + S)
                if key in self.pol:
                    pend['kp'][key] = kpre[0, g].float().cpu().numpy()
                self.n[key] = n + S
            if nh:
                q = rope(qkv[:, :nq].reshape(1, S, nh, HD).transpose(1, 2))
                if self.monitor and self.pol:
                    pend['qp'][L] = qkv[:, :nq].reshape(S, nh, HD).float().cpu().numpy()
                a = vm._z(1, S, nh, HD)
                for g, members, kd, vd in ly['groups']:
                    m = len(members)
                    if len(vd) == 0:
                        continue
                    key = (L, g)
                    T1 = self.n[key]
                    n0 = pend['n0'][key]
                    Kg, Vg = self.K[key][:, :T1], self.V[key][:, :T1]
                    qg = (q.index_select(1, members).index_select(-1, kd) * vm.sf)
                    sc = torch.bmm(Kg, qg.reshape(1, m * S, -1).transpose(1, 2))       # [1,T1,m*S]
                    if S > 1:                   # chunk rows: slot n0+r is hidden from query i < r
                        hide = torch.zeros(T1, S, dtype=torch.bool, device=vm.device)
                        hide[n0:] = ar[:, None] > ar[None, :]
                        sc = sc.masked_fill(hide.repeat(1, m)[None], float('-inf'))
                    if self.mode == 'mask' and self.dropped_any[key]:
                        sc = sc.masked_fill(~self.alive[key][:, :T1], float('-inf'))
                    gp = self.pol.get(key)
                    if self.monitor and gp is not None and gp.prompt_heads:
                        for j, hh in enumerate(members.tolist()):
                            hh = int(ly['heads'][hh])
                            if hh in gp.prompt_heads:
                                pend['pmax'][(L, hh)] = (sc[0, :self.plen, j * S:(j + 1) * S]
                                                         .max(dim=0).values.cpu().numpy(), gp.prompt_lb)
                    w = torch.softmax(sc, dim=1)
                    og = torch.bmm(w.transpose(1, 2), Vg).view(1, m, S, -1)
                    a[:, :, members[:, None], vd[None, :]] = og.transpose(1, 2)
                x = x + ly['o'](a.reshape(S, nh * HD))
            h = vm.rms(x, ly['ln2'])
            gu = ly['gu'](h)
            x = x + ly['down'](F.silu(gu[:, :ly['nu']]) * gu[:, ly['nu']:])
        logits = vm.head(vm.rms(x, vm.norm))
        am = logits.argmax(dim=-1)
        if vm.head_mode == 'dedup':
            am = vm.cand_t[am]
        self._last_chunk_x = x
        return am.tolist(), pend

    def commit(self, pend, m):
        """Keep the first m chunk rows, run the monitors on them, advance, evict at the plain
        loop's eviction points."""
        t0 = self.t
        for key, n0 in pend['n0'].items():
            self.n[key] = n0 + m
        for key, kp in pend['kp'].items():
            gp, n0 = self.pol[key], pend['n0'][key]
            for i in range(m):
                o = (t0 + i - self.plen) % FRAME
                self.cls[key][n0 + i] = gp.key_ok(kp[i], o) if self.monitor else \
                    gp.kclass(kp[i], gp.koff.get(o, ()))[0]
        if self.monitor and self.pol:
            for (L, hh), (mx, lb) in pend['pmax'].items():
                for i in range(m):
                    if float(mx[i]) < lb:
                        raise E.EvictionMonitorError(f'fetch L{L}h{hh} pos {t0 + i}: best prompt score '
                                                     f'{float(mx[i]):.1f} < {lb}')
            for L, qp in pend['qp'].items():
                ly = self.vm.layers[L]
                for i in range(m):
                    off = (t0 + i - self.plen) % FRAME
                    for hi, hh in enumerate(ly['heads'].tolist()):
                        gp = self.pol.get((L, hh // GROUP))
                        if gp is None:
                            continue
                        gp.query_ok(hh, qp[i, hi], off)
                        self.stats['monitor_checks'] += 1
        self.t = t0 + m
        self.last_x = self._last_chunk_x[m - 1]
        if self.mode != 'off' and self.pol:
            self.since += m
            assert self.since <= self.every, 'a round crossed an eviction point'
            if self.since >= self.every:
                self.evict()
                self.since = 0

    def room(self):
        """decode forwards left before the next eviction point"""
        return (self.every - self.since) if (self.mode != 'off' and self.pol) else 1 << 30

    def spec_run(self, prompt, draft, max_new, halt, S=140):
        """Greedy evicting generation with speculation; draft[k] proposes emitted token k."""
        self.reset(len(prompt))
        out = [self.prefill(prompt)]
        self.rounds = self.accepted = 0
        while len(out) < max_new and out[-1] != halt:
            n = len(out)
            nd = min(S - 1, self.room() - 1, max_new - n - 1)
            d = list(draft[n:n + nd])
            preds, pend = self.chunk_forward([out[-1]] + d)
            j = 0
            while j < len(d) and preds[j] == d[j]:
                j += 1
            new = preds[:j + 1]
            if halt in new:
                new = new[:new.index(halt) + 1]
            self.commit(pend, len(new))
            out += new
            self.rounds += 1
            self.accepted += min(j, len(new))
        return out
