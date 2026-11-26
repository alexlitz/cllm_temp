"""Speculative (draft -> chunked verify) greedy decoding for llmvm-qwen2.5-0.5b.

OPT-IN, on top of the lean runner (c4_min/fast_qwen05b.py).  No stored weight changes.

The rule (standard speculative decoding, greedy):
  * the host holds the stream the MODEL has emitted so far, e_0 .. e_{n-1};
  * a draft (any source -- the reference VM, a corrupted copy of it, random tokens) PROPOSES
    d_n .. d_{n+S-2};
  * the model runs ONE causal forward over the chunk [e_{n-1}, d_n, .., d_{n+S-2}] at positions
    t .. t+S-1 (input_ids only, the default causal mask, the KV cache of the accepted prefix);
    let p_i be its argmax at chunk position i;
  * accept j = the longest i-prefix with p_i == d_{n+i}; the new tokens are p_0 .. p_j
    (= d_n .. d_{n+j-1} followed by the model's own token p_j).  The KV rows of chunk positions
    0..j are kept, later rows are discarded (overwritten next round; the causal mask by position
    never lets a query see them).
So every emitted token is the model's argmax given the emitted prefix: e_{n+i} = p_i is the
argmax after [prompt, e_0 .. e_{n+i-1}] because the chunk inputs before position i are exactly
e_{n-1}, e_n .. e_{n+i-1} (accepted tokens equal the draft tokens fed).  By induction the
output equals plain greedy decoding, whatever the draft -- in exact arithmetic.  In float32 the
chunked forward uses different matmul / softmax shapes than one-token decoding, and this model
is exact only at ulp resolution (docs/A5_CANONICAL_05B_BASIN.md), so the token-for-token
equality with the plain loop is MEASURED on every gate, never assumed.

Builder interface: `--model-source` (the builder module: build_prompt, T_HALT, SP_INIT, M_IDS,
T_BYTE, ...) and `--npz` (its sparse export) are parameters, so a rebuilt model (v2) is gated by
pointing them at its files; defaults are the shipped v1 package.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path

if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, *sys.argv],
              {**os.environ, 'PYTHONHASHSEED': '0'})
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np                                   # noqa: E402
import torch                                         # noqa: E402
import torch.nn.functional as F                      # noqa: E402

from c4_min import fast_qwen05b as FQ                # noqa: E402

NL, NKV, HD, D = FQ.NL, FQ.NKV, FQ.HD, FQ.D
FRAME = 35


# ============================================================================ B=1, host-driven
class SpecDecoder:
    """One program, host-driven rounds over LeanVM (compact attention).  Used for the
    long-run (compaction) loop and as the simple reference implementation of the rule."""

    def __init__(self, vm):
        self.vm = vm
        self.rounds = self.accepted_draft = self.fed = 0

    def prefill(self, ids, cap):
        self.vm.reset(1, cap=cap)
        return self.vm.forward([ids])[0]

    def advance(self, last, draft, limit=None):
        """last: the last emitted token (not yet in the cache).  draft: proposed next tokens.
        Returns the list of newly emitted tokens (>= 1), all model argmaxes."""
        vm = self.vm
        if limit is not None:
            draft = draft[:max(0, limit - 1)]
        chunk = [last] + list(draft)
        T0 = vm.T
        preds = vm.forward([chunk], all_positions=True)[0]
        j = 0
        while j < len(draft) and preds[j] == draft[j]:
            j += 1
        vm.T = T0 + j + 1                                  # keep KV rows of chunk[0..j]
        self.rounds += 1
        self.accepted_draft += j
        self.fed += len(chunk)
        return preds[:j + 1]


def spec_generate(vm, prompt, draft_stream, max_new, halt, S, adaptive=True, s_min=8):
    """Greedy generation with speculation; `draft_stream[k]` proposes emitted token k
    (position-aligned; any list, may be wrong or short).  Returns (tokens, stats)."""
    dec = SpecDecoder(vm)
    out = [dec.prefill(prompt, cap=len(prompt) + max_new + S + 8)]
    s = S
    while out[-1] != halt and len(out) < max_new:
        n = len(out)
        d = draft_stream[n:n + s - 1]
        new = dec.advance(out[-1], d, limit=max_new - n)
        for t in new:
            out.append(t)
            if t == halt:
                break
        if adaptive:
            s = min(S, s * 2) if len(new) == len(d) + 1 else max(s_min, s // 2)
    return out, dict(rounds=dec.rounds, accepted_draft_tokens=dec.accepted_draft,
                     fed_tokens=dec.fed, forwards=vm.forwards)


# ============================================================================ lanes, device-side
class SpecLanes:
    """B programs, per-lane positions, a fixed chunk of S tokens per round, acceptance computed
    ON DEVICE (no host sync per round), so a round is a static-shape tensor program that can be
    captured as a CUDA graph.  Per lane b with n_b emitted tokens and position t_b:
        input  = [e_{n-1}, D_b[n], .., D_b[n+S-2]]     at positions t_b .. t_b+S-1
        p      = argmax at every chunk position
        j      = leading matches p_i == D_b[n+i]  (i < S-1)
        adv    = j + 1, cut after a HALT and at the lane's stop budget
        log_b[n .. n+adv-1] = p_0 .. p_{adv-1};  n += adv;  t += adv
    Lanes never mix: every op is per lane (the O3 lane-separation argument of
    docs/PROOF_OPTIMIZATIONS.md applies unchanged: the chunk adds a per-lane position axis)."""

    def __init__(self, vm, prompts, drafts, limits, halt, S, cap, graph=False, rowblock=0, attn_kernel='bmm'):
        assert vm.attn == 'compact' and vm.head_mode == 'dedup'
        # attn_kernel 'bmm': explicit scores + masked softmax (the lean runner's arithmetic);
        # 'sdpa': torch's fused scaled_dot_product_attention with the same boolean causal mask
        self.attn_kernel = attn_kernel
        # rowblock > 0: every linear map is applied to row blocks of exactly `rowblock` rows, so
        # the GEMM shape (and the library's kernel choice / summation order) does not depend on
        # the number of lanes B (see the shape sweep in docs/SPECULATION_ALL_MODELS.md)
        self.rowblock = rowblock
        self.vm, self.B, self.S, self.cap = vm, len(prompts), S, cap
        B, dev = self.B, vm.device
        self.K = [[vm._z(B, cap, len(d)) for d in ly['kd']] for ly in vm.layers]
        self.V = [[vm._z(B, cap, len(d)) for d in ly['vd']] for ly in vm.layers]
        self.Ecand = vm.embed(vm.cand_ids)
        cand = vm.cand_ids
        self.halt_c = int(np.searchsorted(cand, halt))
        assert cand[self.halt_c] == halt
        lmax = max(limits) + S + 2
        self.log = torch.zeros(B, lmax, dtype=torch.long, device=dev)
        # drafts -> candidate-row space; a token outside the distinct rows can never equal an
        # argmax (generic rows are represented by their lowest id g0 only) -> -1
        Dr = np.full((B, lmax + S), -1, dtype=np.int64)
        for b, d in enumerate(drafts):
            d = np.asarray(d[:lmax], dtype=np.int64)
            pos = np.searchsorted(cand, d).clip(0, len(cand) - 1)
            ok = cand[pos] == d
            Dr[b, :len(d)] = np.where(ok, pos, -1)
        self.Dr = torch.from_numpy(Dr).to(dev)
        self.Din = self.Dr.clamp(min=0)                 # embedding index for fed draft tokens
        self.ar = torch.arange(cap, device=dev)
        self.arS = torch.arange(S, device=dev)
        first, lens = [], []
        for i, p in enumerate(prompts):                  # each prompt prefilled alone
            vm.reset(1, cap=len(p))
            first.append(vm.forward([p])[0])
            for L in range(NL):
                for g in range(NKV):
                    self.K[L][g][i, :len(p)] = vm.K[L][g][0, :len(p)]
                    self.V[L][g][i, :len(p)] = vm.V[L][g][0, :len(p)]
            lens.append(len(p))
        self.idx = torch.from_numpy(np.searchsorted(cand, np.asarray(first))).to(dev)
        self.t = torch.tensor(lens, dtype=torch.long, device=dev)
        self.n = torch.ones(B, dtype=torch.long, device=dev)
        self.log[:, 0] = self.idx
        lim = torch.tensor(limits, dtype=torch.long, device=dev)
        self.stop = torch.where(self.idx == self.halt_c, torch.ones_like(lim), lim)
        self.acc_draft = torch.zeros(B, dtype=torch.long, device=dev)
        self.rounds = 0
        self.graph = None
        self.use_graph = graph
        self.use_graph_now = False
        self.captures = 0
        # graph mode attends over a static window Tg (a power-of-two bucket >= the longest lane
        # + S*(sync+1)), re-captured when lanes outgrow it; keys past a lane's position are
        # masked, so the window size changes shapes, not the masked-in set
        self.Tg = None
        self.graph_sync = None

    def _ensure_graph(self, sync):
        need = int(self.t.max().item()) + self.S * (sync + 1)
        if self.Tg is not None and need <= self.Tg:
            return
        Tg = 1024
        while Tg < need:
            Tg *= 2
        self.Tg = min(Tg, self.cap)
        self.use_graph_now = True
        if self.captures == 0:            # one real (eager) round first: lazy library init
            self.step()                   # happens outside the capture
            self.rounds += 1
        torch.cuda.synchronize()
        self.graph = None
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):       # capture records, does not execute
            self.step()
        self.graph = g
        self.captures += 1

    def _lin(self, f, x):
        rb = self.rowblock
        if not rb or x.shape[0] <= rb:
            return f(x)
        return torch.cat([f(x[i:i + rb]) for i in range(0, x.shape[0], rb)], 0)

    @torch.no_grad()
    def step(self):
        vm, B, S = self.vm, self.B, self.S
        lin = self._lin
        n, t = self.n, self.t
        didx = (n[:, None] + self.arS[None, :S - 1])                        # [B,S-1]
        dr = self.Dr.gather(1, didx)                                        # draft (cand idx / -1)
        inp = torch.cat([self.idx[:, None], self.Din.gather(1, didx)], 1)  # [B,S]
        x = self.Ecand.index_select(0, inp.reshape(-1))                    # [B*S,D]
        pos = t[:, None] + self.arS[None, :]                                # [B,S]
        freqs = pos.to(torch.float32)[..., None] * vm.inv_freq             # [B,S,HD/2]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos().to(vm.dtype)[:, None], emb.sin().to(vm.dtype)[:, None]  # [B,1,S,HD]

        def rope(z):                                                        # [B,H,S,HD]
            half = torch.cat((-z[..., HD // 2:], z[..., :HD // 2]), dim=-1)
            return (z * cos) + (half * sin)

        Tm = self.Tg if self.use_graph_now else int(t.max().item()) + S
        hidden = (self.ar[None, :Tm, None] > pos[:, None, :])               # [B,Tm,S]
        vis = (~hidden).transpose(1, 2)[:, None] if self.attn_kernel == 'sdpa' else None  # [B,1,S,Tm]
        hiddenT = hidden.transpose(1, 2).contiguous() if self.attn_kernel == 'rows' else None  # [B,S,Tm]
        for L, ly in enumerate(vm.layers):
            h = vm.rms(x, ly['ln1'])
            nh, nq = len(ly['heads']), ly['nq']
            qkv = lin(ly['qkv'], h)
            k = rope(qkv[:, nq:nq + NKV * HD].reshape(B, S, NKV, HD).transpose(1, 2))  # [B,2,S,HD]
            v = qkv[:, nq + NKV * HD:].reshape(B, S, NKV, HD).transpose(1, 2)
            for g in range(NKV):
                kd, vd = ly['kd'][g], ly['vd'][g]
                if len(kd):
                    self.K[L][g].scatter_(1, pos[:, :, None].expand(B, S, len(kd)),
                                          k[:, g].index_select(-1, kd) * vm.sf)
                if len(vd):
                    self.V[L][g].scatter_(1, pos[:, :, None].expand(B, S, len(vd)),
                                          v[:, g].index_select(-1, vd))
            if nh:
                q = rope(qkv[:, :nq].reshape(B, S, nh, HD).transpose(1, 2))   # [B,nh,S,HD]
                a = vm._z(B, S, nh, HD)
                for g, members, kd, vd in ly['groups']:
                    m = len(members)
                    if len(vd) == 0:
                        continue
                    qg = q.index_select(1, members).index_select(-1, kd) * vm.sf    # [B,m,S,nk]
                    if self.attn_kernel == 'sdpa':
                        Kg = self.K[L][g][:, None, :Tm].expand(B, m, Tm, len(kd))
                        Vg = self.V[L][g][:, None, :Tm].expand(B, m, Tm, len(vd))
                        og = F.scaled_dot_product_attention(qg, Kg, Vg, attn_mask=vis, scale=1.0)
                        a[:, :, members[:, None], vd[None, :]] = og.transpose(1, 2)
                        continue
                    if self.attn_kernel == 'rows':          # scores [B, m*S, Tm], softmax on the
                        sc = torch.bmm(qg.reshape(B, m * S, -1), self.K[L][g][:, :Tm].transpose(1, 2))
                        sc = sc.masked_fill(hiddenT.repeat(1, m, 1), float('-inf'))   # contiguous dim
                        w = torch.softmax(sc, dim=-1)
                        og = torch.bmm(w, self.V[L][g][:, :Tm]).view(B, m, S, -1)
                        a[:, :, members[:, None], vd[None, :]] = og.transpose(1, 2)
                        continue
                    sc = torch.bmm(self.K[L][g][:, :Tm], qg.reshape(B, m * S, -1).transpose(1, 2))
                    sc = sc.masked_fill(hidden.repeat(1, 1, m), float('-inf'))      # [B,Tm,m*S]
                    w = torch.softmax(sc, dim=1)
                    og = torch.bmm(w.transpose(1, 2), self.V[L][g][:, :Tm]).view(B, m, S, -1)
                    a[:, :, members[:, None], vd[None, :]] = og.transpose(1, 2)
                x = x + lin(ly['o'], a.reshape(B * S, nh * HD))
            h = vm.rms(x, ly['ln2'])
            gu = lin(ly['gu'], h)
            x = x + lin(ly['down'], F.silu(gu[:, :ly['nu']]) * gu[:, ly['nu']:])
        p = lin(vm.head, vm.rms(x, vm.norm)).argmax(dim=-1).view(B, S)           # cand idx
        match = (p[:, :S - 1] == dr).to(torch.long)
        j = match.cumprod(1).sum(1)                                         # leading matches
        ish = (p == self.halt_c).to(torch.long)                             # cut after a HALT
        first_h = torch.where(ish.any(1), ish.argmax(1), torch.full_like(j, S))
        adv = torch.minimum(j + 1, first_h + 1)
        adv = torch.minimum(adv, (self.stop - n).clamp(min=0))
        halted_now = (first_h < adv) | (first_h + 1 == adv)
        self.log.scatter_(1, (n[:, None] + self.arS[None, :]).clamp(max=self.log.shape[1] - 1), p)
        last = p.gather(1, (adv - 1).clamp(min=0)[:, None]).squeeze(1)
        live = adv > 0
        self.idx.copy_(torch.where(live, last, self.idx))
        self.acc_draft.add_(torch.minimum(j, adv).clamp(min=0) * live)
        self.n.add_(adv)
        self.t.add_(adv)
        self.stop.copy_(torch.where(halted_now & live, self.n, self.stop))

    def run(self, sync=4):
        """Rounds until every lane reached its stop (HALT or budget).  One readback per `sync`
        rounds.  Returns the emitted token streams."""
        vm = self.vm
        while True:
            done = bool((self.n >= self.stop).all().item())
            if done:
                break
            need = int(self.t.max().item()) + self.S * (sync + 1)
            if need > self.cap:
                raise RuntimeError(f'KV capacity {self.cap} < {need}: allocate a larger cap')
            if self.use_graph:
                self._ensure_graph(sync)
            for _ in range(sync):
                if self.graph is not None:
                    self.graph.replay()
                else:
                    self.step()
                self.rounds += 1
                vm.forwards += 1
        log = self.log.cpu().numpy()
        n = self.n.cpu().numpy()
        return [vm.cand_ids[log[b, :n[b]]].tolist() for b in range(self.B)]


# ============================================================================ long runs
def spec_longrun(A, vm, code, draft_stream, *, max_frames, compact_tokens=9000,
                 compact_every=None, S=140, tail=3):
    """c4_min.autonomous_longrun.run_longrun with the token loop replaced by speculative rounds.
    Frame selection, the compaction trigger and the re-prefill are the same code path's rules;
    a round never crosses the next frame boundary at which compaction may fire, so every token
    is computed in exactly the context the plain loop would use."""
    from c4_min import autonomous_longrun as LR
    from c4_min import isa
    prompt = A.build_prompt(code)
    out = LR.LongRun()
    dec = SpecDecoder(vm)
    started = time.monotonic()
    context, writer = [], {}
    prev_pc, since_compact = 0, 0
    cap_for = lambda n: n + 4 * FRAME + S + 8                           # noqa: E731

    def prefill():
        ids = prompt + [t for m in context for t in m.ids]
        out.prefill_tokens += len(ids)
        out.max_context = max(out.max_context, len(ids))
        nx = dec.prefill(ids, cap=max(cap_for(len(ids)), compact_tokens + 4 * FRAME + S + 8))
        return len(ids), nx

    ctx_len, nxt = prefill()
    out.forwards += 1
    current = []
    pending = [nxt]                    # emitted, not yet processed by the frame logic
    while True:
        # ---- process emitted tokens exactly as the plain loop does
        stop = False
        compacted = False
        while pending:
            tok = pending.pop(0)
            out.emitted.append(tok)
            if tok == A.T_HALT:
                out.halted, out.termination = True, 'halt'
                stop = True
                break
            current.append(tok)
            if len(current) == FRAME:
                out.frames += 1
                is_store = current[A.O_MEMM] == A.T_MST
                meta = LR.FrameMeta(out.frames, current, is_store)
                op = code[prev_pc].op if 0 <= prev_pc < len(code) else None
                if is_store:
                    meta.addr = LR._word(A, current, A.O_A0)
                    meta.width = 1 if op == isa.SC else 4
                    for j in range(meta.width):
                        writer[(meta.addr + j) & 0xFFFFFFFF] = meta.index
                context.append(meta)
                prev_pc = LR._word(A, current, A.OFF['PC'] + 1)
                current = []
                since_compact += 1
                if out.frames >= max_frames:
                    out.termination, stop = 'frame_budget', True
                    break
                # the token about to be fed is the last processed one; tokens still pending are
                # already in the cache only if this is not the round's last boundary (the round
                # cap below guarantees compaction can only fire at the round's last token)
                ctx_tokens = ctx_len - len(pending) + 1
                due = (since_compact >= compact_every if compact_every
                       else ctx_tokens + FRAME >= compact_tokens)
                if due:
                    assert not pending, 'a round crossed a compaction boundary'
                    keep = LR.select_frames(context, set(writer.values()), tail=tail)
                    if len(keep) < len(context):
                        ks = set(keep)
                        context = [m for m in context if m.index in ks]
                        out.compactions += 1
                        out.max_kept_frames = max(out.max_kept_frames, len(context))
                        out.kept_history.append(len(context))
                        if (not compact_every and
                                len(prompt) + FRAME * len(context) + 4 * FRAME >= compact_tokens):
                            out.termination, stop = 'live_set_too_large', True
                            break
                        ctx_len, nx = prefill()
                        out.forwards += 1
                        since_compact = 0
                        pending = [nx]
                        compacted = True
                        continue
                    since_compact = 0
                    if not compact_every and ctx_tokens + FRAME >= compact_tokens:
                        out.termination, stop = 'live_set_too_large', True
                        break
        if stop:
            break
        if compacted and pending:
            continue
        # ---- one speculative round from the last emitted token
        n = len(out.emitted)
        # tokens until the next frame boundary at which `due` can fire
        to_boundary = FRAME - len(current)                 # tokens to finish the current frame
        if compact_every:
            frames_left = compact_every - since_compact    # >= 1
        else:                                              # ctx after f more frames
            f = 1
            # ctx_tokens at the f-th boundary = ctx_len + 1 + to_boundary + (f-1)*FRAME
            while (ctx_len + 1 + to_boundary + (f - 1) * FRAME) + FRAME < compact_tokens:
                f += 1
            frames_left = f
        lim = to_boundary + (frames_left - 1) * FRAME      # new tokens up to that boundary
        d = draft_stream[n:n + S - 1]
        new = dec.advance(out.emitted[-1], d, limit=lim)
        out.forwards += 1
        ctx_len += len(new)
        out.max_context = max(out.max_context, ctx_len)
        pending = list(new)
    out.wall_seconds = time.monotonic() - started
    out.rounds, out.accepted_draft = dec.rounds, dec.accepted_draft
    return out


# ============================================================================ harness
def load_builder(model_source):
    from c4_min import validate_autonomous_corpus88 as V
    A, src = V.load_model_source(Path(model_source))
    return A, V, src


def work_items(a, A, V):
    items = []
    for e in FQ.entries_for(V, a.set, A):
        prompt, expected, ref = FQ.draft(A, V, e['code'], a.max_steps)
        items.append(dict(e=e, prompt=prompt, expected=expected, ref=ref,
                          total=len(prompt) + len(expected)))
    items.sort(key=lambda w: w['total'])
    if a.ids:
        items = [w for w in items if str(w['e']['id']) in set(a.ids)]
    if getattr(a, 'opfilter', None):
        from c4_min import isa
        want = {getattr(isa, o) for o in a.opfilter.split(',')}
        items = [w for w in items if any(ins.op in want for ins in w['e']['code'])]
    if a.max_tokens:
        items = [w for w in items if len(w['expected']) <= a.max_tokens]
    if a.min_tokens:
        items = [w for w in items if len(w['expected']) > a.min_tokens]
    items = items[a.shard[0]::a.shard[1]]
    if a.limit:
        items = items[:a.limit]
    return items


def lane_kv_mib(vm, B, cap):
    per = sum(len(d) for ly in vm.layers for d in ly['kd'] + ly['vd']) * cap * 2 * 4
    return B * per / 2 ** 20


def run_lanes(a, vm, A, items, drafts=None, label='honest'):
    """Speculative lanes over `items`; returns rows (stream vs reference) and batch stats."""
    rows, batches = [], []
    for i in range(0, len(items), a.batch):
        bt = items[i:i + a.batch]
        dr = [w['expected'] for w in bt] if drafts is None else drafts[i:i + a.batch]
        limits = [len(w['expected']) + 70 for w in bt]
        cap = max(len(w['prompt']) + lim for w, lim in zip(bt, limits)) + a.S * (a.sync + 2) + 8
        if str(a.device).startswith('cuda'):
            FQ.wait_gpu(a.device, lane_kv_mib(vm, len(bt), cap) + 2500, minutes=600)
        g0 = FQ.host_state()
        t0 = time.perf_counter()
        st = SpecLanes(vm, [w['prompt'] for w in bt], dr, limits, A.T_HALT, a.S, cap,
                       graph=a.graph, rowblock=a.rowblock, attn_kernel=a.attn_kernel)
        if str(a.device).startswith('cuda'):
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        streams = st.run(sync=a.sync)
        t2 = time.perf_counter()
        acc = st.acc_draft.cpu().tolist()
        for (w, s, ac) in zip(bt, streams, acc):
            bad = FQ.first_diff(s, w['expected'])
            rows.append(dict(id=w['e']['id'], desc=w['e']['desc'], prompt_tokens=len(w['prompt']),
                             steps=len(w['ref']['trace']), tokens=len(w['expected']), emitted=len(s),
                             exact=bad is None, first_bad_token=bad, accepted_draft_tokens=ac,
                             stream=s if a.keep_streams else None))
        batches.append(dict(lanes=len(bt), cap=cap, rounds=st.rounds, graph_captures=st.captures, setup_seconds=t1 - t0,
                            run_seconds=t2 - t1, tokens=sum(len(s) for s in streams),
                            tokens_per_s=sum(len(s) for s in streams) / (t2 - t0),
                            ms_per_round=1000 * (t2 - t1) / max(1, st.rounds), host=g0))
        if a.verbose:
            print(json.dumps({k: v for k, v in batches[-1].items() if k != 'host'}),
                  f"exact {sum(r['exact'] for r in rows[-len(bt):])}/{len(bt)}", flush=True)
        del st
        if str(a.device).startswith('cuda'):
            torch.cuda.empty_cache()
    wall = sum(b['setup_seconds'] + b['run_seconds'] for b in batches)
    toks = sum(r['emitted'] for r in rows)
    steps = sum(r['steps'] for r in rows)
    return dict(label=label, programs=len(rows), exact=sum(r['exact'] for r in rows), steps=steps,
                tokens=toks, total_seconds=wall, tokens_per_s=toks / wall if wall else None,
                steps_per_s=steps / wall if wall else None,
                accepted_draft_tokens=sum(r['accepted_draft_tokens'] for r in rows),
                rounds=sum(b['rounds'] for b in batches),
                not_exact=[{k: v for k, v in r.items() if k != 'stream'} for r in rows if not r['exact']],
                batches=batches, rows=rows)


def stage_gate(a, vm, A, V):
    items = [w for w in work_items(a, A, V)
             if w['ref']['status'] == 'halted' and w['total'] <= 32768]
    rep = run_lanes(a, vm, A, items)
    if a.compare_lean:
        # token-for-token against the lean runner's plain one-token loop (same weights)
        cmp_rows, tp, ts = [], 0.0, 0
        for w in items[:a.compare_lean]:
            t0 = time.perf_counter()
            s = vm.run_ar(w['prompt'], len(w['expected']) + 70, A.T_HALT)
            dt = time.perf_counter() - t0
            mine = next(r for r in rep['rows'] if r['id'] == w['e']['id'])
            same = (mine['stream'] == s) if mine['stream'] is not None else None
            cmp_rows.append(dict(id=w['e']['id'], tokens=len(s), seconds=dt, spec_equals_plain=same,
                                 plain_first_bad=FQ.first_diff(s, w['expected'])))
            tp += dt
            ts += len(s)
        rep['plain_lean_compare'] = dict(rows=cmp_rows, identical=sum(bool(r['spec_equals_plain']) for r in cmp_rows),
                                         of=len(cmp_rows), plain_tokens=ts, plain_seconds=tp,
                                         plain_tokens_per_s=ts / tp if tp else None)
    if a.compare_recorded:
        ar = {str(p['id']): p for p in json.loads(Path(a.compare_recorded).read_text())['programs']}
        same = n = 0
        diffs = []
        for r in rep['rows']:
            p = ar.get(str(r['id']))
            if p is None or r['stream'] is None:
                continue
            n += 1
            ok = r['stream'] == p['emitted_ids']
            same += ok
            if not ok:
                diffs.append(dict(id=r['id'], first_diff=FQ.first_diff(r['stream'], p['emitted_ids'])))
        rep['recorded_plain_compare'] = dict(source=str(a.compare_recorded), identical=same, of=n,
                                             diffs=diffs)
    if a.compare_plain:
        sys.path.insert(0, str(FQ.PKG))
        from llmvm_qwen05b import api
        model = api.load_sparse(a.npz, device=a.plain_device)
        cmp_rows = []
        for w in items[:a.compare_plain]:
            t0 = time.perf_counter()
            with torch.no_grad():
                em, _ = A.run_ar(model, w['prompt'], len(w['expected']) + 70)
            dt = time.perf_counter() - t0
            mine = next(r for r in rep['rows'] if r['id'] == w['e']['id'])
            cmp_rows.append(dict(id=w['e']['id'], tokens=len(em), plain_seconds=dt,
                                 plain_tokens_per_s=len(em) / dt,
                                 spec_equals_plain=(mine['stream'] == em),
                                 plain_equals_reference=(em == w['expected'])))
        rep['plain_package_compare'] = dict(device=a.plain_device, rows=cmp_rows,
                                            identical=sum(r['spec_equals_plain'] for r in cmp_rows),
                                            of=len(cmp_rows))
        del model
    return rep


def corrupt_drafts(A, w):
    """Wrong drafts mirroring A0-A6 of docs/PROOF_FASTPATH_SOUNDNESS.md, for the token stream.
    Returns {name: (draft, index of the first wrong draft token or None)}."""
    e = list(w['expected'])
    nfr = len(e) // FRAME
    out = {'A0_honest': (e, None)}
    # A1 wrong stored value: a store frame late in the trace gets value byte 0 + 1
    stores = [k for k in range(nfr) if e[k * FRAME + A.O_MEMM] == A.T_MST]
    if stores:
        k = stores[len(stores) // 2]
        i = k * FRAME + A.O_V0
        d = list(e)
        d[i] = A.T_BYTE(((d[i] - A.VBASE) + 1) & 255)
        out['A1_wrong_store_value'] = (d, i)
    # A2 AX += 0x100 at a frame start (AX byte 1)
    k = nfr // 2
    i = k * FRAME + A.OFF['AX'] + 2
    d = list(e)
    d[i] = A.T_BYTE(((d[i] - A.VBASE) + 1) & 255)
    out['A2_ax_plus_0x100'] = (d, i)
    # A3 wrong boot: the first frame's SP byte 1 - 1 (the first emitted token is a prefill
    # output, never a draft; corrupt the first drafted token of the first frame's SP)
    d = list(e)
    i = A.OFF['SP'] + 2
    d[i] = A.T_BYTE(((d[i] - A.VBASE) - 1) & 255)
    out['A3_wrong_boot_sp'] = (d, i)
    # A4 halt claimed early: HALT after 2 frames, then the rest of the honest trace
    d = e[:2 * FRAME] + [A.T_HALT] + e[2 * FRAME:]
    out['A4_early_halt'] = (d, 2 * FRAME)
    # A5 non-canonical token: a vocabulary id the VM never emits (generic row) mid-frame
    d = list(e)
    i = (nfr // 3) * FRAME + A.OFF['BP'] + 1
    d[i] = 5
    out['A5_noncanonical_token'] = (d, i)
    # A6 a step executed as a no-op: one frame dropped (the rest is misaligned)
    k = max(1, nfr // 4)
    d = e[:k * FRAME] + e[(k + 1) * FRAME:]
    out['A6_dropped_step'] = (d, FQ.first_diff(d, e))
    # A7 random VM tokens
    rng = np.random.default_rng(963)
    vocab = sorted(set(e))
    d = [int(x) for x in rng.choice(vocab, size=len(e))]
    out['A7_random_tokens'] = (d, FQ.first_diff(d, e))
    return out


def stage_adversarial(a, vm, A, V):
    """Every wrong draft must leave the output equal to plain greedy (lean one-token loop and,
    with --compare-plain, the package loop), and the accepted draft prefix must stop at or
    before the first wrong draft token."""
    items = [w for w in work_items(a, A, V) if w['ref']['status'] == 'halted']
    res, ok_all = [], True
    for w in items:
        plain = vm.run_ar(w['prompt'], len(w['expected']) + 70, A.T_HALT)
        pk = None
        if a.compare_plain:
            sys.path.insert(0, str(FQ.PKG))
            from llmvm_qwen05b import api
            model = api.load_sparse(a.npz, device=a.plain_device)
            with torch.no_grad():
                pk, _ = A.run_ar(model, w['prompt'], len(w['expected']) + 70)
            del model
        for name, (d, bad_at) in corrupt_drafts(A, w).items():
            for engine in ('host', 'lanes'):
                if engine == 'host':
                    s, st = spec_generate(vm, w['prompt'], d, len(w['expected']) + 70, A.T_HALT, a.S)
                    acc = st['accepted_draft_tokens']
                    # per-round acceptance prefix: recompute the first draft token accepted
                    # wrongly (an accepted token is an emitted token, so compare positions)
                else:
                    a2 = argparse.Namespace(**{**vars(a), 'batch': 1, 'keep_streams': True,
                                               'verbose': False})
                    r = run_lanes(a2, vm, A, [w], drafts=[d], label=name)
                    s, acc = r['rows'][0]['stream'], r['accepted_draft_tokens']
                # soundness: output == plain greedy
                eq_plain = s == plain
                # every accepted draft token equals the emitted token at its position, so a
                # wrong draft token can only be "accepted" if it equals the model's argmax
                accepted_wrong = sum(1 for k in range(min(len(s), len(d))) if d[k] != plain[k] and s[k] == d[k]) \
                    if len(s) == len(plain) else None
                row = dict(program=w['e']['id'], draft=name, engine=engine, first_wrong_draft_token=bad_at,
                           output_equals_plain=eq_plain,
                           output_equals_package_plain=(None if pk is None else s == pk),
                           output_equals_reference=(s == w['expected']), emitted=len(s),
                           accepted_draft_tokens=acc, wrong_draft_tokens_emitted=accepted_wrong)
                ok_all &= eq_plain and (pk is None or s == pk) and accepted_wrong == 0
                res.append(row)
                print(json.dumps(row), flush=True)
    return dict(adversarial=res, all_pass=ok_all)


def stage_longrun(a, vm, A, V):
    items = [w for w in work_items(a, A, V) if w['ref']['status'] == 'halted'
             and (a.ids or w['total'] > a.min_total)]
    rows = []
    for w in items:
        t0 = time.perf_counter()
        run = spec_longrun(A, vm, w['e']['code'], w['expected'], max_frames=len(w['ref']['trace']) + 8,
                           compact_tokens=a.compact_tokens, compact_every=a.compact_every or None, S=a.S)
        dt = time.perf_counter() - t0
        bad = FQ.first_diff(run.emitted, w['expected'])
        rows.append(dict(id=w['e']['id'], desc=w['e']['desc'], tokens=len(w['expected']),
                         emitted=len(run.emitted), exact=bad is None, first_bad_token=bad,
                         termination=run.termination, compactions=run.compactions,
                         max_context=run.max_context, rounds=run.rounds,
                         accepted_draft_tokens=run.accepted_draft, seconds=dt,
                         tokens_per_s=len(run.emitted) / dt))
        if a.verbose:
            print(json.dumps(rows[-1]), flush=True)
    toks = sum(r['emitted'] for r in rows)
    sec = sum(r['seconds'] for r in rows)
    return dict(programs=len(rows), exact=sum(r['exact'] for r in rows), tokens=toks, seconds=sec,
                tokens_per_s=toks / sec if sec else None,
                compactions=sum(r['compactions'] for r in rows),
                not_exact=[r for r in rows if not r['exact']], rows=rows)


def stage_bench(a, vm, A, V):
    """Plain lean one-token loop vs speculative, same programs, same process, B=1 each."""
    items = [w for w in work_items(a, A, V)
             if w['ref']['status'] == 'halted' and w['total'] <= 32768]
    out = []
    for w in items:
        h0 = FQ.host_state()
        t0 = time.perf_counter()
        plain = vm.run_ar(w['prompt'], len(w['expected']) + 70, A.T_HALT) if a.bench_plain else None
        tp = time.perf_counter() - t0
        t0 = time.perf_counter()
        if a.engine == 'host':
            s, st = spec_generate(vm, w['prompt'], w['expected'], len(w['expected']) + 70, A.T_HALT, a.S)
        else:
            a2 = argparse.Namespace(**{**vars(a), 'batch': 1, 'keep_streams': True, 'verbose': False})
            r = run_lanes(a2, vm, A, [w])
            s = r['rows'][0]['stream']
            st = dict(rounds=r['rounds'], accepted_draft_tokens=r['accepted_draft_tokens'])
        tsp = time.perf_counter() - t0
        row = dict(id=w['e']['id'], tokens=len(s), steps=len(w['ref']['trace']),
                   spec_seconds=tsp, spec_tokens_per_s=len(s) / tsp,
                   spec_exact=s == w['expected'], **st, host=h0)
        if plain is not None:
            row.update(plain_seconds=tp, plain_tokens_per_s=len(plain) / tp,
                       spec_equals_plain=s == plain, speedup=tp / tsp)
        out.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != 'host'}), flush=True)
    return dict(bench=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='gate', choices=['gate', 'adversarial', 'longrun', 'bench'])
    ap.add_argument('--model-source', type=Path, default=FQ.DEFAULT_MODEL,
                    help='builder module (v1 default; point at a v2 builder to gate it)')
    ap.add_argument('--npz', type=Path, default=FQ.NPZ, help='sparse export of that builder')
    ap.add_argument('--set', default='battery', choices=['battery', 'corpus88', 'corpus1096'])
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--linear', default=None, choices=['csr', 'dense'])
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--batch', type=int, default=1)
    ap.add_argument('--S', type=int, default=140, help='chunk length (tokens per verify forward)')
    ap.add_argument('--sync', type=int, default=4, help='rounds per host readback')
    ap.add_argument('--graph', action='store_true')
    ap.add_argument('--attn-kernel', default='bmm', choices=['bmm', 'rows', 'sdpa'])
    ap.add_argument('--rowblock', type=int, default=0,
                    help='apply linear maps in row blocks of this size (B-invariant GEMM shapes)')
    ap.add_argument('--max-steps', type=int, default=10000)
    ap.add_argument('--max-tokens', type=int, default=0)
    ap.add_argument('--min-tokens', type=int, default=0)
    ap.add_argument('--min-total', type=int, default=32768)
    ap.add_argument('--compact-tokens', type=int, default=9000)
    ap.add_argument('--compact-every', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--ids', nargs='*', default=[])
    ap.add_argument('--opfilter', default='', help='only programs whose code has one of these ops, e.g. DIV,MOD')
    ap.add_argument('--shard', type=int, nargs=2, default=[0, 1])
    ap.add_argument('--keep-streams', action='store_true')
    ap.add_argument('--compare-lean', type=int, default=0)
    ap.add_argument('--compare-recorded', type=Path, default=None)
    ap.add_argument('--compare-plain', type=int, default=0)
    ap.add_argument('--plain-device', default='cpu')
    ap.add_argument('--bench-plain', action='store_true')
    ap.add_argument('--engine', default='lanes', choices=['lanes', 'host'])
    ap.add_argument('--verbose', action='store_true')
    ap.add_argument('--output', type=Path)
    ap.add_argument('--queue', action='store_true', help='print a PROOF_RESULT line (TEST job)')
    a = ap.parse_args()
    if a.compare_lean or a.compare_recorded or a.compare_plain:
        a.keep_streams = True
    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    A, V, src = load_builder(a.model_source)
    lin = a.linear or ('dense' if str(a.device).startswith('cuda') else 'csr')
    t0 = time.perf_counter()
    vm = FQ.LeanVM(npz=a.npz, device=a.device, linear=lin)
    rep = dict(stage=a.stage, set=a.set, model_source=src['path'], model_source_sha256=src['sha256'],
               npz=str(a.npz), weights=vm.info,
               config=dict(device=a.device, linear=lin, threads=a.threads, batch=a.batch, S=a.S,
                           sync=a.sync, graph=a.graph, rowblock=a.rowblock, attn_kernel=a.attn_kernel, shard=a.shard),
               load_seconds=time.perf_counter() - t0, host_start=FQ.host_state())
    rep.update(dict(gate=stage_gate, adversarial=stage_adversarial, longrun=stage_longrun,
                    bench=stage_bench)[a.stage](a, vm, A, V))
    rep['host_end'] = FQ.host_state()
    rep['peak_rss_mib'] = FQ.rss_mib()
    if not a.keep_streams or a.stage != 'gate':
        pass
    for r in rep.get('rows', []):
        r.pop('stream', None)
    brief = {k: v for k, v in rep.items() if k not in ('rows', 'batches', 'adversarial', 'bench')}
    print(json.dumps(brief, indent=1, default=str))
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(rep, indent=1, default=str))
    if a.queue and a.stage != 'adversarial':
        w = vm.info['state_dict_sha256'][:8]
        if a.stage == 'bench':
            b = rep['bench']
            ok = all(r['spec_exact'] and r.get('spec_equals_plain', True) for r in b)
            ts = sum(r['tokens'] for r in b)
            line = (f"bench {a.set} weights {w} {a.device}: {sum(r['spec_exact'] for r in b)}/{len(b)} spec == reference"
                    + (f", {sum(bool(r.get('spec_equals_plain')) for r in b)}/{len(b)} spec == plain lean; "
                       f"plain {ts / sum(r['plain_seconds'] for r in b):.1f} tok/s, " if a.bench_plain else '; ')
                    + f"spec {ts / sum(r['spec_seconds'] for r in b):.1f} tok/s, S={a.S}")
        else:
            ok = rep['programs'] > 0 and rep['exact'] == rep['programs']
            line = (f"{a.stage} {a.set} weights {w} {a.device}: {rep['exact']}/{rep['programs']} programs token-exact, "
                    f"{rep['tokens']} tokens, {rep.get('tokens_per_s') or 0:.1f} tok/s, S={a.S}")
        print(f"PROOF_RESULT: {'PROVEN' if ok else 'REFUTED'} {line}")
        sys.exit(0 if ok else 1)
    if a.stage == 'adversarial':
        n = len(rep['adversarial'])
        good = sum(1 for r in rep['adversarial'] if r['output_equals_plain']
                   and r['output_equals_package_plain'] in (None, True))
        print('ADVERSARIAL', 'PASS' if rep['all_pass'] else 'FAIL')
        print(f"PROOF_RESULT: {'PROVEN' if rep['all_pass'] else 'REFUTED'} 0.5B speculative decoding: "
              f"{good}/{n} (program, draft, engine) runs emit exactly the plain greedy stream "
              f"(lean one-token loop{', package run_ar' if a.compare_plain else ''}) for honest and 7 "
              f"wrong drafts; device {a.device}, S={a.S}")
        sys.exit(0 if rep['all_pass'] else 1)


if __name__ == '__main__':
    main()
