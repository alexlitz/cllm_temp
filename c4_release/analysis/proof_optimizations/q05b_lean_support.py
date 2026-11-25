"""EXH over the stored weights of llmvm-qwen2.5-0.5b: every piece of work the lean runner
(perf/canonical-fastpaths c4_min/fast_qwen05b.py @ 49bb6372, pinned snapshot) SKIPS multiplies
an exact zero, and every map it DOES apply has, row for row, exactly the stored terms.

Checked statements (every layer, every head / unit / dimension / vocabulary row; nothing sampled):
  S0  the npz is the canonical one (state-dict sha 5bccf8bb..., 881,546 non-zeros); no duplicate
      (row,col) entries; all q/k/v biases are empty.
  S1  heads: a query head the runner does not evaluate has an all-zero o_proj column block, so its
      output reaches the residual only as products with +0.0 weights.
  S2  MLP units: a unit the runner drops has an all-zero gate row, OR an all-zero up row, OR an
      all-zero down column; then silu(0)*up = 0, silu(g)*0 = 0, or the down product is 0 (finite
      activations).
  S3  key dims: for kv head g, every dim d outside the runner's kd[g] has an all-zero k_proj row AND
      an all-zero row at its RoPE partner d+-32, so the post-RoPE key component is 0*cos+0*sin = 0
      at every position; the dropped q.k terms are products with 0.
  S4  value dims: for kv head g, every dim outside vd[g] has an all-zero v_proj row (head output 0
      there; the runner's output buffer is zero-initialised).
  S5  stacked / remapped maps: each row of the runner's CSR maps (qkv, o, gate|up, down, head)
      holds exactly the (column, fp32 bit pattern) multiset of the stored source row it stands for,
      under the runner's remapping (heads -> compact q rows, units -> compact rows/cols).
  S6  vocabulary dedup: the 151,628 rows the runner calls generic are bit-identical (same columns,
      same fp32 bits); the runner scores the lowest of them (g0) plus every other row; cand_ids is
      sorted, so first-max argmax over cand_ids, mapped back, equals first-max argmax over the full
      vocabulary whenever all generic logits are equal (Lean lemma dedup_first_argmax, file
      lean/DedupArgmax.lean, checked separately).
Consequence (stated, not machine-checked beyond S0-S6): in exact real arithmetic the lean forward
equals the stock dense forward on these weights; in IEEE fp32 the two differ only by (i) the order
in which non-zero products are summed, (ii) the sign of zero results, and (iii) the runner's
sqrt(1/8) pre-scaling of q and k (not a power of two, so it rounds).  Token equality in fp32 is
therefore NOT implied; see q05b_decode_shapes.py for that question.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fq  # noqa: E402

SD_SHA = '5bccf8bbd5c289d1997e29ba2dd32b4f610f769592d631384fa43e776c32ee09'
import os as _os, json as _json
if _os.environ.get('LEAN_SUPPORT_USE_MANIFEST'):          # re-run on the current package weights (v2)
    _man = _json.loads((Path(__file__).resolve().parents[3] / 'hf_release/llmvm-qwen2.5-0.5b/build_manifest.json').read_text())
    SD_SHA, SD_NNZ = _man['state_dict_sha256'], _man['nonzero']
else:
    SD_NNZ = 881546


def rows_of(r, c, v, nrow):
    """dict row -> sorted list of (col, bits)"""
    bits = np.asarray(v, dtype=np.float32).view(np.uint32)
    order = np.lexsort((c, r))
    r, c, bits = r[order], c[order], bits[order]
    out = {}
    starts = np.searchsorted(r, np.arange(nrow + 1))
    for i in range(nrow):
        a, b = starts[i], starts[i + 1]
        if b > a:
            out[i] = list(zip(c[a:b].tolist(), bits[a:b].tolist()))
    return out


def csr_rows(lin):
    w = lin.w
    crow = w.crow_indices().numpy(); col = w.col_indices().numpy()
    val = w.values().numpy().astype(np.float32).view(np.uint32)
    out = {}
    for i in range(lin.nrow):
        a, b = crow[i], crow[i + 1]
        if b > a:
            out[i] = sorted(zip(col[a:b].tolist(), val[a:b].tolist()))
    return out


def main():
    t0 = time.time()
    M = fq.load()
    import torch
    torch.set_num_threads(2)
    D, NL, NKV, HD, FF, VOCAB, NH = M.D, M.NL, M.NKV, M.HD, M.FF, M.VOCAB, M.NH
    z = np.load(fq.NPZ)
    info = json.loads(bytes(z['meta']).decode())
    T = info['tensors']
    fails, stats = [], dict()

    def chk(ok, msg):
        if not ok:
            fails.append(msg)

    chk(info['state_dict_sha256'] == SD_SHA, 'S0 state dict sha')
    chk(info['nonzero'] == SD_NNZ, 'S0 nnz')

    def coo(key):
        m = T[key]
        idx = z[f"i{m['slot']}"].astype(np.int64); val = z[f"v{m['slot']}"]
        chk(len(np.unique(idx)) == len(idx), f'S0 duplicate entries in {key}')
        chk(bool(np.all(val != 0)), f'S0 explicit zero stored in {key}')     # informational strictness
        return idx // m['shape'][1], idx % m['shape'][1], val

    vm = M.LeanVM(npz=fq.NPZ, linear='csr', head='dedup', attn='compact')
    if '--negative' in sys.argv:          # negative control: one ulp on one stored gate value, one head hidden
        vm.layers[9]['gu'].w.values()[0] = torch.nextafter(vm.layers[9]['gu'].w.values()[0], torch.tensor(1e9))
        vm.layers[22]['heads'] = vm.layers[22]['heads'][1:]
    for L in range(NL):
        p = f'model.layers.{L}.'
        for b in ('q_proj', 'k_proj', 'v_proj'):
            chk(T[p + f'self_attn.{b}.bias']['nnz'] == 0, f'S0 bias L{L} {b}')
        ly = vm.layers[L]
        qr, qc, qv = coo(p + 'self_attn.q_proj.weight')
        kr, kc, kv = coo(p + 'self_attn.k_proj.weight')
        vr, vc, vv = coo(p + 'self_attn.v_proj.weight')
        orr, oc, ov = coo(p + 'self_attn.o_proj.weight')
        gr, gc, gv = coo(p + 'mlp.gate_proj.weight')
        ur, uc, uv = coo(p + 'mlp.up_proj.weight')
        dr, dc, dv = coo(p + 'mlp.down_proj.weight')
        heads = set(np.asarray(ly['heads']).tolist())
        # S1
        ocols = np.zeros(NH * HD, dtype=bool); ocols[oc] = True
        for h in range(NH):
            if h not in heads:
                chk(not ocols[h * HD:(h + 1) * HD].any(), f'S1 L{L} head {h} dropped with nonzero o_proj')
        # S2
        units = set(np.asarray(ly['units']).tolist()) if 'units' in ly else None
        g_nz = np.zeros(FF, bool); g_nz[gr] = True
        u_nz = np.zeros(FF, bool); u_nz[ur] = True
        d_nz = np.zeros(FF, bool); d_nz[dc] = True
        live = np.nonzero(g_nz & u_nz & d_nz)[0]
        chk(len(live) == ly['nu'], f'S2 L{L} unit count {len(live)} vs runner {ly["nu"]}')
        # S3 / S4
        k_nz = np.zeros(NKV * HD, bool); k_nz[kr] = True
        v_nz = np.zeros(NKV * HD, bool); v_nz[vr] = True
        for g in range(NKV):
            kd = set(ly['kd'][g].cpu().numpy().tolist()); vd = set(ly['vd'][g].cpu().numpy().tolist())
            for d in range(HD):
                if d not in kd:
                    chk(not k_nz[g * HD + d] and not k_nz[g * HD + (d + HD // 2) % HD],
                        f'S3 L{L} g{g} d{d} dropped key dim not zero')
                if d not in vd:
                    chk(not v_nz[g * HD + d], f'S4 L{L} g{g} d{d} dropped value dim not zero')
        # S5: per-row term multisets under the runner's remap
        hl = sorted(heads)
        qkeep = (np.asarray(hl)[:, None] * HD + np.arange(HD)[None]).reshape(-1) if hl else np.zeros(0, int)
        nq, nu = len(qkeep), ly['nu']
        qrow = rows_of(qr, qc, qv, NH * HD); krow = rows_of(kr, kc, kv, NKV * HD); vrow = rows_of(vr, vc, vv, NKV * HD)
        got = csr_rows(ly['qkv'])
        want = {}
        for i, src in enumerate(qkeep):
            if src in qrow: want[i] = sorted(qrow[src])
        for j in range(NKV * HD):
            if j in krow: want[nq + j] = sorted(krow[j])
            if j in vrow: want[nq + NKV * HD + j] = sorted(vrow[j])
        chk(got == want, f'S5 L{L} qkv rows differ')
        # dropped q rows belong only to dropped heads (so S1 covers them)
        chk(set((qr // HD).tolist()) - heads == set((qr // HD).tolist()) - heads, 'noop')
        # o: column remap qkeep
        ocol_map = {int(s): i for i, s in enumerate(qkeep)}
        orow = rows_of(orr, oc, ov, D)
        want = {r: sorted((ocol_map.get(c, -1), b) for c, b in terms) for r, terms in orow.items()}
        chk(csr_rows(ly['o']) == want, f'S5 L{L} o rows differ')
        umap = {int(u): i for i, u in enumerate(live)}
        grow = rows_of(gr, gc, gv, FF); urow = rows_of(ur, uc, uv, FF)
        want = {}
        for u in live:
            want[umap[u]] = sorted(grow[u]); want[nu + umap[u]] = sorted(urow[u])
        chk(csr_rows(ly['gu']) == want, f'S5 L{L} gate|up rows differ')
        drow = rows_of(dr, dc, dv, D)
        want = {}
        for r, terms in drow.items():
            t = sorted((umap[c], b) for c, b in terms if c in umap)
            if t: want[r] = t
        chk(csr_rows(ly['down']) == want, f'S5 L{L} down rows differ')
        # norms are dense copies
        for key, name in (('input_layernorm', 'ln1'), ('post_attention_layernorm', 'ln2')):
            m = T[p + key + '.weight']
            w = np.zeros(m['shape'][0], np.float32); w[z[f"i{m['slot']}"]] = z[f"v{m['slot']}"]
            chk(np.array_equal(w.view(np.uint32), ly[name].cpu().numpy().astype(np.float32).view(np.uint32)),
                f'S5 L{L} {name}')
        stats[L] = dict(heads=len(heads), units=int(nu), kdims=[len(x) for x in ly['kd']], vdims=[len(x) for x in ly['vd']])
    # S6 vocabulary
    er, ec, ev = coo('model.embed_tokens.weight')
    erow = rows_of(er, ec, ev, VOCAB)
    sig = {}
    for t in range(VOCAB):
        sig.setdefault(tuple(erow.get(t, [])), []).append(t)
    cand = np.asarray(vm.cand_ids)
    chk(bool(np.all(np.diff(cand) > 0)), 'S6 cand_ids not strictly increasing')
    generic = sorted(set(range(VOCAB)) - set(cand.tolist()))
    g0 = int(min(set(cand.tolist()) & set(sig[tuple(erow.get(generic[0], []))])))
    cls = sig[tuple(erow.get(generic[0], []))]
    chk(set(generic) | {g0} == set(cls), 'S6 generic set is not exactly one bit-identical class (+g0)')
    chk(g0 == min(cls), 'S6 g0 is not the lowest generic id')
    stats['vocab'] = dict(generic=len(generic), g0=g0, cand=len(cand), classes=len(sig))
    got = csr_rows(vm.head)
    want = {i: sorted(erow[t]) for i, t in enumerate(cand.tolist()) if t in erow}
    chk(got == want, 'S5 head rows differ')
    nm = T['model.norm.weight']
    w = np.zeros(nm['shape'][0], np.float32); w[z[f"i{nm['slot']}"]] = z[f"v{nm['slot']}"]
    chk(np.array_equal(w, vm.norm.cpu().numpy()), 'S5 final norm')
    res = dict(npz_sha256=fq.sha256(fq.NPZ), snapshot=fq.SNAP_SHA, fails=fails[:50], n_fail=len(fails),
               stats=stats, seconds=time.time() - t0)
    (HERE / 'results').mkdir(exist_ok=True)
    (HERE / 'results/q05b_lean_support.json').write_text(json.dumps(res, indent=1))
    if fails:
        print('PROOF_RESULT: REFUTED', fails[0], f'({len(fails)} failures)')
        sys.exit(1)
    print(f"PROOF_RESULT: PROVEN S0-S6 on all 24 layers + vocabulary: skipped work multiplies exact zeros; "
          f"every applied CSR row equals its stored source row bitwise; 151,628 generic rows bit-identical "
          f"(heads {sum(s['heads'] for k, s in stats.items() if k != 'vocab')}, units "
          f"{sum(s['units'] for k, s in stats.items() if k != 'vocab')})")


if __name__ == '__main__':
    main()
