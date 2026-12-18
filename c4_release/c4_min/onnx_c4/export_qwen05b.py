"""llmvm-qwen2.5-0.5b as a rank-2 ONNX step graph for the C4-C runtime (c4onnx.c).
*[draft — AI-written, pending review]*  docs/ONNX_05B.md §4, docs/CHECKLIST_ONNX_BUNDLER_QUINE.md §9.

The same function as c4_min/onnx_qwen05b.py (the stock Qwen2ForCausalLM forward: RMSNorm, q/k/v
projections, RoPE angle = fl32(inv_freq * fl32(position)), grouped-query softmax attention with scores
(q k^T) * 1/8, o_proj, SwiGLU, final norm, tied head, argmax), written with rank-2 standard ONNX
operators only (opset 17), so that c4onnx.c can run it:

  Gather MatMul Add Mul Div Sqrt ReduceSum ReduceMax Sub Exp Sigmoid Cos Sin Cast Unsqueeze Concat
  Transpose GreaterOrEqual Where ArgMax

Exact rewrites of the stock graph (each one is the same function on every input; nothing is fitted):
  * per attention head: q_h = h @ Wq_h^T ([896, 64]); heads whose o_proj columns are all zero are
    left out (their output is multiplied by zeros only), as are FFN units whose gate, up or down
    weights are all zero (silu(g) * u * 0 terms);
  * per kv group the cached key / value keep only the dims that can be non-zero (kd: the k_proj rows'
    dims closed under the RoPE pairing d <-> d +- 32; vd: the v_proj rows' dims), as the lean runner
    (fast_qwen05b.LeanVM) does: the dropped dims are exactly 0, so they add +-0 to the dot products;
  * RoPE rotate-half as Gather(t, [32..63, 0..31], axis=1) * [-1 x 32, +1 x 32] (= cat(-t2, t1));
  * the q/k/v biases are all zero in every build (asserted) and are omitted;
  * the tied head is evaluated on the DISTINCT embedding rows: most of the 151,936 rows are bit-identical
    copies of one "generic" row; logits over the distinct rows plus the first generic row, ArgMax (first
    index on ties), then Gather of the row's vocabulary id.  The candidate list is sorted, so the first
    maximum is the same token as the full argmax's first maximum.
  * the attention mask is causal by POSITION (as unbounded_qwen05b.BoundedVM, and onnx_qwen05b --pos-mask):
    row j visible to query i iff pos_j <= pos_i.  Within one graph run the new rows must have strictly
    increasing positions (every caller here: one row per run, or a chunk of consecutive positions).

Streaming KV interface (the frame networks' canonical step graph interface, c4onnx.c `step`):
  inputs  tokens int64 [S], positions int64 [S]; per (layer L, kv group g), i = 2 L + g:
          pp<i> int64 [n_i] (cached rows' positions), pk<i> float [n_i, |kd|], pv<i> float [n_i, |vd|]
  outputs next int64 [S] (argmax token per row), ko<i> [S, |kd|], vo<i> [S, |vd|] (the new rows' K/V)
metadata_props: c4onnx.qwen05b = "readout_layer readout_group vbase anchor_base n_anchors w_tail" (the v5
eviction policy's parameters, read by the runtime's v5 driver), c4onnx.sha256 = the weights' state_dict sha256.

    python -m c4_min.onnx_c4.export_qwen05b --npz V.sparse.npz --out model.onnx
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

D, NL, NH, NKV, HD, FF, VOCAB = 896, 24, 14, 2, 64, 4864, 151936
GROUP = NH // NKV
EPS, THETA = 1e-6, 1000000.0


def inv_freq():
    import torch
    return (1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.int64).to(torch.float) / HD))).numpy()


def export(npz, out, opset=17):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from c4_min import autonomous_qwen05b_v5_fixes as FX5
    z = np.load(npz)
    meta = json.loads(bytes(z['meta']).decode())
    T = meta['tensors']
    side = json.loads(open(str(npz) + '.json').read()) if os.path.exists(str(npz) + '.json') else {}
    nodes, inits, sp_inits = [], [], []
    cnt = [0]

    def coo(name):
        m = T[name]
        idx = z[f"i{m['slot']}"].astype(np.int64)
        return idx // m['shape'][1], idx % m['shape'][1], z[f"v{m['slot']}"].astype(np.float32)

    def vec(name):
        m = T[name]
        a = np.zeros(m['shape'][0], np.float32)
        a[z[f"i{m['slot']}"]] = z[f"v{m['slot']}"]
        return a

    def sparse(name, r, c, v, shape):
        """a [rows, cols] float matrix with entries (r, c, v) as a sparse_initializer (row-major sorted)"""
        r, c, v = np.asarray(r, np.int64), np.asarray(c, np.int64), np.asarray(v, np.float32)
        lin = r * shape[1] + c
        o = np.argsort(lin, kind='stable')
        assert len(np.unique(lin)) == len(lin)
        sp_inits.append(helper.make_sparse_tensor(numpy_helper.from_array(v[o], name),
                                                  numpy_helper.from_array(lin[o], name + '_i'), list(shape)))
        return name

    def const(name, arr):
        inits.append(numpy_helper.from_array(np.asarray(arr), name))
        return name

    def N(op, ins, **kw):
        cnt[0] += 1
        o = f'{op.lower()}_{cnt[0]}'
        nodes.append(helper.make_node(op, ins, [o], **kw))
        return o

    def named(op, ins, o, **kw):
        nodes.append(helper.make_node(op, ins, [o], **kw))
        return o

    one = const('one', np.array([[1.0]], np.float32))
    eps = const('eps', np.array([[EPS]], np.float32))
    dmod = const('dmodel', np.array([[float(D)]], np.float32))
    scale = const('scale', np.array([[HD ** -0.5]], np.float32))
    ninf = const('ninf', np.array([[-np.inf]], np.float32))
    ax1 = const('ax1', np.array([1], np.int64))
    ax0 = const('ax0', np.array([0], np.int64))
    invf = const('invf', inv_freq().reshape(1, HD // 2).astype(np.float32))
    perm = const('rot_perm', np.concatenate([np.arange(HD // 2, HD), np.arange(HD // 2)]).astype(np.int64))
    sign = const('rot_sign', np.concatenate([-np.ones(HD // 2), np.ones(HD // 2)]).astype(np.float32).reshape(1, HD))

    def rms(x, w):
        ss = N('ReduceSum', [N('Mul', [x, x]), ax1], keepdims=1)          # [S, 1]
        var = N('Div', [ss, dmod])
        inv = N('Div', [one, N('Sqrt', [N('Add', [var, eps])])])
        return N('Mul', [w, N('Mul', [x, inv])])

    # embedding (full table: any token id can be fed)
    er, ec, ev = coo('model.embed_tokens.weight')
    emb = sparse('embed', er, ec, ev, (VOCAB, D))
    x = N('Gather', [emb, 'tokens'], axis=0)                                # [S, D]
    posf = N('Unsqueeze', [N('Cast', ['positions'], to=TensorProto.FLOAT), ax1])   # [S, 1]
    fr = N('Mul', [posf, invf])                                              # [S, 32]
    embp = N('Concat', [fr, fr], axis=1)
    cos, sin = N('Cos', [embp]), N('Sin', [embp])                            # [S, 64]
    qcol = N('Unsqueeze', ['positions', ax1])                                # [S, 1] int64

    def rope(t):
        rot = N('Mul', [N('Gather', [t, perm], axis=1), sign])
        return N('Add', [N('Mul', [t, cos]), N('Mul', [rot, sin])])

    inputs = [helper.make_tensor_value_info('tokens', TensorProto.INT64, ['S']),
              helper.make_tensor_value_info('positions', TensorProto.INT64, ['S'])]
    outputs = [helper.make_tensor_value_info('next', TensorProto.INT64, ['S'])]
    census = dict(heads=0, units=0, kdims=[], vdims=[])
    for L in range(NL):
        p = f'model.layers.{L}.'
        for b in ('q', 'k', 'v'):
            assert T[p + f'self_attn.{b}_proj.bias']['nnz'] == 0, (L, b)
        h = rms(x, const(p + 'ln1', vec(p + 'input_layernorm.weight').reshape(1, D)))
        qr, qc, qv = coo(p + 'self_attn.q_proj.weight')
        kr, kc, kv = coo(p + 'self_attn.k_proj.weight')
        vr, vc, vv = coo(p + 'self_attn.v_proj.weight')
        orr, oc, ov = coo(p + 'self_attn.o_proj.weight')
        heads = np.unique(oc // HD)
        heads_out = []
        for g in range(NKV):
            i = 2 * L + g
            d = np.unique(kr[kr // HD == g] % HD)
            kd = np.unique(np.concatenate([d, (d + HD // 2) % HD])).astype(np.int64)
            vd = np.unique(vr[vr // HD == g] % HD).astype(np.int64)
            if len(kd) == 0:
                kd = np.array([0, HD // 2], np.int64)       # an all-zero key: keep two zero dims (shape > 0)
            if len(vd) == 0:
                vd = np.array([0], np.int64)
            census['kdims'].append(len(kd))
            census['vdims'].append(len(vd))
            sel = kr // HD == g
            kfull = N('MatMul', [h, sparse(p + f'k{g}', kc[sel], kr[sel] % HD, kv[sel], (D, HD))])
            kdi = const(p + f'kd{g}', kd)
            knew = named('Gather', [rope(kfull), kdi], f'ko{i}', axis=1)            # [S, |kd|]
            sel = vr // HD == g
            vmap = np.full(HD, -1, np.int64)
            vmap[vd] = np.arange(len(vd))
            vnew = named('MatMul', [h, sparse(p + f'v{g}', vc[sel], vmap[vr[sel] % HD], vv[sel], (D, len(vd)))], f'vo{i}')
            inputs += [helper.make_tensor_value_info(f'pp{i}', TensorProto.INT64, [f'n{i}']),
                       helper.make_tensor_value_info(f'pk{i}', TensorProto.FLOAT, [f'n{i}', len(kd)]),
                       helper.make_tensor_value_info(f'pv{i}', TensorProto.FLOAT, [f'n{i}', len(vd)])]
            outputs += [helper.make_tensor_value_info(f'ko{i}', TensorProto.FLOAT, ['S', len(kd)]),
                        helper.make_tensor_value_info(f'vo{i}', TensorProto.FLOAT, ['S', len(vd)])]
            hs = [int(x) for x in heads if x // GROUP == g]
            if not hs:
                continue
            Kt = N('Transpose', [N('Concat', [f'pk{i}', knew], axis=0)], perm=[1, 0])   # [|kd|, T]
            Va = N('Concat', [f'pv{i}', vnew], axis=0)                              # [T, |vd|]
            prow = N('Unsqueeze', [N('Concat', [f'pp{i}', 'positions'], axis=0), ax0])   # [1, T]
            mask = N('GreaterOrEqual', [qcol, prow])                                 # [S, T]
            for hh in hs:
                sel = qr // HD == hh
                q = N('Gather', [rope(N('MatMul', [h, sparse(p + f'q{hh}', qc[sel], qr[sel] % HD, qv[sel], (D, HD))])), kdi], axis=1)
                sc = N('Where', [mask, N('Mul', [N('MatMul', [q, Kt]), scale]), ninf])
                e = N('Exp', [N('Sub', [sc, N('ReduceMax', [sc], axes=[1], keepdims=1)])])
                w = N('Div', [e, N('ReduceSum', [e, ax1], keepdims=1)])
                heads_out.append((hh, vd, N('MatMul', [w, Va])))                     # [S, |vd|]
                census['heads'] += 1
        # o_proj over the concatenated live-head outputs
        rowof, base = {}, 0
        for hh, vd, _o in heads_out:
            for j, dd in enumerate(vd):
                rowof[hh * HD + int(dd)] = base + j
            base += len(vd)
        keep = np.array([c in rowof for c in oc.tolist()], bool)
        if heads_out:
            cat = N('Concat', [o for _h, _v, o in heads_out], axis=1) if len(heads_out) > 1 else heads_out[0][2]
            orows = np.array([rowof[c] for c in oc[keep].tolist()], np.int64)
            x = N('Add', [x, N('MatMul', [cat, sparse(p + 'o', orows, orr[keep], ov[keep], (base, D))])])
        h = rms(x, const(p + 'ln2', vec(p + 'post_attention_layernorm.weight').reshape(1, D)))
        gr, gc, gv = coo(p + 'mlp.gate_proj.weight')
        ur, uc, uv = coo(p + 'mlp.up_proj.weight')
        dr, dc, dv = coo(p + 'mlp.down_proj.weight')
        units = np.intersect1d(np.intersect1d(np.unique(gr), np.unique(ur)), np.unique(dc))
        census['units'] += len(units)
        if len(units):
            um = np.full(FF, -1, np.int64)
            um[units] = np.arange(len(units))
            gs, us, ds = np.isin(gr, units), np.isin(ur, units), np.isin(dc, units)
            gt = N('MatMul', [h, sparse(p + 'gate', gc[gs], um[gr[gs]], gv[gs], (D, len(units)))])
            up = N('MatMul', [h, sparse(p + 'up', uc[us], um[ur[us]], uv[us], (D, len(units)))])
            act = N('Mul', [N('Mul', [gt, N('Sigmoid', [gt])]), up])
            x = N('Add', [x, N('MatMul', [act, sparse(p + 'down', um[dc[ds]], dr[ds], dv[ds], (len(units), D))])])
    hf = rms(x, const('normw', vec('model.norm.weight').reshape(1, D)))
    # tied head on the distinct embedding rows (fast_qwen05b.LeanVM's candidate set)
    o = np.lexsort((ec, er))
    er2, ec2, ev2 = er[o], ec[o], ev[o]
    crow = np.zeros(VOCAB + 1, np.int64)
    np.add.at(crow, er2 + 1, 1)
    crow = np.cumsum(crow)
    nnz_row = np.diff(crow)
    cand = np.nonzero(nnz_row == np.bincount(nnz_row).argmax())[0]
    k = int(nnz_row[cand[0]])
    cols = ec2[crow[cand][:, None] + np.arange(k)[None]]
    vals = ev2[crow[cand][:, None] + np.arange(k)[None]]
    same = np.all(cols == cols[0], axis=1) & np.all(vals.view(np.uint32) == vals[0].view(np.uint32), axis=1)
    generic = np.zeros(VOCAB, bool)
    generic[cand[same]] = True
    cand_ids = np.sort(np.concatenate([np.nonzero(~generic)[0], [np.nonzero(generic)[0][0]]])).astype(np.int64)
    # every generic row is bit-identical to the kept one (same columns, same value bits): check
    gid = np.nonzero(generic)[0]
    assert np.all(nnz_row[gid] == k)
    cm = np.full(VOCAB, -1, np.int64)
    cm[cand_ids] = np.arange(len(cand_ids))
    sel = cm[er] >= 0
    head = sparse('head_t', ec[sel], cm[er[sel]], ev[sel], (D, len(cand_ids)))      # E_cand^T
    am = N('ArgMax', [N('MatMul', [hf, head])], axis=1, keepdims=0)
    named('Gather', [const('cand_ids', cand_ids), am], 'next', axis=0)
    g = helper.make_graph(nodes, 'llmvm_qwen05b_c4', inputs, outputs, initializer=inits, sparse_initializer=sp_inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid('', opset)], producer_name='llmvm export_qwen05b (c4 form)')
    m.ir_version = 8
    fr_ = side.get('fetch_readout') or {}
    ab = FX5.anchor_base_for(side)
    for kk, vv_ in (('c4onnx.qwen05b', f"{int(fr_.get('layer', 1))} {int(fr_.get('kv_group', 0))} 100000 {ab} 32 70"),
                    ('c4onnx.sha256', meta['state_dict_sha256'])):
        e = m.metadata_props.add()
        e.key, e.value = kk, vv_
    onnx.checker.check_model(m)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(out))
    nnz = sum(len(numpy_helper.to_array(t.indices)) for t in sp_inits)
    return dict(npz=str(npz), state_dict_sha256=meta['state_dict_sha256'], onnx=str(out), bytes=out.stat().st_size,
                nodes=len(nodes), ops=sorted({n.op_type for n in nodes}), sparse_initializers=len(sp_inits), sparse_nnz=int(nnz),
                live_heads=census['heads'], ffn_units=census['units'], kd_total=int(sum(census['kdims'])),
                vd_total=int(sum(census['vdims'])), head_candidates=len(cand_ids), generic_rows=int(generic.sum()),
                metadata={p.key: p.value for p in m.metadata_props})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    print(json.dumps(export(a.npz, a.out)))


if __name__ == '__main__':
    main()
