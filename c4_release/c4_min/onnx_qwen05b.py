"""ONNX export of llmvm-qwen2.5-0.5b (stock Qwen2 shape) and an onnxruntime runner.
*[draft — AI-written, pending review]*  (docs/ONNX_05B.md)

Export: the sparse package export (.sparse.npz) is written as a DENSE ONNX graph with external data,
one tensor at a time (peak RAM = one dense tensor, the 545 MB embedding), so the 494M-parameter
model is never held dense in memory during export.  Standard ONNX operators only (opset 18): Gather,
MatMul, Gemm, Add, Mul, Div, Sqrt, ReduceMean, Reshape, Transpose, Slice, Concat, Neg, Cast, Cos,
Sin, Sigmoid, Softmax, Where, Trilu, ConstantOfShape, Shape, ArgMax.  The graph is the stock
Qwen2ForCausalLM forward (eager attention arithmetic): RMSNorm, q/k/v projections with bias, RoPE
fl32(inv_freq * fl32(position)), grouped-query attention (14 query heads, 2 kv heads) with
scores (q k^T) * 1/8 and softmax, o_proj, SwiGLU MLP, final norm, tied LM head (Gemm transB on
the embedding), argmax.

KV-cache interface (as HF ONNX decoders with past): inputs `input_ids` [S], `position_ids` [S]
and, per layer L and kv group g, `past_k_L_g`, `past_v_L_g` [n_Lg, 64] (rotated keys / values of
the cached rows, each group its own length); outputs `next_ids` [S] (argmax per row) and
`present_k_L_g`, `present_v_L_g` [S, 64] (the new rows' rotated keys / values).  Every cached
row is older than every new row; new rows are causal among themselves.  The host keeps the
returned K/V and selects which rows stay cached (the v5 eviction policy of unbounded_qwen05b,
selection only); it computes no value.

    python -m c4_min.onnx_qwen05b export --npz V.sparse.npz --out /tmp/x/model.onnx
"""
from __future__ import annotations

import argparse
import hashlib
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


class _Writer:
    """initializers as external data, written one at a time (4096-aligned)"""

    def __init__(self, path):
        self.path = Path(path)
        self.f = open(path, 'wb')
        self.off = 0
        self.h = hashlib.sha256()

    def add(self, name, arr):
        from onnx import TensorProto, helper
        arr = np.ascontiguousarray(arr)
        pad = (-self.off) % 4096
        if pad:
            self.f.write(b'\0' * pad)
            self.off += pad
        b = arr.tobytes()
        self.f.write(b)
        self.h.update(name.encode() + b)
        t = TensorProto()
        t.name = name
        t.data_type = helper.np_dtype_to_tensor_dtype(arr.dtype)
        t.dims.extend(arr.shape)
        t.data_location = TensorProto.EXTERNAL
        for k, v in (('location', self.path.name), ('offset', str(self.off)), ('length', str(len(b)))):
            e = t.external_data.add()
            e.key, e.value = k, v
        self.off += len(b)
        return t


def export(npz, out, sparse=False, pos_mask=False):
    """sparse=True: every weight as a graph sparse_initializer (COO, linear int64 indices); no external data.
    pos_mask=True (the I/O builds, v5h/v5i): extra inputs `past_pos_L_g` int64 [n_Lg], the position of
    every cached row, and the attention mask is causal by POSITION, as unbounded_qwen05b.BoundedVM's:
    a cached row is visible iff its position <= the query's; a new row j is visible to new row i iff
    pos_j < pos_i, or pos_j == pos_i and j <= i.  Mid-run input rows are appended at positions behind
    the frames, so they see the program and the earlier input rows only.  With positions increasing
    along the rows (every non-I/O run) this is the plain causal mask."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    z = np.load(npz)
    meta = json.loads(bytes(z['meta']).decode())
    T = meta['tensors']
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    W = _Writer(out.with_suffix('.onnx.data'))
    inits, nodes = [], []

    def dense(name):
        m = T[name]
        a = np.zeros(int(np.prod(m['shape'])), np.float32)
        a[z[f"i{m['slot']}"]] = z[f"v{m['slot']}"]
        return a.reshape(m['shape'])

    sp_inits = []

    def init(name, arr):
        if sparse:
            arr = np.ascontiguousarray(arr)
            flat = arr.reshape(-1)
            nz = np.nonzero(flat)[0].astype(np.int64)
            vals = numpy_helper.from_array(flat[nz].astype(np.float32), name)
            idx = numpy_helper.from_array(nz, name + '_idx')
            sp_inits.append(helper.make_sparse_tensor(vals, idx, list(arr.shape)))
            return name
        inits.append(W.add(name, arr))
        return name

    def const(name, arr):
        inits.append(helper.make_tensor(name, helper.np_dtype_to_tensor_dtype(np.asarray(arr).dtype),
                                        np.asarray(arr).shape, np.asarray(arr).flatten().tolist()))
        return name

    cnt = [0]

    def N(op, ins, n_out=1, **kw):
        cnt[0] += 1
        outs = [f'{op.lower()}_{cnt[0]}_{i}' for i in range(n_out)]
        nodes.append(helper.make_node(op, ins, outs, **kw))
        return outs[0] if n_out == 1 else outs

    def named(op, ins, out_name, **kw):
        nodes.append(helper.make_node(op, ins, [out_name], **kw))
        return out_name

    eps = const('eps', np.array(EPS, np.float32))
    one = const('one', np.array(1.0, np.float32))
    scale = const('scale', np.array(HD ** -0.5, np.float32))
    ninf = const('ninf', np.array(-np.inf, np.float32))
    ax_last = const('ax_last', np.array([-1], np.int64))
    const('invf', inv_freq().reshape(1, HD // 2).astype(np.float32))
    shp_q = const('shp_q', np.array([0, NH, HD], np.int64))
    shp_kv = const('shp_kv', np.array([0, NKV, HD], np.int64))
    shp_o = const('shp_o', np.array([0, NH * HD], np.int64))
    s0 = const('s0', np.array([0], np.int64))
    s1 = const('s1', np.array([1], np.int64))
    s32 = const('s32', np.array([HD // 2], np.int64))
    s64 = const('s64', np.array([HD], np.int64))
    big = const('big', np.array([1 << 40], np.int64))

    def rms(x, w):
        var = N('ReduceMean', [N('Mul', [x, x]), ax_last], keepdims=1)
        inv = N('Div', [one, N('Sqrt', [N('Add', [var, eps])])])
        return N('Mul', [w, N('Mul', [x, inv])])

    emb = init('model.embed_tokens.weight', dense('model.embed_tokens.weight'))
    x = N('Gather', [emb, 'input_ids'], axis=0)                       # [S, D]
    # RoPE tables (HF Qwen2RotaryEmbedding, default): angle = fl32(inv_freq * fl32(position))
    posf = N('Cast', ['position_ids'], to=TensorProto.FLOAT)
    fr = N('Mul', [N('Unsqueeze', [posf, s1]), 'invf'])               # [S, 32]
    embp = N('Concat', [fr, fr], axis=-1)
    cos, sin = N('Cos', [embp]), N('Sin', [embp])                     # [S, 64]
    # causal block for the new rows [S, S] and the shape S
    S_ = N('Shape', ['input_ids'])
    SS = N('Concat', [S_, S_], axis=0)
    tri = N('Cast', [N('Trilu', [N('ConstantOfShape', [SS], value=helper.make_tensor('v1', TensorProto.FLOAT, [1], [1.0]))],
                         upper=0)], to=TensorProto.BOOL)
    if pos_mask:
        qcol = N('Unsqueeze', ['position_ids', s1])                   # [S, 1]
        prow = N('Unsqueeze', ['position_ids', s0])                   # [1, S]
        tri = N('Or', [N('Less', [prow, qcol]), N('And', [N('Equal', [prow, qcol]), tri])])

    def rope(t):                                                      # [H, S, 64]
        lo = N('Slice', [t, s0, s32, ax_last])
        hi = N('Slice', [t, s32, s64, ax_last])
        rot = N('Concat', [N('Neg', [hi]), lo], axis=-1)
        return N('Add', [N('Mul', [t, cos]), N('Mul', [rot, sin])])

    inputs = [helper.make_tensor_value_info('input_ids', TensorProto.INT64, ['S']),
              helper.make_tensor_value_info('position_ids', TensorProto.INT64, ['S'])]
    outputs = []
    for L in range(NL):
        p = f'model.layers.{L}.'
        h = rms(x, init(p + 'input_layernorm.weight', dense(p + 'input_layernorm.weight')))
        proj = {}
        for b in ('q', 'k', 'v'):
            w = init(p + f'self_attn.{b}_proj.weight.T', dense(p + f'self_attn.{b}_proj.weight').T)
            bias = init(p + f'self_attn.{b}_proj.bias', dense(p + f'self_attn.{b}_proj.bias'))
            proj[b] = N('Add', [N('MatMul', [h, w]), bias])
        q = rope(N('Transpose', [N('Reshape', [proj['q'], shp_q])], perm=[1, 0, 2]))   # [14,S,64]
        k = rope(N('Transpose', [N('Reshape', [proj['k'], shp_kv])], perm=[1, 0, 2]))  # [2,S,64]
        v = N('Transpose', [N('Reshape', [proj['v'], shp_kv])], perm=[1, 0, 2])
        heads = []
        for g in range(NKV):
            pk, pv = f'past_k_{L}_{g}', f'past_v_{L}_{g}'
            inputs += [helper.make_tensor_value_info(pk, TensorProto.FLOAT, [f'n{L}_{g}', HD]),
                       helper.make_tensor_value_info(pv, TensorProto.FLOAT, [f'n{L}_{g}', HD])]
            gi = const(f'g{L}_{g}', np.array([g], np.int64))
            kg = named('Squeeze', [N('Gather', [k, gi], axis=0), s0], f'present_k_{L}_{g}')
            vg = named('Squeeze', [N('Gather', [v, gi], axis=0), s0], f'present_v_{L}_{g}')
            outputs += [helper.make_tensor_value_info(f'present_k_{L}_{g}', TensorProto.FLOAT, ['S', HD]),
                        helper.make_tensor_value_info(f'present_v_{L}_{g}', TensorProto.FLOAT, ['S', HD])]
            Ka = N('Concat', [pk, kg], axis=0)                         # [T, 64]
            Va = N('Concat', [pv, vg], axis=0)
            qg = N('Slice', [q, const(f'qa{L}_{g}', np.array([g * GROUP], np.int64)),
                             const(f'qb{L}_{g}', np.array([(g + 1) * GROUP], np.int64)), s0])   # [7,S,64]
            sc = N('Mul', [N('MatMul', [qg, N('Transpose', [Ka], perm=[1, 0])]), scale])  # [7,S,T]
            if pos_mask:
                pp = f'past_pos_{L}_{g}'
                inputs.append(helper.make_tensor_value_info(pp, TensorProto.INT64, [f'n{L}_{g}']))
                ones = N('LessOrEqual', [N('Unsqueeze', [pp, s0]), qcol])   # [S, n]
            else:
                npast = N('Slice', [N('Shape', [pk]), s0, s1])
                ones = N('ConstantOfShape', [N('Concat', [S_, npast], axis=0)],
                         value=helper.make_tensor('vt', TensorProto.BOOL, [1], [True]))
            mask = N('Concat', [ones, tri], axis=1)                    # [S, T]
            w = N('Softmax', [N('Where', [mask, sc, ninf])], axis=-1)
            heads.append(N('MatMul', [w, Va]))                         # [7,S,64]
        a = N('Reshape', [N('Transpose', [N('Concat', heads, axis=0)], perm=[1, 0, 2]), shp_o])
        x = N('Add', [x, N('MatMul', [a, init(p + 'self_attn.o_proj.weight.T', dense(p + 'self_attn.o_proj.weight').T)])])
        h = rms(x, init(p + 'post_attention_layernorm.weight', dense(p + 'post_attention_layernorm.weight')))
        gt = N('MatMul', [h, init(p + 'mlp.gate_proj.weight.T', dense(p + 'mlp.gate_proj.weight').T)])
        up = N('MatMul', [h, init(p + 'mlp.up_proj.weight.T', dense(p + 'mlp.up_proj.weight').T)])
        act = N('Mul', [N('Mul', [gt, N('Sigmoid', [gt])]), up])
        x = N('Add', [x, N('MatMul', [act, init(p + 'mlp.down_proj.weight.T', dense(p + 'mlp.down_proj.weight').T)])])
    hf = rms(x, init('model.norm.weight', dense('model.norm.weight')))
    logits = N('Gemm', [hf, emb], transB=1)                           # tied LM head [S, VOCAB]
    named('ArgMax', [logits], 'next_ids', axis=1, keepdims=0)
    outputs = [helper.make_tensor_value_info('next_ids', TensorProto.INT64, ['S'])] + outputs
    W.f.close()
    g = helper.make_graph(nodes, 'llmvm_qwen05b', inputs, outputs, initializer=inits, sparse_initializer=sp_inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid('', 18)], producer_name='llmvm onnx_qwen05b')
    m.ir_version = 9
    onnx.save_model(m, str(out))
    ops = sorted({n.op_type for n in nodes})
    info = dict(npz=str(npz), state_dict_sha256=meta['state_dict_sha256'], onnx=str(out), pos_mask=pos_mask,
                onnx_bytes=out.stat().st_size, data_bytes=W.off, data_sha256_named=W.h.hexdigest(),
                nodes=len(nodes), ops=ops, initializers=len(inits),
                dense_params=int(sum(int(np.prod(t.dims)) for t in inits) + sum(int(np.prod(t.dims)) for t in sp_inits)),
                sparse_initializers=len(sp_inits), sparse_nnz=int(sum(len(t.values.float_data) or (len(t.values.raw_data) // 4) for t in sp_inits)))
    if sparse:
        os.remove(W.path)
    return info


# ----------------------------------------------------------------------------- runner
def session(path, threads=4):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = False
    so.add_session_config_entry('session.disable_prepacking', '1')
    return ort.InferenceSession(str(path), so, providers=['CPUExecutionProvider'])


def make_bounded(sess, A, evict=True, **kw):
    """unbounded_qwen05b.BoundedVM with the forward done by onnxruntime (the host keeps the
    returned K/V rows and applies the same selection policy)."""
    import torch
    from . import unbounded_qwen05b as UB

    ins = {i.name: i for i in sess.get_inputs()}
    c4form = 'tokens' in ins          # c4_min/onnx_c4/export_qwen05b.py (rank-2 form, kd/vd-compacted cache)
    if c4form:
        n_tok, n_pos, n_next = 'tokens', 'positions', 'next'
        nk = lambda L, g: f'pk{2 * L + g}'
        nv = lambda L, g: f'pv{2 * L + g}'
        npp = lambda L, g: f'pp{2 * L + g}'
        ok_ = lambda L, g: f'ko{2 * L + g}'
        ov_ = lambda L, g: f'vo{2 * L + g}'
        width = lambda name: int(ins[name].shape[1])
    else:
        n_tok, n_pos, n_next = 'input_ids', 'position_ids', 'next_ids'
        nk = lambda L, g: f'past_k_{L}_{g}'
        nv = lambda L, g: f'past_v_{L}_{g}'
        npp = lambda L, g: f'past_pos_{L}_{g}'
        ok_ = lambda L, g: f'present_k_{L}_{g}'
        ov_ = lambda L, g: f'present_v_{L}_{g}'
        width = lambda name: HD

    class _VM:
        device, dtype = 'cpu', torch.float32
        layers = [dict(kd=[np.arange(width(nk(L, g))) for g in range(NKV)],
                       vd=[np.arange(width(nv(L, g))) for g in range(NKV)]) for L in range(NL)]

    pos_inputs = npp(0, 0) in ins

    class OrtBounded(UB.BoundedVM):
        def _prefill(self, prompt):
            """prefill_rows > 0 (and no chunked-prefill policy, no jump): the prompt goes through the graph in
            pieces of prefill_rows rows with NO eviction between them.  Attention is causal, so this is the
            same computation as one forward of the whole prompt (row for row; only the [heads, S, T] score
            tensors are smaller: a 5,550-row prompt in one call needs several GB)."""
            pr = getattr(self, 'prefill_rows', 0)
            if not pr or getattr(self, 'prefill_chunk', 0) or self.jump or len(prompt) <= pr:
                return super()._prefill(prompt)
            out = None
            for s0 in range(0, len(prompt), pr):
                out = self.forward(prompt[s0:s0 + pr])
            return [out]

        def reset(self, prompt, code):
            super().reset(prompt, code)
            self.caches = [[UB.GroupCache(width(nk(L, g)), width(nv(L, g)), 'cpu', torch.float32) for g in range(NKV)]
                           for L in range(NL)]
            self.ort_calls = 0

        @torch.no_grad()
        def forward(self, ids, all_positions=False):
            t0 = len(self.tokens)
            S = len(ids)
            rows = np.arange(t0, t0 + S)
            if self.pending_pos is not None:
                abspos = list(self.pending_pos)
            else:
                abspos = [self.position(int(t)) + self.base for t in rows]
            self.row_pos.extend(abspos)
            if self.pending_pos is None:
                self.gen_hi = max(abspos)
            pos = np.asarray([p - self.base for p in abspos], np.int64)
            if c4form:      # the c4-form mask is position-only: new rows must be in strictly increasing position order
                assert S == 1 or bool(np.all(np.diff(pos) > 0)), 'c4-form graph: chunk positions not increasing'
            feed = {n_tok: np.asarray(ids, np.int64), n_pos: pos}
            rp = np.asarray(self.row_pos, dtype=np.int64)
            for L in range(NL):
                for g in range(NKV):
                    c = self.caches[L][g]
                    if c.n and S > 1 and not pos_inputs:
                        assert rp[c.rows[:c.n]].max() < pos.min() + self.base, 'cached row not older than the new rows'
                    feed[nk(L, g)] = c.K[:c.n].numpy()
                    feed[nv(L, g)] = c.V[:c.n].numpy()
                    if pos_inputs:          # cached rows' positions (same origin as position_ids)
                        feed[npp(L, g)] = rp[c.rows[:c.n]] - self.base
            names = [n_next] + [f(L, g) for L in range(NL) for g in range(NKV) for f in (ok_, ov_)]
            res = dict(zip(names, sess.run(names, feed)))
            self.ort_calls += 1
            for L in range(NL):
                for g in range(NKV):
                    self.caches[L][g].append(torch.from_numpy(res[ok_(L, g)]), torch.from_numpy(res[ov_(L, g)]), rows)
            self.tokens.extend(int(i) for i in ids)
            am = res[n_next].tolist()
            return am if all_positions else am[-1]

    return OrtBounded(_VM(), A, evict=evict, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['export'])
    ap.add_argument('--npz', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--sparse', action='store_true')
    ap.add_argument('--pos-mask', action='store_true', help='position-causal mask with past_pos inputs (I/O builds)')
    a = ap.parse_args()
    print(json.dumps(export(a.npz, a.out, a.sparse, a.pos_mask)))


if __name__ == '__main__':
    main()
