"""KV-cache step graph of a frame network in standard ONNX, for runtimes that decode one token at a
time (the C4-C runtime c4_min/onnx_c4/c4onnx.c and onnxruntime).
*[draft — AI-written, pending review]*  docs/CHECKLIST_ONNX_BUNDLER_QUINE.md.

Same network and the same operators as onnx_export.export (the dense evaluator: every row attends
causally to every cached row with softmax1 + clipped ALiBi; every FFN unit on every row), written as
the usual LLM "past / present" step graph:

  inputs   tokens int64 [n], positions int64 [n], past_pos int64 [P],
           past_k_<h> [P, dk_h], past_v_<h> [P, dv_h]   for every head h (network dtype)
  outputs  next int64 [n] (argmax token, local id), logits [n, |out_ids|],
           present_pos [P + n], present_k_<h> [P + n, dk_h], present_v_<h> [P + n, dv_h]

New op types against onnx_export: none (Concat on axis 0 is used for the caches).  With P = 0 and
n = the whole stream the graph computes exactly onnx_export's graph.

sparse=True stores every rank-2 float initializer whose density is below 1/2 as a standard ONNX
`sparse_initializer` (SparseTensorProto: values [nnz] + linear int64 indices [nnz] + dims).  The
graph and its nodes are unchanged; onnxruntime densifies sparse initializers at load.  This is what
makes the file small (the frame networks are >99.8% zeros).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def export_step(net, path, sparse=True, density=0.5):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    dt = net.spec.dtype
    T = TensorProto.DOUBLE if dt == np.float64 else TensorProto.FLOAT
    nodes, inits, sinits = [], [], []
    cnt = [0]
    head_io = []                 # (name, dk, dv)

    def name(b):
        cnt[0] += 1
        return f"{b}_{cnt[0]}"

    def const(a, b="c"):
        n = name(b)
        a = np.asarray(a)
        if (sparse and a.ndim == 2 and a.dtype.kind == "f" and a.size
                and np.count_nonzero(a) < density * a.size):
            flat = a.reshape(-1)
            idx = np.flatnonzero(flat).astype(np.int64)
            vals = numpy_helper.from_array(flat[idx].astype(a.dtype), n)
            ind = numpy_helper.from_array(idx, n + "_i")
            sinits.append(helper.make_sparse_tensor(vals, ind, list(a.shape)))
        else:
            inits.append(numpy_helper.from_array(a, n))
        return n

    def op(t, ins, b=None, **kw):
        o = name(b or t)
        nodes.append(helper.make_node(t, ins, [o], **kw))
        return o

    x = op("Gather", [const(net.E.astype(dt), "E"), "tokens"], axis=0)
    pos = "positions"
    if net.pos is not None:
        pl = pos if not net.pos_mod else op("Mod", [pos, const(np.int64(net.pos_mod))])
        plf = op("Cast", [pl], to=T)
        onehot = np.zeros((1, net.D), dt); onehot[0, net.pos] = 1
        x = op("Add", [x, op("Mul", [op("Unsqueeze", [plf, const(np.array([1], np.int64))]),
                                      const(onehot)])])
    allpos = op("Concat", ["past_pos", pos], axis=0)
    nodes.append(helper.make_node("Identity", [allpos], ["present_pos"]))
    pq = op("Unsqueeze", [pos, const(np.array([1], np.int64))])
    pk = op("Unsqueeze", [allpos, const(np.array([0], np.int64))])
    dist = op("Sub", [pq, pk])                       # [n, P+n]
    causal = op("GreaterOrEqual", [dist, const(np.int64(0))])
    neg_inf = const(np.array(-np.inf, dt))
    zero = const(np.array(0.0, dt))
    distf_cache = {}

    def distf(dcap):
        if dcap not in distf_cache:
            d = dist if not dcap else op("Min", [dist, const(np.int64(dcap))])
            distf_cache[dcap] = op("Cast", [d], to=T)
        return distf_cache[dcap]

    def softmax1(logits, axis):
        m = op("Max", [op("ReduceMax", [logits], axes=[axis], keepdims=1), zero])
        e = op("Exp", [op("Sub", [logits, m])])
        den = op("Add", [op("Exp", [op("Neg", [m])]),
                         op("ReduceSum", [e, const(np.array([axis], np.int64))], keepdims=1)])
        return e, den, m

    C = const(np.array(net.spec.round_c, dt))
    hn = 0
    for kind, layer in net.layers:
        if kind == "attn":
            if not layer["heads"]:
                continue
            delta = None
            for hd in layer["heads"]:
                hname = f"h{hn}"
                hn += 1
                dk, dv = hd["K"].shape[0], hd["V"].shape[0]
                head_io.append((hname, dk, dv))
                q = op("Add", [op("MatMul", [x, const(np.ascontiguousarray(hd["Q"].T))]), const(hd["qb"])])
                k = op("Add", [op("MatMul", [x, const(np.ascontiguousarray(hd["K"].T))]), const(hd["kb"])])
                v = op("MatMul", [x, const(np.ascontiguousarray(hd["V"].T))])
                K = op("Concat", [f"past_k_{hname}", k], axis=0)
                V = op("Concat", [f"past_v_{hname}", v], axis=0)
                nodes.append(helper.make_node("Identity", [K], [f"present_k_{hname}"]))
                nodes.append(helper.make_node("Identity", [V], [f"present_v_{hname}"]))
                s = op("MatMul", [q, op("Transpose", [K], perm=[1, 0])])
                s = op("Sub", [s, op("Mul", [const(np.array(hd["rho"], dt)), distf(hd["h"].dcap)])])
                s = op("Where", [causal, s, neg_inf])
                e, den, _ = softmax1(s, 1)
                w = op("Div", [e, den])
                out = op("MatMul", [w, V])
                d = op("MatMul", [out, const(np.ascontiguousarray(hd["O"].T))])
                delta = d if delta is None else op("Add", [delta, d])
            x = op("Add", [x, delta])
        else:
            L = layer["all"]
            if L["H"] == 0:
                continue
            pre = op("Add", [op("MatMul", [x, const(np.ascontiguousarray(L["Win"].T))]), const(L["b"])])
            parts = []
            for kname in ("relu", "lin", "rnd"):
                idx = L[kname]
                if not len(idx):
                    continue
                g = op("Gather", [pre, const(np.asarray(idx, np.int64))], axis=1)
                if kname == "relu":
                    g = op("Relu", [g])
                elif kname == "rnd":
                    g = op("Sub", [op("Add", [g, C]), C])
                parts.append((idx, g))
            if len(L["sw"]):
                gg = op("Add", [op("MatMul", [x, const(np.ascontiguousarray(L["Wg"].T))]), const(L["bg"])])
                u = op("Gather", [pre, const(np.asarray(L["sw"], np.int64))], axis=1)
                silu = op("Mul", [gg, op("Sigmoid", [gg])])
                parts.append((L["sw"], op("Mul", [silu, u])))
            for (i, Ks, kbs) in L["sinks"]:
                lg = op("Add", [op("MatMul", [x, const(np.ascontiguousarray(Ks.T))]), const(kbs)])
                e, den, m = softmax1(lg, 1)
                parts.append((np.array([i]), op("Div", [op("Exp", [op("Neg", [m])]), den])))
            order = np.concatenate([np.asarray(p[0], np.int64) for p in parts])
            hcat = op("Concat", [p[1] for p in parts], axis=1) if len(parts) > 1 else parts[0][1]
            Wout = L["Wout"][:, order]
            x = op("Add", [x, op("MatMul", [hcat, const(np.ascontiguousarray(Wout.T))])])
    logits = op("Add", [op("MatMul", [x, const(np.ascontiguousarray(net.U.T))]), const(net.ub)], "logits")
    am = op("ArgMax", [logits], axis=1, keepdims=0)
    nxt = op("Gather", [const(np.asarray(net.out_ids, np.int64)), am], "next")
    nodes.append(helper.make_node("Identity", [logits], ["logits_out"]))
    nodes.append(helper.make_node("Identity", [nxt], ["next"]))
    ins = [helper.make_tensor_value_info("tokens", TensorProto.INT64, ["N"]),
           helper.make_tensor_value_info("positions", TensorProto.INT64, ["N"]),
           helper.make_tensor_value_info("past_pos", TensorProto.INT64, ["P"])]
    outs = [helper.make_tensor_value_info("next", TensorProto.INT64, ["N"]),
            helper.make_tensor_value_info("logits_out", T, ["N", len(net.out_ids)]),
            helper.make_tensor_value_info("present_pos", TensorProto.INT64, ["PN"])]
    for hname, dk, dv in head_io:
        ins.append(helper.make_tensor_value_info(f"past_k_{hname}", T, ["P", dk]))
        ins.append(helper.make_tensor_value_info(f"past_v_{hname}", T, ["P", dv]))
        outs.append(helper.make_tensor_value_info(f"present_k_{hname}", T, ["PN", dk]))
        outs.append(helper.make_tensor_value_info(f"present_v_{hname}", T, ["PN", dv]))
    g = helper.make_graph(nodes, "frame_network_step", ins, outs, inits, sparse_initializer=sinits)
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return dict(nodes=len(nodes), initializers=len(inits), sparse_initializers=len(sinits),
                heads=len(head_io), op_types=sorted({n.op_type for n in nodes}),
                bytes=os.path.getsize(path), dtype=str(np.dtype(dt)))


class OrtStepper:
    """Greedy decoding with the step graph in onnxruntime (graph optimisations disabled)."""

    def __init__(self, path, threads=2):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.ins = [i for i in self.s.get_inputs()]
        self.outs = [o.name for o in self.s.get_outputs()]
        self.dt = np.float64 if "double" in self.ins[3].type else np.float32
        self.reset()

    def reset(self):
        self.past = {"past_pos": np.zeros((0,), np.int64)}
        for i in self.ins[3:]:
            self.past[i.name] = np.zeros((0, i.shape[1]), self.dt)
        self.n = 0

    def feed(self, toks):
        toks = np.asarray(toks, np.int64)
        pos = np.arange(self.n, self.n + len(toks), dtype=np.int64)
        res = dict(zip(self.outs, self.s.run(None, {"tokens": toks, "positions": pos, **self.past})))
        for k in list(self.past):
            self.past[k] = res["present" + k[4:]]
        self.n += len(toks)
        return res["next"]
