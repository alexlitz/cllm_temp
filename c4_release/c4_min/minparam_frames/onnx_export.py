"""ONNX export of a frame network (dense evaluator semantics) + onnxruntime corpus check.
*[draft — AI-written, pending review]*  docs/FRAMES_E1M1_MOE.md section "ONNX".

The graph is the network itself, written with standard ONNX operators only (Gather, MatMul, Add,
Sub, Mul, Div, Relu, Sigmoid, Exp, ReduceMax, ReduceSum, Max, Min, Mod, Cast, Where, ArgMax; MoE
builds add Equal for the step-row test of the top-1 router):

  inputs  tokens int64 [N] (local ids), positions int64 [N] (row indices; unbounded builds use
          pos mod pos_mod for the positional lane and exact integer distances clipped per head)
  outputs logits [N, |out_ids|] (network dtype), next int64 [N] (argmax local id per row)

Every row attends causally (by position) to every row of the input with the head's softmax1 and
ALiBi bias -- the DENSE evaluator of core.Runner (no support index, no eviction; equal to the fast
evaluator, which the existing gates check).  FFN sublayers evaluate every unit on every row (dense
semantics): relu, lin, round R(z) = (z + C) - C, swiglu silu(g) * u, and the sink units
exp(-m) / (exp(-m) + sum exp(l - m)).  onnxruntime runs with graph optimisations DISABLED, so
(z + C) - C is not folded and no op is fused.

Gate: for corpus programs, the reference token stream is fed teacher-forced in one run; the
network's argmax at every emitted position must equal the next reference token.  (If every
teacher-forced argmax equals the reference, greedy autoregressive decoding produces exactly the
reference stream: each decoding step sees the same prefix.)

    python -m c4_min.minparam_frames.onnx_export --kind fp64 --variant doom --every 40 --out analysis/frames_e1m1/onnx/doom_fp64.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("LLMVM_SIGNED_DIVMOD") != "1":
    os.environ["LLMVM_SIGNED_DIVMOD"] = "1"
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "2")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402


def export(net, path, kv=False, moe=True, route_mutant=False):
    """kv=True: streaming export.  Extra inputs per head i (global order): pp{i} int64 [P_i] (cached
    row positions), pk{i} [P_i, dk], pv{i} [P_i, dv] (cached keys/values, as this graph emitted them);
    extra outputs ko{i}, vo{i}: the chunk's own keys/values.  The chunk's rows attend causally to the
    cached rows and to each other; the host only chooses WHICH earlier rows stay cached.

    MoE builds (moe.moe_spec; the compiled layer carries "route"): with moe=True every MoE layer is
    exported with its top-1 routing IN THE GRAPH: router MatMul + Add on the residual, ArgMax,
    Gather of the routed expert's unit mask, Where(mask, h, 0).  moe=False exports every cell
    ungated (= the non-MoE network).  route_mutant=True is the negative control: the router's
    choice is rotated by one expert on step rows (must give token mismatches)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    dt = net.spec.dtype
    T = TensorProto.DOUBLE if dt == np.float64 else TensorProto.FLOAT
    nodes, inits = [], []
    cnt = [0]

    def name(b):
        cnt[0] += 1
        return f"{b}_{cnt[0]}"

    def const(a, b="c"):
        n = name(b)
        inits.append(numpy_helper.from_array(np.asarray(a), n))
        return n

    def op(t, ins, b=None, **kw):
        o = name(b or t)
        nodes.append(helper.make_node(t, ins, [o], **kw))
        return o

    # embedding + positional lane
    x = op("Gather", [const(net.E.astype(dt), "E"), "tokens"], axis=0)
    pos = "positions"
    if net.pos is not None:
        pl = pos if not net.pos_mod else op("Mod", [pos, const(np.int64(net.pos_mod))])
        plf = op("Cast", [pl], to=T)
        onehot = np.zeros((1, net.D), dt); onehot[0, net.pos] = 1
        x = op("Add", [x, op("Mul", [op("Unsqueeze", [plf, const(np.array([1], np.int64))]),
                                      const(onehot)])])
    # pairwise distance d[q, k] = pos_q - pos_k (int64), causal mask k <= q
    pq = op("Unsqueeze", [pos, const(np.array([1], np.int64))])
    pk = op("Unsqueeze", [pos, const(np.array([0], np.int64))])
    dist = op("Sub", [pq, pk])
    causal = op("GreaterOrEqual", [dist, const(np.int64(0))])
    kv_in, kv_out = [], []
    hid = [0]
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
        den = op("Add", [op("Exp", [op("Neg", [m])]), op("ReduceSum", [e, const(np.array([axis], np.int64))], keepdims=1)])
        return e, den, m

    C = const(np.array(net.spec.round_c, dt))
    C32 = const(np.array(net.C32, np.float32)) if getattr(net, "plan", None) else None

    step_idx = net.spec.lanes.get(net.spec.step_lane) if net.spec.step_lane else None  # ROLE_END_0
    n_moe = [0]

    def route_of(R, x):
        """MoE layer: the routed expert per row, int64 [N].  e = ArgMax(x Wr^T + br) on step rows
        (IS_STEP lane != 0); rows that are not step rows get the extra index len(experts), whose
        mask row is all-true (core.Runner evaluates every unit on them)."""
        n_moe[0] += 1
        rl = op("Add", [op("MatMul", [x, const(np.ascontiguousarray(R["Wr"].T.astype(dt)), "Wr")]),
                        const(R["br"].astype(dt), "br")])
        e = op("ArgMax", [rl], "route", axis=1, keepdims=0)
        st = op("Gather", [x, const(np.int64(step_idx))], axis=1)
        if route_mutant:
            e = op("Mod", [op("Add", [e, const(np.int64(1))]), const(np.int64(len(R["experts"])))])
        return op("Where", [op("Equal", [st, zero]), const(np.int64(len(R["experts"]))), e], "route")

    def ffn_pack(L, x, pdt, Cc, gate=None):
        """Wout @ h of one FFN pack on x (tensor of dtype pdt; weights cast to pdt); None if empty.
        gate = (route tensor, masks [routes, H] bool): top-1 MoE gate -- h of the units outside the
        routed expert is replaced by 0 (Where), as core.Runner(moe="routed") does."""
        if L["H"] == 0:
            return None
        cst = lambda a, b="c": const(np.ascontiguousarray(np.asarray(a).astype(pdt)), b)
        pre = op("Add", [op("MatMul", [x, cst(L["Win"].T)]), cst(L["b"])])
        parts = []           # (index array, tensor [N, k])
        for kname in ("relu", "lin", "rnd"):
            idx = L[kname]
            if not len(idx):
                continue
            g = op("Gather", [pre, const(np.asarray(idx, np.int64))], axis=1)
            if kname == "relu":
                g = op("Relu", [g])
            elif kname == "rnd":
                g = op("Sub", [op("Add", [g, Cc]), Cc])
            parts.append((idx, g))
        if len(L["sw"]):
            gg = op("Add", [op("MatMul", [x, cst(L["Wg"].T)]), cst(L["bg"])])
            u = op("Gather", [pre, const(np.asarray(L["sw"], np.int64))], axis=1)
            silu = op("Mul", [gg, op("Sigmoid", [gg])])
            parts.append((L["sw"], op("Mul", [silu, u])))
        for (i, Ks, kbs) in L["sinks"]:
            lg = op("Add", [op("MatMul", [x, cst(Ks.T)]), cst(kbs)])
            e, den, m = softmax1(lg, 1)
            parts.append((np.array([i]), op("Div", [op("Exp", [op("Neg", [m])]), den])))
        # h columns in unit order, then Wout
        order = np.concatenate([np.asarray(p[0], np.int64) for p in parts])
        hcat = op("Concat", [p[1] for p in parts], axis=1) if len(parts) > 1 else parts[0][1]
        if gate is not None:
            route, masks = gate
            mk = np.concatenate([np.asarray(masks, bool)[:, order],
                                 np.ones((1, len(order)), bool)])
            keep = op("Gather", [const(mk, "moe_mask"), route], axis=0)
            hcat = op("Where", [keep, hcat, const(np.array(0.0, pdt))])
        Wout = L["Wout"][:, order]
        return op("MatMul", [hcat, cst(Wout.T)])

    for kind, layer in net.layers:
        if kind == "attn":
            if not layer["heads"]:
                continue
            delta = None
            for hd in layer["heads"]:
                q = op("Add", [op("MatMul", [x, const(np.ascontiguousarray(hd["Q"].T))]), const(hd["qb"])])
                k = op("Add", [op("MatMul", [x, const(np.ascontiguousarray(hd["K"].T))]), const(hd["kb"])])
                v = op("MatMul", [x, const(np.ascontiguousarray(hd["V"].T))])
                if kv:
                    i = hid[0]
                    hid[0] += 1
                    dk, dv = hd["K"].shape[0], hd["V"].shape[0]
                    kv_in += [helper.make_tensor_value_info(f"pp{i}", TensorProto.INT64, [f"P{i}"]),
                              helper.make_tensor_value_info(f"pk{i}", T, [f"P{i}", dk]),
                              helper.make_tensor_value_info(f"pv{i}", T, [f"P{i}", dv])]
                    nodes.append(helper.make_node("Identity", [k], [f"ko{i}"]))
                    nodes.append(helper.make_node("Identity", [v], [f"vo{i}"]))
                    kv_out += [helper.make_tensor_value_info(f"ko{i}", T, ["N", dk]),
                               helper.make_tensor_value_info(f"vo{i}", T, ["N", dv])]
                    k = op("Concat", [f"pk{i}", k], axis=0)
                    v = op("Concat", [f"pv{i}", v], axis=0)
                    pkk = op("Unsqueeze", [op("Concat", [f"pp{i}", pos], axis=0),
                                           const(np.array([0], np.int64))])
                    dh = op("Sub", [pq, pkk])
                    caus_h = op("GreaterOrEqual", [dh, const(np.int64(0))])
                    dcap = hd["h"].dcap
                    dfh = op("Cast", [dh if not dcap else op("Min", [dh, const(np.int64(dcap))])], to=T)
                else:
                    caus_h, dfh = causal, distf(hd["h"].dcap)
                s = op("MatMul", [q, op("Transpose", [k], perm=[1, 0])])
                s = op("Sub", [s, op("Mul", [const(np.array(hd["rho"], dt)), dfh])])
                s = op("Where", [caus_h, s, neg_inf])
                e, den, _ = softmax1(s, 1)
                w = op("Div", [e, den])
                out = op("MatMul", [w, v])
                d = op("MatMul", [out, const(np.ascontiguousarray(hd["O"].T))])
                delta = d if delta is None else op("Add", [delta, d])
            x = op("Add", [x, delta])
        elif "p64" in layer:
            # mixed-precision plan (core.Compiled(plan=...)): the fp64 cells on x; the fp32 cells on
            # Cast(x -> FLOAT) with FLOAT weights and the fp32 round constant, their FLOAT output
            # Cast back to DOUBLE; x = (x + d64) + d32 (core.Runner's order)
            R = layer.get("route") if moe else None
            route = route_of(R, x) if R else None      # router on the DOUBLE residual
            d64 = ffn_pack(layer["p64"]["all"], x, dt, C, (route, R["masks_p64"]) if R else None)
            x32 = op("Cast", [x], to=TensorProto.FLOAT) if layer["p32"]["all"]["H"] else None
            d32 = ffn_pack(layer["p32"]["all"], x32, np.float32, C32,
                           (route, R["masks_p32"]) if R else None) if x32 else None
            if d64 is not None:
                x = op("Add", [x, d64])
            if d32 is not None:
                x = op("Add", [x, op("Cast", [d32], to=T)])
        else:
            R = layer.get("route") if moe else None
            d = ffn_pack(layer["all"], x, dt, C, (route_of(R, x), R["masks"]) if R else None)
            if d is None:
                continue
            x = op("Add", [x, d])
    logits = op("Add", [op("MatMul", [x, const(np.ascontiguousarray(net.U.T))]), const(net.ub)], "logits")
    am = op("ArgMax", [logits], axis=1, keepdims=0)
    nxt = op("Gather", [const(np.asarray(net.out_ids, np.int64)), am], "next")
    nodes.append(helper.make_node("Identity", [logits], ["logits_out"]))
    nodes.append(helper.make_node("Identity", [nxt], ["next"]))
    g = helper.make_graph(nodes, "frame_network",
                          [helper.make_tensor_value_info("tokens", TensorProto.INT64, ["N"]),
                           helper.make_tensor_value_info("positions", TensorProto.INT64, ["N"])] + kv_in,
                          [helper.make_tensor_value_info("logits_out", T, ["N", len(net.out_ids)]),
                           helper.make_tensor_value_info("next", TensorProto.INT64, ["N"])] + kv_out,
                          inits)
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    ops = sorted({n.op_type for n in nodes})
    import hashlib
    return dict(nodes=len(nodes), initializers=len(inits), op_types=ops, opset=17, ir_version=8,
                moe_layers_in_graph=n_moe[0], kv_heads=hid[0],
                sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                bytes=os.path.getsize(path))


class StreamCaches:
    """Host side of the streaming export: per head, the cached rows the graph's next chunk may
    attend to.  SELECTION ONLY -- every key/value is the graph's own output (ko/vo).  The kept
    rows are the fast evaluator's (batch_u.EvictBatchRunner): support rows (flag lane == 1 in
    the head's key), minus rows evicted by the proven-exact (D) dominance and (Z) zero-word rules
    (batch_u.HC, evict.py, proofs/check_unbounded.py).  No caches are shared between heads."""

    def __init__(self, net):
        from c4_min.minparam_frames.batch_u import HC
        self.heads = [hd for kind, layer in net.layers if kind == "attn" for hd in layer["heads"]]
        dt = net.spec.dtype
        self.hc = [HC(hd["h"], hd["K"].shape[0], hd["V"].shape[0], dt, True) for hd in self.heads]
        self.dt = dt

    def feeds(self):
        out = {}
        for i, c in enumerate(self.hc):
            if c.cam:
                sl = [x for b in c.buckets.values() for x in b]
            else:
                sl = list(c.lst)
            sl = np.asarray(sorted(sl, key=lambda x: int(c.slab.rows[x])), np.int64)
            out[f"pp{i}"] = np.ascontiguousarray(c.slab.rows[sl])
            out[f"pk{i}"] = np.ascontiguousarray(c.slab.K[sl])
            out[f"pv{i}"] = np.ascontiguousarray(c.slab.V[sl])
        return out

    def insert(self, pos, kvs):
        for i, c in enumerate(self.hc):
            k, v = kvs[2 * i], kvs[2 * i + 1]
            fl = k[:, self.heads[i]["h"].flag_dim]
            sup = np.nonzero(fl != 0)[0]
            if len(sup):
                if not np.all(fl[sup] == 1):
                    raise AssertionError(f"head {i}: support flag != 1")
                c.insert(pos[sup], k[sup], v[sup])
            log = []
            c.evict_pending(log)
            for _, _, _, slot in log:
                c.slab.free.append(slot)
            c.recent = []

    def rows(self):
        return sum(c.n for c in self.hc)


def stream_run(sess, net, seq, n_prompt, start_pos, chunk):
    """Teacher-forced streaming run of seq[:-1]; returns the argmax ids for rows n_prompt-1..."""
    C = StreamCaches(net)
    nh = len(C.hc)
    outs = ["next"] + [f"{t}{i}" for i in range(nh) for t in ("ko", "vo")]
    feed_toks = np.asarray(seq[:-1], np.int64)
    got, peak = [], 0
    for a in range(0, len(feed_toks), chunk):
        tk = feed_toks[a:a + chunk]
        pos = np.arange(start_pos + a, start_pos + a + len(tk), dtype=np.int64)
        r = sess.run(outs, {"tokens": tk, "positions": pos, **C.feeds()})
        got.append(r[0])
        C.insert(pos, r[1:])
        peak = max(peak, C.rows())
    return np.concatenate(got)[n_prompt - 1:], peak


def graph_dtypes(path):
    """element types present in the saved graph: initializers by dtype (count, elements) and the
    Cast targets (what actually runs in which precision)"""
    import onnx
    from onnx import TensorProto
    m = onnx.load(str(path))
    out = {}
    for t in m.graph.initializer:
        k = TensorProto.DataType.Name(t.data_type)
        c = out.setdefault(k, [0, 0])
        c[0] += 1
        c[1] += int(np.prod(t.dims)) if len(t.dims) else 1
    casts = {}
    for n in m.graph.node:
        if n.op_type == "Cast":
            to = TensorProto.DataType.Name([a for a in n.attribute if a.name == "to"][0].i)
            casts[to] = casts.get(to, 0) + 1
    return dict(initializers=out, cast_to=casts)


def session(path, threads=2):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("fp64", "fp32", "mixed", "mixed-plan"), default="fp64")
    ap.add_argument("--variant", choices=("doom", "base", "doom-moe"), default="doom")
    ap.add_argument("--no-moe-routing", action="store_true",
                    help="doom-moe: export every cell ungated (no router in the graph)")
    ap.add_argument("--route-mutant", action="store_true",
                    help="negative control: router choice rotated by one expert; mismatches expected")
    ap.add_argument("--corpus", default="1096")
    ap.add_argument("--every", type=int, default=40, help="corpus sample: every k-th program")
    ap.add_argument("--max-tokens", type=int, default=6000, help="skip longer streams (dense N^2)")
    ap.add_argument("--start-pos", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stream", action="store_true",
                    help="KV-cache streaming export (StreamCaches): memory bounded by the kept cache")
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--min-tokens", type=int, default=0, help="only streams longer than this")
    a = ap.parse_args()
    from c4_min.minparam_frames import codec as C, run as RR, validate_corpus as VC
    from c4_min.minparam_frames.batch_u_check import get
    spec, net = get(a.kind, a.variant)
    t0 = time.time()
    if a.model is None:
        a.model = Path(f"/tmp/frame_net_{a.kind}_{a.variant}_{os.getpid()}.onnx")
    info = export(net, a.model, kv=a.stream, moe=not a.no_moe_routing, route_mutant=a.route_mutant)
    if a.variant == "doom-moe" and not a.no_moe_routing:
        assert info["moe_layers_in_graph"] == len(spec.moe["routers"]) > 0, info["moe_layers_in_graph"]
    info["export_s"] = round(time.time() - t0, 1)
    info["dtypes_in_graph"] = graph_dtypes(a.model)
    sess = session(a.model)
    fetch24 = a.variant in ("doom", "doom-moe")
    rows, n_pass, n_bad, n_skip, toks = {}, 0, 0, 0, 0
    part = a.out.with_suffix(".partial.json")       # resume: finished programs of an interrupted run
    done = {}
    if part.exists():
        pj = json.loads(part.read_text())
        if pj.get("sha256") == info["sha256"] and pj.get("args") == [a.stream, a.chunk, a.start_pos]:
            done = pj["rows"]
    si, sn = map(int, a.shard.split("/"))
    t_part = time.time()
    for k, (pid, desc, exp, code, reasons) in enumerate(VC.programs(a.corpus)):
        if k % a.every or (k // a.every) % sn != si or code is None or reasons:
            continue
        ref, want = RR.reference_tokens(code)
        if ref["status"] != "halted":
            continue
        prompt = [t - C.VBASE for t in C.build_prompt(code, fetch24=fetch24)]
        want = [t - C.VBASE for t in want]
        seq = prompt + want
        if len(seq) <= a.min_tokens:
            continue
        if len(seq) > a.max_tokens:
            n_skip += 1
            rows[str(pid)] = dict(verdict="skipped_long", tokens=len(seq))
            continue
        if str(pid) in done and done[str(pid)]["tokens"] == len(want):
            rows[str(pid)] = done[str(pid)]
            ok = rows[str(pid)]["verdict"] == "pass"
            n_pass += ok
            n_bad += not ok
            toks += len(want)
            continue
        t1 = time.time()
        peak = None
        if a.stream:
            got, peak = stream_run(sess, net, seq, len(prompt), a.start_pos, a.chunk)
        else:
            nxt = sess.run(["next"], {"tokens": np.asarray(seq[:-1], np.int64),
                                      "positions": np.arange(a.start_pos, a.start_pos + len(seq) - 1,
                                                             dtype=np.int64)})[0]
            got = nxt[len(prompt) - 1:]
        bad = next((i for i, (g, w) in enumerate(zip(got.tolist(), want)) if g != w), None)
        ok = bad is None
        n_pass += ok
        n_bad += not ok
        toks += len(want)
        rows[str(pid)] = dict(verdict="pass" if ok else "token_mismatch", first_bad=bad,
                              tokens=len(want), s=round(time.time() - t1, 2),
                              **({"peak_cache_rows": int(peak)} if peak is not None else {}))
        print(pid, rows[str(pid)], flush=True)
        if time.time() - t_part > 60:
            t_part = time.time()
            part.parent.mkdir(parents=True, exist_ok=True)
            tmp = part.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(sha256=info["sha256"], args=[a.stream, a.chunk, a.start_pos],
                                           rows={k: v for k, v in rows.items() if v["verdict"] != "skipped_long"})))
            os.replace(tmp, part)
    rep = dict(kind=a.kind, variant=a.variant, fingerprint=spec.fingerprint()[:16], export=info,
               start_pos=a.start_pos, corpus=a.corpus, every=a.every, passed=n_pass, failed=n_bad,
               skipped_long=n_skip, tokens_checked=toks, rows=rows, stream=a.stream, chunk=a.chunk,
               min_tokens=a.min_tokens, shard=a.shard, moe_routing_in_graph=info["moe_layers_in_graph"],
               route_mutant=a.route_mutant, resumed_rows=len(done),
               onnxruntime=__import__("onnxruntime").__version__, optimisation="ORT_DISABLE_ALL")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1))
    if part.exists():
        part.unlink()
    line = (f"ONNX {a.variant} {a.kind} {spec.fingerprint()[:8]}: corpus {a.corpus} every {a.every}th shard {a.shard}: "
            f"{n_pass}/{n_pass + n_bad} programs every emitted token == reference in onnxruntime "
            f"({toks} tokens; {n_skip} longer than {a.max_tokens} skipped"
            + (f"; only streams longer than {a.min_tokens}" if a.min_tokens else "")
            + (f"; streaming KV export, chunk {a.chunk}, host keeps support rows minus proven-exact"
               f" evictions" if a.stream else "")
            + (f"; top-1 MoE routing in the graph, {info['moe_layers_in_graph']} MoE layers"
               if info["moe_layers_in_graph"] else "")
            + ("; ROUTE MUTANT (negative control)" if a.route_mutant else "")
            + f"; opset {info['opset']}, {info['bytes']} bytes, graph sha256 {info['sha256'][:16]})")
    print(("PROOF_RESULT: PROVEN " if n_bad == 0 and n_pass else "PROOF_RESULT: REFUTED ") + line)
    return 0 if n_bad == 0 and n_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
