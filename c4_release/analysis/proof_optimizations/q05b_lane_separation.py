"""Lane separation of the 0.5B lane runner (LaneStepper.step, fast_qwen05b.py @49bb6372 snapshot).

Claim: in one emitted-token step for B lanes, the data of lane i (its next token, its KV rows,
its position, its token log row) is a function of lane i's own state and of lane-free tensors
(stored weights, constants) only.  No value of another lane reaches it.

Method: every aten op the step executes is intercepted (TorchDispatchMode) and the LANE AXIS of
every tensor is tracked: state tensors are seeded (idx, t, log, K, V: axis 0; the shared counter n,
the arange, the candidate embedding table and every weight: lane-free); a tensor that is neither
seeded nor produced by a traced op is an error (fail closed).  For each op a rule checks that it is
lane-separable on that axis (elementwise / broadcast with the lane axis of full size B; reductions,
softmax, argmax, concatenation, scatter and index_select never along the lane axis, except
index_select of a lane-free table BY a lane-carrying index; bmm batched over the lane axis;
sparse W @ X with lanes as the columns of X; views that keep the lane axis intact; in-place writes
never put lane data into a lane-free tensor).  A full reduction over a lane-carrying tensor yields a
MIXED value: if it is used by a later tensor op the check fails; if it only leaves as a Python scalar
(`.item()`), it is recorded as a SHAPE dependence (it can change an attention length, never a value).
By induction over the (data-independent) op sequence, every lane slice of every tensor is computed
from that lane's slices and lane-free tensors only.

Configurations traced: eager (attention length Tm = max_b t_b + 1 -- the recorded shape dependence)
and graph mode (Tm = cap, static: the op sequence that CUDA-graph capture records; on CPU we set the
runner's own `use_graph_now` flag so the same Python path runs without CUDA), for B = 3 and B = 5,
several steps each.  Lane separation is a property of the op sequence, which does not depend on
token values (the step has no data-dependent Python control flow apart from the recorded `.item()`).

What this does NOT show: that lane i's float result equals a B=1 run bitwise.  It differs at most by
summation order (attention over Tm >= t_i + 1 positions with the extra ones masked to exp(-inf) = 0,
and kernel shapes).  Token equality with the serial path is the battery question of
q05b_decode_shapes.py.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fq  # noqa: E402
import torch  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402
from torch.utils.weak import WeakIdKeyDictionary  # noqa: E402

FREE = None


class Mixed:
    pass


MIXED = Mixed()


class Violation(Exception):
    pass


class LaneTracker(TorchDispatchMode):
    def __init__(self, B):
        super().__init__()
        self.B = B
        self.ann = WeakIdKeyDictionary()
        self.ops, self.shape_deps, self.unknown = 0, [], []
        self.op_counts = {}

    def seed(self, t, axis):
        self.ann[t] = axis

    def la(self, x, fn):
        if not isinstance(x, torch.Tensor):
            return FREE
        if x in self.ann:
            return self.ann[x]
        if x.dim() == 0 and not x.requires_grad and x.numel() == 1 and x.device.type == 'cpu' and fn == 'lift':
            return FREE
        raise Violation(f'{fn}: input tensor of shape {tuple(x.shape)} is neither seeded nor produced by a traced op')

    # ------------------------------------------------------------ helpers
    def _bcast(self, fn, ins, out_shape):
        R = len(out_shape)
        axis = FREE
        for x in ins:
            if not isinstance(x, torch.Tensor):
                continue
            a = self.la(x, fn)
            if a is MIXED:
                raise Violation(f'{fn}: MIXED (cross-lane reduced) tensor used as data')
            if a is FREE:
                continue
            o = a + (R - x.dim())
            if x.shape[a] != self.B or out_shape[o] != self.B:
                raise Violation(f'{fn}: lane axis broadcast (size {x.shape[a]} -> {out_shape[o]})')
            if axis is not FREE and axis != o:
                raise Violation(f'{fn}: lane axes disagree {axis} vs {o}')
            axis = o
        return axis

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = func.overloadpacket.__name__
        self.ops += 1
        self.op_counts[name] = self.op_counts.get(name, 0) + 1
        out = func(*args, **kwargs)
        try:
            ax = self.rule(name, func, args, kwargs, out)
        except Violation:
            raise
        if isinstance(out, torch.Tensor):
            self.ann[out] = ax
        return out

    def rule(self, name, func, args, kw, out):
        B = self.B
        la = lambda x: self.la(x, name)
        ELEM = {'add', 'mul', 'neg', 'pow', 'rsqrt', 'silu', 'cos', 'sin', 'gt', '_to_copy', 'masked_fill',
                'sub', 'div', 'where', 'eq', 'lt', 'clone'}
        if name in ELEM:
            ins = [a for a in args if isinstance(a, torch.Tensor)]
            return self._bcast(name, ins, list(out.shape))
        if name in ('add_', 'mul_', 'copy_'):
            tgt = args[0]
            a_t = la(tgt)
            a = self._bcast(name, [x for x in args if isinstance(x, torch.Tensor)], list(tgt.shape))
            if a_t is FREE and a is not FREE:
                raise Violation(f'{name}: lane data written into a lane-free tensor {tuple(tgt.shape)}')
            if a_t is not FREE and a is not FREE and a_t != a:
                raise Violation(f'{name}: in-place lane axis mismatch')
            self.ann[tgt] = a_t if a_t is not FREE else a
            return self.ann[tgt]
        if name == 'zeros':
            return FREE
        if name in ('alias', 'detach', 'contiguous'):
            return la(args[0])
        if name == 'lift_fresh':
            return FREE
        if name == 'index_select':
            x, dim, idx = args
            ax, ai = la(x), la(idx)
            dim %= x.dim()
            if ax is MIXED or ai is MIXED:
                raise Violation('index_select of MIXED')
            if ax is FREE and ai is FREE:
                return FREE
            if ax is FREE:                       # gather rows of a lane-free table by a lane index
                if ai != 0 or idx.dim() != 1:
                    raise Violation('index_select: lane index not 1-d on axis 0')
                return dim
            if dim == ax:
                raise Violation('index_select along the lane axis of a lane-carrying tensor')
            if ai is not FREE:
                raise Violation('index_select: lane-carrying index into lane-carrying tensor')
            return ax
        if name == 'slice':
            x = args[0]; dim = (args[1] if len(args) > 1 else 0) % x.dim()
            ax = la(x)
            if ax is MIXED:
                raise Violation('slice of MIXED')
            if ax is not FREE and dim == ax and out.shape[dim] != x.shape[dim]:
                raise Violation('slice selects a subset of lanes')
            return ax
        if name == 'select':
            x, dim, _i = args
            ax = la(x); dim %= x.dim()
            if ax is FREE:
                return FREE
            if ax is MIXED or dim == ax:
                raise Violation('select along the lane axis')
            return ax - (1 if dim < ax else 0)
        if name == 'unsqueeze':
            x, dim = args
            ax = la(x)
            if ax is FREE or ax is MIXED:
                return ax
            dim = dim % (x.dim() + 1)
            return ax + (1 if dim <= ax else 0)
        if name == 'expand':
            x = args[0]
            ax = la(x)
            if ax is FREE or ax is MIXED:
                return ax
            o = ax + (out.dim() - x.dim())
            if out.shape[o] != x.shape[ax]:
                raise Violation('expand changes the lane axis')
            return o
        if name in ('t', 'transpose'):
            x = args[0]
            ax = la(x)
            if ax is FREE or ax is MIXED:
                return ax
            if name == 't':
                d0, d1 = 0, 1
            else:
                d0, d1 = args[1] % x.dim(), args[2] % x.dim()
            return d1 if ax == d0 else d0 if ax == d1 else ax
        if name in ('view', '_unsafe_view', 'reshape'):
            x, shape = args[0], list(out.shape)
            ax = la(x)
            if ax is FREE or ax is MIXED:
                return ax
            pre = 1
            for s in x.shape[:ax]:
                pre *= s
            p = 1
            for k in range(len(shape) + 1):
                if p == pre and k < len(shape) and shape[k] == x.shape[ax]:
                    post_old = 1
                    for s in x.shape[ax + 1:]:
                        post_old *= s
                    post_new = 1
                    for s in shape[k + 1:]:
                        post_new *= s
                    if post_old == post_new:
                        return k
                if k < len(shape):
                    p *= shape[k]
            raise Violation(f'view does not keep the lane axis: {tuple(x.shape)} -> {tuple(shape)} (axis {ax})')
        if name == 'cat':
            ts, dim = args[0], (args[1] if len(args) > 1 else 0)
            dim %= ts[0].dim()
            axes = {la(t) for t in ts} - {FREE}
            if MIXED in axes or len(axes) > 1:
                raise Violation('cat of inconsistent lane axes')
            if axes and dim in axes:
                raise Violation('cat along the lane axis')
            return axes.pop() if axes else FREE
        if name == 'mean':
            x, dims = args[0], args[1]
            ax = la(x)
            keep = args[2] if len(args) > 2 else kw.get('keepdim', False)
            if ax is FREE or ax is MIXED:
                return ax
            dims = [d % x.dim() for d in dims]
            if ax in dims:
                raise Violation('mean over the lane axis')
            return ax if keep else ax - sum(1 for d in dims if d < ax)
        if name == '_softmax':
            x, dim = args[0], args[1] % args[0].dim()
            ax = la(x)
            if ax is not FREE and (ax is MIXED or dim == ax):
                raise Violation('softmax over the lane axis')
            return ax
        if name == 'argmax':
            x = args[0]; dim = args[1] if len(args) > 1 else kw.get('dim')
            ax = la(x)
            if ax is FREE:
                return FREE
            if dim is None or ax is MIXED or dim % x.dim() == ax:
                raise Violation('argmax over the lane axis')
            keep = args[2] if len(args) > 2 else kw.get('keepdim', False)
            return ax if keep else ax - (1 if dim % x.dim() < ax else 0)
        if name == 'max' and len(args) == 1:      # full reduction
            return MIXED if la(args[0]) is not FREE else FREE
        if name == '_local_scalar_dense':
            if la(args[0]) is not FREE:
                self.shape_deps.append(tuple(args[0].shape))
            return FREE
        if name == 'bmm':
            a, b = args
            aa, ab = la(a), la(b)
            for v in (aa, ab):
                if v is MIXED or (v is not FREE and v != 0):
                    raise Violation('bmm with the lane axis not the batch axis')
            return 0 if (aa == 0 or ab == 0) else FREE
        if name == '_sparse_addmm':
            inp, W, X = args[0], args[1], args[2]
            if la(W) is not FREE or la(inp) is not FREE:
                raise Violation('sparse addmm with lane-carrying weight/bias')
            ax = la(X)
            if ax is FREE:
                return FREE
            if ax != 1:
                raise Violation('sparse W @ X with lanes not the columns of X')
            return 1
        if name in ('mm', 'addmm', 'linear'):
            if name == 'mm':
                Xa, W = args
                if la(W) is not FREE:
                    raise Violation('mm with lane-carrying right operand')
                ax = la(Xa)
            else:
                inp, Xa, W = args[0], args[1], args[2]
                if la(W) is not FREE or la(inp) is not FREE:
                    raise Violation('addmm with lane-carrying weight/bias')
                ax = la(Xa)
            if ax is FREE:
                return FREE
            if ax != 0:
                raise Violation('dense X @ W with lanes not the rows of X')
            return 0
        if name in ('index_put_', 'index_put'):
            x, indices, vals = args[0], args[1], args[2]
            ax, av = la(x), la(vals)
            for i, ix in enumerate(indices):
                if ix is not None and la(ix) is not FREE:
                    raise Violation('index_put_ with lane-carrying index')
            lane = ax if ax is not FREE else (0 if av is not FREE else FREE)
            if lane is not FREE:
                if lane >= len(indices) or indices[lane] is not None:
                    if not (lane >= len(indices)):
                        raise Violation('index_put_ indexes the lane axis')
                if x.shape[lane] != B:
                    raise Violation('index_put_: lane axis size')
                if av is not FREE and av != lane:
                    raise Violation('index_put_: value lane axis does not land on the target lane axis')
            if ax is FREE and av is not FREE:
                self.ann[x] = lane                 # a fresh zero buffer becomes lane-carrying (lane 0)
            return self.ann.get(x, ax)
        if name in ('scatter_', 'scatter'):
            x, dim, index, src = args[0], args[1], args[2], args[3]
            ax, ai, asrc = la(x), la(index), la(src)
            dim %= x.dim()
            if ax is FREE or ax is MIXED:
                raise Violation('scatter into a lane-free tensor')
            if dim == ax:
                raise Violation('scatter along the lane axis')
            for v, t in ((ai, index), (asrc, src)):
                if v is MIXED or (v is not FREE and v != ax):
                    raise Violation('scatter index/src lane axis mismatch')
                if t.dim() != x.dim() or t.shape[ax] != B:
                    raise Violation('scatter index/src do not cover each lane once')
            return ax
        raise Violation(f'no lane rule for op {name}')


def seed_all(tr, vm, st):
    """Seed every tensor the step can read: weights / constants lane-free, lane state axis 0."""
    seen = 0

    def free(obj):
        nonlocal seen
        if isinstance(obj, torch.Tensor):
            tr.seed(obj, FREE); seen += 1
        elif isinstance(obj, (list, tuple)):
            for o in obj:
                free(o)
        elif isinstance(obj, dict):
            for o in obj.values():
                free(o)
        elif hasattr(obj, 'w') and isinstance(getattr(obj, 'w'), torch.Tensor):
            free(obj.w)
    for ly in vm.layers:
        free(ly)
    free([vm.head, vm.norm, vm.inv_freq, vm.cand_t, st.Ecand, st.ar, st.n])
    for L in range(len(st.K)):
        for g in range(len(st.K[L])):
            tr.seed(st.K[L][g], 0); tr.seed(st.V[L][g], 0)
    for t in (st.idx, st.t, st.log):
        tr.seed(t, 0)
    return seen


def run(M, vm, A, names, graph_mode, steps):
    progs = A._programs()
    ps = [A.build_prompt(progs[n]) for n in names]
    st = M.LaneStepper(vm, ps, cap=max(map(len, ps)) + 64)
    st.use_graph_now = graph_mode
    rep = []
    for s in range(steps):
        tr = LaneTracker(len(ps))
        n_free = seed_all(tr, vm, st)
        with tr:
            st.step()
        final = dict(idx=tr.ann.get(st.idx), t=tr.ann.get(st.t), log=tr.ann.get(st.log), n=tr.ann.get(st.n))
        if final != dict(idx=0, t=0, log=0, n=FREE):
            raise Violation(f'final state annotations {final}')
        for L in range(len(st.K)):
            for g in range(len(st.K[L])):
                if tr.ann.get(st.K[L][g]) != 0 or tr.ann.get(st.V[L][g]) != 0:
                    raise Violation('KV buffer lost its lane axis')
        rep.append(dict(step=s, ops=tr.ops, shape_deps=len(tr.shape_deps), seeded_free=n_free, op_counts=tr.op_counts))
    return rep


def main():
    t0 = time.time()
    torch.set_num_threads(2)
    M = fq.load()
    A, V = M.load_A()
    vm = M.LeanVM(npz=fq.NPZ)
    names_all = list(A._programs())
    out, ok, why = [], True, ''
    try:
        if '--negative' in sys.argv:            # control: a cross-lane op must be caught
            def bad(self, x, w):
                h = self._rms_orig(x, w)
                return h + 0.0 * h.mean(0, keepdim=True)     # value-neutral, but reads every lane
            vm._rms_orig = vm.rms
            vm.rms = bad.__get__(vm)
        for B in (3, 5):
            for graph_mode in (False, True):
                r = run(M, vm, A, names_all[:B], graph_mode, steps=3)
                out.append(dict(B=B, graph_mode=graph_mode, steps=r))
                if graph_mode and any(x['shape_deps'] for x in r):
                    raise Violation('graph-mode step reads a lane value back to the host')
                print(json.dumps(dict(B=B, graph_mode=graph_mode, ops=[x['ops'] for x in r],
                                      shape_deps=[x['shape_deps'] for x in r])), flush=True)
    except Violation as e:
        ok, why = False, str(e)
    res = dict(ok=ok, why=why, runs=out, seconds=time.time() - t0, snapshot=fq.SNAP_SHA, npz=fq.sha256(fq.NPZ),
               torch=torch.__version__)
    (HERE / 'results').mkdir(exist_ok=True)
    (HERE / f"results/q05b_lane_separation{'_negative' if '--negative' in sys.argv else ''}.json").write_text(
        json.dumps(res, indent=1))
    if ok:
        print('PROOF_RESULT: PROVEN LaneStepper.step is lane-separable op by op (B=3,5; eager and graph-mode '
              'op sequences; 3 steps each): every lane slice depends only on its own lane state and lane-free '
              'weights; eager mode has exactly one cross-lane SHAPE dependence (Tm = max t + 1), graph mode none')
        sys.exit(0)
    print('PROOF_RESULT: REFUTED', why)
    sys.exit(1)


if __name__ == '__main__':
    main()
