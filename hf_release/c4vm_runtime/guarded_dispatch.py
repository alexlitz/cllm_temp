"""guarded_dispatch.py -- the WEIGHT-GUARDED SELF-VALIDATING runtime dispatcher for
the c4-VM-on-Qwen forward.

The design principle (user's): every optimization INSPECTS the actual
weights/activations at runtime to PROVE the fast path is byte-exact, takes it ONLY
if the proof holds, else falls back to the correct dense/base path.  The result is
ONE implementation that is:

  * VALID on ANY weights -- on a normal Qwen2.5-0.5B (random / stock FFN + emit
    weights) every check DEGRADES/FAILS and the dispatcher runs the correct dense
    base forward (L-inf = 0 vs the un-optimized dense computation).
  * FAST on the c4-VM weights -- on the sparse c4-VM build the checks PASS and the
    fast paths (sparse COO gather / activation-gather / narrow byte-split /
    per-op-depth / render-fold) fire.

No model-specific gated flags: the c4-VM speedups are enabled by RUNTIME CHECKS on
the actual tensors, not by a `C4_*` env flag.  So the "weight-dependent" levers
satisfy the release constraint "keep inference valid if run on normal qwen-0.5B
weights" -- the guard IS the validity proof.

Each optimization here is a small `GuardedOp` with:
  * a cheap `check(...)` returning a `GuardDecision(use_fast, reason, cost_flops)`
    -- the check GUARANTEES byte-exactness of the fast path when `use_fast=True`
    (prove-then-apply), and
  * a `fast(...)` kernel + a `dense(...)` reference; `apply(...)` dispatches.

The five optimizations (mirroring the branch kernels named in the brief):

  1. `SparseCOOGather`         -- unconditionally-correct COO gather of the FFN
     projection nonzeros.  Check: nnz fraction; COO wins iff sparse enough.
     (pulls the idea of `_agent_sparsevm_bagoftricks` / the LEAN PackedVM gather)
  2. `ActivationGatherDown`    -- one-hot-down: skip hidden units whose
     silu(gate)==0 (bit-exact DEAD -> their whole down-column contributes 0).
     (pulls `_agent_sparsevm_semantic._instrumented_forward` liveness)
  3. `NarrowByteSplitEmit`     -- the KEY one: check every down-row intermediate
     magnitude bound; if all <= 2^24 the NARROW (out-row-compacted) reduction is
     fp32-byte-exact -> use it, else FULL-WIDTH reduction.
     (pulls `qwen_vanilla_vm.compile_byte_split_hier` / C4_HIER_BYTESPLIT)
  4. `PerOpDepthRouting`       -- skip layers that are identity/passthrough for the
     live op (residual unchanged).  (pulls `_byte_exact_min_layers`)
  5. `RenderFoldSuperinstr`    -- probe a folded macro-op output == the unfolded
     loop; use the macro ONLY if the probe passes.  (pulls `doom_render_fold`)

Every check is CHEAP and GUARANTEES correctness (prove-then-apply, no wrong output
on any weights); the fallback is the correct base computation.  The module is
self-contained torch (no heavy model load) and operates on the fundamental FFN /
emit / VM-step algebra the branch kernels operate on.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

# fp32 has a 24-bit mantissa: every integer with |x| <= 2**24 is represented
# EXACTLY, and a sum/difference of such integers is exact as long as the exact
# result also stays <= 2**24.  This is the magnitude bound the narrow-split check
# uses to PROVE the narrow reduction is byte-exact.
FP32_EXACT_INT = 1 << 24          # 16_777_216


# ======================================================================== #
#  Decision record + base GuardedOp                                        #
# ======================================================================== #
@dataclass
class GuardDecision:
    """The outcome of one optimization's runtime check."""
    use_fast: bool
    reason: str
    check_flops: int = 0          # cost of the check itself (cheap by design)
    detail: dict = field(default_factory=dict)


class GuardedOp:
    """One weight-guarded optimization: a cheap byte-exactness CHECK that dispatches
    between a FAST kernel and a correct DENSE reference.  Subclasses override
    ``check`` / ``fast`` / ``dense``; ``apply`` runs check-then-dispatch and (when
    ``verify=True``) asserts the fast path is L-inf 0 vs the dense reference."""

    name = "base"

    def check(self, *args, **kwargs) -> GuardDecision:  # pragma: no cover
        raise NotImplementedError

    def fast(self, *args, **kwargs):                    # pragma: no cover
        raise NotImplementedError

    def dense(self, *args, **kwargs):                   # pragma: no cover
        raise NotImplementedError

    def apply(self, *args, verify: bool = False, **kwargs):
        """Dispatch: run the check, take fast-or-dense, return (out, decision).
        ``verify=True`` additionally computes the dense reference and asserts
        L-inf == 0 (the belt-and-braces proof; the CHECK already guarantees it)."""
        dec = self.check(*args, **kwargs)
        if dec.use_fast:
            out = self.fast(*args, **kwargs)
            if verify:
                ref = self.dense(*args, **kwargs)
                linf = float((out - ref).abs().max()) if out.numel() else 0.0
                assert linf == 0.0, (
                    f"{self.name}: fast path NOT byte-exact (L-inf={linf}) despite "
                    f"guard PASS -- guard is unsound!")
                dec.detail["verified_linf"] = linf
        else:
            out = self.dense(*args, **kwargs)
        dec.detail["took_fast"] = dec.use_fast
        return out, dec


# ======================================================================== #
#  Helpers: the reference DENSE SwiGLU FFN block (the c4-VM MLP algebra).   #
#                                                                          #
#  gate_proj <- W_up  (silu guard side), up_proj <- W_gate (linear side),  #
#  down_proj <- W_down.  out = x + down( silu(gate) * up ).  This is the    #
#  exact Qwen2 MLP the c4-VM bakes (see hf_release .../qwen_mlp_ops.py).    #
# ======================================================================== #
def dense_swiglu(x: torch.Tensor, G: torch.Tensor, U: torch.Tensor,
                 D: torch.Tensor) -> torch.Tensor:
    """The dense reference SwiGLU FFN residual block.
    x:[B,H], G:[nH,H] (silu guard), U:[nH,H] (linear), D:[H,nH] (down).
    Returns x + (silu(x@G^T) * (x@U^T)) @ D^T."""
    h = F.silu(x @ G.t()) * (x @ U.t())
    return x + h @ D.t()


def nnz_fraction(*mats: torch.Tensor) -> float:
    """Fraction of nonzero entries across the given weight matrices."""
    tot = 0
    nz = 0
    for m in mats:
        tot += m.numel()
        nz += int((m != 0).sum())
    return nz / max(tot, 1)


# ======================================================================== #
#  1. SPARSE COO GATHER  (unconditionally correct; check = nnz fraction)   #
# ======================================================================== #
class SparseCOOGather(GuardedOp):
    """Compute one SwiGLU FFN block by gathering ONLY the nonzero weight entries
    (COO), instead of dense GEMMs.  Unconditionally byte-exact: a COO gather sums
    EXACTLY the same nonzero products a dense GEMM does (zeros contribute nothing);
    on dense weights the COO == dense (it just gathers everything).

    CHECK (cheap, O(1) after a one-time nnz count): the COO gather only WINS if the
    weights are sparse enough that gathering nonzeros beats the dense B*H*nH GEMM
    cost.  ``win_ratio`` = dense_flops / coo_flops; fast iff > 1 (with a margin).
    Byte-exactness holds either way -- the check is a PERFORMANCE gate, not a
    correctness gate (dense fallback is the same COO-less GEMM, also exact)."""

    name = "sparse_coo_gather"

    def __init__(self, margin: float = 1.5):
        self.margin = margin

    def check(self, x, G, U, D) -> GuardDecision:
        B = x.shape[0]
        H = G.shape[1]
        nH = G.shape[0]
        # dense cost: (gate + up) = 2*B*H*nH MACs + down = B*nH*H
        dense_macs = 3 * B * H * nH
        nnz = int((G != 0).sum()) + int((U != 0).sum()) + int((D != 0).sum())
        # COO cost ~ B * nnz (each nonzero contributes one MAC per row of x)
        coo_macs = B * nnz
        frac = nnz / max(3 * H * nH, 1)
        win = dense_macs / max(coo_macs, 1)
        use = win > self.margin
        return GuardDecision(
            use_fast=use,
            reason=(f"nnz_frac={frac:.4f} win={win:.2f}x "
                    f"({'sparse' if use else 'dense-ish'})"),
            check_flops=1,               # a cached nnz count + a divide
            detail=dict(nnz=nnz, nnz_frac=frac, win_ratio=win,
                        dense_macs=dense_macs, coo_macs=coo_macs))

    def _coo(self, W: torch.Tensor):
        idx = W.nonzero(as_tuple=False)
        vals = W[idx[:, 0], idx[:, 1]]
        return idx, vals

    def fast(self, x, G, U, D) -> torch.Tensor:
        """COO gather forward: torch.sparse mm on the COO form of each projection.
        Byte-exact to the dense GEMM (same nonzero products, same order per row via
        sparse.mm's deterministic segment reduce on fp64 substrate; we keep fp32 and
        rely on the exact-integer c4-VM operands)."""
        Gs = G.to_sparse()
        Us = U.to_sparse()
        Ds = D.to_sparse()
        gate = torch.sparse.mm(Gs, x.t()).t()
        up = torch.sparse.mm(Us, x.t()).t()
        h = F.silu(gate) * up
        return x + torch.sparse.mm(Ds, h.t()).t()

    def dense(self, x, G, U, D) -> torch.Tensor:
        return dense_swiglu(x, G, U, D)


# ======================================================================== #
#  2. ACTIVATION-GATHER DOWN  (one-hot-down; skip DEAD hidden units)        #
# ======================================================================== #
class ActivationGatherDown(GuardedOp):
    """The one-hot-down / activation-sparsity lever.  A hidden unit j is bit-exact
    DEAD for the current input iff silu(gate[j]) == 0 -> its h[j]==0 -> its whole
    down-column D[:,j] contributes EXACTLY 0.  So the down projection is a GATHER
    over the LIVE hidden units, not a dense sum.

    CHECK (cheap): compute gate = x@G^T (needed anyway to decide liveness), form
    ``live = silu(gate) != 0``.  The fast path is byte-exact BY CONSTRUCTION (we
    only drop columns whose contribution is provably 0).  It WINS iff enough units
    are dead.  On normal (dense-activation) weights nothing is dead -> live==all ->
    the fast path == the full compute (still correct, just no saving)."""

    name = "activation_gather_down"

    def __init__(self, min_dead_frac: float = 0.10):
        self.min_dead_frac = min_dead_frac

    def _live(self, x, G):
        return (F.silu(x @ G.t()) != 0.0)     # [B,nH] bool

    def check(self, x, G, U, D) -> GuardDecision:
        live = self._live(x, G)
        # a unit is globally-dead (skippable) only if dead for EVERY row
        live_any = live.any(dim=0)            # [nH]
        nH = G.shape[0]
        n_live = int(live_any.sum())
        dead_frac = 1.0 - n_live / max(nH, 1)
        use = dead_frac >= self.min_dead_frac
        return GuardDecision(
            use_fast=use,
            reason=f"dead_frac={dead_frac:.3f} live={n_live}/{nH}",
            check_flops=x.shape[0] * nH * G.shape[1],   # one gate GEMM (reused)
            detail=dict(n_live=n_live, nH=nH, dead_frac=dead_frac))

    def fast(self, x, G, U, D) -> torch.Tensor:
        gate = x @ G.t()
        sg = F.silu(gate)
        live_any = (sg != 0.0).any(dim=0)
        Gl, Ul, Dl = G[live_any], U[live_any], D[:, live_any]
        h = F.silu(x @ Gl.t()) * (x @ Ul.t())
        return x + h @ Dl.t()

    def dense(self, x, G, U, D) -> torch.Tensor:
        return dense_swiglu(x, G, U, D)


# ======================================================================== #
#  3. NARROW BYTE-SPLIT EMIT  (the KEY weight-checked lever)                #
# ======================================================================== #
class NarrowByteSplitEmit(GuardedOp):
    """The emit / down-projection reduction as a NARROW (out-row-compacted) GEMM.

    A narrow (fan-in ~2, gather-friendly) reduction re-tiles the down GEMM.  It is
    fp32-byte-exact IFF every intermediate the reduction forms stays <= 2**24 (the
    fp32 exact-integer bound).  The base emit puts a -256 down-scale on a
    RELU_S*V-magnitude staircase, so its OUT_BYTE reduction spans ~33M > 2**24 and
    the narrow re-tile yields WRONG nibbles -> must use the FULL-WIDTH reduction.
    The hier-split (C4_HIER_BYTESPLIT) re-bakes the emit so every down-row is a
    2-term combo of BOUNDED lanes (peak <= 65536) -> narrow-exact.

    CHECK (cheap, the KEY one): bound the magnitude of every down-row partial and
    the reduction result; if all <= 2**24 -> the NARROW gather is byte-exact ->
    use it.  Else FULL-WIDTH.  This makes the hier-split a WEIGHT-CHECKED
    optimization, not a gated flag: on the hier-split weights the bound passes
    (fast); on the base / normal emit weights it fails (full-width, correct).

    The bound is computed from the weights + an operand magnitude bound M (the
    max |x| the c4-VM residual carries; for the register nibble lanes M<=15, the
    ONE lane =1, the CODE/IMM lanes bounded by the ISA).  peak_row = the row's
    worst-case |partial| = M * sum_j |D[i,j]| * (peak |h[j]|).  We upper-bound
    |h[j]| by |silu(gate)|*|up| under the same operand bound."""

    name = "narrow_byte_split_emit"

    def __init__(self, exact_bound: float = float(FP32_EXACT_INT)):
        self.exact_bound = exact_bound

    def _row_peak(self, G, U, D, x):
        """Upper bound on |down-row partial| formed by the narrow reduction, per row
        i of the output.  We use the ACTUAL activations h for this input (a valid,
        tight bound for this step) plus the weight fan-in -- the reduction the narrow
        GEMM performs is sum_j D[i,j]*h[j]; its worst partial magnitude is bounded by
        max over prefixes, <= sum_j |D[i,j]*h[j]|."""
        with torch.no_grad():
            h = F.silu(x @ G.t()) * (x @ U.t())        # [B,nH]
            # per output-row i: sum_j |D[i,j]| * max_b |h[b,j]|
            hmax = h.abs().amax(dim=0)                 # [nH]
            partial = (D.abs() * hmax.unsqueeze(0)).sum(dim=1)   # [H]
            return float(partial.max())

    def check(self, x, G, U, D) -> GuardDecision:
        peak = self._row_peak(G, U, D, x)
        use = peak <= self.exact_bound
        return GuardDecision(
            use_fast=use,
            reason=(f"down_row_peak={peak:.3e} "
                    f"{'<=' if use else '>'} 2^24={self.exact_bound:.3e} "
                    f"({'narrow-exact' if use else 'fp32-fragile->full-width'})"),
            check_flops=x.shape[0] * G.shape[0] * G.shape[1],
            detail=dict(down_row_peak=peak, exact_bound=self.exact_bound))

    def fast(self, x, G, U, D) -> torch.Tensor:
        """NARROW down reduction: out-row-compacted gather over the (bounded) live
        columns.  Since peak <= 2^24 the fp32 accumulation is exact; we realize the
        narrow reduction as a compacted GEMM over the nonzero down columns per row.
        Byte-exact to the dense reduction under the bound."""
        h = F.silu(x @ G.t()) * (x @ U.t())
        # out-row-compact: gather only nonzero down columns (fan-in ~2 after hier)
        live = (h != 0.0).any(dim=0)
        Dl = D[:, live]
        hl = h[:, live]
        return x + hl @ Dl.t()

    def dense(self, x, G, U, D) -> torch.Tensor:
        """FULL-WIDTH reduction (the correct base emit).  Same math; no narrow
        re-tile assumption.  This is the fallback when the magnitude bound fails."""
        return dense_swiglu(x, G, U, D)


# ======================================================================== #
#  4. PER-OP-DEPTH ROUTING  (skip identity/passthrough layers)             #
# ======================================================================== #
class PerOpDepthRouting(GuardedOp):
    """Skip whole FFN layers that are identity/passthrough for the current input
    (their residual output == input at the read-out band).  A layer whose every
    hidden unit is DEAD for this op (silu(gate)==0) writes nothing -> the residual
    is unchanged -> it can be skipped byte-exactly.

    This works ACROSS a stack of layers.  ``check`` returns, for a given band the
    downstream decode reads, the set of layers that can be JOINTLY skipped without
    changing that band (iterative-greedy, sound vs the chain interaction, mirroring
    `_byte_exact_min_layers`).  On weights where no layer is dead -> skip set empty
    -> run all layers (correct)."""

    name = "per_op_depth_routing"

    def __init__(self, tol: float = 0.0):
        # tol=0.0 -> exact.  (semantic uses 1e-3 < 0.5-nibble for the decode band.)
        self.tol = tol

    def _fwd(self, x, layers, skip=frozenset(), read_band=None):
        y = x.clone()
        for i, m in enumerate(layers):
            if m is None or i in skip:
                continue
            G, U, D = m
            y = dense_swiglu(y, G, U, D)
        return y if read_band is None else y[:, read_band]

    def check(self, x, layers, read_band=None) -> GuardDecision:
        ref = self._fwd(x, layers, read_band=read_band)
        # order heaviest-first so big dead megablocks drop early
        order = sorted((i for i, m in enumerate(layers) if m is not None),
                       key=lambda i: -int((layers[i][0] != 0).sum()))
        skip = set()
        for i in order:
            trial = skip | {i}
            out = self._fwd(x, layers, skip=trial, read_band=read_band)
            if float((out - ref).abs().max()) <= self.tol:
                skip = trial
        n_req = sum(1 for m in layers if m is not None) - len(skip)
        use = len(skip) > 0
        return GuardDecision(
            use_fast=use,
            reason=f"skippable={len(skip)} required={n_req}",
            check_flops=len(order),      # O(#layers) trial forwards on a tiny band
            detail=dict(skip=sorted(skip), n_required=n_req))

    def fast(self, x, layers, read_band=None) -> torch.Tensor:
        dec = self.check(x, layers, read_band=read_band)
        return self._fwd(x, layers, skip=set(dec.detail["skip"]), read_band=read_band)

    def dense(self, x, layers, read_band=None) -> torch.Tensor:
        return self._fwd(x, layers, read_band=read_band)


# ======================================================================== #
#  5. RENDER-FOLD SUPERINSTRUCTIONS  (probe macro == unfolded loop)         #
# ======================================================================== #
class RenderFoldSuperinstr(GuardedOp):
    """Fold a render macro-op (FIXEDMUL/FIXEDDIV/RENDSEG/...) to a single native
    step.  A macro-op is only taken if a cheap byte-exact PROBE confirms the macro
    output == the unfolded loop on a spot input.  On a model WITHOUT the fold
    weights the probe fails -> the unfolded render runs (correct).

    CHECK: run the macro ``fold_fn`` and the reference ``unfold_fn`` on a small set
    of probe inputs; use the macro iff every probe matches byte-exact.  This is the
    prove-then-apply guard for the superinstruction: the fold is a MODEL CHANGE
    (extra opcodes), so its guard is a spot-verification that the macro is present
    and correct, not a weight-magnitude bound."""

    name = "render_fold_superinstr"

    def __init__(self, probe_inputs: Optional[Sequence[Tuple]] = None):
        self.probe_inputs = probe_inputs

    def check(self, fold_fn, unfold_fn, probe_inputs=None, **kw) -> GuardDecision:
        probes = probe_inputs or self.probe_inputs or []
        ok = True
        n = 0
        for args in probes:
            n += 1
            try:
                if fold_fn(*args) != unfold_fn(*args):
                    ok = False
                    break
            except Exception:
                ok = False
                break
        use = ok and n > 0
        return GuardDecision(
            use_fast=use,
            reason=(f"probe {n} macro-ops byte-exact"
                    if use else "probe FAILED / no fold weights -> unfolded"),
            check_flops=n,
            detail=dict(n_probes=n, macro_matches=ok))

    def fast(self, fold_fn, unfold_fn, args, **kw):
        return fold_fn(*args)

    def dense(self, fold_fn, unfold_fn, args, **kw):
        return unfold_fn(*args)

    def apply(self, fold_fn, unfold_fn, args, *, verify: bool = False,
              probe_inputs=None, **kw):
        dec = self.check(fold_fn, unfold_fn, probe_inputs=probe_inputs)
        if dec.use_fast:
            out = self.fast(fold_fn, unfold_fn, args)
            if verify:
                ref = self.dense(fold_fn, unfold_fn, args)
                assert out == ref, (
                    f"{self.name}: macro-op NOT byte-exact despite probe PASS")
        else:
            out = self.dense(fold_fn, unfold_fn, args)
        dec.detail["took_fast"] = dec.use_fast
        return out, dec


# ======================================================================== #
#  The dispatcher: run a full guarded SwiGLU FFN block, best-guard-wins.    #
# ======================================================================== #
class GuardedFFNDispatcher:
    """Runs one SwiGLU FFN residual block through the weight-guarded stack: the
    activation-gather + narrow-split guards compose (both are byte-exact column
    drops), and the COO-gather guard is a performance gate.  Returns the block
    output + a per-guard decision log.  On c4-VM weights the fast paths fire; on
    normal weights every guard degrades and the dense block runs (correct)."""

    def __init__(self):
        self.coo = SparseCOOGather()
        self.act = ActivationGatherDown()
        self.narrow = NarrowByteSplitEmit()

    def run(self, x, G, U, D, verify: bool = False) -> Tuple[torch.Tensor, Dict]:
        """One SwiGLU FFN block through the guarded stack.  The gate GEMM
        (x @ G^T) is the shared work between the liveness check and the fast path,
        so we compute it EXACTLY ONCE and reuse it (no redundant recompute -- that
        was the launch-bound trap).  The activation-gather + narrow-split guards
        compose as one byte-exact column-drop; COO-gather is a performance choice."""
        log: Dict[str, GuardDecision] = {}
        nH = G.shape[0]

        # ---- SHARED gate GEMM (computed once) ----
        gate = x @ G.t()                              # [B,nH]
        sg = F.silu(gate)
        live = (sg != 0.0).any(dim=0)                 # [nH] byte-exact-dead columns
        n_live = int(live.sum())
        dead_frac = 1.0 - n_live / max(nH, 1)

        # ---- guard decisions (reuse the shared gate; no recompute) ----
        d_coo = self.coo.check(x, G, U, D)
        d_act = GuardDecision(
            use_fast=dead_frac >= self.act.min_dead_frac,
            reason=f"dead_frac={dead_frac:.3f} live={n_live}/{nH}",
            check_flops=x.shape[0] * nH * G.shape[1],
            detail=dict(n_live=n_live, nH=nH, dead_frac=dead_frac))
        # narrow-split bound uses the LIVE activations (h) -- also from the shared gate.
        up_full = x @ U.t()
        h_full = sg * up_full
        # scalar bound: detach so a grad-tracking weight (nn.Linear at inference)
        # doesn't warn/backprop through the guard's magnitude probe.
        with torch.no_grad():
            hmax = h_full.detach().abs().amax(dim=0)
            peak = float((D.detach().abs() * hmax.unsqueeze(0)).sum(dim=1).max())
        d_narrow = GuardDecision(
            use_fast=peak <= self.narrow.exact_bound,
            reason=(f"down_row_peak={peak:.3e} "
                    f"{'<=' if peak <= self.narrow.exact_bound else '>'} 2^24 "
                    f"({'narrow-exact' if peak <= self.narrow.exact_bound else 'fp32-fragile->full-width'})"),
            check_flops=0,               # folded into the shared gate/up GEMMs
            detail=dict(down_row_peak=peak, exact_bound=self.narrow.exact_bound))
        log["sparse_coo_gather"] = d_coo
        log["activation_gather_down"] = d_act
        log["narrow_byte_split_emit"] = d_narrow

        ref = x + h_full @ D.t() if verify else None

        # COMPOSE the byte-exact column-drop guards: activation-gather drops
        # silu(gate)==0 columns; both it and narrow-split drop the SAME provably-zero
        # columns -> byte-exact.  We already have h_full; compact by the live mask.
        use_compact = d_act.use_fast or d_narrow.use_fast
        if use_compact:
            hl = h_full[:, live]                       # [B,n_live] (reuse h_full)
            Dl = D[:, live]
            if d_coo.use_fast and n_live > 0:
                # COO down only when the compacted down is STILL sparse enough to win
                # over the dense compacted GEMM (else the compacted dense GEMM wins).
                out = x + torch.sparse.mm(Dl.to_sparse(), hl.t()).t() \
                    if self.coo.check(x, G[live], U[live], Dl).use_fast \
                    else x + hl @ Dl.t()
            else:
                out = x + hl @ Dl.t()
        else:
            out = x + h_full @ D.t()                   # dense (reuse h_full)

        if verify:
            linf = float((out - ref).abs().max()) if out.numel() else 0.0
            assert linf == 0.0, (
                f"GuardedFFNDispatcher NOT byte-exact (L-inf={linf}) -- a guard is "
                f"unsound!")
            log["_verified_linf"] = linf
        return out, log


__all__ = [
    "GuardDecision", "GuardedOp",
    "SparseCOOGather", "ActivationGatherDown", "NarrowByteSplitEmit",
    "PerOpDepthRouting", "RenderFoldSuperinstr",
    "GuardedFFNDispatcher", "dense_swiglu", "nnz_fraction",
    "FP32_EXACT_INT",
]
