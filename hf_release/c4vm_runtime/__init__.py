"""c4vm_runtime -- the WEIGHT-GUARDED SELF-VALIDATING runtime for the c4-VM-on-Qwen
forward.

The single source of truth for the performant forward the four
``hf_release/<slug>/modeling_c4vm.py`` files import.  Every optimization inspects
the actual weights/activations at runtime to PROVE its fast path is byte-exact,
takes it ONLY if the proof holds, else falls back to the correct dense base path.

    ONE implementation, VALID on any weights (correct dense fallback on stock
    Qwen-0.5B) AND fast on the c4-VM weights -- no model-specific gated flags.

Interface for the modeling files
--------------------------------
    from c4vm_runtime import GuardedFFNDispatcher, dense_swiglu

    disp = GuardedFFNDispatcher()
    out, log = disp.run(x, gate_proj_w, up_proj_w, down_proj_w, verify=False)
    # x:[B,H]  gate_proj_w<-W_up (silu guard)  up_proj_w<-W_gate  down_proj_w<-W_down
    # `out` is byte-exact to `dense_swiglu(x, ...)` on ANY weights; on the sparse
    # c4-VM weights the guards fire and it is fast.  `log` is the per-guard decision.

    # individual guards (each a prove-then-apply GuardedOp):
    from c4vm_runtime import (SparseCOOGather, ActivationGatherDown,
                              NarrowByteSplitEmit, PerOpDepthRouting,
                              RenderFoldSuperinstr)
    out, decision = SparseCOOGather().apply(x, G, U, D, verify=True)

    # render-fold macro-ops (probe fold==unfold before taking the macro):
    from c4vm_runtime import RenderFoldSuperinstr, render_macro_pairs
    for name, fold, unfold, probes in render_macro_pairs():
        res, dec = RenderFoldSuperinstr().apply(fold, unfold, (a, b),
                                                probe_inputs=probes, verify=True)
"""
from __future__ import annotations

from .guarded_dispatch import (
    GuardDecision, GuardedOp,
    SparseCOOGather, ActivationGatherDown, NarrowByteSplitEmit,
    PerOpDepthRouting, RenderFoldSuperinstr,
    GuardedFFNDispatcher, dense_swiglu, nnz_fraction, FP32_EXACT_INT,
)
from .fast_paths import (
    HAVE_RENDER_FOLD, render_macro_pairs, opcode_route,
    fold_fixed_mul, fold_fixed_div2, fold_fixed_div,
    unfold_fixed_mul, unfold_fixed_div2,
    FIXEDMUL_PROBES, FIXEDDIV_PROBES,
)

__version__ = "0.1.0"

__all__ = [
    "GuardDecision", "GuardedOp",
    "SparseCOOGather", "ActivationGatherDown", "NarrowByteSplitEmit",
    "PerOpDepthRouting", "RenderFoldSuperinstr",
    "GuardedFFNDispatcher", "dense_swiglu", "nnz_fraction", "FP32_EXACT_INT",
    "HAVE_RENDER_FOLD", "render_macro_pairs", "opcode_route",
    "fold_fixed_mul", "fold_fixed_div2", "fold_fixed_div",
    "unfold_fixed_mul", "unfold_fixed_div2",
    "FIXEDMUL_PROBES", "FIXEDDIV_PROBES",
]
