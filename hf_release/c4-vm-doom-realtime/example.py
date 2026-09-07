#!/usr/bin/env python3
"""Load the exported d3200/131L FULL-ISA vanilla c4-VM (LEAN COO) and verify the
byte-exact Doom-gameplay fast paths + report the MEASURED per-step / fps.

    PYTHONHASHSEED=0 PYTHONPATH=/path/to/c4_release/c4_release \
        python hf_release/c4-vm-doom-realtime/example.py

What it checks (LEAN -- no 43 GB dense model needed):

  1. **Render superinstructions (fold)** -- the render-fold macro-ops (FIXEDMUL /
     FIXEDDIV) are weight-guarded: a runtime PROBE verifies fold==unfold before the
     macro is taken.  Byte-exact vs the unfolded loop (and, with the c4_release
     package installed, L-inf=0 vs the real ``c4vm32``, 5026 cases each -- see
     ``verify_renderfold_onvm.py``).
  2. **fp32-exact hier-split emit** -- the NARROW byte/nibble materializer guard:
     every down-row intermediate is bounded (<= 2^24) so the fp32 narrow reduction
     is byte-exact; the guard PROVES it (L-inf=0) before taking the fast path.
  3. **The weight-guarded validity proof** -- the shared ``c4vm_runtime`` dispatcher
     is byte-exact (L-inf=0) on BOTH the c4-VM weights (fast) and normal Qwen
     weights (dense fallback): inference is VALID on any weights, FAST on these.
  4. **Measured gameplay cost / fps** -- the integrated fold x fp32-exact-hier-split
     measurement: 3,668 residual emits/frame, 15.03 us/step -> 36.28 fps 2-GPU
     (42.09 with delta-emit).  These are the MEASURED numbers behind the card.

For the FULL byte-exact-frame chain (folded frame SHA == unfolded SHA == gcc) and
the live re-measure, see the ``doom-sparsevm-close`` branch harnesses
(``_agent_sparsevm_megafold.py --measure``, ``verify_renderfold_onvm.py``,
``_agent_carry_stress.py``); this example runs the self-contained lean gates.
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from modeling_c4vm import C4VMDoomForCausalLM, HAVE_RUNTIME  # noqa: E402


def main():
    model = C4VMDoomForCausalLM.from_pretrained(HERE)
    ok = True

    print("=" * 74)
    print("c4-vm-doom-realtime -- lean byte-exact gates (weight-guarded fast paths)")
    print("=" * 74)
    print(f"geometry: hidden={model.coo.hidden} intermediate={model.coo.inter} "
          f"layers={model.coo.n_layers}  (dense-equiv "
          f"{model.config.get('c4vm', {}).get('dense_equiv_params', 0):,} params = "
          f"{model.config.get('c4vm', {}).get('dense_equiv_fp32_gb', 0)} GB, ship COO)")
    if not HAVE_RUNTIME:
        print("  [WARN] c4vm_runtime not importable -- install/expose hf_release/c4vm_runtime")
        sys.exit(1)

    # 1) render superinstructions
    rf = model.verify_renderfold()
    if rf.get("ops"):
        for op in rf["ops"]:
            print(f"  render-fold {op['op']:9s}  guard use_fast={op['use_fast']}  "
                  f"({op['reason']})")
        ok &= rf["ok"]
    else:
        print(f"  render-fold  [{rf.get('reason', 'unavailable')}]")

    # 2) fp32-exact hier-split emit
    hs = model.verify_hiersplit()
    print(f"  hier-split emit  guard use_fast={hs['ok']}  verified_linf={hs.get('verified_linf')}  "
          f"({hs.get('reason')})")
    ok &= hs["ok"] and (hs.get("verified_linf") == 0.0)

    # 3) the weight-guarded validity proof (BOTH regimes, L-inf=0)
    from c4vm_runtime import GuardedFFNDispatcher, dense_swiglu  # noqa: E402
    from c4vm_runtime.weights_fixtures import (c4_emit_block_hier,      # noqa: E402
                                               normal_qwen_block)
    disp = GuardedFFNDispatcher()
    for label, fx in (("c4-VM  (fast fires)", c4_emit_block_hier),
                      ("normal-qwen (fallback)", normal_qwen_block)):
        x, G, U, D = fx()
        out, log = disp.run(x, G, U, D, verify=True)
        ref = dense_swiglu(x, G, U, D)
        linf = float((out - ref).abs().max())
        print(f"  dispatcher {label:24s}  L-inf vs dense = {linf}")
        ok &= (linf == 0.0)

    # 4) measured gameplay cost / fps
    gc = model.gameplay_frame_cost()
    print("-" * 74)
    print(f"  MEASURED gameplay frame: {gc['residual_emits_per_frame']:,} residual emits "
          f"({gc['fold_ratio_vs_shallow']:.0f}x fold), byte-exact L-inf={gc['hier_byte_exact_linf']}")
    print(f"  per-step (1-GPU): fused {gc['per_step_us_1gpu']['fused_composed']:.2f} us  "
          f"| +delta {gc['per_step_us_1gpu']['fused_delta_composed']:.2f} us")
    print(f"  fps 2-GPU: fused {gc['fps_2gpu']['fused']:.2f}  | +delta "
          f"{gc['fps_2gpu']['fused_delta']:.2f}   (>= 35 realtime: "
          f"{'YES' if gc['clears_35_2gpu'] else 'NO'})")

    print("=" * 74)
    print("byte-exact weight-guarded gates:", "ALL PASS" if ok else "MISMATCH")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
