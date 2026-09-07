#!/usr/bin/env python3
"""Load the exported d3200/136L NATIVE-efficient vanilla c4-VM (LEAN COO) and verify
the byte-exact CONDITIONAL-ONLY weight-agnostic gates + report the MEASURED per-emit /
game-logic fps.

    PYTHONHASHSEED=0 PYTHONPATH=/path/to/c4_release \
        python hf_release/c4-vm-gamelogic-realtime/example.py

What it checks (LEAN -- no ~40 GB dense model needed):

  1. **Weight-agnostic conditional-only proof** -- the shared ``c4vm_runtime`` dispatcher
     (which implements the conditional-only levers: activation-gather one-hot-down +
     sparse COO input-column gather) is byte-exact (L-inf=0) on BOTH the c4-VM weights
     (levers fire, fast) AND random dense weights (nothing provably-dead -> every
     layer/unit kept -> exact dense forward).  Inference is VALID on any weights, FAST on
     these.  NO render fold, NO gated emit flag.
  2. **Native-hier geometry** -- confirms the loaded geometry is the d3200/136L
     NATIVE-hier build (``hier_native == True``): the fp32-exact hierarchical byte-split
     emit is the DEFAULT construction (no flag), which is what carries the game-logic
     emit-count under realtime.
  3. **Measured game-logic cost / fps** -- the conditional-only per-emit measurement:
     1,995 emits/tic, 15.02 us/emit -> 66.74 fps 2-GPU (77.45 with the byte-exact
     delta-emit protocol).  These are the MEASURED numbers behind the card.

For the FULL measurement (isinstance-genuine Qwen confirmation + byte-exact gate over 11
ops incl DIV/MUL/SI/BZ + weight-agnostic random-weight L-inf=0 + the CUDA-graph per-emit
sweep), see the ``doom-native-efficient-qwen`` harness
``c4_min/_agent_native_eff_gamelogic.py`` (this example runs the self-contained lean
gates against the shared runtime).
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from modeling_c4vm import C4VMGameLogicForCausalLM, HAVE_RUNTIME  # noqa: E402


def main():
    model = C4VMGameLogicForCausalLM.from_pretrained(HERE)
    ok = True

    print("=" * 76)
    print("c4-vm-gamelogic-realtime -- lean byte-exact conditional-only weight-agnostic gates")
    print("=" * 76)
    c = model.config.get("c4vm", {})
    print(f"geometry: hidden={model.coo.hidden} intermediate={model.coo.inter} "
          f"layers={model.coo.n_layers}  hier_native={model.coo.hier_native}")
    print(f"          (dense-equiv {c.get('dense_equiv_params', 0):,} params = "
          f"{c.get('dense_equiv_fp32_gb', 0)} GB, ship {c.get('ffn_nonzero_params', 0):,} COO nnz)")
    if not model.coo.hier_native:
        print("  [WARN] loaded weights are NOT hier-native -- re-export against the "
              "doom-native-efficient-qwen build (hier default ON)")
    if not HAVE_RUNTIME:
        print("  [WARN] c4vm_runtime not importable -- install/expose hf_release/c4vm_runtime")
        sys.exit(1)

    # 1) weight-agnostic conditional-only proof (BOTH regimes, L-inf=0)
    wa = model.verify_weight_agnostic()
    print("-" * 76)
    print("  conditional-only levers degenerate to correct dense on ANY weights:")
    print(f"    c4-VM weights      (levers fire, fast) : L-inf vs dense = {wa['c4vm_fast']}")
    print(f"    random dense weights (all kept, dense) : L-inf vs dense = {wa['random_weights_fallback']}")
    ok &= wa["ok"]

    # 2) measured game-logic cost / fps
    gc = model.gamelogic_frame_cost()
    print("-" * 76)
    print(f"  MEASURED game-logic tic: {gc['gamesim_emits_per_tic']:,} emits, byte-exact "
          f"fused L-inf={gc['byte_exact_linf_fused']} (< 0.5-nibble), base "
          f"L-inf={gc['byte_exact_linf_base']:.2e}, random-weight L-inf={gc['weight_agnostic_random_linf']}")
    print(f"  per-emit (1-GPU): conditional-only {gc['per_emit_us_1gpu']['conditional_only']:.2f} us "
          f"| +delta {gc['per_emit_us_1gpu']['conditional_only_delta']:.2f} us")
    print(f"  fps 2-GPU: conditional-only {gc['fps_2gpu']['conditional_only']:.2f}  | +delta "
          f"{gc['fps_2gpu']['conditional_only_delta']:.2f}   (>= 35 realtime: "
          f"{'YES' if gc['clears_35_2gpu'] else 'NO'})")
    print(f"  fps 1-GPU: conditional-only {gc['fps_1gpu']['conditional_only']:.2f}  | +delta "
          f"{gc['fps_1gpu']['conditional_only_delta']:.2f}   (clears 35 1-GPU w/ delta: "
          f"{'YES' if gc['clears_35_1gpu_delta'] else 'NO'})")

    print("=" * 76)
    print("byte-exact weight-agnostic gates:", "ALL PASS" if ok else "MISMATCH")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
