#!/usr/bin/env python3
"""Measure the fp32-limb machine's nonzero-weight census FROM THIS PACKAGE.

Same methodology as the research ``examples/fp64_vs_fp32_census_and_pythia_fit.py::
fp32_limb_census`` — the deployed (#960) state: §593 SwiGLU MUL fold ON, bit-serial
bitwise cell with the SwiGLU product ON, fp32 cells.  Reports the assembled
machine's UNROLLED / LOOPED nonzeros, the distinct-value count, the component
breakdown, and the I/O head.

    python tools/census.py
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch  # noqa: E402

from c4vm_minflop_mixed import vm_fullisa as FI  # noqa: E402
from c4vm_minflop_mixed.vm_fullisa import (assembled_machine_census,  # noqa: E402
                                          census_delta_vs_lut,
                                          syscall_param_account)
from c4vm_minflop_mixed.cells import ArithCell, MemoryCAMCell  # noqa: E402
from c4vm_minflop_mixed.vm_fullisa import BitSerialBitwise  # noqa: E402
from c4vm_minflop_mixed import limbs as FO  # noqa: E402


def fp32_limb_census() -> dict:
    FO.USE_SWIGLU_MUL_593 = True                      # the deployed #960 state
    cen = assembled_machine_census()
    acct = syscall_param_account()
    # distinct values of the real fp32 cells + the sequencer framing constants
    vals = set()
    for cell in (ArithCell(torch.float32), MemoryCAMCell(),
                 BitSerialBitwise(32, torch.float32, use_swiglu_product=True)):
        for p in cell.parameters():
            for v in p.detach().flatten().tolist():
                if v != 0:
                    vals.add(round(float(v), 9))
    vals |= {1.0, 4.0, 8.0, 256.0}
    return {
        "looped": cen["looped"]["TOTAL"],
        "unrolled": cen["unrolled"]["TOTAL"],
        "distinct": len(vals),
        "looped_breakdown": cen["looped"],
        "unrolled_breakdown": cen["unrolled"],
        "delta_vs_lut": census_delta_vs_lut(),
        "syscall_39op_looped": acct["full_39op_looped"],
        "syscall_39op_unrolled": acct["full_39op_unrolled"],
        "io_head_nonzero": acct["delta_vs_31op"],
        "io_head_detail": acct["neural_io_stdin_head"]["detail"],
    }


if __name__ == "__main__":
    out = fp32_limb_census()
    print(json.dumps(out, indent=1, default=str))
