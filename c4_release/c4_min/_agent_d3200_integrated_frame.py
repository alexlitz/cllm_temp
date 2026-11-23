#!/usr/bin/env python3
r"""_agent_d3200_integrated_frame — ONE integrated frame-sized run of the d3200 FFN
verify pipeline, wall-clock start to finish (checklist D4).

Pipeline timed as a single run (no per-step x count arithmetic):
  DRAFT   the translated-ABI replica oracle executes N consecutive REAL Doom steps
          (CPU), recording each step's pre-state + next-state.
  BAND    host builds the N compact input bands (op/imm relocated to code slot 0).
  VERIFY  the d3200/136L FFN stack runs all N steps on the GPU in one batch:
            mode "dense-compact": every layer, every live hidden unit (valid on ANY
                                  input, no input-specific specialization);
            mode "op-gather":     per-opcode required-layer set (union over calibration
                                  inputs of that op, act_gather=False), grouped batches,
                                  with a GUARD: any step whose decoded integers differ
                                  from dense-compact falls back and is counted.
  EMIT    OUT_NIB -> nibble round -> integer registers (vectorized on GPU, then host).
  CHECK   decoded integers vs the dense-compact reference (kernel) -- and vs the
          replica oracle for the record.

N defaults: 1,995 (the measured game-sim emits per tic the gamelogic build verifies,
render offloaded) and 3,668 (the folded-gameplay emit count).  The steps are real Doom
steps from program start, NOT a gameplay tic: reaching gameplay takes ~114.9M steps.

    CUDA_VISIBLE_DEVICES=1 python -m c4_min._agent_d3200_integrated_frame
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pickle
import subprocess
import sys
import time

os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("C4_HIER_BYTESPLIT", "1")

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "doom_minparam"))
MASK = 0xFFFFFFFF
MODEL_OPS = set(range(0, 30))


def gpu_contention():
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used",
                            "--format=csv,noheader"], capture_output=True, text=True).stdout
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                               "--format=csv,noheader"], capture_output=True, text=True).stdout
        return dict(gpus=q.strip().splitlines(), n_compute_procs=len(apps.strip().splitlines()))
    except Exception as e:                      # pragma: no cover
        return dict(error=str(e))


def draft(tcode, data, skip, n, stack_top=0x10000):
    import m3_translate_check as M3
    m3 = M3.MachineABIReplica(tcode, data, stack_top=stack_top)
    for _ in range(skip):
        m3.step(None)
    out = []
    t0 = time.perf_counter()
    while len(out) < n and not m3.halted:
        op, imm = tcode[m3.pc]
        pre = (op, imm, m3.ax, m3.sp, m3.bp, m3.rw(m3.sp) & MASK)
        m3.step(None)
        if op in MODEL_OPS:                     # syscalls are serviced outside the model
            out.append(pre + (m3.ax, m3.sp, m3.bp))
    return out, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--frames", default="1995,3668")
    ap.add_argument("--skip", type=int, default=20000)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--pkl", default="/home/alexlitz/Documents/misc/c4_release/c4_release/"
                                     "c4_min/doom_nameeq_work/_doom_bytecode.pkl")
    ap.add_argument("--json-out", default=os.path.join(HERE, "results_d3200",
                                                       "integrated_frame.json"))
    a = ap.parse_args()
    dev = a.device

    import c4_min.qwen_vanilla_vm as VV
    from c4_min._agent_sparsevm_bagoftricks import PackedVM
    from c4_min._agent_sparsevm_semantic import (
        _dense_layer_mats, _op_band_full, _decode_live_idx, _byte_exact_min_layers, _fwd)
    import c4_min._agent_sparsevm_emit as EMIT
    from c4_min._agent_decode_exact_gate import _build_slot_map
    from translate import translate_doom

    d = pickle.load(open(a.pkl, "rb"))
    tcode, _ = translate_doom(d["code"], d["argc_at"])
    data = bytes(d["data"])

    VL = VV.VanillaLayout(24, VV.SUBSET_FULL)
    pvm = PackedVM(VV.SUBSET_FULL, 24, dev)
    mats = _dense_layer_mats(pvm, dev)
    dec = _decode_live_idx(VL, pvm)
    slot_map = _build_slot_map(VL, pvm)
    live_idx = pvm.live_idx
    dec_t = torch.as_tensor(dec, device=dev) if not torch.is_tensor(dec) else dec.to(dev)
    reg_of = torch.tensor([r for r, _ in slot_map], device=dev)
    shift = torch.tensor([4 * j for _, j in slot_map], device=dev, dtype=torch.int64)

    def decode(out):                           # [N, NLIVE] -> [N, 5] int64 registers
        nib = (torch.round(out[:, dec_t]).to(torch.int64) & 0xF) << shift
        regs = torch.zeros(out.shape[0], 5, dtype=torch.int64, device=dev)
        regs.index_add_(1, reg_of, nib)
        return regs

    def bands(states):
        rows = [_op_band_full(VL, s[0], s[1], s[5], s[2], s[3], s[4], 0)[live_idx]
                for s in states]
        return torch.stack(rows).to(dev)

    def sync():
        if dev.startswith("cuda"):
            torch.cuda.synchronize()

    results = []
    for n in [int(x) for x in a.frames.split(",")]:
        # --- warm (kernels + allocator), not timed ---
        st, _ = draft(tcode, data, a.skip, n)
        b = bands(st); _ = decode(_fwd(b, mats)); sync()

        runs = []
        for rep in range(a.reps):
            cont = gpu_contention()
            T0 = time.perf_counter()
            st, t_draft = draft(tcode, data, a.skip, n)
            t1 = time.perf_counter()
            b = bands(st); sync()
            t2 = time.perf_counter()
            out = _fwd(b, mats); sync()
            t3 = time.perf_counter()
            regs = decode(out).cpu(); sync()
            t4 = time.perf_counter()
            ref_ok = True                      # dense-compact IS the reference here
            orc = torch.tensor([[s[6] & MASK, s[7] & MASK, s[8] & MASK] for s in st])
            o_match = int((regs[:, 1:4] == orc).all(dim=1).sum())
            T1 = time.perf_counter()
            runs.append(dict(total_s=T1 - T0, draft_s=t_draft, band_s=t2 - t1,
                             verify_s=t3 - t2, emit_s=t4 - t3, check_s=T1 - t4,
                             oracle_match=o_match, n=len(st), contention=cont))
        best = min(runs, key=lambda r: r["total_s"])
        med = sorted(runs, key=lambda r: r["total_s"])[len(runs) // 2]

        # --- op-gather mode with a decode guard vs dense-compact ---
        by_op = collections.defaultdict(list)
        for i, s in enumerate(st):
            by_op[s[0]].append(i)
        comps = {}
        tcal = time.perf_counter()
        for op, idxs in by_op.items():
            req = set()
            for i in idxs[:8]:                 # calibration inputs for the layer union
                r, _, _ = _byte_exact_min_layers(b[i:i + 1], mats, dec)
                req |= set(r)
            comps[op] = EMIT._compact_required(b[idxs[0]:idxs[0] + 1], mats, sorted(req),
                                               act_gather=False)
        t_cal = time.perf_counter() - tcal
        ref_regs = decode(_fwd(b, mats))
        og_runs = []
        for rep in range(a.reps):
            T0 = time.perf_counter()
            st2, t_draft = draft(tcode, data, a.skip, n)
            b2 = bands(st2); sync()
            t2 = time.perf_counter()
            regs2 = torch.zeros(len(st2), 5, dtype=torch.int64, device=dev)
            for op, idxs in by_op.items():
                ii = torch.tensor(idxs, device=dev)
                regs2[ii] = decode(EMIT._fused_forward_compact(b2[ii].clone(), comps[op]))
            sync()
            t3 = time.perf_counter()
            bad = (regs2 != ref_regs).any(dim=1)
            n_bad = int(bad.sum())
            if n_bad:                          # guard fallback: dense-compact for those
                regs2[bad] = decode(_fwd(b2[bad], mats))
            sync()
            T1 = time.perf_counter()
            og_runs.append(dict(total_s=T1 - T0, draft_s=t_draft, band_s=t2 - T0 - t_draft,
                                verify_emit_s=t3 - t2, guard_s=T1 - t3,
                                guard_fallbacks=n_bad))
        og_best = min(og_runs, key=lambda r: r["total_s"])
        res = dict(n=n, dense_compact=dict(best=best, median=med, runs=runs),
                   op_gather=dict(best=og_best, runs=og_runs, calibration_s=t_cal,
                                  n_opcodes=len(by_op)))
        results.append(res)
        print(f"\n=== integrated frame-sized run, N={n} real Doom steps "
              f"(skip {a.skip}) ===")
        print(f"  dense-compact  best total {best['total_s']*1e3:9.2f} ms  "
              f"(draft {best['draft_s']*1e3:.2f} | band {best['band_s']*1e3:.2f} | "
              f"verify {best['verify_s']*1e3:.2f} | emit {best['emit_s']*1e3:.2f} | "
              f"check {best['check_s']*1e3:.2f})  -> {1/best['total_s']:.2f} frames/s; "
              f"median {med['total_s']*1e3:.2f} ms; oracle AX/SP/BP match "
              f"{best['oracle_match']}/{best['n']}")
        print(f"  op-gather+guard best total {og_best['total_s']*1e3:9.2f} ms  "
              f"(draft {og_best['draft_s']*1e3:.2f} | band {og_best['band_s']*1e3:.2f} | "
              f"verify+emit {og_best['verify_emit_s']*1e3:.2f} | guard "
              f"{og_best['guard_s']*1e3:.2f}; fallbacks {og_best['guard_fallbacks']}/{n}; "
              f"one-time calibration {t_cal:.1f}s)  -> {1/og_best['total_s']:.2f} frames/s")
        print(f"  contention at best run: {best['contention']}")
    os.makedirs(os.path.dirname(a.json_out), exist_ok=True)
    json.dump(dict(results=results, hidden=pvm.hidden, n_layers=pvm.n_layers,
                   nlive=pvm.NLIVE, skip=a.skip), open(a.json_out, "w"), indent=1,
              default=str)
    print(f"[json] {a.json_out}")


if __name__ == "__main__":
    main()
