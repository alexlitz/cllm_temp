#!/usr/bin/env python3
"""probe_r7_lanes.py -- W-R7: reproduce the D7c 8/4794 decode-assert mismatch
under the HARNESS import scope with FULL lane detail, and A/B it against
alternative scopes (repo/HEAD, or single-module overlay scopes), without
touching the pinned aug8 tree (runtime attribute wrapping only -- the W-SE
probe method, extended).

Scopes (--scope):
  harness : sys.path = [aug8, doom] exactly like proof_e2e.py's D7c subprocess
            -> the pinned dim-1224 build (the one that reported 8/4794)
  custom  : sys.path = [<--scope-dir>, aug8, doom] -> a bisection overlay scope
            built by make_scope.py (single modules reverted/swapped)

The REAL pinned pipeline module (aug8/c4_min/_agent_drawpatch_e2e_pipeline.py)
is loaded from file and its REAL main() is executed with --n-frames 3, exactly
like the D7c subprocess.  Three module attributes are wrapped AT RUNTIME:
  e2e.build_doom_draft            -> capture the draft (d.frames = per-step op)
  e2e._dispatch                   -> capture dispatch outputs (warmup + verify);
                                     after the verify call a private exception
                                     stops main() before the timed frame loops
  PS.build_schedule_tables_only   -> capture the want-tables schedule + the model
The lane formula is the pipeline's own (pc|ax|sp|bp, halt-lane ax-only, files
excluded).  Also recorded: built dim/blocks, a streaming sha256 of the built
state_dict (build determinism evidence), torch/GPU/env provenance, and the
resolved __file__ of every c4_min module on the build/dispatch path.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys

p = argparse.ArgumentParser()
p.add_argument("--scope", default="harness", choices=["harness", "custom"])
p.add_argument("--scope-dir", default=None)
p.add_argument("--out", required=True)
p.add_argument("--device", default="cuda:0")
p.add_argument("--n-frames", type=int, default=3)
p.add_argument("--aug8", default="/home/alexlitz/.claude/jobs/89327063/tmp/wd/aug8_root")
p.add_argument("--doom", default="/home/alexlitz/Documents/misc/c4_doom")
p.add_argument("--keep-frame-loops", action="store_true",
               help="do NOT stop after the verify (run the timed loops too)")
args = p.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))

# --- the D7c subprocess import order, verbatim --------------------------------
sys.path.insert(0, args.doom)
sys.path.insert(0, args.aug8)
if args.scope == "custom":
    assert args.scope_dir
    sys.path.insert(0, os.path.abspath(args.scope_dir))

PIPE = os.path.join(args.aug8, "c4_min/_agent_drawpatch_e2e_pipeline.py")


def main() -> int:
    import torch

    scope_paths = list(sys.path[:4])
    spec = importlib.util.spec_from_file_location("e2e", PIPE)
    e2e = importlib.util.module_from_spec(spec)
    sys.modules["e2e"] = e2e
    spec.loader.exec_module(e2e)

    import c4_min
    PS = sys.modules["c4_min.precomputed_schedule"]
    cap: dict = {}
    calls = {"dispatch": 0}

    orig_draft = e2e.build_doom_draft

    def draft(nsteps):
        d = orig_draft(nsteps)
        cap["draft"] = d
        return d

    e2e.build_doom_draft = draft

    orig_bst = PS.build_schedule_tables_only

    def bst(*a, **k):
        r = orig_bst(*a, **k)
        cap["s_ver"] = r
        if "model" not in cap and len(a) >= 2:
            cap["model"], cap["L"] = a[0], a[1]
        return r

    PS.build_schedule_tables_only = bst
    orig_disp = e2e._dispatch

    class StopAfterVerify(Exception):
        pass

    def disp(sched, sg, dev, n, block0_dk, h0dk=None):
        out = orig_disp(sched, sg, dev, n, block0_dk, h0dk)
        calls["dispatch"] += 1
        cap[f"dispatch_{calls['dispatch']}"] = out
        if calls["dispatch"] == 2 and not args.keep_frame_loops:
            raise StopAfterVerify()
        return out

    e2e._dispatch = disp

    rc = 0
    main_exc = None
    try:
        e2e.main(["--device", args.device, "--n-frames", str(args.n_frames)])
    except StopAfterVerify:
        main_exc = "StopAfterVerify (verify pass captured; frame loops skipped)"
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else 1
        if not isinstance(e.code, int):
            main_exc = f"SystemExit: {e.code}"
    except Exception as e:                      # record verbatim, keep captures
        main_exc = f"{type(e).__name__}: {e}"
        rc = 1

    out = dict(scope=args.scope, scope_dir=args.scope_dir,
               scope_paths=scope_paths,
               c4_min=os.path.dirname(c4_min.__file__),
               pipeline=PIPE,
               torch=torch.__version__, cuda=torch.version.cuda,
               main_rc=rc, main_exc=main_exc,
               env_c4={k: v for k, v in os.environ.items() if k.startswith("C4_")
                       or k in ("OMP_NUM_THREADS", "PYTHONHASHSEED",
                                "PYTORCH_CUDA_ALLOC_CONF")})
    try:
        out["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        out["gpu"] = None

    if "s_ver" not in cap or "dispatch_2" not in cap:
        out["fail"] = ("verify pass not captured: "
                       f"{main_exc!r}; dispatch_calls={calls['dispatch']}")
        json.dump(out, open(args.out, "w"), indent=1, default=str)
        print(json.dumps(out, indent=1, default=str))
        return 1

    # module provenance: every loaded c4_min module's __file__
    prov = {}
    for name, mod in sorted(sys.modules.items()):
        if name.startswith("c4_min") and getattr(mod, "__file__", None):
            prov[name] = mod.__file__
    out["c4_min_modules_resolved"] = prov

    s_ver = cap["s_ver"]
    d = cap.get("draft")
    model = cap.get("model")
    if model is not None:
        try:
            out["built"] = dict(blocks=len(model.blocks),
                                dim=int(model.embed.shape[1]))
        except Exception as e:
            out["built_err"] = f"{type(e).__name__}: {e}"
        try:
            h = hashlib.sha256()
            nparams = 0
            sd = model.state_dict()
            for k in sorted(sd.keys()):
                t = sd[k].detach().to(torch.float64).cpu().numpy().ravel()
                h.update(k.encode())
                h.update(t.tobytes())
                nparams += int(t.size)
            out["state_dict_sha256"] = h.hexdigest()
            out["state_dict_tensors"] = len(sd)
            out["state_dict_params"] = nparams
        except Exception as e:
            out["state_dict_hash_err"] = f"{type(e).__name__}: {e}"

    MASK = 0xFFFFFFFF
    ser_pc, ser_sp, ser_bp, ser_ax = cap["dispatch_2"]
    ser_ax = ser_ax & MASK
    want_pc, want_ax = s_ver.want_pc, s_ver.want_ax & MASK
    want_sp, want_bp = s_ver.want_sp, s_ver.want_bp
    is_file, is_halt = s_ver.is_file, s_ver.is_halt
    bad_normal = ((ser_pc != want_pc) | (ser_ax != want_ax) |
                  (ser_sp != want_sp) | (ser_bp != want_bp))
    bad = torch.where(is_halt, ser_ax != want_ax, bad_normal) & (~is_file)
    n_bad = int(bad.sum())
    lanes = bad.nonzero().flatten().cpu().tolist()

    out.update(n_lanes=n_bad, n_total=int(bad.numel()), lanes=lanes)
    detail = []
    if d is not None:
        frames = d.frames
        for i in lanes:
            fr = dict(frames[i]) if i < len(frames) else {}
            frp = dict(frames[i - 1]) if 0 < i - 1 < len(frames) else {}
            row = dict(
                lane=int(i), op=fr.get("op"), op_prev=frp.get("op"),
                is_file=bool(is_file[i]), is_halt=bool(is_halt[i]),
                pc=[int(want_pc[i]), int(ser_pc[i])],
                ax=[int(want_ax[i]), int(ser_ax[i])],
                sp=[int(want_sp[i]), int(ser_sp[i])],
                bp=[int(want_bp[i]), int(ser_bp[i])],
                draft_frame={k: (v if isinstance(v, (int, bool)) else str(v))
                             for k, v in fr.items()},
                draft_frame_prev={k: (v if isinstance(v, (int, bool)) else str(v))
                                  for k, v in frp.items()})
            row["channels"] = [c for c, a, b in (
                ("pc", ser_pc[i], want_pc[i]), ("ax", ser_ax[i], want_ax[i]),
                ("sp", ser_sp[i], want_sp[i]), ("bp", ser_bp[i], want_bp[i]))
                if int(a) != int(b)]
            detail.append(row)
        out["lane_gaps"] = sorted(set(b - a for a, b in zip(lanes, lanes[1:])))
    out["lane_detail"] = detail

    if "dispatch_1" in cap:
        w_pc, w_sp, w_bp, w_ax = cap["dispatch_1"]
        w_ax = w_ax & MASK
        d12 = int(((w_pc != ser_pc) | (w_ax != ser_ax) |
                   (w_sp != ser_sp) | (w_bp != ser_bp)).sum())
        out["warmup_vs_verify_dispatch_diff_lanes"] = d12

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1, default=str)
    print(f"\n[probe] scope={args.scope} mismatches: {n_bad} / {bad.numel()}")
    for r in detail[:16]:
        print(f"  lane {r['lane']:>5} op={r.get('op')}/prev={r.get('op_prev')} "
              f"ch={r['channels']} pc={r['pc']} ax={r['ax']} sp={r['sp']} "
              f"bp={r['bp']}")
    print(f"[probe] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
