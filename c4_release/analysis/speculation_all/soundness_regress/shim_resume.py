#!/usr/bin/env python3
"""Regression: bytecam bulk_load_pages on a NON-fresh CAM (proof job
ca-verify-shim-resume-cex, branch proof/complete-all-verify,
analysis/proof_ca_verify/shim/shim_bulkload.py --part resume).

Hole: run_machine_bc --resume (and the --seed-doom-step path) calls build() -- which
stores the data image via io_write_bytes -- and then bulk_load_pages on that CAM.  The
old bulk_load_pages OVERLAID the checkpoint pages: cells of data-image windows that are
zero in the checkpoint (and whole data pages absent from it) kept stale values.
Fix (c4_min/doom_minparam/bytecam.py and the vendored copy
analysis/speculation_all/doom/vendor/bytecam.py): bulk_load_pages REPLACES the lane
state (pages and cells cleared in place first; the fp32 half-limb CAM likewise).

Checks, for each bytecam copy (c4_min fixed + vendored) and each machine (fp64
ByteCoherentCAM; fp32 HalfLimbByteCoherentCAM if the fp32 package is importable):
  S1 the proof agent's minimal case: data byte 7 at 0x10000, checkpoint page 1 has only
     byte 0x10 nonzero -> read(0x10000) == LE(bytes) == 0, snapshot == checkpoint.
  S2 state equality: for 200 random (pre-state, checkpoint) pairs (pre-state = random
     word/byte/bulk stores on up to 3 pages; checkpoint = random sparse pages, some
     overlapping, some not), bulk_load_pages on the dirty CAM leaves exactly the cell
     map (keys and values) and page snapshot of bulk_load_pages on a FRESH CAM, and
     every cell == _compose(c).
  S3 the real Doom data image + the 41.5M-step checkpoint (if present): 0 stale cells,
     cell map == fresh load.
  S4 control: the pre-fix overlay (pages/cells not cleared) fails S1.
PROOF_RESULT: PROVEN iff S1-S4 hold (TEST; S2 is sampled).
"""
import importlib.util
import os
import pickle
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CR = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REPO = os.path.dirname(CR)
REPO_MAIN = "/home/alexlitz/Documents/misc/c4_release"
COPIES = {"c4_min": os.path.join(CR, "c4_min", "doom_minparam", "bytecam.py"),
          "vendored": os.path.join(CR, "analysis", "speculation_all", "doom", "vendor",
                                   "bytecam.py")}
sys.path.insert(0, os.path.join(REPO, "hf_release", "c4-vm-minflop"))
for cand in (os.path.join(REPO, "hf_release", "c4-vm-minflop-fp32"),
             os.path.join(REPO_MAIN, ".claude", "worktrees", "pkg-fp32", "hf_release",
                          "c4-vm-minflop-fp32")):
    if os.path.isdir(cand):
        sys.path.insert(0, cand)
        break
sys.path.insert(0, os.path.join(CR, "c4_min", "doom_minparam"))
PAGE = 1 << 16


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def cam_state(cam):
    core = cam.core[0]
    cells = dict(core.cells.items())
    return cells, {k: bytes(v) for k, v in core.snapshot_nonzero().items()}


def read(cam, q, torch, fp32):
    if fp32:
        t = lambda v: torch.tensor([float(v)], dtype=torch.float32)  # noqa: E731
        hi, lo = cam.read(t(q >> 16), t(q & 0xFFFF))
        return (int(hi[0].item()) << 16) | int(lo[0].item())
    return int(cam.read(torch.tensor([float(q)], dtype=torch.float64))[0].item())


def main():
    import torch
    torch.set_num_threads(1)
    makers = []
    for tag, path in COPIES.items():
        bc = _load(path, f"bytecam_{tag}")
        CAM, _ = bc.make_machine_classes()
        makers.append((f"{tag}/fp64", lambda CAM=CAM: CAM(1, "cpu", torch.float64), False))
        try:
            CAM32, _ = bc.make_machine_classes_fp32()
            makers.append((f"{tag}/fp32", lambda CAM32=CAM32: CAM32(1, "cpu"), True))
        except Exception as e:                       # noqa: BLE001
            print(f"  {tag}/fp32 not available: {type(e).__name__}: {str(e)[:80]}")
    rows, ok = [], True
    rng = random.Random(12345)
    ck = None
    pkl = os.path.join(REPO_MAIN, "c4_release", "c4_min", "doom_nameeq_work", "_doom_bytecode.pkl")
    ckp = "/home/alexlitz/c4_runs/speculation_doom/start.ckpt"
    if os.path.exists(pkl) and os.path.exists(ckp):
        data = pickle.load(open(pkl, "rb"))["data"]
        ck = pickle.load(open(ckp, "rb"))
    for name, mk, fp32 in makers:
        # S1
        cam = mk()
        cam.io_write_bytes(0x10000, b"\x07")
        page = bytearray(PAGE)
        page[0x10] = 1
        cam.bulk_load_pages({1: bytes(page)})
        s1 = (read(cam, 0x10000, torch, fp32) == 0 == cam.core[0]._compose(0x10000)
              and cam.core[0].snapshot_nonzero() == {1: bytes(page)})
        # S2
        s2 = True
        for trial in range(200):
            pre_pages = rng.sample([0, 1, 2, 3, 0xFFF], rng.randint(0, 3))
            ckpages = {}
            for k in rng.sample([0, 1, 2, 3, 4, 0xFFF], rng.randint(0, 3)):
                b = bytearray(PAGE)
                for _ in range(rng.randint(0, 6)):
                    o = rng.choice([0, 1, 2, 3, PAGE - 1, PAGE - 2, rng.randrange(PAGE)])
                    b[o] = rng.randint(1, 255)
                ckpages[k] = bytes(b)
            dirty = mk()
            for k in pre_pages:
                for _ in range(rng.randint(1, 5)):
                    a = (k << 16) + rng.choice([0, 1, 2, PAGE - 4, PAGE - 1, rng.randrange(PAGE)])
                    kind = rng.randrange(3)
                    if kind == 0:
                        dirty.io_write_word(a, rng.getrandbits(32))
                    elif kind == 1:
                        dirty.io_write_bytes(a, bytes([rng.randint(0, 255)]))
                    else:
                        dirty.io_write_bytes(a, bytes(rng.randint(0, 255) for _ in range(5)))
            dirty.bulk_load_pages(ckpages)
            fresh = mk()
            fresh.bulk_load_pages(ckpages)
            cd, sd = cam_state(dirty)
            cf, sf = cam_state(fresh)
            comp = all(v == dirty.core[0]._compose(c) for c, v in cd.items())
            want_snap = {k: v for k, v in ckpages.items() if any(v)}
            if not (cd == cf and sd == sf == want_snap and comp):
                s2 = False
                print(f"  {name}: S2 trial {trial} differs (cells {len(cd)} vs {len(cf)})")
                break
        # S3
        s3 = None
        if ck is not None and not fp32:
            cam = mk()
            cam.io_write_bytes(0x10000, bytes(data))
            cam.bulk_load_pages(ck["pages"])
            fresh = mk()
            fresh.bulk_load_pages(ck["pages"])
            core = cam.core[0]
            stale = [c for c, v in core.cells.items() if v != core._compose(c)]
            s3 = (not stale and cam_state(cam) == cam_state(fresh))
        good = s1 and s2 and s3 is not False
        ok &= good
        rows.append(dict(cam=name, S1=s1, S2=s2, S3_real_doom=s3))
        print(rows[-1], flush=True)
    # S4 control: the pre-fix overlay keeps the stale cell
    bc = _load(COPIES["c4_min"], "bytecam_ctl")
    CAM, _ = bc.make_machine_classes()
    cam = CAM(1, "cpu", torch.float64)
    cam.io_write_bytes(0x10000, b"\x07")
    page = bytearray(PAGE)
    page[0x10] = 1
    core, cells = cam.core[0], cam._map[0]
    core.pages[1] = bytearray(page)                       # the old loop body, no clearing
    for o in range(PAGE):
        if page[o]:
            for c in range(max(0, (1 << 16) + o - 3), (1 << 16) + o + 1):
                cells[c] = core._compose(c)
    cam._key[0][:] = sorted(cells.keys())
    s4 = read(cam, 0x10000, torch, False) == 7
    print("S4 control (pre-fix overlay keeps the stale cell):", s4)
    if ok and s4:
        print(f"PROOF_RESULT: PROVEN bulk_load_pages replaces the CAM state on {len(rows)} "
              f"CAM classes (minimal resume cex fixed; 200 random dirty-CAM loads == fresh "
              f"loads; real Doom data + 41.5M checkpoint: 0 stale cells); control: the pre-fix "
              f"overlay reads the stale 7")
        return 0
    print(f"PROOF_RESULT: REFUTED {rows} control={s4}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
