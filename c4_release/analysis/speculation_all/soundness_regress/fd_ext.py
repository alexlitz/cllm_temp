#!/usr/bin/env python3
"""Regression: the fd part of the Doom / E1M1 seam state (proof job
ca-verify-e1m1-fdext-cex, branch proof/complete-all-verify,
analysis/proof_ca_verify/e1m1/fd_ext_cex.py part 1).

Hole: the seam ext kept (fd, basename(f.name), offset) and the next lane re-opened
WAD_DIR/basename -- not complete for an OPEN of a path with a directory part ("sub/x"
re-opened as WAD_DIR/x).  Fix (doom_verify.fd_path / fd_reopen): the ext carries the
absolute path of the file the descriptor refers to (/proc/self/fd link), re-opened as is.

Checks, in a temp dir with x = b"AAAA", sub/x = b"BBBB", ../y = b"CCCC" (cwd = WAD_DIR = the
temp dir), on the real E1LaneVerifier._io_ext / _lane_io, LaneVerifier._io_ext /
_lane_io, doom_draft.ext_state and e1m1_verify.draft_ext:
  F1 for each OPEN path in {"x", "./x", "sub/x", "sub/../x", "../y", absolute sub/x,
     a symlink l -> sub/x}: open as the serial DoomIO does, read 1 byte, take the seam ext,
     rebuild the next lane's fd table from it: the next byte equals the serial file's.
  F2 the draft-side ext functions produce the same ext tuple as the lane side for the
     same open file (so honest drafts still pass C3_seam_io).
  F3 control: the pre-fix rule (basename under WAD_DIR) differs on "sub/x".
PROOF_RESULT: PROVEN iff F1-F3 hold (TEST over these paths; the stated assumption is
that opened files are not modified during the run).
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CR = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REPO = os.path.dirname(CR)
DOOM = os.path.join(CR, "analysis", "speculation_all", "doom")
DI = os.path.join(CR, "c4_min", "doom_indefinite")
sys.path.insert(0, os.path.join(REPO, "hf_release", "c4-vm-minflop"))
for p in (DOOM, os.path.join(DOOM, "vendor"), DI):
    sys.path.insert(0, p)
os.environ.setdefault("OMP_NUM_THREADS", "1")


def main():
    import torch
    torch.set_num_threads(1)
    import e1m1_verify as E
    import doom_verify as DV
    import doom_draft as D
    from c4vm_minflop import isa
    root = tempfile.mkdtemp(prefix="fdext_regress_")
    d = os.path.join(root, "wad")
    os.makedirs(os.path.join(d, "sub"))
    open(os.path.join(d, "x"), "wb").write(b"AAAA")
    open(os.path.join(d, "sub", "x"), "wb").write(b"BBBB")
    open(os.path.join(root, "y"), "wb").write(b"CCCC")
    os.symlink(os.path.join(d, "sub", "x"), os.path.join(d, "l"))
    cwd = os.getcwd()
    os.chdir(d)
    DV.WAD_DIR = d
    D.WAD_DIR = d
    lv_e = E.E1LaneVerifier([(isa.HALT, 0)], 1, 1)
    lv_d = DV.LaneVerifier([(isa.HALT, 0)], 1, 1)
    host = E.LiteHost().state(b"")
    paths = ["x", "./x", "sub/x", "sub/../x", "../y", os.path.join(d, "sub", "x"), "l"]
    rows, f1, f2 = [], True, True
    try:
        for p in paths:
            for tag, lv, ext0 in (("e1m1", lv_e, ((), 3, host)), ("doom", lv_d, ((), 3))):
                io, _ = lv._lane_io(0, ext0)
                f = open(p, "rb")                      # == DoomIO OPEN of path p (cwd = WAD_DIR)
                io._doom_fds[3] = f
                io._next_fd = 4
                f.read(1)
                ext = type(lv)._io_ext(io)
                class _Dr:                             # noqa: E306  F2: draft side, same file
                    files = {3: f}
                    next_fd = 4
                    stdout = b""
                    host = E.LiteHost()
                dext = E.draft_ext(_Dr()) if tag == "e1m1" else D.ext_state(_Dr())
                serial_next = f.read(1)
                io2, _ = lv._lane_io(0, ext)           # the next lane's reconstruction
                lane_next = io2._doom_fds[3].read(1)
                ok = serial_next == lane_next
                f1 &= ok
                if tag == "e1m1":
                    same = dext[:2] == ext[:2]
                else:
                    same = dext == ext
                f2 &= same
                rows.append(dict(machine=tag, path=p, ext_fds=ext[0], serial_next=serial_next,
                                 lane_next=lane_next, ok=ok, draft_ext_equal=same))
                f.close()
                for g in list(io._doom_fds.values()) + list(io2._doom_fds.values()):
                    g.close()
        # F3 control: pre-fix rule
        f = open("sub/x", "rb")
        f.read(1)
        old = open(os.path.join(d, os.path.basename(f.name)), "rb")
        old.seek(f.tell())
        f3 = old.read(1) != f.read(1)
        f.close(); old.close()
    finally:
        os.chdir(cwd)
    for r in rows:
        print(r)
    print("F1", f1, "F2", f2, "F3 (control differs)", f3)
    if f1 and f2 and f3:
        print(f"PROOF_RESULT: PROVEN fd seam ext complete on {len(paths)} OPEN path forms x 2 "
              f"verifiers (next byte after the seam == serial; draft ext == lane ext); the "
              f"pre-fix basename rule differs on 'sub/x' (control)")
        return 0
    print(f"PROOF_RESULT: REFUTED F1={f1} F2={f2} F3={f3}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
