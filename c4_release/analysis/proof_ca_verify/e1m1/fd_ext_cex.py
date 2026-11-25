#!/usr/bin/env python3
"""The fd part of the E1M1 / Doom seam state, ext = ((fd, basename(f.name), f.tell()), ...),
next_fd), and when it is complete.

Part 1 (EXPECTED REFUTED, real code): ext is NOT complete state for an OPEN whose path
has a directory component that does not resolve to WAD_DIR.  The serial DoomIO OPEN
does ``open(path, "rb")`` relative to the cwd; LaneVerifier._io_ext keeps only the
basename and LaneVerifier._lane_io re-opens ``WAD_DIR/basename`` for the next lane.
In a temp dir with x = b"AAAA" and sub/x = b"BBBB": the serial file opened as "sub/x"
read 1 byte, the seam ext is ((3, 'x', 1),), and the next lane's file yields b"A" where
the serial file yields b"B".  (Real _io_ext / _lane_io of E1LaneVerifier.)

Part 2 (BATTERY, informational): every OPEN the E1M1 image performs in the first
--seconds of the plain-bytes reference (signed-divide stream, cwd = WAD_DIR) with its
path and result -- the domain condition is "every successfully opened path p satisfies
realpath(p) == realpath(WAD_DIR/basename(p))".
"""
import argparse
import json
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CR = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REPO = os.path.dirname(CR)
DOOM = os.path.join(CR, "analysis", "speculation_all", "doom")
DI = os.path.join(CR, "c4_min", "doom_indefinite")
sys.path.insert(0, os.path.join(REPO, "hf_release", "c4-vm-minflop"))
for p in (DOOM, os.path.join(DOOM, "vendor"), DI):
    sys.path.insert(0, p)
os.environ.setdefault("OMP_NUM_THREADS", "1")


def part1():
    import torch
    torch.set_num_threads(1)
    import e1m1_verify as E
    import doom_verify as DV
    from c4vm_minflop import isa
    lv = E.E1LaneVerifier([(isa.HALT, 0)], 1, 1)
    d = tempfile.mkdtemp(prefix="fdext_")
    os.makedirs(os.path.join(d, "sub"))
    open(os.path.join(d, "x"), "wb").write(b"AAAA")
    open(os.path.join(d, "sub", "x"), "wb").write(b"BBBB")
    cwd = os.getcwd()
    os.chdir(d)
    DV.WAD_DIR = d
    try:
        host = E.LiteHost().state(b"")
        io, _shim = lv._lane_io(0, ((), 3, host))
        f = open("sub/x", "rb")                    # == DoomIO OPEN of the path "sub/x"
        io._doom_fds[3] = f
        io._next_fd = 4
        f.read(1)
        ext = E.E1LaneVerifier._io_ext(io)
        serial_next = f.read(1)
        io2, _ = lv._lane_io(0, ext)                # the next lane's reconstruction
        lane_next = io2._doom_fds[3].read(1)
    finally:
        os.chdir(cwd)
    return dict(seam_ext_fds=ext[0], next_fd=ext[1], serial_next_byte=serial_next,
                lane_next_byte=lane_next, differs=serial_next != lane_next)


def part2(seconds):
    import common as C
    from translate_signed import translate_doom_signed
    code, data, argc_at, hdr = C.load_c4img(C.IMG)
    tcode, _ = translate_doom_signed(code, argc_at)
    cwd = os.getcwd()
    os.chdir(C.WAD_DIR)
    Ref = C.make_reference_class()
    opens = []

    class R(Ref):
        def syscall(self, op, argv):
            r = super().syscall(op, argv)
            if op == 30:
                s, a = bytearray(), argv[0]
                while len(s) < 4096:
                    b = self.flat.rb(a)
                    if not b:
                        break
                    s.append(b)
                    a += 1
                p = s.decode("latin-1")
                opens.append(dict(step=int(self.cycle), path=p, result=int(r) & 0xFFFFFFFF,
                                  resolves_to_wad_dir_basename=os.path.realpath(p) ==
                                  os.path.realpath(os.path.join(C.WAD_DIR, os.path.basename(p)))))
            return r
    ref = R(tcode, bytes(data), hdr["stack_top"])
    t0, n = time.time(), 0
    while time.time() - t0 < seconds:
        for _ in range(50000):
            ref.step(None)
        n += 50000
    os.chdir(cwd)
    return dict(steps=n, opens=opens,
                open_files_now={int(fd): f.name for fd, f in getattr(ref, "files", {}).items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=40)
    a = ap.parse_args()
    r1 = part1()
    print(json.dumps(r1, default=str))
    r2 = part2(a.seconds)
    print(json.dumps(r2, default=str)[:3000])
    json.dump(dict(part1=r1, part2=r2), open(os.path.join(HERE, "results_fd_ext.json"), "w"),
              indent=1, default=str)
    if r1["differs"]:
        print(f"PROOF_RESULT: REFUTED fd seam ext is not complete state: serial file opened as "
              f"'sub/x' continues with {r1['serial_next_byte']!r}, the next lane's re-opened "
              f"WAD_DIR/x with {r1['lane_next_byte']!r} (ext {r1['seam_ext_fds']}); E1M1 probe "
              f"(BATTERY, {r2['steps']} steps): opens {[(o['path'], o['result']) for o in r2['opens']]}")
        return 1
    print("PROOF_RESULT: INCONCLUSIVE basename re-open matched")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
