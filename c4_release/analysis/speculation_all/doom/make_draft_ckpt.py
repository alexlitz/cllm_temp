"""SMOKE-TEST ONLY: a checkpoint produced by the (untrusted) draft, for exercising the
lane I/O path on windows that contain syscalls without verifying 20-50M steps first.
Its C0 tie is to the DRAFT, not to the machine; no result from it is a verification."""
import os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import doom_draft as D
from doom_verify import ckpt_digest
src, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
tcode, _s, data = D.load_program()
ck = pickle.load(open(src, "rb"))
dr = D.seed_draft(D.make_draft_class(), tcode, data, ck)
for _ in range(n):
    dr.step(None)
new = dict(version=1, regs=(dr.pc, dr.ax & D.MASK, dr.sp, dr.bp), halted=dr.halted,
           pages={k: bytes(p) for k, p in dr.flat.pages.items() if any(p)},
           stdout=bytes(dr.stdout), next_fd=dr.next_fd,
           fds={fd: (f.name, f.tell()) for fd, f in dr.files.items()},
           tsteps_abs=ck["tsteps_abs"] + n, draft_derived=True)
new["digest"] = ckpt_digest(new)
pickle.dump(new, open(out, "wb"))
print("wrote", out, new["tsteps_abs"], new["regs"])
