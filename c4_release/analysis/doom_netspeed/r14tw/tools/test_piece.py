"""CPU-only check of NS14_HASH_PIECE: hash_records / hash_records_async with one 2 MB buffer and with 64K-token pieces give the
same folded chain for random records (several sizes, HALT flag cases, a carried partial block V.hb)."""
import hashlib
import os
import sys
import time

import numpy as np

sys.path.insert(0, "/home/alexlitz/Documents/misc/c4_release/.claude/worktrees/agent-a697116ed71bc421f/c4_release")
os.environ.setdefault("NS_HASH_THREADS", "4")
from c4_min.minparam_frames import fast_verify4 as FV  # noqa: E402

F = FV.F


class V:
    def __init__(self, hb=b""):
        self.hb = bytearray(hb)
        self.S = {"H": hashlib.sha256(b"chain-seed").hexdigest()}


def fold(futs):
    H = bytes.fromhex("00" * 32)
    for f in futs:
        dg = f.result()
        for q in range(0, len(dg), 32):
            H = hashlib.sha256(H + dg[q:q + 32]).digest()
    return H


def run(recs, ntok, hb, piece):
    os.environ["NS14_HASH_PIECE"] = str(piece)
    v = V(hb)
    futs = FV.hash_records_async(v, recs, ntok)
    h_async = fold(futs)
    v2 = V(hb)
    t0 = time.perf_counter()
    FV.hash_records(v2, recs, ntok)
    dt = time.perf_counter() - t0
    return h_async, v.S["H"], v2.S["H"], bytes(v.hb), bytes(v2.hb), dt


rng = np.random.default_rng(3)
ok = True
for case, (nrec, ntok, hb) in enumerate([(300000, 35 * 300000, b""), (60000, 35 * 60000, b"\x01\x02" * 300000),
                                        (40000, 35 * 40000 - 7, b""), (100, 35 * 100, b"\x05" * 1_900_000)]):
    recs = rng.integers(0, 2**32, size=(nrec, 8), dtype=np.uint64).astype(np.uint32)
    recs[:, 7] = rng.integers(0, 8, nrec)               # flags incl. FL_M / FL_PUT bits
    recs[-1, 7] |= 1                                     # FL_HALT on the last record (the +1 token after the frame)
    r0 = run(recs, ntok, hb, 0)
    r1 = run(recs, ntok, hb, 65536)
    r2 = run(recs, ntok, hb, 16384)
    same = r0[:4] == r1[:4] == r2[:4]
    ok &= same
    print(f"case {case}: nrec={nrec} ntok={ntok} hb={len(hb)}: async {r0[0].hex()[:16]} sync {r0[1][:16]} | piece64K {r1[0].hex()[:16]} {r1[1][:16]}"
          f" | piece16K {r2[0].hex()[:16]} {r2[1][:16]} | identical={same}  (sync hash time: {1000 * r0[5]:.1f} / {1000 * r1[5]:.1f} / {1000 * r2[5]:.1f} ms)")
print("PIECE_DIGESTS_IDENTICAL" if ok else "PIECE_DIGESTS_DIFFER")
sys.exit(0 if ok else 1)
