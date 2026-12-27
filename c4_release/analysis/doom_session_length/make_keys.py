#!/usr/bin/env python3
"""make_keys.py OUT N [god|godcombat]  -- a long key log for session-length runs, from the fidelity key logs
(analysis/doom_fidelity/results/keys_*.bin; same file format: u32 batch, u32 len, bytes).

  (default)  batches 1..1099 of walk_7 and combat_7 alternating, cyclically, for frames 1..N.  The player dies
             near frame 10,000 and the screen is static from there (measured): good for 6,000 frames of play.
  god        batches 1..19 of cheat_test (it types iddqd and idkfa in batches 5..14), then walk_7, combat_7 and
             turns_7 (batches 1..1100 each) cyclically; the first batch of every cycle also releases the keys the
             previous cycle left down.  The player cannot die, so the session stays in play.
  godcombat  as god, with combat_7 alone repeated (wave 17): the fire key is held in 23 % of the batches (god: 8 %)
             and pressed 46 times per 1,100 batches.  Whether a shot hits anything is not looked at.
*[draft -- AI-written, pending review]*"""
import struct
import sys
from pathlib import Path

FID = Path(__file__).resolve().parents[1] / "doom_fidelity" / "results"
IDLE = b"\xff\x00"


def load(name):
    b = (FID / f"keys_{name}.bin").read_bytes()
    i, d = 0, {}
    while i < len(b):
        k, n = struct.unpack_from("<II", b, i)
        i += 8
        d[k] = bytes(b[i:i + n])
        i += n
    return d


def events(batch):
    """(type, code) pairs of a batch (type 0 = down, 1 = up), up to its ff 00"""
    out, i = [], 0
    while i + 1 < len(batch) and batch[i] != 0xFF:
        out.append((batch[i], batch[i + 1]))
        i += 2
    return out


out, n = Path(sys.argv[1]), int(sys.argv[2])
god = len(sys.argv) > 3 and sys.argv[3] in ("god", "godcombat")
log = {}
if god:
    ch = load("cheat_test")
    for k in range(0, 20):
        log[k] = ch.get(k, IDLE)
    src = [load("combat_7")] if sys.argv[3] == "godcombat" else [load("walk_7"), load("combat_7"), load("turns_7")]
    k, c, held = 20, 0, set()
    while k <= n:
        s = src[c % len(src)]
        for j in range(1, 1101):
            if k > n:
                break
            b = s.get(j, IDLE)
            if j == 1 and held:                      # release what the previous cycle left down
                b = bytes(x for code in sorted(held) for x in (1, code)) + b
                held = set()
            for t, code in events(b):
                (held.add if t == 0 else held.discard)(code)
            log[k] = b
            k += 1
        c += 1
else:
    src = [load("walk_7"), load("combat_7")]
    if 0 in src[0]:
        log[0] = src[0][0]
    for k in range(1, n + 1):
        c, j = divmod(k - 1, 1099)
        log[k] = src[c % 2].get(j + 1, IDLE)
buf = bytearray()
for k in sorted(log):
    buf += struct.pack("<II", k, len(log[k])) + log[k]
out.write_bytes(buf)
print(f"{out}: batches {min(log)}..{max(log)}, {sum(v != IDLE for v in log.values())} with key events, {len(buf)} bytes")
