#!/usr/bin/env python3
"""Key files for the new programs, in the Doom key-file format that e1m1_faithful.load_keys reads
(analysis/doom_fidelity/results/keys_*.bin: repeated (u32 batch index, u32 length, bytes); a batch the file
does not hold is ff 00).  A batch is (type, key) pairs, doom_rt keycodes (type 0 = down, 1 = up), then the
ff 00 end marker.  *[draft -- AI-written, pending review]*

    python analysis/doom_generality/tools/make_keys.py brick --frames 400 --out keys/brick_bot_400.bin
    python analysis/doom_generality/tools/make_keys.py none --out keys/none.bin        (an empty file: every batch ff 00)
"""
import argparse
import json
import struct
from pathlib import Path

LEFT, RIGHT, UP, FIRE = 0xAC, 0xAE, 0xAD, 157


def tdiv(n, d):
    """C's / and the frame VM's DIV: truncation towards zero"""
    q = abs(n) // d
    return -q if n < 0 else q


def write_keys(path, batches):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        for k in sorted(batches):
            b = batches[k]
            assert len(b) <= 16, (k, len(b))
            f.write(struct.pack("<II", k, len(b)) + b)


# ---------------------------------------------------------------- brick: the game's update() mirrored, a paddle that follows the ball
class Brick:
    """brick.c's state machine, field for field (update(), reset_all(), reset_ball()); it only decides the keys,
    so a slip costs a miss and nothing else"""

    def __init__(self):
        self.reset_all()

    def reset_all(self):
        self.px = 128
        self.score = 0
        self.lives = 3
        self.state = 0
        self.reset_bricks()
        self.reset_ball()

    def reset_bricks(self):
        self.bricks = [1] * 50

    def reset_ball(self):
        self.bx = self.px + 30
        self.by = 180
        self.bvx = 2
        self.bvy = -3

    def update(self, kleft, kright, kfire):
        if self.state == 1:
            if kfire:
                self.reset_all()
            return
        if kleft:
            self.px -= 10
        if kright:
            self.px += 10
        self.px = max(0, min(256, self.px))
        obx, oby = self.bx, self.by
        self.bx += self.bvx
        self.by += self.bvy
        if self.bx <= 0:
            self.bx = 0
            self.bvx = -self.bvx
        if self.bx >= 316:
            self.bx = 316
            self.bvx = -self.bvx
        if self.by <= 0:
            self.by = 0
            self.bvy = -self.bvy
        if self.bvy > 0 and self.by + 4 >= 188 and self.bx + 4 > self.px and self.bx < self.px + 64:
            self.by = 184
            self.bvy = -self.bvy
            self.bvx += tdiv(self.bx - self.px - 32, 12)
            self.bvx = max(-4, min(4, self.bvx))
            if self.bvx == 0:
                self.bvx = 1
        hit = False
        for r in range(5):
            for c in range(10):
                if self.bricks[r * 10 + c] and self.bx + 4 > c * 32 + 2 and self.bx < c * 32 + 30 \
                        and self.by + 4 > 16 + r * 12 and self.by < 26 + r * 12:
                    self.bricks[r * 10 + c] = 0
                    self.score += 1
                    hit = True
                    if obx + 4 > c * 32 + 2 and obx < c * 32 + 30:
                        self.bvy = -self.bvy
                    else:
                        self.bvx = -self.bvx
                    self.bx, self.by = obx, oby
                    break
            if hit:
                break
        if self.by > 200:
            self.lives -= 1
            if self.lives <= 0:
                self.state = 1
            else:
                self.reset_ball()
        if hit and sum(self.bricks) == 0:
            self.reset_bricks()


def brick_bot(nframes):
    """batches 0..nframes-1: after each frame the paddle steers towards the ball's x (the keys of batch k
    act on frame k+1); at game over a FIRE tap restarts"""
    g = Brick()
    held = {LEFT: False, RIGHT: False}
    batches = {}
    kleft = kright = kfire = 0
    stats = dict(misses=0, restarts=0, final_score=None)
    prev_lives = g.lives
    for k in range(nframes):
        g.update(kleft, kright, kfire)
        kfire = 0
        if g.lives < prev_lives:
            stats["misses"] += 1
            prev_lives = g.lives
        ev = []
        if g.state == 1:
            want = {LEFT: False, RIGHT: False}
            ev += [(0, FIRE), (1, FIRE)]
            kfire = 1
            stats["restarts"] += 1
        else:
            want = {LEFT: g.bx < g.px + 24, RIGHT: g.bx > g.px + 36}
        for key in (LEFT, RIGHT):
            if want[key] and not held[key]:
                ev.append((0, key))
            elif not want[key] and held[key]:
                ev.append((1, key))
            held[key] = want[key]
        kleft = 1 if held[LEFT] else 0
        kright = 1 if held[RIGHT] else 0
        batches[k] = bytes(x for pair in ev for x in pair) + b"\xff\x00"
    stats["final_score"] = g.score
    stats["final_lives"] = g.lives
    stats["state"] = g.state
    return batches, stats


def chip8_keys(nframes):
    """batches for chip8.c (CHIP-8 key numbers as key codes): key 5 taps at frames 0 and every 50 after (launch /
    restart), keys 6 then 4 held 8 frames each in turn (the paddle moves right / left)"""
    batches = {}
    held = {4: False, 6: False, 5: False}
    for k in range(nframes):
        ev = []
        want = {4: (k // 8) % 2 == 1, 6: (k // 8) % 2 == 0}
        if k >= 2 else {4: False, 6: False}
        want[5] = (k % 50) == 0
        for key in (4, 6, 5):
            if want[key] and not held[key]:
                ev.append((0, key))
            elif not want[key] and held[key]:
                ev.append((1, key))
            held[key] = want[key]
        batches[k] = bytes(x for pair in ev for x in pair) + b"\xff\x00"
    return batches, dict(taps_5=sum(1 for k in range(nframes) if k % 50 == 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["brick", "chip8", "none"])
    ap.add_argument("--frames", type=int, default=400)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if a.what == "brick":
        batches, stats = brick_bot(a.frames)
        write_keys(a.out, batches)
        info = dict(what=a.what, frames=a.frames, out=a.out, batches=len(batches), **stats)
    elif a.what == "chip8":
        batches, stats = chip8_keys(a.frames)
        write_keys(a.out, batches)
        info = dict(what=a.what, frames=a.frames, out=a.out, batches=len(batches), **stats)
    else:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_bytes(b"")
        info = dict(what=a.what, out=a.out, batches=0)
    print(json.dumps(info))
    if a.json:
        Path(a.json).write_text(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
