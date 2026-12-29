"""Causal frame barriers for the single-worker verification benchmark."""
import hashlib
import json
import math
import os
import select
import struct
import sys
import time


def record(index, batch):
    return struct.pack("<II", index, len(batch)) + batch


def read_batch(index, stream, prompts):
    """One line of hex event pairs per request. Empty line = no events."""
    print(json.dumps({"request": index}), file=prompts, flush=True)
    line = stream.readline(1025)
    if not line.endswith("\n"):
        raise ValueError("missing or oversized input batch")
    return decode(line) + b"\xff\x00"


def decode(line):
    data = bytes.fromhex(line)
    if len(data) % 2 or any(t not in (0, 1) for t in data[::2]):
        raise ValueError("expected pairs of event type (0 or 1) and key code")
    return data


class EventSampler:
    """Sample complete replies in order. Keep a partial line across frames."""

    def __init__(self):
        self.pending = b""
        self.consumed = 0

    def sample(self, index, fd, prompts, frame):
        if prompts is not None:
            print(json.dumps({"request": index}), file=prompts, flush=True)
        if select.select([fd], [], [], 0)[0]:
            block = os.read(fd, 8192)
            if not block:
                raise EOFError("live input closed during run")
            self.pending += block
        *lines, self.pending = self.pending.split(b"\n")
        if len(self.pending) > 1024 or any(len(line)>1024 for line in lines):
            raise ValueError("oversized event line")
        data = b"".join(decode(line.decode("ascii")) for line in lines)
        if len(data) > 512:
            raise ValueError("too many events in one frame")
        self.consumed += len(lines)
        frame["replies_consumed"] = self.consumed
        frame["event_pairs"] = len(data)//2
        return data + b"\xff\x00"


class GatedBatches:
    """One outstanding READ. E1M1Tool.scan raises BatchPending until its batch arrives."""

    def __init__(self):
        self.index = None

    def available(self, index):
        return index == self.index

    def supply(self, index, batch):
        self.index, self.batch = index, batch

    def __call__(self, index):
        if not self.available(index):
            raise RuntimeError(f"batch {index} was not released")
        return self.batch


class FrameGate:
    """Only the host chooses the next batch, after checking the current frame."""

    def __init__(self, tool, count, directory):
        self.tool = tool
        self.hz = float(os.getenv("NS_FRAME_HZ", "0"))
        if not math.isfinite(self.hz) or self.hz < 0:
            raise ValueError("invalid frame rate")
        self.start = len(tool.frames)
        self.anchor = None
        self.end = self.start + count if count is not None else None
        self.replay = tool.script
        self.capture = directory / "input.bin" if os.getenv("NS_FRAME_STDIN") == "1" else None
        self.push = os.getenv("NS_PUSH_INPUT") == "1"
        self.ack_at = {}
        self.sampler = EventSampler() if os.getenv("NS_SAMPLE_INPUT") == "1" else None
        self.fresh = getattr(tool, "fresh", False)
        self.accepted = None
        # The old gate appends to pending AFTER the READ. In fresh mode scan()
        # picks up the released batch DURING that READ on both sides.
        tool.script = GatedBatches() if self.fresh else lambda k: b""

    def before_read(self, index, inbox, on_frame=None):
        """After draining the verified prefix, before drafting the READ step."""
        k = len(self.tool.frames)
        if not self.fresh or self.accepted is not None or index != k + 1:
            raise RuntimeError(f"unexpected wait for batch {index} at frame {k}")
        pixels = self.tool.printed_frame()
        if pixels is None:
            raise RuntimeError(f"no complete accepted frame {k} before READ")
        frame = dict(k=k, sha256=hashlib.sha256(pixels).hexdigest())
        if on_frame:
            on_frame(frame)
        self.accepted = frame, pixels
        self.release(frame, index, inbox)

    def after_read(self, frame, nfr, inbox, on_frame=None):
        """Keep the usual token count through the READ for comparison with CPU replay."""
        if self.fresh:
            if (self.accepted is None or nfr != frame["k"] + 1 or self.accepted[0]["k"] != frame["k"]
                    or self.accepted[0]["sha256"] != frame["sha256"]):
                raise RuntimeError(f"READ disagrees with accepted frame {frame['k']}")
            frame.update(self.accepted[0])
            self.accepted = None
        else:
            if on_frame:
                on_frame(frame)
            self.release(frame, nfr, inbox)

    def release(self, frame, nfr, inbox):
        index = frame["k"] + 1
        if index != nfr or frame.get("equal") is False:
            raise RuntimeError(f"frame acceptance failed at {index-1}")
        ready = frame["ready_ns"] = time.monotonic_ns()
        if self.anchor is None:
            self.anchor = ready
            if self.push:
                print(json.dumps({"started": self.end, "hz": self.hz}), file=sys.stderr, flush=True)
        if frame["k"] in self.ack_at:
            print(json.dumps({"verified_after": self.ack_at.pop(frame["k"]), "frame": frame["k"]}),
                  file=sys.stderr, flush=True)
        if self.hz:
            deadline = self.anchor + round((frame["k"] - self.start)*1e9/self.hz)
            frame["deadline_ns"] = deadline
            remaining = deadline - time.monotonic_ns()
            if remaining > 0:
                time.sleep(remaining/1e9)
        if self.capture is None:
            batch = self.replay(index)
        elif index == self.end:
            # The replay script defaults to idle beyond the end of the capture.
            batch = b"\xff\x00" if self.fresh else b""
        else:
            frame["request_ns"] = time.monotonic_ns()
            if self.sampler is None:
                batch = read_batch(index, sys.stdin, sys.stderr)
            else:
                before = self.sampler.consumed
                batch = self.sampler.sample(index, sys.stdin.fileno(), None if self.push else sys.stderr, frame)
            frame["received_ns"] = time.monotonic_ns()
            if self.push and self.sampler.consumed > before:
                print(json.dumps({"sampled": self.sampler.consumed, "frame": frame["k"]}),
                      file=sys.stderr, flush=True)
                # First possible response, even when no pixel changes.
                self.ack_at[index if self.fresh else index + 1] = self.sampler.consumed
            with self.capture.open("ab") as out:
                out.write(record(index, batch))
        if self.fresh:
            self.tool.script.supply(index, batch)
        else:
            self.tool.pending.extend(batch)
        frame["release_ns"] = time.monotonic_ns()
        inbox.put(("frame_ack", index, batch))
