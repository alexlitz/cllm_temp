"""Causal frame barriers for the single-worker verification benchmark."""
import json
import math
import os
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
    data = bytes.fromhex(line)
    if len(data) % 2 or any(t not in (0, 1) for t in data[::2]):
        raise ValueError("expected pairs of event type (0 or 1) and key code")
    return data + b"\xff\x00"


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
        # scan() normally queues the next batch while handling the current read.
        tool.script = lambda k: b""

    def release(self, frame, nfr, inbox):
        index = frame["k"] + 1
        if index != nfr or frame.get("equal") is False:
            raise RuntimeError(f"frame acceptance failed at {index-1}")
        ready = frame["ready_ns"] = time.monotonic_ns()
        if self.anchor is None:
            self.anchor = ready
        if self.hz:
            deadline = self.anchor + round((frame["k"] - self.start)*1e9/self.hz)
            frame["deadline_ns"] = deadline
            remaining = deadline - time.monotonic_ns()
            if remaining > 0:
                time.sleep(remaining/1e9)
        if self.capture is None:
            batch = self.replay(index)
        elif index == self.end:
            batch = b""
        else:
            frame["request_ns"] = time.monotonic_ns()
            batch = read_batch(index, sys.stdin, sys.stderr)
            frame["received_ns"] = time.monotonic_ns()
            with self.capture.open("ab") as out:
                out.write(record(index, batch))
        self.tool.pending.extend(batch)
        frame["release_ns"] = time.monotonic_ns()
        inbox.put(("frame_ack", index, batch))
