"""Host-only tests. No GPU, network, weights or trace files required."""
import hashlib
import io
import json
import os
import tempfile
import struct
import unittest
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from c4_min.minparam_frames.frame_gate import EventSampler, FrameGate, read_batch, record
from c4_min.minparam_frames.rocm_build import hip_source
from .verify_one import FrameView, IMAGES, KINDS, OTHER, cpu_groups, image_file, load_want, summarize


class FrameTests(unittest.TestCase):
    def test_replay(self):
        tool = SimpleNamespace(script=Mock(return_value=b"x"), frames=[], pending=bytearray())
        script = tool.script
        with patch.dict("os.environ", NS_FRAME_HZ="0", NS_FRAME_STDIN="0"):
            gate = FrameGate(tool, 2, None)
        inbox = Mock()
        self.assertEqual(tool.script(1), b"")
        script.assert_not_called()
        for n, equal in [(2, True), (1, False)]:
            with self.assertRaises(RuntimeError):
                gate.release(dict(k=0, equal=equal), n, inbox)
        inbox.put.assert_not_called()
        frame = dict(k=0, equal=True)
        gate.release(frame, 1, inbox)
        self.assertLessEqual(frame["ready_ns"], frame["release_ns"])
        self.assertEqual(tool.pending, b"x")
        inbox.put.assert_called_once_with(("frame_ack", 1, b"x"))

    def test_stdin(self):
        tool = SimpleNamespace(script=None, frames=[], pending=bytearray())
        with tempfile.TemporaryDirectory() as d, patch.dict("os.environ", NS_FRAME_STDIN="1", NS_FRAME_HZ="0"):
            gate = FrameGate(tool, 2, Path(d))
            with patch("sys.stdin", io.StringIO("00ad\n")), patch("sys.stderr", io.StringIO()) as prompts:
                gate.release(dict(k=0), 1, Mock())
                gate.release(dict(k=1), 2, Mock())
                self.assertEqual(json.loads(prompts.getvalue()), {"request": 1})
            self.assertEqual(gate.capture.read_bytes(), record(1, bytes.fromhex("00adff00")))
            self.assertEqual(tool.pending, bytes.fromhex("00adff00"))

    def test_reject_missing_or_corrupt(self):
        for line in ["", "0\n", "00\n", "02ad\n", "00"*600+"\n"]:
            with self.assertRaises(ValueError):
                read_batch(3, io.StringIO(line), io.StringIO())

    def test_partial_and_coalesced_lines(self):
        fd, writer = os.pipe()
        try:
            events = EventSampler()
            frame, prompts = {}, io.StringIO()
            os.write(writer, b"00")
            self.assertEqual(events.sample(1, fd, prompts, frame), bytes.fromhex("ff00"))
            os.write(writer, b"ad\n01ad\n")
            self.assertEqual(events.sample(2, fd, prompts, frame), bytes.fromhex("00ad01adff00"))
            self.assertEqual(frame["replies_consumed"], 2)
            self.assertEqual(frame["event_pairs"], 2)
        finally:
            os.close(writer)
            os.close(fd)

    def test_push_coalesced_and_verified(self):
        tool = SimpleNamespace(script=None, frames=[], pending=bytearray())
        env = dict(NS_FRAME_STDIN="1", NS_SAMPLE_INPUT="1", NS_PUSH_INPUT="1", NS_FRAME_HZ="35")
        fd, writer = os.pipe()
        with os.fdopen(fd) as source, os.fdopen(writer, "wb", buffering=0) as sink, \
                tempfile.TemporaryDirectory() as d, patch.dict(os.environ, env), \
                patch("sys.stdin", source), patch("sys.stderr", io.StringIO()) as prompts:
            gate = FrameGate(tool, 3, Path(d))
            sink.write(b"00ad\n01ad\n")
            frames = [dict(k=k) for k in range(3)]
            for k, frame in enumerate(frames):
                gate.release(frame, k + 1, Mock())
            self.assertEqual([json.loads(s) for s in prompts.getvalue().splitlines()], [
                {"started": 3, "hz": 35}, {"sampled": 2, "frame": 0},
                {"verified_after": 2, "frame": 2}])
            self.assertEqual(frames[0]["event_pairs"], 2)
            self.assertEqual(frames[1]["event_pairs"], 0)
            self.assertEqual(gate.capture.read_bytes(),
                             record(1, bytes.fromhex("00ad01adff00")) + record(2, b"\xff\x00"))

    def test_view(self):
        """The view carries every accepted frame and the input it first shows; a refused frame is never sent."""
        tool = SimpleNamespace(script=None, frames=[], pending=bytearray(), frame_bytes=lambda k: bytes([k])*64000)
        env = dict(NS_FRAME_STDIN="1", NS_SAMPLE_INPUT="1", NS_PUSH_INPUT="1", NS_FRAME_HZ="35")
        fd, writer = os.pipe()
        out, sink = os.pipe()
        with os.fdopen(fd) as source, os.fdopen(writer, "wb", buffering=0) as events, tempfile.TemporaryDirectory() as d, \
                patch.dict(os.environ, env), patch("sys.stdin", source), patch("sys.stderr", io.StringIO()):
            gate, view = FrameGate(tool, 9, Path(d)), FrameView(sink)
            release = view.wrap(FrameGate.release)
            events.write(b"00ad\n01ad\n")
            for k in range(4):
                release(gate, dict(k=k), k + 1, Mock())
            with self.assertRaises(RuntimeError):
                release(gate, dict(k=4, equal=False), 5, Mock())
            view.close()
        os.close(sink)
        with os.fdopen(out, "rb") as f:
            data = f.read()
        got, n = [], struct.calcsize(FrameView.HEAD)
        while data:
            magic, k, lines, _, size = struct.unpack_from(FrameView.HEAD, data)
            self.assertEqual((magic, zlib.decompress(data[n:n+size])), (FrameView.MAGIC, bytes([k])*64000))
            got.append((k, lines))
            data = data[n+size:]
        self.assertEqual(got, [(0, 0), (1, 0), (2, 2), (3, 2)])
        self.assertEqual((view.sent, view.dropped, view.error), (4, 0, None))

    def test_view_slow_reader(self):
        """A reader that takes nothing costs view frames, not verifier time."""
        out, sink = os.pipe()
        view = FrameView(sink, depth=2)
        gate = SimpleNamespace(sampler=None, tool=SimpleNamespace(frame_bytes=lambda k: os.urandom(64000)))
        release = view.wrap(lambda *_: None)
        for k in range(20):
            release(gate, dict(k=k), k + 1, None)
        self.assertGreaterEqual(view.dropped, 15)
        os.close(out)
        view.close()
        self.assertIsNotNone(view.error)
        os.close(sink)

    def test_fresh_read_and_view(self):
        """The real fd-0 READ gets the current batch, including one at the penultimate frame."""
        from analysis.doom_live.view_bridge import frames
        from c4_min.minparam_frames.doom_e1m1 import BatchPending, E1M1Tool
        from c4_min.minparam_frames.doom_frames import READ
        env = dict(NS_FRAME_STDIN="1", NS_SAMPLE_INPUT="1", NS_PUSH_INPUT="1", NS_FRAME_HZ="0",
                   LLMVM_FRESH_INPUT="1")
        fd, writer = os.pipe()
        with os.fdopen(fd) as source, os.fdopen(writer, "wb", buffering=0) as events, tempfile.TemporaryDirectory() as d, \
                patch.dict(os.environ, env), patch("sys.stdin", source), patch("sys.stderr", io.StringIO()) as prompts, \
                tempfile.TemporaryFile() as out:
            idle = b"\xff\x00"
            tool = E1M1Tool(b"", lambda _: idle)
            tool.slot = 4
            mem = SimpleNamespace(rw={8: 0, 4: 0, 0: 512}.__getitem__)
            gate, view, inbox = FrameGate(tool, 3, Path(d)), FrameView(out.fileno()), Mock()
            with patch.object(FrameGate, "release", view.wrap(FrameGate.release)):
                for k, data in enumerate((b"\x00\xad\x00\xae", b"\x01\xad", b"")):
                    tool.stdout.extend(bytes([k]).hex().encode()*64000 + b"\n")
                    with self.assertRaises(BatchPending):
                        tool.handle(READ, 3, 0, mem)
                    self.assertEqual(len(tool.frames), k)
                    if data:
                        events.write(b"".join(data[i:i+2].hex().encode()+b"\n" for i in range(0,len(data),2)))
                    gate.before_read(k+1, inbox)
                    inbox.put.assert_called_with(("frame_ack", k+1, data+idle))
                    self.assertEqual(tool.handle(READ, 3, 0, mem), struct.pack("<I", len(data)+2)+data+idle)
                    frame = dict(k=k, sha256=tool.frames[k], tokens=35*(k+1))
                    gate.after_read(frame, k+1, inbox)
                    self.assertIn("ready_ns", frame)
                    self.assertEqual(frame["tokens"], 35*(k+1))
            view.close()
            out.seek(0)
            got = [(k, lines, offset) for k, lines, _, offset in frames(out, io.BytesIO())]
            self.assertEqual(got, [(0, 0, 0), (1, 2, 0), (2, 3, 0)])
            self.assertEqual(gate.capture.read_bytes(),
                             record(1, bytes.fromhex("00ad00aeff00")) + record(2, bytes.fromhex("01adff00")))
            self.assertEqual([json.loads(s) for s in prompts.getvalue().splitlines()][1:], [
                {"sampled": 2, "frame": 0}, {"verified_after": 2, "frame": 1},
                {"sampled": 3, "frame": 1}, {"verified_after": 3, "frame": 2}])

    def test_fresh_rejected_frame(self):
        tool = SimpleNamespace(script=Mock(), frames=[], fresh=True, printed_frame=Mock(return_value=None))
        with patch.dict(os.environ, NS_FRAME_STDIN="0", NS_FRAME_HZ="0"):
            gate = FrameGate(tool, 2, None)
        inbox = Mock()
        with self.assertRaisesRegex(RuntimeError, "unexpected wait"):
            gate.before_read(2, inbox)
        with self.assertRaisesRegex(RuntimeError, "no complete"):
            gate.before_read(1, inbox)
        tool.printed_frame.return_value = bytes(64000)
        with self.assertRaisesRegex(RuntimeError, "acceptance failed"):
            gate.before_read(1, inbox, lambda f: f.update(equal=False))
        inbox.put.assert_not_called()
        gate.replay.assert_not_called()
        self.assertFalse(tool.script.available(1))

    def test_deadline_accounting(self):
        a = SimpleNamespace(frames=2, image="f", hz=35, stdin=False, steps={0: 1, 1: 2})
        fr = [dict(k=i, sha256=str(i), ready_ns=i*30_000_000, deadline_ns=i*28_571_429,
                   release_ns=i*30_000_000, tokens=35*(i+1)) for i in range(2)]
        r = dict(frames_verified=fr, exact=True, seed=dict(boot=True), image_sha256=IMAGES["f"][1],
                 fingerprint="8b5d4fe1c21ba359", stream_sha256="test", tokens=350)
        self.assertEqual(summarize(r, ["0", "1"], a)["missed"], 1)
        with self.assertRaises(RuntimeError):
            summarize(r, ["0", "different"], a)

    def test_other_image_with_replayed_keys(self):
        self.assertEqual(hashlib.sha256(image_file("sl3")[0].read_bytes()).hexdigest(), OTHER["sl3"][1])
        with tempfile.TemporaryDirectory() as d:
            want = Path(d)/"want.json"
            want.write_text(json.dumps(dict(frames=[dict(frame=i, sha256=str(i), detected_at_step=10*(i+1))
                                                    for i in range(3)])))
            hashes, steps = load_want(want)
            keys = Path(d)/"keys.bin"
            keys.write_bytes(b"k")
            named = Path(d)/"named.json"
            named.write_text(json.dumps(dict(image_sha256=OTHER["sl3"][1], keys_sha256=hashlib.sha256(b"k").hexdigest(),
                                             frames=[dict(frame=0, sha256="0")])))
            self.assertEqual(load_want(named, OTHER["sl3"][1], keys)[0], {0: "0"})
            with self.assertRaises(RuntimeError):
                load_want(named, OTHER["sl2"][1], keys)
            keys.write_bytes(b"other")
            with self.assertRaises(RuntimeError):
                load_want(named, OTHER["sl3"][1], keys)
        a = SimpleNamespace(frames=3, image="sl3", hz=35, stdin=False, keys=Path("keys.bin"), steps=steps)
        fr = [dict(k=i, sha256=str(i), ready_ns=i*20_000_000+1, deadline_ns=i*28_571_429,
                   release_ns=i*28_571_429, tokens=350*(i+1)) for i in range(3)]
        r = dict(frames_verified=fr, exact=True, seed=dict(boot=True), image_sha256=OTHER["sl3"][1],
                 fingerprint="8b5d4fe1c21ba359", stream_sha256="unpublished", tokens=1050)
        v = summarize(r, hashes, a)
        self.assertEqual((v["frames_equal"], v["missed"], v["step_offsets_equal"]), (3, 0, 3))
        self.assertEqual(v["service_ms"]["max"], 20.0)
        fr[2]["tokens"] += 35
        with self.assertRaises(RuntimeError):          # a frame at another step than the CPU replay's: not verified
            summarize(r, hashes, a)
        fr[2]["tokens"] -= 35
        a.steps = None
        with self.assertRaises(RuntimeError):          # no step list: not verified
            summarize(r, hashes, a)
        a.steps = steps
        r["image_sha256"] = IMAGES["f"][1]
        with self.assertRaises(RuntimeError):
            summarize(r, hashes, a)

    def test_kind_stream_and_layout(self):
        fr = [dict(k=i, sha256=str(i), ready_ns=i*20_000_000+1, release_ns=i*20_000_000+2, tokens=35*(i+1))
              for i in range(2)]
        r = dict(frames_verified=fr, exact=True, seed=dict(boot=True), image_sha256=IMAGES["f"][1],
                 fingerprint=KINDS["fp64"][1], stream_sha256="abc", tokens=70)
        a = SimpleNamespace(frames=2, image="f", hz=0, stdin=False, kind="fp64", stream="abc", steps={0: 1, 1: 2})
        self.assertEqual(summarize(r, ["0", "1"], a)["frames_equal"], 2)
        a.stream = "abd"
        with self.assertRaises(RuntimeError):
            summarize(r, ["0", "1"], a)
        a.stream, a.kind = None, "fp32"
        with self.assertRaises(RuntimeError):
            summarize(r, ["0", "1"], a)
        self.assertEqual(hashlib.sha256(image_file("faithful")[0].read_bytes()).hexdigest(), image_file("faithful")[1])
        cores = list(range(100, 160))
        self.assertEqual(cpu_groups(cores, "8,8,8"), (cores[:8], cores[8:16], cores[16:24]))
        self.assertEqual(cpu_groups(cores, "4,12,6@24"), (cores[24:28], cores[28:40], cores[40:46]))
        for bad in ("8,8", "8,8,0", "30,30,30"):
            with self.assertRaises(ValueError):
                cpu_groups(cores, bad)

    def test_wave64(self):
        self.assertEqual(hip_source(b"__shfl_xor_sync(0xffffffffu, k, i)"), b"__shfl_xor(k, i, 32)")
        self.assertIn(b"threadIdx.x & 32", hip_source(b"__ballot_sync(0xffffffffu, m)"))
