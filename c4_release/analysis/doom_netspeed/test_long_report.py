"""Host-only regression checks for long, segmented runs."""
import unittest
from .long_report import report
from .verify_one import IMAGES


class LongTests(unittest.TestCase):
    def setUp(self):
        self.cpu = [dict(frame=k, sha256=str(k), detected_at_step=100*(k+1)) for k in range(4)]
        self.parts = []
        for n in [0, 2]:
            start = 0 if n == 0 else 201
            frames = []
            for k in [n,n+1]:
                now = (n+k)*30_000_000
                frames.append(dict(k=k, sha256=str(k), ready_ns=now, deadline_ns=now,
                                   release_ns=now, tokens=35*(100*(k+1)-start)))
            self.parts.append(dict(frames_verified=frames, exact=True, first_bad=None, start_step=start,
                                   fingerprint="8b5d4fe1c21ba359", image_sha256=IMAGES["f"][1],
                                   keys="walk_7", evaluator="v14", tokens=frames[-1]["tokens"],
                                   stream_sha256="ab"*32, seed=dict(boot=n==0,frames_before=n)))

    def test_span_and_boundary(self):
        result = report(self.cpu, self.parts, 4)
        self.assertEqual(result["intervals"], 2)
        self.assertEqual(result["within_segment_fps"], 33.333)
        self.assertEqual(result["first_ready_to_last_release_fps"], 20)
        self.assertEqual(result["tokens"], 399*35)

    def test_corruption(self):
        for field, wrong in [("k", 1), ("sha256", "bad"), ("tokens", 0)]:
            frame = self.parts[1]["frames_verified"][0]
            saved = frame[field]
            frame[field] = wrong
            with self.assertRaises(ValueError):
                report(self.cpu, self.parts, 4)
            frame[field] = saved
        with self.assertRaises(ValueError):
            report(self.cpu, self.parts[:1], 4)
        self.parts[1]["start_step"] += 1
        with self.assertRaises(ValueError):
            report(self.cpu, self.parts, 4)
