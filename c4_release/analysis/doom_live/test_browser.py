"""Run from c4_release with python -m unittest analysis.doom_live.test_browser.
*[draft, AI-written, pending review]*
"""
import json
from pathlib import Path
import threading
import unittest
from unittest.mock import patch, Mock, call

from analysis.doom_live import browser, paced, prepare_view


class BrowserTests(unittest.TestCase):
    def test_view_change(self):
        prepare_view.check_image(bytes([9, 7]), bytes([5, 7]), 5)
        prepare_view.check_image(bytes([9, 7]), bytes([11, 7]), 11)
        for bad in ([3, 7], [5, 8], [5, 7, 9], [9, 7]):
            with self.assertRaises(ValueError):
                prepare_view.check_image(bytes([9, 7]), bytes(bad), 5)

    def test_fixed_modes(self):
        self.assertEqual(set(browser.modes(None)), {"0", "1"})
        with patch.object(Path, "is_file", lambda path: "view3" in str(path)):
            modes = browser.modes(Path("/views"))
        self.assertEqual(set(modes), {"0", "1", "view3"})
        lead, files, options = modes["view3"]
        self.assertEqual(lead, 1)
        self.assertEqual(files["LLMVM_IMG"], Path("/views/view3.c4img"))
        self.assertEqual(options["LLMVM_PACE_DISPLAY"], "1")
        self.assertEqual(modes["0"], (0, browser.SOURCES, {}))

        with patch.object(Path, "is_file", return_value=True):
            modes = browser.modes(Path("/views"))
        self.assertEqual(modes["view11"][1]["LLMVM_IMG"], Path("/views/view11.c4img"))
        self.assertEqual(modes["view11"][0], 1)

    def test_verified_only(self):
        from io import BytesIO
        pixels = bytes(320 * 200 * 3)
        reads = []
        def read(path):
            reads.append(path.name)
            return pixels
        table = b"1\t1\t0\n2\t2\t0\n3\t3"
        folder = Path("unused")
        with patch.object(Path, "open", lambda *args: BytesIO(table)):
            with patch.object(Path, "read_bytes", read):
                self.assertEqual(browser.latest(folder, -1), (2, pixels))
                self.assertIsNone(browser.latest(folder, 2))
                self.assertEqual(reads, ["f2.raw"])
            with patch.object(Path, "read_bytes", return_value=b"short"):
                self.assertIsNone(browser.latest(folder, 1))

    def test_gpu_availability(self):
        self.assertEqual(browser.pick_gpu(b"0, 14000, 0\n1, 24000, 98\n"), 0)
        self.assertIsNone(browser.pick_gpu(b"0, 10000, 0\n1, 20000, 89"))
        self.assertEqual(browser.pick_gpu(b"0, 12000, 0\n1, 16000, 0"), 1)

    def test_private_devices(self):
        with patch.object(browser.subprocess, "check_output") as who:
            self.assertFalse(browser.same_owner("192.0.2.1", 42))
            who.assert_not_called()
            for user, tags, expected in ((42, [], True), (41, [], False), (42, ["tag:x"], False)):
                who.return_value = json.dumps({"Node": {"User": user, "Tags": tags}})
                self.assertEqual(browser.same_owner("100.64.0.1", 42), expected)
            who.side_effect = OSError()
            self.assertFalse(browser.same_owner("100.64.0.1", 42))

    def test_pace_never_moves_the_deadline_after_a_stall(self):
        session = object.__new__(paced.PacedSession)
        session.epoch = None
        session.verified_t = {}
        session.present = threading.Lock()
        session._log = Mock()
        def publish(k, fb):
            session.verified_t[k] = fb
        with patch.object(paced.live_play.LiveSession, "verified", side_effect=publish) as send, \
                patch.object(paced, "time") as clock:
            clock.monotonic.side_effect = [0, 0, .02, 1 / 35, .1, .1, .102, .102, .103]
            for k in (1, 2, 3, 4, 4):
                session.verified(k, b"pixel")
            clock.sleep.assert_called_once_with(1 / 35 - .02)
            self.assertEqual(send.call_args_list, [call(k, b"pixel") for k in range(1, 5)])
            self.assertAlmostEqual(session._log.call_args.args[0]["deadline_s"], 3 / 35)


if __name__ == "__main__":
    unittest.main()
