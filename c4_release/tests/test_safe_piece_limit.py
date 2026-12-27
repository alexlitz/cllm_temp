"""The dense (safe) path never gets a piece of 2^24 rows or more (gpu_frames13.SAFE_ROWS_MAX).  CPU only: v12's evaluation is
replaced by a recorder.  *[draft -- AI-written, pending review]*"""
import numpy as np
import pytest
import torch

from c4_min.minparam_frames import gpu_frames13 as G


class Fake(G.V13Runner):
    def __init__(self):
        self.dev = torch.device("cpu")
        self._safe, self._rec_args, self._ctl13, self.stats = True, None, {}, {}
        self.force_retry, self.next_pos = True, 0          # force_retry: every piece goes through the safe path

    def commit_pending(self):
        pass

    def _ctx_from_tokens(self, toks, a):
        pass


@pytest.fixture
def sizes(monkeypatch):
    seen = []

    def feed(self, toks, positions=None, record=False):
        n = len(toks) if toks is not None else 35 * self._rec_args[2] + (self._rec_args[3] == 2)
        if self._safe:
            seen.append(n)
        return torch.zeros(1, dtype=torch.int16)
    monkeypatch.setattr(G.V12Runner, "_feed", feed)
    return seen


def test_limit():
    assert G.SAFE_ROWS_MAX % 35 == 0 and G.SAFE_ROWS_MAX < 2 ** 24


@pytest.mark.parametrize("piece", ["16800000", "2100000", None])
def test_tokens(sizes, monkeypatch, piece):
    monkeypatch.setenv("NS13_SAFE_PIECE", piece) if piece else monkeypatch.delenv("NS13_SAFE_PIECE", raising=False)
    Fake()._feed(torch.zeros(16800000, dtype=torch.int8))
    assert sum(sizes) == 16800000 and max(sizes) <= min(G.SAFE_ROWS_MAX, int(piece or 2100000))


def test_records(sizes, monkeypatch):
    monkeypatch.setenv("NS13_SAFE_PIECE", "16800000")
    r = Fake()
    r._rec_args = (torch.zeros(480000, 1), torch.zeros(1), 480000, 1)
    r._feed(None)
    assert sum(sizes) == 16800000 and max(sizes) <= G.SAFE_ROWS_MAX


def test_unsplit_is_refused(sizes, monkeypatch):
    monkeypatch.setenv("NS13_SAFE_PIECE_TOK", "0")
    with pytest.raises(RuntimeError, match="2\\^24"):
        Fake()._feed(torch.zeros(16800000, dtype=torch.int8))
    assert not sizes
