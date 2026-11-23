"""Property test for the frame-selection rules R1-R4 (no model)."""
import random

from c4_min.autonomous_longrun import FrameMeta, select_frames


def _check(n, stores, live, tail=3):
    metas = [FrameMeta(i, [], i in stores) for i in range(1, n + 1)]
    keep = select_frames(metas, live, tail=tail)
    ks = set(keep)
    assert all(i in ks for i in live)                      # R2
    assert all(i in ks for i in range(max(1, n - tail + 1), n + 1))   # R1
    for i in keep:
        if i in stores and i > 1:
            assert i - 1 in ks                             # R3: kept stores are faithful
        if i + 1 <= n and i + 1 in stores:
            assert i + 1 in ks                             # R4
        if i - 1 not in ks and i > 1:
            assert i not in stores                         # run heads are non-store frames
    if 1 in stores:
        assert 1 in ks                                     # R4 for the seed
    return keep


def test_rules_random():
    rng = random.Random(0)
    for _ in range(2000):
        n = rng.randint(3, 120)
        stores = {i for i in range(1, n + 1) if rng.random() < rng.choice([0.1, 0.4, 0.8])}
        live = {i for i in stores if rng.random() < 0.3}
        _check(n, stores, live)


def test_idempotent_across_compactions():
    rng = random.Random(1)
    for _ in range(300):
        n = rng.randint(10, 80)
        stores = {i for i in range(1, n + 1) if rng.random() < 0.5}
        live = {i for i in stores if rng.random() < 0.3}
        keep = _check(n, stores, live)
        # a later compaction over the surviving frames (liveness only shrinks)
        live2 = {i for i in live if rng.random() < 0.7}
        metas = [FrameMeta(i, [], i in stores) for i in keep]
        keep2 = select_frames(metas, live2)
        assert set(keep2) <= set(keep)
