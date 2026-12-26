"""fast_segments.collect_frames: the frame part of a two-GPU run's verdict (wave 15, 2026-12-24).
A segment may report one frame twice with the same hash (the last segment's final chunk: deferred path + drained
path); that counts once.  A wrong hash (equal False), two hashes for one index, or a missing frame index fail it."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from c4_min.minparam_frames.fast_segments import collect_frames  # noqa: E402


def fr(k, sha=None, equal=True):
    return dict(k=k, sha256=sha or f"{k:064x}", equal=equal)


def test_duplicate_report_counts_once():
    seg0 = [fr(k) for k in range(1, 51)]
    seg1 = [fr(k) for k in range(51, 100)] + [fr(99), fr(100)]        # 99 again (the drained path), then 100
    frames, v = collect_frames([seg0, seg1], [0, 50, 100])
    assert v["complete"] and v["all_equal"] and v["duplicate_reports"] == 1 and not v["hash_conflicts"]
    assert v["reported"] == 101 and v["distinct"] == 100 and [f["k"] for f in frames] == list(range(1, 101))


def test_wrong_hash_is_a_failure_even_if_reported_equal_elsewhere():
    seg0 = [fr(k) for k in range(1, 51)]
    seg1 = [fr(k) for k in range(51, 100)] + [fr(99, equal=False), fr(100)]
    frames, v = collect_frames([seg0, seg1], [0, 50, 100])
    assert v["complete"] and not v["all_equal"]


def test_two_hashes_for_one_index_is_a_failure():
    seg0 = [fr(k) for k in range(1, 51)]
    seg1 = [fr(k) for k in range(51, 100)] + [fr(99, sha="f" * 64), fr(100)]
    _, v = collect_frames([seg0, seg1], [0, 50, 100])
    assert not v["complete"] and v["hash_conflicts"] == [99]


def test_missing_frame_is_a_failure():
    seg0 = [fr(k) for k in range(1, 51)]
    seg1 = [fr(k) for k in range(51, 100)]                           # never reached 100
    _, v = collect_frames([seg0, seg1], [0, 50, 100])
    assert not v["complete"]


def test_doom_shape_unchanged():
    segs = [[fr(k) for k in range(1, 56)], [fr(k) for k in range(56, 111)]]
    frames, v = collect_frames(segs, [0, 55, 110])
    assert v["complete"] and v["all_equal"] and v["duplicate_reports"] == 0 and len(frames) == 110


def _old_rule(frame_lists, bounds):
    """the verdict's frame part before the change (fast_segments.py at f4be85375): the concatenated reports, sorted,
    must be exactly the index range"""
    frames = [f for lst in frame_lists for f in lst]
    return sorted(f["k"] for f in frames) == list(range(bounds[0] + 1, bounds[-1] + 1)) and all(f.get("equal") for f in frames)


def test_old_rule_rejects_the_duplicate_report():
    """the gate fails without the change: the rule it replaced rejects the light-frame shape (brick two GPUs, 2026-12-24)"""
    seg0 = [fr(k) for k in range(1, 51)]
    seg1 = [fr(k) for k in range(51, 100)] + [fr(99), fr(100)]
    assert not _old_rule([seg0, seg1], [0, 50, 100])
    _, v = collect_frames([seg0, seg1], [0, 50, 100])
    assert v["complete"] and v["all_equal"]


def test_boot_segment_wants_frames_from_zero():
    # (wave 16 integration) --bounds boot,0,2: the unseeded boot segment contributes frame 0, the seeded one frames 1..2
    boot, seg1 = [fr(0)], [fr(1), fr(2)]
    frames, v = collect_frames([boot, seg1], [0, 2], first=0)
    assert v["complete"] and v["all_equal"] and [f["k"] for f in frames] == [0, 1, 2]
    assert not collect_frames([[], seg1], [0, 2], first=0)[1]["complete"]        # frame 0 missing: not complete
    assert not collect_frames([boot, seg1], [0, 2])[1]["complete"]               # without a boot segment frame 0 is not wanted
    # --bounds boot,3 alone: one unseeded run through frame 3
    assert collect_frames([[fr(k) for k in range(4)]], [3], first=0)[1]["complete"]


if __name__ == "__main__":
    n = 0
    try:
        for name, fn in sorted(globals().items()):
            if name.startswith("test_"):
                fn()
                print("ok", name)
                n += 1
    except AssertionError as e:
        print(f"PROOF_RESULT: REFUTED {name}: {e!r}")
        raise SystemExit(1)
    print(f"PROOF_RESULT: PROVEN fast_segments.collect_frames: {n} cases (a duplicate report with one hash counts once; a wrong hash, "
          "two hashes for one index, a missing index fail; the Doom shape unchanged; the replaced rule rejects the duplicate report; a boot segment wants frames from 0)")
