"""The asynchronous stream hash of the Doom verify loop v4 (c4_min/minparam_frames/fast_verify4.py, NS14_HASH_ASYNC):
a hash-pool task that raises -- also in the host thread's LAST fold, at its exit -- must be a hard error
(StreamHashStale), never a silently stale S["H"].  CPU only, no network.
"""
import collections
import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from c4_min.minparam_frames import fast_verify4 as FV

H0 = hashlib.sha256(b"seed").hexdigest()


def _chain(h, blocks):
    H = bytes.fromhex(h)
    for b in blocks:
        H = hashlib.sha256(H + hashlib.sha256(b).digest()).digest()
    return H.hex()


def _boom():
    raise OSError("hash task failed")


def test_fold_equals_synchronous_chain_and_releases_slots():
    blocks = [bytes([i]) * 1000 for i in range(7)]
    S = {"H": H0}
    released = []
    with ThreadPoolExecutor(3) as pool:
        hpend = collections.deque()
        hpend.append(([pool.submit(lambda b=b: hashlib.sha256(b).digest()) for b in blocks[:3]], 5))
        # a group future: several block digests concatenated in block order
        hpend.append(([pool.submit(lambda: b"".join(hashlib.sha256(b).digest() for b in blocks[3:6])),
                       pool.submit(lambda: hashlib.sha256(blocks[6]).digest())], None))
        FV.fold_digests(S, hpend, released.append, True)
    assert S["H"] == _chain(H0, blocks) and not hpend and released == [5]
    assert FV.hash_stale_reason(False, len(hpend), []) is None


def test_task_raising_in_the_exit_fold_is_a_hard_error():
    """the gap: the host thread's last act was a bare hflush(True); a raising task killed the thread with no flag"""
    blocks = [b"a" * 100, b"b" * 100]
    S = {"H": H0}
    herr, hexit, released = [], [], []
    hpend = collections.deque()
    with ThreadPoolExecutor(2) as pool:
        hpend.append(([pool.submit(lambda: hashlib.sha256(blocks[0]).digest())], 1))
        hpend.append(([pool.submit(_boom)], 2))
        hpend.append(([pool.submit(lambda: hashlib.sha256(blocks[1]).digest())], 3))
        th = threading.Thread(target=FV.hash_exit_flush,
                              args=(lambda block: FV.fold_digests(S, hpend, released.append, block), herr, hexit))
        th.start()
        th.join(10)
    # the chain stopped at the last whole chunk: stale, and it is flagged
    assert S["H"] == _chain(H0, blocks[:1]) and released == [1] and len(hpend) == 2
    assert len(hexit) == 1 and isinstance(hexit[0], OSError) and herr == hexit
    why = FV.hash_stale_reason(th.is_alive(), len(hpend), hexit)
    assert why is not None and "final fold raised OSError" in why
    with pytest.raises(FV.StreamHashStale):
        raise FV.StreamHashStale(why) from hexit[0]


def test_unfinished_thread_or_unfolded_chunks_are_stale():
    assert "did not finish" in FV.hash_stale_reason(True, 0, [])
    assert "never folded" in FV.hash_stale_reason(False, 2, [])


def test_loop_raises_on_a_stale_hash():
    """the loop's own exit path (source check: the reason is computed after the host thread's join and raised before
    any result is built)"""
    import inspect
    src = inspect.getsource(FV)
    i = src.index("ht.join(timeout=60)")
    j = src.index("hstale = hash_stale_reason(ht.is_alive(), len(hpend), hexit)", i)
    k = src.index("raise StreamHashStale(hstale)", j)
    assert i < j < k < src.index("res = self.progress(time.time() - t_seg", k)
    assert "hash_exit_flush(hflush, herr, hexit)" in src
