"""One-token feedback probe. Imports no reference predictions during decoding.

Run as a module from c4_release with e1m1_faithful gpu arguments and no --pipe.
"""
import statistics
import time

import numpy as np

from c4_min.minparam_frames import doom_gpu, e1m1_faithful


def probe(self, chunk, **kw):
    # The chunk argument controls seed ingestion. Decode always uses a single token.
    warmup, samples = 70, 3500
    ids, times = [], []
    x = int(self.S["last"])
    for i in range(warmup + samples):
        start = time.perf_counter_ns()
        pred = self.G.feed_chunk(np.array([x], dtype=np.int64), commit=False)
        fed = time.perf_counter_ns()
        self.G.commit_pending()
        committed = time.perf_counter_ns()
        x = int(pred[0].item())
        done = time.perf_counter_ns()
        ids.append(x)
        if i >= warmup:
            times.append((fed-start, committed-fed, done-committed, done-start))
        if x in (doom_gpu.C.L_TOOL, doom_gpu.C.L_HALT):
            break
    if not times or not np.array_equal(ids, self.stream(0, len(ids))):
        raise RuntimeError("insufficient sample or serial token mismatch")
    self._hash(ids)
    names = ("feed", "commit", "readback", "total")
    return dict(sample=len(ids), warmup=warmup, timed=len(times),
                tokens_per_second=1e9/statistics.mean(t[-1] for t in times),
                mean_host_us={n: statistics.mean(v)/1000 for n, v in zip(names, zip(*times))})


if __name__ == "__main__":
    from unittest.mock import patch
    with patch.object(doom_gpu.Verifier, "run", probe):
        e1m1_faithful.main()
