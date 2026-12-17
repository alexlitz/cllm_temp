"""Speed patch for c4_min.unbounded_qwen05b.BoundedVM (no semantic change): row_pos becomes a growable
int64 buffer whose np.asarray is an O(1) view.  The runner converts the whole Python list to an array on
every speculative forward of every (layer, group) and at every eviction, which is O(tokens) per frame and
made the 68k-293k-token corpus programs CPU-bound (GPU 2% busy).  Import before constructing BoundedVM:
    import fastrows; fastrows.patch()
"""
import numpy as np


class GrowArray:
    def __init__(self):
        self.buf = np.zeros(4096, np.int64)
        self.n = 0

    def _grow(self, m):
        if self.n + m > len(self.buf):
            nb = np.zeros(max(2 * len(self.buf), self.n + m), np.int64)
            nb[:self.n] = self.buf[:self.n]
            self.buf = nb

    def extend(self, it):
        v = np.fromiter((int(x) for x in it), np.int64)
        self._grow(len(v))
        self.buf[self.n:self.n + len(v)] = v
        self.n += len(v)

    def append(self, x):
        self.extend([x])

    def __len__(self):
        return self.n

    def __bool__(self):
        return self.n > 0

    def __getitem__(self, i):
        r = self.buf[:self.n][i]
        return int(r) if np.ndim(r) == 0 else r

    def __delitem__(self, sl):
        assert isinstance(sl, slice) and sl.stop is None and sl.step is None, sl
        start = sl.start if sl.start is not None else 0
        self.n = min(self.n, max(0, start if start >= 0 else self.n + start))

    def __iter__(self):
        return iter(self.buf[:self.n].tolist())

    def __array__(self, dtype=None, copy=None):
        a = self.buf[:self.n]
        return a if dtype is None else a.astype(dtype, copy=False)


def patch():
    from c4_min import unbounded_qwen05b as UB
    if getattr(UB.BoundedVM, '_fastrows', False):
        return
    orig = UB.BoundedVM.reset

    def reset(self, *a, **k):
        orig(self, *a, **k)
        assert len(self.row_pos) == 0
        self.row_pos = GrowArray()
    UB.BoundedVM.reset = reset
    UB.BoundedVM._fastrows = True
