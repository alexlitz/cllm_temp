"""Deliberately weakened copies of select_frames, used only to show that the
checkers have teeth (each weakening must produce a counterexample)."""
from typing import List, Set


def make(drop: str = "", tail_override=None):
    def select(metas, live: Set[int], tail: int = 3) -> List[int]:
        if tail_override is not None:
            tail = tail_override
        by_index = {m.index: m for m in metas}
        last = metas[-1].index
        keep: Set[int] = set() if drop == "R2" else set(i for i in live if i in by_index)
        for i in range(max(1, last - tail + 1), last + 1):
            if i in by_index:
                keep.add(i)
        changed = True
        while changed:
            changed = False
            for i in list(keep):
                m = by_index[i]
                if drop != "R3" and m.is_store and i - 1 >= 1 and i - 1 not in keep:
                    if i - 1 in by_index:
                        keep.add(i - 1)
                        changed = True
                nxt = by_index.get(i + 1)
                if drop != "R4" and nxt is not None and nxt.is_store and i + 1 not in keep:
                    keep.add(i + 1)
                    changed = True
            first = by_index.get(1)
            if drop not in ("R4", "SEED") and first is not None and first.is_store and 1 not in keep:
                keep.add(1)
                changed = True
        return sorted(keep)
    return select
