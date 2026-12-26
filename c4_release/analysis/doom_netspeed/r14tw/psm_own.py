"""(wave 16 integration) which `/dev/shm/psm_*` blocks are a gate's OWN.  *[draft -- AI-written, pending review]*

The gates' leak checks compared the machine's `psm_*` files before and after: on a shared machine another session's
block made in between counted as this gate's leak (a pass turned into a fail), and an unmapped one was removed -- a file
that was not the gate's to remove.  `OwnBlocks(root_pid)` samples, every `period` seconds, the memory maps of the process
tree under `root_pid` (default: the gate itself, so every worker it starts and their drafter children; a process seen
once is followed until it exits, also when its parent is gone) and keeps the names of the `psm_*` blocks they map.
Only those are the gate's: `left()` = the ones whose file still exists, `remove_unmapped()` unlinks those of them no
live process maps.  A block made and dropped between two samples is not seen (a leak that matters stays mapped for its
maker's life: `multiprocessing.shared_memory` maps what it creates).
"""
from __future__ import annotations

import os
import re
import threading
from pathlib import Path

_PSM = re.compile(r"/dev/shm/(psm_[0-9A-Za-z_]+)")


def _children(pid):
    out = []
    try:
        for t in os.listdir(f"/proc/{pid}/task"):
            try:
                out += [int(x) for x in Path(f"/proc/{pid}/task/{t}/children").read_text().split()]
            except (OSError, ValueError):
                pass
    except OSError:
        pass
    return out


def tree(pid):
    """pid and every descendant alive now"""
    seen, todo = set(), [int(pid)]
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.add(p)
        todo += _children(p)
    return seen


def mapped(pid):
    """the psm_* block names in a process's maps (empty if it is gone)"""
    try:
        return set(_PSM.findall(Path(f"/proc/{pid}/maps").read_text()))
    except OSError:
        return set()


def mapped_by_anyone(name, shm="/dev/shm"):
    path = f"{shm}/{name}"
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                if path in Path(f"/proc/{d}/maps").read_text():
                    return True
            except OSError:
                pass
    return False


class OwnBlocks:
    def __init__(self, root_pid=None, period=0.5, shm="/dev/shm", start=True):
        self.root = os.getpid() if root_pid is None else int(root_pid)
        self.period, self.shm = period, shm
        self.pids, self.names = set(), set()
        self._stop = threading.Event()
        self._th = None
        if start:
            self._th = threading.Thread(target=self._run, daemon=True)
            self._th.start()

    def sample(self):
        self.pids |= tree(self.root)
        for p in list(self.pids):
            if p == os.getpid() and self.root == p:
                continue                                 # the gate itself creates no block
            m = mapped(p)
            self.names |= m
            if not m and not os.path.exists(f"/proc/{p}"):
                self.pids.discard(p)

    def _run(self):
        while not self._stop.is_set():
            try:
                self.sample()
            except Exception:                            # noqa: BLE001  (never in the way of the gate)
                pass
            self._stop.wait(self.period)

    def stop(self):
        """one last sample (processes still alive), then the sampler stops"""
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=10)
        try:
            self.sample()
        except Exception:                                # noqa: BLE001
            pass

    def left(self):
        """own blocks whose file still exists"""
        return sorted(n for n in self.names if os.path.exists(f"{self.shm}/{n}"))

    def remove_unmapped(self):
        """unlink the own blocks no live process maps -> their names"""
        gone = []
        for n in self.left():
            if not mapped_by_anyone(n, self.shm):
                try:
                    os.unlink(f"{self.shm}/{n}")
                    gone.append(n)
                except OSError:
                    pass
        return gone
