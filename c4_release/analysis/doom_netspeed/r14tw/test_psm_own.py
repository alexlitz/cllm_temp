"""(wave 16 integration) CPU test of psm_own.OwnBlocks: a block made by a child of the gate is the gate's (seen, reported
as left when its maker is killed, removed); a block made meanwhile by a process that is NOT under the gate (started
through a double fork, as another session's would be) is neither counted nor removed, mapped or not.
*[draft -- AI-written, pending review]*      usage: test_psm_own.py     prints PROOF_RESULT: PROVEN|REFUTED ..."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from psm_own import OwnBlocks, mapped_by_anyone    # noqa: E402

MAKER = ("import sys, time\nfrom multiprocessing import shared_memory, resource_tracker\n"
         "s = shared_memory.SharedMemory(create=True, size=1 << 16)\n"
         "resource_tracker.unregister(s._name, 'shared_memory')\n"      # (as a killed worker: nobody unlinks it)
         "print(s.name, flush=True)\ntime.sleep(float(sys.argv[1]))\n")
bad = []
# another session's maker: double fork, so it is not under this process
r, w = os.pipe()
if os.fork() == 0:
    os.setsid()
    p = subprocess.Popen([sys.executable, "-c", MAKER, "3"], stdout=w)
    os._exit(0)
os.wait()
other = os.read(r, 64).decode().strip()
own = OwnBlocks(period=0.1)
mine_p = subprocess.Popen([sys.executable, "-c", MAKER, "60"], stdout=subprocess.PIPE, text=True)
mine = mine_p.stdout.readline().strip()
try:
    time.sleep(0.6)
    if mine not in own.names:
        bad.append(f"own block {mine} not seen ({sorted(own.names)})")
    if other in own.names:
        bad.append("another session's block counted as own")
    mine_p.send_signal(signal.SIGKILL)
    mine_p.wait()
    time.sleep(3.2)                                      # the other maker exits: its block is now unmapped and still there
    own.stop()
    if own.left() != [mine]:
        bad.append(f"left() {own.left()} != [{mine}]")
    if mapped_by_anyone(other) or not os.path.exists(f"/dev/shm/{other}"):
        bad.append("the other block should exist unmapped at this point")
    gone = own.remove_unmapped()
    if gone != [mine] or os.path.exists(f"/dev/shm/{mine}"):
        bad.append(f"own leaked block not removed ({gone})")
    if not os.path.exists(f"/dev/shm/{other}"):
        bad.append("another session's unmapped block was removed")
finally:
    for n in (mine, other):                              # this test's two blocks
        if n and os.path.exists(f"/dev/shm/{n}"):
            os.unlink(f"/dev/shm/{n}")
print("PROOF_RESULT:", "REFUTED " + " | ".join(bad) if bad else
      "PROVEN a child's block is seen, reported as left after its maker is killed and removed; a block made meanwhile outside the "
      "gate's process tree is neither counted nor removed (the before/after rule counted and removed it)")
raise SystemExit(1 if bad else 0)
