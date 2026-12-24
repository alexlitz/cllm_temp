"""leaktest.py: which exit path leaks a multiprocessing SharedMemory block?  Each case runs a fresh interpreter (the
'creator') that creates a 16 MB SharedMemory and exits some way; afterwards the test checks whether /dev/shm/psm_* still has it.
usage: python leaktest.py            (prints one line per case: leaked or unlinked)"""
import glob
import os
import subprocess
import sys
import time

PY = sys.executable
BASE = len(glob.glob("/dev/shm/psm_*"))


def psm_now():
    return set(glob.glob("/dev/shm/psm_*"))


CREATE = "import multiprocessing as mp, multiprocessing.shared_memory as sm; s = sm.SharedMemory(create=True, size=1 << 24); "
CASES = {
    "create, exit normally": CREATE + "print('ok')",
    "create, SystemExit(0)": CREATE + "import sys; sys.exit(0)",
    "create, os._exit(0)": CREATE + "import os; os._exit(0)",
    "create, SIGTERM default": CREATE + "import os, signal, time; os.kill(os.getpid(), signal.SIGTERM); time.sleep(5)",
    "create, SIGKILL": CREATE + "import os, signal, time; os.kill(os.getpid(), signal.SIGKILL); time.sleep(5)",
    "create, spawn child (daemon) alive, then exit": CREATE + """
import time
ctx = mp.get_context('spawn')
def child():
    time.sleep(30)
p = ctx.Process(target=child, daemon=True); p.start(); time.sleep(0.5); print('ok')
""",
    "create, spawn child NON-daemon that exits first, then exit": CREATE + """
import time
ctx = mp.get_context('spawn')
def child():
    time.sleep(0.3)
p = ctx.Process(target=child); p.start(); p.join(); print('ok')
""",
    "create, spawn child that ATTACHES to the block by name and exits, then exit": CREATE + """
import time
ctx = mp.get_context('spawn')
def child(name):
    from multiprocessing import shared_memory, resource_tracker
    x = shared_memory.SharedMemory(name=name)
    try: resource_tracker.unregister(name, 'shared_memory')
    except Exception: pass
    x.close()
p = ctx.Process(target=child, args=(s.name,)); p.start(); p.join(); print('ok')
""",
    "create, spawn child attaches WITHOUT unregistering, exits, then exit": CREATE + """
import time
ctx = mp.get_context('spawn')
def child(name):
    from multiprocessing import shared_memory
    x = shared_memory.SharedMemory(name=name); x.close()
p = ctx.Process(target=child, args=(s.name,)); p.start(); p.join(); print('ok')
""",
    "create, two daemon children alive (a spare pattern), exit": CREATE + """
import time
ctx = mp.get_context('spawn')
def child():
    time.sleep(60)
for i in range(2):
    p = ctx.Process(target=child, daemon=True); p.start()
time.sleep(0.5); print('ok')
""",
}
only = sys.argv[1:]
for name, code in CASES.items():
    if only and not any(o in name for o in only):
        continue
    before = psm_now()
    p = subprocess.run([PY, "-c", code], capture_output=True, text=True, timeout=60)
    time.sleep(1.5)                       # give the tracker a moment
    after = psm_now() - before
    tag = "LEAKED" if after else "unlinked"
    print(f"{tag:<9} rc={p.returncode:<3} {name}" + (f"  stderr: {p.stderr.strip().splitlines()[-1][:100]}" if p.stderr.strip() else ""))
    for f in after:                       # clean up what the case leaked
        try:
            os.unlink(f)
        except OSError:
            pass
print("psm files before/after the whole test:", BASE, len(psm_now()))
