"""holdmem.py GB SECONDS: hold GB of resident anonymous memory (touched 4 KB pages) for SECONDS, then exit — the memory-occupancy
lever for the quiet window (16 GB resident raised the host-side per-step costs to the slow windows' values in six alternating
pairs on the loaded machine)."""
import sys
import time

gb, secs = int(sys.argv[1]), float(sys.argv[2])
chunks = []
t0 = time.time()
for i in range(gb):
    b = bytearray(1 << 30)
    for j in range(0, len(b), 4096):
        b[j] = 1
    chunks.append(b)
print(f"holding {gb} GB anonymous (took {time.time() - t0:.1f} s)", flush=True)
time.sleep(secs)
