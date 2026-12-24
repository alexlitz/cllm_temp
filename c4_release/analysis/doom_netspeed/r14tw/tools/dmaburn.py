"""dmaburn.py: a pinned-host -> device copy loop on one GPU (a PCIe / IOMMU disturbance with no compute), rate in GB/s per
second on stdout.  usage: dmaburn.py DEV DURATION_S [MIB] [LIMIT_GBPS]"""
import json
import sys
import time

import torch

dev, dur = sys.argv[1], float(sys.argv[2])
mb = int(sys.argv[3]) if len(sys.argv) > 3 else 32
limit = float(sys.argv[4]) if len(sys.argv) > 4 else 0
torch.cuda.set_device(dev)
buf = torch.empty(mb << 20, dtype=torch.uint8).pin_memory()
dst = torch.empty(mb << 20, dtype=torch.uint8, device=dev)
t0 = time.time()
t_end = t0 + dur
tw = t0
n = n0 = 0
while time.time() < t_end:
    dst.copy_(buf, non_blocking=True)
    n += 1
    if n % 8 == 0:
        torch.cuda.synchronize(dev)
    t = time.time()
    if t - tw > 1.0:
        print(json.dumps(dict(t=t, mode="dma", dev=dev, gbps=round((n - n0) * mb / 1024 / (t - tw), 3))), flush=True)
        tw = t
        n0 = n
    if limit > 0:
        want = n * mb / 1024 / limit
        have = t - t0
        if have < want:
            time.sleep(min(0.05, want - have))
torch.cuda.synchronize(dev)
