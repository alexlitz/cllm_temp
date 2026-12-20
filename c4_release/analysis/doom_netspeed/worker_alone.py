"""timing experiment: the two-GPU worker process evaluating whole chunks alone (no split)"""
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    from c4_min.minparam_frames.doom_gpu import load_caches
    from c4_min.minparam_frames.doom_run import build_net
    from c4_min.minparam_frames.fast_verify2 import TwoGpuProc
    seed = os.path.expanduser('~/c4_runs/wave8_netspeed/seed_fid_fp32')
    st = pickle.load(open(seed + '/ckpt.pkl', 'rb'))
    toks = np.load(seed + '/tokens_6x2100000.npy').astype(np.int64)
    spec, net = build_net('fp32')
    G = TwoGpuProc(net, 'fp32', ['cuda:0', 'cuda:1'], ev='v3')
    C = 2100000
    for rep in range(2):
        load_caches(G, st['caches'])
        G.next_pos, G.n = st['next_pos'], st['n']
        G.sync_to_worker()
        last, n = st['S']['last'], 0
        t0 = time.time()
        for k in range(6):
            d = toks[n:n + C - 1]
            G.cmd_q.put(("feed", np.concatenate([[last], d]), np.arange(G.next_pos, G.next_pos + C), False, False))
            G._get()
            G.cmd_q.put(("commit", False))
            G._get()
            G.next_pos += C
            last, n = int(toks[n + C - 1]), n + C
        print('worker alone, whole chunks:', round(time.time() - t0, 3), 's for 6 chunks', G.worker_stats()[0], flush=True)
    G.close()


if __name__ == "__main__":
    main()
