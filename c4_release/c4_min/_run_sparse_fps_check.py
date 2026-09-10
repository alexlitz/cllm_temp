import os, json, traceback
os.environ.setdefault("PYTHONHASHSEED", "0")


def mark(s):
    with open("/dev/shm/sparse_progress.txt", "a") as f:
        f.write(s + "\n")


mark("=== start ===")
try:
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    mark(f"torch {torch.__version__} cuda={torch.cuda.is_available()} dev={torch.cuda.device_count()}")
    from c4_min import _agent_sparsevm_qwen05b_fps as A
    mark("imported agent")
    res_base = A.run(device="cuda:0", subsets=("BASE",),
                     batches=(1, 64, 1024, 16384, 65536), N=30)
    mark("BASE run done")
    json.dump({"base": res_base}, open("/dev/shm/sparsefps_base.json", "w"),
              indent=1, default=str)
    mark("BASE json written")
    res_full = A.run_lean(device="cuda:0", subsets=("FULL",),
                          batches=(1, 64, 1024, 16384, 65536, 262144), N=30)
    mark("FULL run_lean done")
    json.dump({"full": res_full}, open("/dev/shm/sparsefps_full.json", "w"),
              indent=1, default=str)
    mark("=== DONE ===")
except Exception as e:
    mark("EXC: " + repr(e))
    mark(traceback.format_exc())
