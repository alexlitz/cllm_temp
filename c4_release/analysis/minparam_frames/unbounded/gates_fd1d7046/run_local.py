import json, os, subprocess, sys, time
sys.argv
CWD = "/home/alexlitz/c4_wt/fub-gate-fd1d7046/c4_release"
OUT = "/home/alexlitz/c4_runs/fub_local"
QG = "python3 c4_min/minparam_frames/queue_gate.py"
IG = "python3 -m c4_min.minparam_frames.io_gate"
D = "analysis/minparam_frames/unbounded"
jobs = []
for k in ("fp64", "fp32"):
    for s in range(16):
        jobs.append((f"fub-{k}-c1096-evict-{s:02d}of16", f"{QG} --corpus 1096 --kind {k} --mode fast --unbounded --evict --shard {s}/16 --out {D}/q_c1096_{k}_evict_s{s:02d}.json"))
for k in ("fp64", "fp32"):
    for s in range(4):
        jobs.append((f"fub-{k}-c88-both-evict-{s}of4", f"{QG} --corpus 88 --kind {k} --mode both --unbounded --evict --shard {s}/4 --out {D}/q_c88_{k}_both_evict_s{s}.json"))
    for sp in (16774216, 2147483653, 1099511627783):
        jobs.append((f"fub-{k}-c88-evict-r{sp}", f"{QG} --corpus 88 --kind {k} --mode fast --unbounded --evict --start-pos {sp} --out {D}/q_c88_{k}_evict_r{sp}.json"))
jobs.append(("fub-fp32-base-c88-r16774216-NEGCTRL", f"{QG} --corpus 88 --kind fp32 --mode fast --start-pos 16774216 --only 501 900 --out {D}/q_negctrl_fp32_base.json"))
for k in ("fp64", "fp32"):
    for mode, sets, names, tag in (("neural", "asm argv", "", "neural-asm-argv"), ("neural", "print", "", "neural-print"),
                                   ("neural", "stdin", "", "neural-stdin"),
                                   ("tool", "asm tool argv", " --names flag_read tool_hello tool_missing tool_stdin argv_echo", "tool-small"),
                                   ("tool", "tool", " --names tool_cat_file", "tool-catfile")):
        jobs.append((f"fub-{k}-io-{tag}-evict", f"{IG} --kind {k} --mode {mode} --set {sets}{names} --unbounded --evict --output {D}/io_{k}_{tag}.json"))
N = int(sys.argv[1]) if len(sys.argv) > 1 else 8
res_path = f"{OUT}/results.json"
res = json.load(open(res_path)) if os.path.exists(res_path) else {}
todo = [j for j in jobs if j[0] not in res]
running = {}
env = {**os.environ, "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1"}
while todo or running:
    for jid, (p, t0, lf) in list(running.items()):
        if p.poll() is not None:
            lf.close()
            log = open(f"{OUT}/{jid}.log").read().splitlines()
            line = next((l for l in reversed(log) if l.startswith("PROOF_RESULT")), "NO_RESULT_LINE")
            res[jid] = dict(exit=p.returncode, wall_s=round(time.time() - t0, 1), result=line[:600])
            json.dump(res, open(res_path, "w"), indent=1)
            del running[jid]
            print(jid, line[:200], flush=True)
    while todo and len(running) < N:
        jid, cmd = todo.pop(0)
        lf = open(f"{OUT}/{jid}.log", "w")
        p = subprocess.Popen(["nice", "-n", "10", "bash", "-c", cmd], cwd=CWD, stdout=lf, stderr=subprocess.STDOUT, env=env)
        running[jid] = (p, time.time(), lf)
    time.sleep(5)
print("ALL DONE", flush=True)
