"""Low-overhead system sampler for the netspeed two-worker attribution (no root, no perf).

samples at ~HSZ Hz: per-CPU scaling_cur_freq (requested P-state, amd-pstate-epp active mode) and /proc/cpuinfo MHz, the
k10temp temperatures, load average, /proc/stat per-CPU busy, /proc/vmstat reclaim/swap counters, and for every thread of
the worker / drafter processes (cmdline matches --match, default 'gpu-serve|spawn_main'): utime, stime, last CPU,
schedstat (on-CPU ns, run-queue wait ns, slices), voluntary / non-voluntary context switches, allowed CPUs.
A second thread polls nvidia-smi at ~3 Hz.  Output: JSON lines with the sample time (time.time()) and CLOCK_MONOTONIC.

usage: sampler.py --out FILE [--hz 10] [--match RE] [--match-pid PID ...] [--duration S | stop when --stopfile exists]
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time

CPUS = sorted(int(x[3:]) for x in (os.listdir("/sys/devices/system/cpu")) if x.startswith("cpu") and x[3:].isdigit())
FREQ = {c: f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq" for c in CPUS}
TEMPS = {}
HW = "/sys/class/hwmon/hwmon1"
if os.path.isdir(HW):
    for f in sorted(os.listdir(HW)):
        m = re.match(r"temp(\d+)_input", f)
        if m:
            lab = f"{HW}/temp{m.group(1)}_label"
            TEMPS[open(lab).read().strip() if os.path.exists(lab) else f] = f"{HW}/{f}"
VM = ["pswpin", "pswpout", "pgscan_kswapd", "pgscan_direct", "pgsteal_kswapd", "pgsteal_direct", "allocstall_normal", "compact_stall", "compact_fail", "compact_success", "thp_fault_alloc", "thp_fault_fallback", "thp_collapse_alloc", "pgfault", "pgdemote_kswapd", "pgdemote_direct", "kswapd_low_wat_hit", "pageoutrun", "pgsteal_anon", "pgsteal_file", "slabs_scanned",
      "allocstall_movable", "pgmajfault", "numa_pages_migrated", "pgpgin", "pgpgout"]


def rd(p):
    try:
        with open(p) as f:
            return f.read()
    except OSError:
        return ""


def cpu_mhz():
    """{cpu index: 'cpu MHz'} from /proc/cpuinfo (one read)"""
    out = {}
    cur = None
    for ln in rd("/proc/cpuinfo").splitlines():
        if ln.startswith("processor"):
            cur = ln.split(":")[1].strip()
        elif ln.startswith("cpu MHz") and cur is not None:
            out[cur] = ln.split(":")[1].strip()
    return out


def procs(match):
    out = []
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        cl = rd(f"/proc/{p}/cmdline")
        if match.search(cl):
            out.append(int(p))
    return out


def threads(pid):
    try:
        return sorted(int(t) for t in os.listdir(f"/proc/{pid}/task"))
    except OSError:
        return []


def thr_stat(pid, tid):
    s = rd(f"/proc/{pid}/task/{tid}/stat")
    if not s:
        return None
    r = s.rsplit(")", 1)[1].split()           # after the comm
    # fields from state (3): utime(14) stime(15) ... processor(39) => index in r: state=0 => utime=11, stime=12, processor=36
    ss = rd(f"/proc/{pid}/task/{tid}/schedstat").split()
    st = rd(f"/proc/{pid}/task/{tid}/status")
    vol = nvol = None
    allowed = ""
    name = s[s.find("(") + 1:s.rfind(")")]
    for ln in st.splitlines():
        if ln.startswith("voluntary_ctxt_switches"):
            vol = int(ln.split()[1])
        elif ln.startswith("nonvoluntary_ctxt_switches"):
            nvol = int(ln.split()[1])
        elif ln.startswith("Cpus_allowed_list"):
            allowed = ln.split()[1]
    return dict(t=tid, name=name, ut=int(r[11]), sti=int(r[12]), cpu=int(r[36]), oncpu=int(ss[0]) if ss else -1,
                rq=int(ss[1]) if ss else -1, slices=int(ss[2]) if ss else -1, vol=vol, nvol=nvol, allow=allowed)


def thr_once(pids, keep):
    res = {}
    for pid in list(pids):
        ts = threads(pid)
        if not ts and pid in keep:
            continue
        for tid in ts:
            v = thr_stat(pid, tid)
            if v:
                res[f"{pid}/{tid}"] = v
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--match", default=r"gpu-serve|spawn_main|e1m1_faithful gpu|fastdraft")
    ap.add_argument("--match-pid", type=int, nargs="*", default=[])
    ap.add_argument("--duration", type=float, default=0)
    ap.add_argument("--stopfile", default=None)
    ap.add_argument("--pin", type=int, default=46)
    ap.add_argument("--gpu", type=int, default=1)
    a = ap.parse_args()
    if a.pin >= 0:
        try:
            os.sched_setaffinity(0, {a.pin})
        except OSError:
            pass
    rx = re.compile(a.match)
    out = open(a.out, "a")
    stop = threading.Event()
    t_end = time.time() + a.duration if a.duration else None
    last_pids = set(a.match_pid)

    def gpu_loop():
        q = "index,clocks.sm,power.draw,temperature.gpu,utilization.gpu,utilization.memory,clocks.mem"
        try:
            extra = subprocess.run(["nvidia-smi", "--help-query-gpu"], capture_output=True, text=True).stdout
        except Exception:                      # noqa: BLE001
            extra = ""
        for k in ("clocks_event_reasons.hw_slowdown", "clocks_event_reasons.sw_thermal_slowdown", "clocks_event_reasons.hw_thermal_slowdown",
                  "clocks_throttle_reasons.hw_slowdown", "clocks_throttle_reasons.sw_thermal_slowdown", "clocks_throttle_reasons.hw_thermal_slowdown"):
            if k in extra:
                q += "," + k
        while not stop.is_set():
            t = time.time()
            try:
                r = subprocess.run(["nvidia-smi", "--query-gpu={q}".format(q=q), "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=2)
                out.write(json.dumps(dict(t=t, mono=time.monotonic(), gpu=[x.strip() for x in r.stdout.strip().splitlines()])) + "\n")
            except Exception as e:            # noqa: BLE001
                out.write(json.dumps(dict(t=t, gpu_err=repr(e))) + "\n")
            out.flush()
            stop.wait(0.3)

    th = threading.Thread(target=gpu_loop, daemon=True)
    th.start()
    n = 0
    while True:
        t = time.time()
        if t_end and t > t_end:
            break
        if a.stopfile and os.path.exists(a.stopfile):
            break
        pids = set(procs(rx)) | set(a.match_pid)
        rec = dict(t=t, mono=time.monotonic(), freq={c: rd(FREQ[c]).strip() for c in CPUS},
                   mhz=cpu_mhz(),
                   temp={k: rd(v).strip() for k, v in TEMPS.items()}, loadavg=open("/proc/loadavg").read().split()[:3],
                   cpu_stat=[int(x) for x in rd("/proc/stat").splitlines()[0].split()[1:]],
                   vmstat={k: v for k, v in (ln.split() for ln in rd("/proc/vmstat").splitlines()) if k in VM},
                   meminfo={k: v.strip() for k, v in (ln.split(":", 1) for ln in rd("/proc/meminfo").splitlines())
                            if k in ("MemFree", "MemAvailable", "SwapFree", "Dirty", "Writeback", "Shmem")})
        rec["thr"] = thr_once(pids, last_pids)
        # (round 14) memory state: the buddy allocator's free blocks per order (zone Normal's orders 8-10 decide whether a
        # 2 MB huge page is available) and, per matched process, the huge-page bytes and RSS of its mappings
        rec["buddy"] = rd("/proc/buddyinfo").strip().splitlines()
        hp = {}
        for pid_ in pids:
            sr = rd(f"/proc/{pid_}/smaps_rollup")
            if sr:
                d_ = {}
                for ln in sr.splitlines():
                    if ln.startswith(("Rss:", "AnonHugePages:", "Shared_HugePages:", "Anonymous:", "Swap:")):
                        d_[ln.split(":")[0]] = int(ln.split()[1])
                hp[str(pid_)] = d_
        rec["hp"] = hp
        rec["dt"] = round(time.time() - t, 4)
        out.write(json.dumps(rec, default=str) + "\n")
        out.flush()
        n += 1
        dt = time.time() - t
        stop.wait(max(0.0, 1.0 / a.hz - dt))
    stop.set()
    th.join(timeout=3)
    out.close()


if __name__ == "__main__":
    main()
