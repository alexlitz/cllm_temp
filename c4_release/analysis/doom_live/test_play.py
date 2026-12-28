"""play.py end to end on a private Xvfb with xdotool keys: the bridge with the CPU stand-in (default, no GPU), or `--gpu N`.
usage: test_play.py [SECONDS_OF_PLAY] [--close] PLAY_ARGUMENTS...     --close: close the window instead of waiting for the end"""
import ctypes, json, os, random, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent
av = sys.argv[1:]; close = "--close" in av; av = [x for x in av if x != "--close"]
secs, args = float(av[0]) if av else 15, av[1:] or ["--remote", sys.executable, str(H/"cpu_view.py"), "400", "15"]
r, w = os.pipe()
xv = subprocess.Popen(["Xvfb", "-displayfd", str(w), "-screen", "0", "1280x1024x24", "-nolisten", "tcp"], pass_fds=(w,), stderr=subprocess.DEVNULL)
os.close(w); disp = ":"+os.read(r, 16).decode().strip(); env = dict(os.environ, DISPLAY=disp)
name = f"test_{os.getpid()}"; S = Path("/dev/shm/llmvm_live/w15")/name; out = Path.home()/"c4_runs/play"/name
x = lambda *a: subprocess.run(["xdotool", *a], env=env, check=True, capture_output=True, timeout=8)
def ask_close(win):
    """WM_DELETE_WINDOW to the window: what a window manager's close button sends (xdotool needs a window manager for it)"""
    X = ctypes.CDLL("libX11.so.6"); X.XOpenDisplay.restype = ctypes.c_void_p; X.XInternAtom.restype = ctypes.c_ulong
    dp = ctypes.c_void_p(X.XOpenDisplay(disp.encode()))
    class M(ctypes.Structure):
        _fields_ = [("type", ctypes.c_int), ("serial", ctypes.c_ulong), ("send", ctypes.c_int), ("dpy", ctypes.c_void_p),
                    ("win", ctypes.c_ulong), ("mtype", ctypes.c_ulong), ("format", ctypes.c_int), ("l", ctypes.c_long*5), ("pad", ctypes.c_long*24)]
    m = M(type=33, dpy=dp, win=int(win, 16), mtype=X.XInternAtom(dp, b"WM_PROTOCOLS", 0), format=32)
    m.l[0] = X.XInternAtom(dp, b"WM_DELETE_WINDOW", 0)
    assert X.XSendEvent(dp, ctypes.c_ulong(int(win, 16)), 0, ctypes.c_long(0), ctypes.byref(m))
    X.XCloseDisplay(dp)
psm = lambda: set(Path("/dev/shm").glob("psm_*"))
before, sent = psm(), []
p = subprocess.Popen([sys.executable, str(H/"play.py"), "--name", name, *args], env=env)
try:
    t = time.time()
    while not ((S/"frames.tsv").exists() and (S/"frames.tsv").read_text().count("\n") > 5):
        assert p.poll() is None and time.time()-t < 300, "no frames"
        time.sleep(.1)
    tree = subprocess.run(["xwininfo", "-root", "-tree"], env=env, capture_output=True, text=True).stdout
    win = next(l.split()[0] for l in tree.splitlines() if "llmvm live" in l)
    x("windowfocus", win); time.sleep(.3); rng = random.Random(2); end = time.time()+secs
    while time.time() < end and p.poll() is None:
        k, n = rng.choice([("Up", "up"), ("Left", "left"), ("Right", "right"), ("Control_L", "ctrl"), ("space", "space")])
        x("keydown", k); time.sleep(rng.uniform(.15, .5)); x("keyup", k); sent += [[n, 0], [n, 1]]; time.sleep(rng.uniform(.1, .3))
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "x11grab", "-video_size", "1280x1024", "-i", disp, "-frames:v", "1", str(out/"end.png")], timeout=20)
    if close:
        time.sleep(1); assert p.poll() is None, "the session ended before the window was closed"; ask_close(win); t_close = time.time()
    rc = p.wait(40 if close else 1200)
    if close: print("stopped", round(time.time()-t_close, 1), "s after the window was closed")
finally:
    if p.poll() is None: p.terminate()
    xv.terminate()
ev = [json.loads(l) for l in open(out/"events.jsonl")]
got = [[k, t] for e in ev if e.get("event") == "key_commit" for k, t in zip(e.get("keys") or [], e.get("types") or [])]
t = time.time()
while psm()-before and time.time()-t < 10: time.sleep(.2)          # shared memory is removed shortly after the driver exits
f = json.loads((out/"summary_front.json").read_text())["frames"]
print(dict(rc=rc, sent=len(sent), committed=len(got), in_order=got == sent[:len(got)], frames=f, psm_left=len(psm()-before)))
assert rc == 0 and got == sent[:len(got)] and len(sent)-len(got) <= (4 if close else 0) and not (f["skipped"] > f["skipped_at_join"] or f["order_errors"] or f["raw_errors"]) and not psm()-before
print("PLAY TEST PASSED")
