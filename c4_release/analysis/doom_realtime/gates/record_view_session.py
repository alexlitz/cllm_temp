#!/usr/bin/env python3
"""Record a session through the --view keyboard path (doom_gpu --view --record-keys FILE),
driving the terminal with a keystroke script under a pseudo-terminal.
*[draft -- AI-written, pending review]*
This exercises exactly the path a person at the terminal uses (raw tty bytes -> the view's
keyboard thread -> key down / auto-release after 180 ms -> the pipeline), but the keystrokes are
SCRIPTED (terminal-autorepeat-like held keys at 30 Hz, taps, fire), not typed by a person.
A person records a session the same way by hand:
  doom_gpu ... --view --record-keys session.txt
  python3 gates/record_view_session.py OUT.txt SECONDS [SEED]   (env DOOM_GPU, LIBMIR, LIBGPU, IMG)"""
import os, pty, random, select, sys, time
G = os.environ.get("DOOM_GPU", "/tmp/doom_mirror_target/release/doom_gpu")
MIR = os.environ.get("LIBMIR", "/tmp/mirror_patch/m/libmir_e1m1.so")
LIB = os.environ.get("LIBGPU", "/tmp/doom_mirror_target/libgpu_verify.so")
IMG = os.environ.get("IMG", "/tmp/mirror_patch/doom_angle_patch.c4img")
out, secs = os.path.abspath(sys.argv[1]), float(sys.argv[2])
rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 1)
argv = [G, "--mode", "e1m1", "--img", IMG, "--lib", LIB, "--mirror", MIR, "--rule", "c1prime", "--block-aligned", "--K", "4096", "--S", "32",
        "--pin-draft", "29", "--gpus", "0,1", "--verifier-cpus", "0-27", "--cpu-workers", "24", "--cpu-queue", "4", "--cpu-K", "262144",
        "--cpu-S", "1", "--batch-steps", "8388608", "--lead", "1", "--quiet", "--view", "--record-keys", out, "--frames", "1000000",
        "--max-wall-s", str(secs), "--json", out + ".run.json", "--dump-inputs", out + ".keys.bin"]
pid, fd = pty.fork()
if pid == 0:
    os.execv(G, argv)
# the script: (start s, key bytes, duration s or 0 for a tap), generated ahead
script, t = [], 4.0
while t < secs - 2:
    r = rng.random()
    if r < 0.4:
        script.append((t, b"w", 0.6 + rng.random() * 1.6))
    elif r < 0.7:
        script.append((t, rng.choice([b"a", b"d", b"\x1b[D", b"\x1b[C"]), 0.15 + rng.random() * 0.5))
    elif r < 0.9:
        script.append((t, b" ", 0.0))
    else:
        script.append((t, b"e", 0.0))
    t += 0.3 + rng.random() * 0.9
t0, sent = time.time(), 0
active = []  # (until, bytes)
i = 0
next_rep = 0.0
while True:
    now = time.time() - t0
    while i < len(script) and script[i][0] <= now:
        s, b, dur = script[i]
        os.write(fd, b)
        sent += 1
        if dur > 0:
            active.append((s + dur, b))
        i += 1
    if now >= next_rep:
        active = [(u, b) for u, b in active if u > now]
        for _, b in active:
            os.write(fd, b)  # autorepeat while held
            sent += 1
        next_rep = now + 1 / 30
    r, _, _ = select.select([fd], [], [], 0.005)
    if r:
        try:
            if not os.read(fd, 1 << 20):
                break
        except OSError:
            break
    if now > secs + 120:
        os.write(fd, b"q")
        break
os.waitpid(pid, 0)
print(f"sent {sent} keystrokes; recorded {sum(1 for _ in open(out))} key events -> {out}")
