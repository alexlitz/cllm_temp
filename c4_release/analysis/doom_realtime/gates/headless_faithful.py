#!/usr/bin/env python3
"""Headless Chromium gates for the faithful-image page (dist/canonical/canonical.html, local only).
*[draft -- AI-written, pending review]*

Serves dist/ on 127.0.0.1:<port> (a new port; nothing public) and runs:
  text    the page text: says "a ported step function re-checks every step", states the measured
          through-the-network fps "0.0067–0.0125", and does not say "verified by the network";
  script  E1M1, scripted input, frames 0-25: every frame hash == native linuxdoom-1.10
          (doom_fidelity_native_ref.json); checked fps over frames 1..25;
  keys    keyboard mode: real key events (Playwright keyboard) during the run; the page's
          committed input log is written as a keys file, native linuxdoom-1.10 is run on it, and
          every checked frame is compared with native (round trip: key -> page log -> game ->
          checked frame == native); input-to-checked-frame latency from the page;
  soak    N seconds of scripted play: checked fps over time, no rejection, renderer RSS, and the
          frame hashes vs native linuxdoom on the same (looping) script;
  tamper  negative controls on the mirror path: each must be REJECTED.
Results -> results/browser_faithful/<label>_<gate>.json
"""
import argparse, functools, http.server, json, os, socketserver, struct, subprocess, sys, threading, time
from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
FID = os.path.abspath(os.path.join(ROOT, "..", "doom_fidelity"))
OUTD = os.path.join(ROOT, "results", "browser_faithful")
NATIVE = os.environ.get("DOOM_NATIVE", "/tmp/doom_fid_native/linuxdoom_native")
WADDIR = os.environ.get("DOOM_WADDIR", os.path.join(ROOT, "..", "browser_webgpu", "web"))


def serve(directory, port):
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a, **k):
            pass
    h = functools.partial(Quiet, directory=directory)
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", port), h)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def renderer_rss_mb():
    """sum of RSS of the chromium processes started by this script (MB)"""
    tot = 0
    me = os.getpid()
    try:
        out = subprocess.run(["ps", "-eo", "pid,ppid,rss,comm"], capture_output=True, text=True).stdout.split("\n")[1:]
        kids, rss = {}, {}
        for l in out:
            p = l.split()
            if len(p) < 4:
                continue
            kids.setdefault(int(p[1]), []).append(int(p[0]))
            rss[int(p[0])] = int(p[2])
        st = [me]
        seen = set()
        while st:
            x = st.pop()
            for c in kids.get(x, []):
                if c not in seen:
                    seen.add(c)
                    tot += rss.get(c, 0)
                    st.append(c)
    except Exception:
        return None
    return round(tot / 1024, 1)


def gate_json(page):
    return json.loads(page.evaluate("""JSON.stringify(Object.assign({}, window.__gate || {}, {pipe: undefined}))"""))


def wait_done(page, timeout_s, every=1.0, on_poll=None):
    t0 = time.time()
    g = None
    while time.time() - t0 < timeout_s:
        g = gate_json(page)
        if on_poll:
            on_poll(g, time.time() - t0)
        if g.get("done") or g.get("error"):
            break
        time.sleep(every)
    return g, time.time() - t0


def native_hashes(keys_path, n):
    out = os.path.join("/tmp", f"bf_native_{os.getpid()}_{n}.json")
    subprocess.run([sys.executable, os.path.join(FID, "tools", "run_native.py"), NATIVE, WADDIR, keys_path, str(n), out],
                   check=True, capture_output=True)
    fr = json.load(open(out))["frames"]
    os.remove(out)
    return [f["sha256"] for f in fr]


def write_keys(log, path):
    with open(path, "wb") as f:
        for k, b in log:
            f.write(struct.pack("<II", k, len(b)) + bytes(b))


def fps_after_first(fr):
    if len(fr) < 2:
        return None
    return (len(fr) - 1) / (fr[-1]["wallS"] - fr[0]["wallS"])


def pct(v, q):
    if not v:
        return None
    v = sorted(v)
    return round(v[min(len(v) - 1, int(q * len(v)))], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8817)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--expanders", type=int, default=3)
    ap.add_argument("--label", default="local")
    ap.add_argument("--only", default="text,script,keys,tamper,soak")
    ap.add_argument("--soak-s", type=int, default=300)
    ap.add_argument("--keys-frames", type=int, default=120)
    ap.add_argument("--extra", default="", help="extra query string, e.g. lead=1")
    a = ap.parse_args()
    os.makedirs(OUTD, exist_ok=True)
    srv, base = serve(os.path.join(ROOT, "dist"), a.port)
    url = base + "/canonical/canonical.html"
    q0 = f"workers={a.workers}&expanders={a.expanders}" + (("&" + a.extra) if a.extra else "")
    ref = {f["k"]: f["sha256"] for f in json.load(open(os.path.join(ROOT, "dist", "canonical", "doom_fidelity_native_ref.json")))["frames"]}
    only = a.only.split(",")
    summary = {}
    with sync_playwright() as p:
        br = p.chromium.launch(headless=True, args=["--disable-background-timer-throttling", "--disable-renderer-backgrounding"])
        ver = br.version
        ctx = br.new_context()

        def save(name, d):
            d.update(browser=ver, page=url, label=a.label, time=time.strftime("%Y-%m-%dT%H:%M:%S"), loadavg=os.getloadavg(),
                     workers=a.workers, expanders=a.expanders, extra=a.extra)
            json.dump(d, open(os.path.join(OUTD, f"{a.label}_{name}.json"), "w"), indent=1)
            summary[name] = d.get("verdict")
            print(name, d.get("verdict"), json.dumps(d.get("headline", {})), flush=True)

        if "text" in only:
            pg = ctx.new_page()
            pg.goto(url)
            txt = " ".join(pg.evaluate("document.body.innerText").split())
            html = pg.content()
            checks = {"says_ported_step_function_rechecks_every_step": "a ported step function re-checks every step" in txt,
                      "states_network_fps_0.0067-0.0125": "0.0067–0.0125" in txt,
                      "no_verified_by_the_network": "verified by the network" not in html.lower(),
                      "says_not_the_network": "This is not the network" in txt,
                      "names_faithful_image_b0737433": "b0737433" in txt}
            save("text", dict(checks=checks, verdict="PASS" if all(checks.values()) else "FAIL", headline=checks))
            pg.close()

        if "script" in only:
            pg = ctx.new_page()
            logs = []
            pg.on("console", lambda m: logs.append(m.text))
            pg.goto(f"{url}?mode=e1m1&{q0}&frames=26&autostart=1")
            g, wall = wait_done(pg, 1800)
            fr = g.get("frames", [])
            eq = sum(1 for f in fr[:26] if ref.get(f["k"]) == f["sha256"])
            st = g.get("summary") or {}
            h = dict(frames=len(fr), equal_native=eq, rejected=g.get("rejected"), error=g.get("error"),
                     first_frame_s=fr[0]["wallS"] if fr else None, checked_fps_frames_1_25=fps_after_first(fr[:26]),
                     accepted_steps=st.get("accepted"), accepted_steps_per_s=st.get("acceptedPerS"), fast=st.get("fastSteps"),
                     draft_error=st.get("draftError"))
            save("script", dict(gate=g, console=logs[-20:], wall_s=wall, headline=h,
                                verdict="PASS" if eq == 26 and len(fr) >= 26 and not g.get("rejected") and not g.get("error") else "FAIL"))
            pg.close()

        if "keys" in only:
            pg = ctx.new_page()
            logs = []
            pg.on("console", lambda m: logs.append(m.text))
            pg.goto(f"{url}?mode=e1m1&{q0}&input=keys&frames={a.keys_frames}&autostart=1")
            pg.wait_for_function("window.__gate && window.__gate.frames.length >= 1", timeout=600000)
            seq = [("ArrowUp", 1500), ("ArrowLeft", 600), ("Control", 200), ("ArrowRight", 900), ("Control", 200),
                   ("ArrowUp", 1200), (" ", 200), ("ArrowDown", 700), ("Control", 200), ("ArrowLeft", 400)]
            pressed = []
            i = 0
            t0 = time.time()
            g = None
            while time.time() - t0 < 1800:
                k, ms = seq[i % len(seq)]
                pg.keyboard.down(k); pg.wait_for_timeout(ms); pg.keyboard.up(k)
                pressed.append(k); i += 1
                pg.wait_for_timeout(250)
                g = gate_json(pg)
                if g.get("done") or g.get("error"):
                    break
            g, _ = wait_done(pg, 600)
            fr = g.get("frames", [])
            log = g.get("inputLog") or []
            kp = os.path.join(OUTD, f"{a.label}_keys_log.bin")
            write_keys(log, kp)
            nat = native_hashes(kp, len(fr))
            eq = sum(1 for f in fr if f["k"] < len(nat) and nat[f["k"]] == f["sha256"])
            diff = [f["k"] for f in fr if not (f["k"] < len(nat) and nat[f["k"]] == f["sha256"])]
            codes = {"ArrowUp": 0xad, "ArrowLeft": 0xac, "ArrowRight": 0xae, "ArrowDown": 0xaf, "Control": 0x9d, " ": 32}
            seen = set()
            for _, b in log:
                for j in range(0, len(b) - 2, 2):
                    seen.add((b[j], b[j + 1]))
            rt = all((0, codes[k]) in seen and (1, codes[k]) in seen for k in set(pressed))
            lat = [x for f in fr for x in f.get("keyLatencyMs", [])]
            h = dict(frames=len(fr), keys_pressed=len(pressed), key_events_in_log=sum((len(b) - 2) // 2 for _, b in log),
                     every_pressed_key_down_and_up_in_committed_log=rt, frames_equal_native=eq, frames_differing=diff[:20],
                     latency_ms=dict(n=len(lat), p50=pct(lat, 0.5), p95=pct(lat, 0.95), max=pct(lat, 1.0)),
                     checked_fps=fps_after_first(fr), rejected=g.get("rejected"), error=g.get("error"))
            save("keys", dict(gate=g, pressed=pressed, console=logs[-20:], native_frames=len(nat), headline=h,
                              verdict="PASS" if rt and eq == len(fr) and len(fr) >= 2 and not g.get("rejected") and not g.get("error") else "FAIL"))
            pg.close()

        if "tamper" in only:
            res = {}
            for mode, t, steps in [("e1m1", "reg@3000000", 4000000), ("e1m1", "mem@2000000", 4000000),
                                   ("e1m1", "memnew@2000000", 4000000), ("e1m1", "inbyte@20000", 2000000),
                                   ("e1m1", "ckreg@5", 3000000), ("e1m1", "ckmem@3", 3000000),
                                   ("title", "boot@0", 2000000), ("title", "out@100", 2000000)]:
                pg = ctx.new_page()
                pg.goto(f"{url}?mode={mode}&workers=3&expanders=2&steps={steps}&tamper={t}&autostart=1")
                g, wall = wait_done(pg, 600)
                rej = g.get("rejected")
                shown = pg.evaluate("getComputedStyle(document.getElementById('reject')).display") != "none"
                res[f"{mode}:{t}"] = dict(check=rej and rej.get("check"), banner=shown, accepted=(g.get("summary") or {}).get("accepted"),
                                          draft_error=(g.get("summary") or {}).get("draftError"), verdict="PASS" if rej and shown else "FAIL")
                print("  tamper", mode, t, res[f"{mode}:{t}"], flush=True)
                pg.close()
            # an honest run of the same length must be accepted
            pg = ctx.new_page()
            pg.goto(f"{url}?mode=e1m1&workers=3&expanders=2&steps=4000000&autostart=1")
            g, wall = wait_done(pg, 600)
            st = g.get("summary") or {}
            res["honest"] = dict(rejected=g.get("rejected"), accepted=st.get("accepted"), allAccepted=st.get("allAccepted"),
                                 verdict="PASS" if st.get("allAccepted") and st.get("accepted") == 4000000 else "FAIL")
            pg.close()
            save("tamper", dict(runs=res, headline={k: v["check"] if "check" in v else v["accepted"] for k, v in res.items()},
                                verdict="PASS" if all(v["verdict"] == "PASS" for v in res.values()) else "FAIL"))

        if "soak" in only:
            pg = ctx.new_page()
            logs = []
            pg.on("console", lambda m: logs.append(m.text))
            pg.goto(f"{url}?mode=e1m1&{q0}&autostart=1")
            samples = []
            t0 = time.time()
            last = [0]

            def poll(g, el):
                if el - last[0] >= 15:
                    last[0] = el
                    samples.append(dict(t=round(el, 1), frames=len(g.get("frames", [])), rss_mb=renderer_rss_mb()))
            while time.time() - t0 < a.soak_s:
                g = gate_json(pg)
                poll(g, time.time() - t0)
                if g.get("done") or g.get("error"):
                    break
                time.sleep(1)
            g = gate_json(pg)
            fr = g.get("frames", [])
            # the scripted input loops every 26 frames; native on the same looping script
            kp = os.path.join("/tmp", f"bf_soak_keys_{os.getpid()}.bin")
            subprocess.run([sys.executable, os.path.join(FID, "tools", "mk_script_keys.py"), kp, str(len(fr) + 2)], check=True)
            nat = native_hashes(kp, len(fr))
            os.remove(kp)
            diff = [f["k"] for f in fr if not (f["k"] < len(nat) and nat[f["k"]] == f["sha256"])]
            after = [f for f in fr if f["wallS"] >= fr[0]["wallS"]] if fr else []
            per_min = []
            if fr:
                for m0 in range(0, a.soak_s, 60):
                    w = [f for f in fr if m0 <= f["wallS"] - fr[0]["wallS"] < m0 + 60]
                    per_min.append(dict(minute=m0 // 60, frames=len(w), fps=round(len(w) / 60, 2)))
            h = dict(seconds=round(time.time() - t0, 1), frames=len(fr), checked_fps_after_first=fps_after_first(fr),
                     frames_equal_native=len(fr) - len(diff), frames_differing=diff[:40], rejected=g.get("rejected"), error=g.get("error"),
                     rss_mb_first=samples[1]["rss_mb"] if len(samples) > 1 else None, rss_mb_last=samples[-1]["rss_mb"] if samples else None,
                     per_minute=per_min)
            frames_light = [{k: f[k] for k in ("k", "sha256", "wallS", "acceptedSteps")} for f in fr]
            g.pop("frames", None)
            save("soak", dict(gate=g, frames=frames_light, samples=samples, console=logs[-20:], headline=h,
                              verdict="PASS" if fr and not g.get("rejected") and not g.get("error") else "FAIL"))
            pg.close()
        br.close()
    srv.shutdown()
    print("SUMMARY", json.dumps(summary))


if __name__ == "__main__":
    main()
