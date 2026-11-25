#!/usr/bin/env python3
"""Headless Chromium gate for the page (dist/canonical/canonical.html).

Serves dist/ on 127.0.0.1 (or uses --base-url for a remote/tunnelled server) and loads:
  1. E1M1, scripted input, --frames N: every verified frame hash must equal the committed
     c4vm32 reference; no rejection.
  2. title boot -> HALT: HALT verified, stdout sha256 f2a03561..., title line 2e883404...
  3. negative controls (?tamper=...): each must be REJECTED by the predicted check.
Results -> results/headless_<label>.json
"""
import argparse, functools, http.server, json, os, socketserver, sys, threading, time
from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))


def serve(directory):
    h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=directory)
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a, **k):
            pass
    h = functools.partial(Quiet, directory=directory)
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), h)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def run_page(page, url, timeout_s):
    logs = []
    page.on("console", lambda m: logs.append(f"{m.type}: {m.text}"))
    page.on("pageerror", lambda e: logs.append(f"pageerror: {e}"))
    t0 = time.time()
    page.goto(url)
    g = None
    while time.time() - t0 < timeout_s:
        g = page.evaluate("JSON.stringify(window.__gate || null)")
        g = json.loads(g) if g else None
        if g and (g.get("done") or g.get("error")):
            break
        time.sleep(1.0)
    status = page.evaluate("document.getElementById('status').textContent")
    caption = page.evaluate("document.getElementById('caption').textContent")
    canvas_nonblank = page.evaluate("""(() => { const c = document.getElementById('screen');
        const d = c.getContext('2d').getImageData(0, 0, 320, 200).data; let n = 0;
        for (let i = 0; i < d.length; i += 4) if (d[i] || d[i+1] || d[i+2]) n++; return n; })()""")
    return dict(url=url, gate=g, status=status, caption=" ".join(caption.split()),
                console=logs[-30:], wall_s=round(time.time() - t0, 1), canvas_nonblack_pixels=canvas_nonblank)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=None, help="e.g. https://host/doom (page at <base>/canonical/)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--label", default="local")
    ap.add_argument("--only", default="e1m1,title,tamper")
    ap.add_argument("--ignore-https-errors", action="store_true")
    ap.add_argument("--host-resolver-rules", default=None)
    a = ap.parse_args()
    srv = None
    if a.base_url is None:
        srv, base = serve(os.path.join(ROOT, "dist"))
    else:
        base = a.base_url.rstrip("/")
    page_url = base + "/canonical/canonical.html"
    out = dict(page=page_url, workers=a.workers, started=time.strftime("%Y-%m-%dT%H:%M:%S"), runs={})
    args = ["--disable-background-timer-throttling", "--disable-renderer-backgrounding"]
    if a.host_resolver_rules:
        args.append(f"--host-resolver-rules={a.host_resolver_rules}")
    with sync_playwright() as p:
        br = p.chromium.launch(headless=True, args=args)
        out["browser_version"] = br.version
        ctx = br.new_context(ignore_https_errors=a.ignore_https_errors)
        only = a.only.split(",")
        if "e1m1" in only:
            pg = ctx.new_page()
            r = run_page(pg, f"{page_url}?mode=e1m1&workers={a.workers}&frames={a.frames}&autostart=1", 3600)
            fr = (r["gate"] or {}).get("frames", [])
            r["verdict"] = ("PASS" if len(fr) >= a.frames and all(f["equalsCommitted"] for f in fr[:a.frames])
                            and not (r["gate"] or {}).get("rejected") else "FAIL")
            out["runs"]["e1m1"] = r
            print("e1m1", r["verdict"], len(fr), "frames", r["wall_s"], "s", flush=True)
            pg.close()
        if "keys" in only:
            # keyboard mode: the page commits each input batch (trusted); press keys during
            # the run.  Frame 0 precedes any key and must equal the committed frame 0.
            pg = ctx.new_page()
            pg.goto(f"{page_url}?mode=e1m1&workers={a.workers}&input=keys&frames=3&autostart=1")
            t0 = time.time()
            keys = ["ArrowUp", "ArrowLeft", "Control", "ArrowRight"]
            i = 0
            g = None
            while time.time() - t0 < 1800:
                pg.keyboard.down(keys[i % 4]); pg.wait_for_timeout(300); pg.keyboard.up(keys[i % 4]); i += 1
                g = json.loads(pg.evaluate("JSON.stringify(window.__gate)"))
                if g.get("done") or g.get("error"):
                    break
                time.sleep(2)
            fr = g.get("frames", [])
            r = dict(url=pg.url, gate=g, wall_s=round(time.time() - t0, 1), keys_pressed=i,
                     status=pg.evaluate("document.getElementById('status').textContent"))
            r["verdict"] = ("PASS" if len(fr) >= 3 and fr[0]["sha256"].startswith("615cc11b")
                            and not g.get("rejected") and not g.get("error") else "FAIL")
            out["runs"]["keys"] = r
            print("keys", r["verdict"], [f["sha256"][:8] for f in fr], flush=True)
            pg.close()
        if "title" in only:
            pg = ctx.new_page()
            r = run_page(pg, f"{page_url}?mode=title&workers={a.workers}&autostart=1", 1800)
            s = (r["gate"] or {}).get("summary") or {}
            fr = (r["gate"] or {}).get("frames", [])
            r["verdict"] = ("PASS" if s.get("haltVerified") and s.get("stdoutSha256", "").startswith("f2a03561")
                            and any(f["lineSha256"].startswith("2e883404") for f in fr)
                            and s.get("accepted") == 97552051 else "FAIL")
            out["runs"]["title"] = r
            print("title", r["verdict"], r["wall_s"], "s", flush=True)
            pg.close()
        if "tamper" in only:
            for mode, t, steps, expect in [("title", "boot@0", 2000000, "C0_boot"),
                                           ("e1m1", "reg@3000000", 4000000, "C1_step_regs"),
                                           ("e1m1", "mem@2000000", 4000000, "C3_seam_mem"),
                                           ("e1m1", "memnew@2000000", 4000000, "C3_seam_mem"),
                                           ("title", "out@100", 2000000, "C3_seam_io"),
                                           ("e1m1", "inbyte@20000", 2000000, "C3_seam_io")]:
                pg = ctx.new_page()
                r = run_page(pg, f"{page_url}?mode={mode}&workers=3&steps={steps}&tamper={t}&autostart=1", 600)
                rej = (r["gate"] or {}).get("rejected")
                shown = pg.evaluate("getComputedStyle(document.getElementById('reject')).display")
                r["reject_banner_displayed"] = shown != "none"
                r["verdict"] = "PASS" if rej and rej.get("check") == expect and shown != "none" else "FAIL"
                out["runs"][f"tamper_{mode}_{t}"] = r
                print("tamper", mode, t, "->", rej and rej.get("check"), r["verdict"], flush=True)
                pg.close()
        br.close()
    out["verdict"] = "PASS" if all(r["verdict"] == "PASS" for r in out["runs"].values()) else "FAIL"
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    path = os.path.join(ROOT, "results", f"headless_{a.label}.json")
    json.dump(out, open(path, "w"), indent=1)
    print(out["verdict"], path)
    if srv:
        srv.shutdown()


if __name__ == "__main__":
    main()
