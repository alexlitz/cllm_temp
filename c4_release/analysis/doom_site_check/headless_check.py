#!/usr/bin/env python3
"""headless_check.py — drive the repo's browser Doom demo in headless Chromium.

Serves a temporary directory of symlinks to analysis/browser_doom/web and
analysis/browser_webgpu/web on 127.0.0.1 only, then:

  1. frame gate, in the page: the WASM VM (c4vm.js + browser_doom.wasm) runs the
     26-frame scripted input twice — once on the plain path (runToNextFrame,
     every instruction interpreted, frame read from the VM's hex output) and
     once on the path index.html uses (runToNextPresent: render fold +
     host-present) — and each frame's sha256 is compared with the committed
     c4vm32 reference json;
  2. soak: index.html runs for --soak seconds with synthetic key presses;
     frame counter, fps, JS heap and browser-process RSS are sampled;
  3. WebGPU: whether navigator.gpu / an adapter exists in this headless
     browser, and what webgpu.html reports.

Nothing is uploaded anywhere.  Output: one JSON file.
"""
import argparse
import functools
import http.server
import json
import os
import tempfile
import threading
import time

import psutil
from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.abspath(os.path.join(HERE, ".."))

GATE_JS = """
async () => {
  const { C4Doom } = await import('./c4vm.js');
  const get = async (u) => new Uint8Array(await (await fetch(u)).arrayBuffer());
  const [wasm, img, wad] = await Promise.all([get('./browser_doom.wasm'),
      get('./doom_interactive_level32.c4img'), get('./doom1.wad')]);
  const ref = await (await fetch('./doom_interactive_level32_ref.json')).json();
  const sched = {};
  for (const [f, evs] of ref.input) sched[f] = evs;
  const hex = (b) => Array.from(new Uint8Array(b)).map(x => x.toString(16).padStart(2,'0')).join('');
  const out = {};
  for (const mode of ['plain', 'fold_present']) {
    const vm = await C4Doom.load(wasm);
    vm.init(img, wad);
    const rows = [];
    const t0 = performance.now();
    for (let f = 0; f < ref.frames.length; f++) {
      for (const [t, k] of (sched[f] || [])) vm.feedRecord(t, k);
      vm.feedSentinel();
      const fb = mode === 'plain' ? vm.runToNextFrame(1000000) : vm.runToNextPresent(2000000);
      if (!fb) { rows.push({frame: f, sha256: null, match: false}); break; }
      const sha = hex(await crypto.subtle.digest('SHA-256', fb));
      rows.push({frame: f, sha256: sha, match: sha === ref.frames[f].sha256, cycle: vm.cycle()});
    }
    out[mode] = {frames: rows.length, matching: rows.filter(r => r.match).length,
                 wall_s: (performance.now() - t0) / 1000, rows};
  }
  return out;
}
"""


def serve(root):
    h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=root)
    h.log_message = lambda *a, **k: None
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def tree_rss_mib():
    me = psutil.Process()
    tot = 0
    for c in me.children(recursive=True):
        try:
            tot += c.memory_info().rss
        except psutil.Error:
            pass
    return round(tot / 2 ** 20, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--soak", type=float, default=300)
    ap.add_argument("--json", default=os.path.join(HERE, "results", "headless_check.json"))
    ap.add_argument("--skip-gate", action="store_true")
    ap.add_argument("--query", default="", help='e.g. "?fold=1"')
    ap.add_argument("--control", action="store_true",
                    help="open a second tab with a trivial timer page during the soak; "
                         "if it dies too, the cause is the browser/host, not the demo")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.json), exist_ok=True)
    root = tempfile.mkdtemp(prefix="doom_site_")
    for d in ("browser_webgpu/web", "browser_doom/web"):       # second wins
        for f in os.listdir(os.path.join(AN, d)):
            dst = os.path.join(root, f)
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(os.path.join(AN, d, f), dst)
    ref_json = os.path.join(AN, "browser_doom", "doom_interactive_level32_ref.json")
    dst = os.path.join(root, "doom_interactive_level32_ref.json")
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(ref_json, dst)
    with open(os.path.join(root, "control.html"), "w") as fh:
        fh.write("<!doctype html><title>control</title><div id=n>0</div><script>"
                 "let n=0;setInterval(()=>{document.getElementById('n').textContent=++n;},100);"
                 "</script>")
    srv = serve(root)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    res = dict(served_on=base, start_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

    def dump():
        json.dump(res, open(a.json, "w"), indent=1)

    with sync_playwright() as pw:
        br = pw.chromium.launch(headless=True, args=["--enable-precise-memory-info"])
        res["browser"] = br.version
        console = []

        def hook(page, tag):
            page.on("console", lambda m: console.append(dict(page=tag, type=m.type, text=m.text[:300]))
                    if m.type in ("error", "warning") else None)
            page.on("pageerror", lambda e: console.append(dict(page=tag, type="pageerror", text=str(e)[:300])))

        # 3. WebGPU availability first (cheap)
        pg = br.new_page()
        hook(pg, "webgpu.html")
        pg.goto(base + "/webgpu.html")
        pg.wait_for_timeout(6000)
        res["webgpu"] = pg.evaluate("""async () => {
            const has = !!navigator.gpu; let adapter = null;
            if (has) { try { const a = await navigator.gpu.requestAdapter(); adapter = a ? 'adapter' : null; } catch (e) { adapter = 'error: ' + e; } }
            return {navigator_gpu: has, adapter,
                    status: (document.getElementById('status') || {}).textContent || null,
                    hud: (document.getElementById('hud') || {}).textContent || null}; }""")
        pg.close()
        dump()

        # 1. frame gate
        if not a.skip_gate:
            pg = br.new_page()
            hook(pg, "gate")
            pg.goto(base + "/playpal.json")
            pg.set_default_timeout(900000)
            res["frame_gate"] = pg.evaluate(GATE_JS)
            for m in res["frame_gate"].values():
                m["first_frame_sha256"] = m["rows"][0]["sha256"] if m["rows"] else None
            pg.close()
            dump()

        # 2. soak of index.html
        pg = br.new_page()
        hook(pg, "index.html")
        crashed = []
        pg.on("crash", lambda *_: crashed.append(round(time.time(), 1)))
        ctl = None
        if a.control:
            ctl = br.new_page()
            hook(ctl, "control.html")
            ctl.on("crash", lambda *_: crashed.append(("control", round(time.time(), 1))))
            ctl.goto(base + "/control.html")
        pg.goto(base + "/index.html" + a.query)
        keys = ["ArrowUp", "ArrowRight", "ArrowLeft", "Control", "ArrowDown", " "]
        samples = []
        t0 = time.time()
        i = 0
        while time.time() - t0 < a.soak:
            k = keys[i % len(keys)]
            try:
                pg.keyboard.down(k)
                pg.wait_for_timeout(1500)
                pg.keyboard.up(k)
                pg.wait_for_timeout(8500)
            except Exception as e:                       # page crash
                cstate = None
                if ctl is not None:
                    try:
                        cstate = int(ctl.evaluate("() => +document.getElementById('n').textContent"))
                    except Exception as e2:
                        cstate = "error: " + str(e2)[:200]
                res["soak_crash"] = dict(t_s=round(time.time() - t0, 1), error=str(e)[:200],
                                         crash_events=crashed, control_after=cstate,
                                         browser_connected=br.is_connected())
                dump()
                break
            i += 1
            s = pg.evaluate("""() => ({hud: document.getElementById('hud').textContent,
                status: document.getElementById('status').textContent,
                js_heap_mib: performance.memory ? performance.memory.usedJSHeapSize / 1048576 : null})""")
            s.update(t_s=round(time.time() - t0, 1), browser_rss_mib=tree_rss_mib())
            if ctl is not None:
                try:
                    s["control_ticks"] = int(ctl.evaluate("() => +document.getElementById('n').textContent"))
                except Exception as e:
                    s["control_error"] = str(e)[:200]
            samples.append(s)
            res["soak"] = dict(seconds=round(time.time() - t0, 1), samples=samples)
            dump()
        res["console"] = console
        res["soak_page"] = "/index.html" + a.query
        dump()
        try:
            br.close()
        except Exception:
            pass
    srv.shutdown()
    print(json.dumps({k: v for k, v in res.items() if k != "soak"}, indent=1)[:6000])
    if "soak" in res:
        for s in res["soak"]["samples"][:3] + res["soak"]["samples"][-3:]:
            print(s)


if __name__ == "__main__":
    main()
