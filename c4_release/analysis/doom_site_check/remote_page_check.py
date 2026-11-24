"""Load the deployed /doom/ page headless through an ssh tunnel and sample its HUD."""
import json, sys, time
from playwright.sync_api import sync_playwright
port, secs, out = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
res = {"url": "https://alexlitzenberger.com/doom/", "samples": [], "console_errors": [], "page_errors": []}
with sync_playwright() as p:
    b = p.chromium.launch(args=[f"--host-resolver-rules=MAP alexlitzenberger.com 127.0.0.1:{port}"])
    pg = b.new_page()
    pg.on("console", lambda m: m.type == "error" and res["console_errors"].append(m.text))
    pg.on("pageerror", lambda e: res["page_errors"].append(str(e)))
    r = pg.goto("https://alexlitzenberger.com/doom/", wait_until="load", timeout=60000)
    res["status"] = r.status
    res["title"] = pg.title()
    res["h1"] = pg.inner_text("h1")
    t0 = time.time()
    keys = ["ArrowUp", "ArrowLeft", "ArrowRight", "Control"]
    i = 0
    while time.time() - t0 < secs:
        pg.wait_for_timeout(10000)
        try:
            pg.keyboard.press(keys[i % 4]); i += 1
        except Exception:
            pass
        res["samples"].append({"t_s": round(time.time() - t0, 1), "hud": pg.inner_text("#hud"),
                               "status": pg.inner_text("#status")})
        print(res["samples"][-1], flush=True)
    b.close()
json.dump(res, open(out, "w"), indent=1)
