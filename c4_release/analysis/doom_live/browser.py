#!/usr/bin/env python3
"""Private browser front end for the local fp32 verifier. Run with python3 browser.py.
Needs aiohttp, the same inputs as play.py and an NVIDIA GPU. Loopback by default.
*[draft, AI-written, pending review]*
"""
import argparse
import asyncio
import contextlib
import fcntl
import ipaddress
import json
import subprocess
import os
from pathlib import Path
import secrets
import shutil
import signal
import sys
import time

from aiohttp import web, WSMsgType
if __package__:
    from . import liveproto as lp
    from .keymap import NAME_TO_CODE
else:
    import liveproto as lp
    from keymap import NAME_TO_CODE

HERE = Path(__file__).resolve().parent
RUNS = Path.home() / "c4_runs"
SL = RUNS / "wave16_session_length"
KEYS = set(NAME_TO_CODE) - {"comma", "period", "0"}
SOURCES = dict(LLMVM_IMG=HERE.parent / "doom_session_length/images/sl3.c4img",
               LLMVM_PREFIX=SL / "prefix_sl3_fp32.pkl",
               LLMVM_CKPT=SL / "refck_sl3_idle/frame00_read.pkl")


def latest(folder, last):
    # The row can become visible just before its raw file. Retry on the next poll.
    try:
        with (folder / "frames.tsv").open("rb") as f:
            f.seek(max(f.seek(0, 2) - 512, 0))
            rows = f.read().split(b"\n")[:-1]
        if rows:
            k = int(rows[-1].split(b"\t")[0])
            if k > last:
                rgb = (folder / "frames" / f"f{k}.raw").read_bytes()
                if len(rgb) == 320 * 200 * 3:
                    return k, rgb
    except FileNotFoundError:
        pass


def pick_gpu(data):
    # Prefer an idle GPU when another program has memory allocated on both cards.
    parsed = [s.split(b",") for s in data.splitlines() if s.strip()]
    choices = [(int(use), -int(free), int(i)) for i, free, use in parsed
               if int(free) >= 10240 and use.strip().isdigit() and int(use) < 30]
    return min(choices)[2] if choices else None


async def free_gpu():
    proc = await asyncio.create_subprocess_exec(
        "nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu", "--format=csv,noheader,nounits",
        stdout=asyncio.subprocess.PIPE)
    data, _ = await proc.communicate()
    if proc.returncode:
        raise RuntimeError("Cannot read NVIDIA memory")
    return pick_gpu(data)


async def finish(driver):
    # The driver and its workers were started in a new session.
    if driver.returncode is not None:
        return
    for sig, timeout in [(signal.SIGINT, 12), (signal.SIGTERM, 8), (signal.SIGKILL, 5)]:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(driver.pid, sig)
        try:
            await asyncio.wait_for(driver.wait(), timeout)
            return
        except asyncio.TimeoutError:
            pass
    raise RuntimeError("Driver is still stopping")


def modes(root):
    # No filesystem paths are accepted from the browser.
    result = {"0": (0, SOURCES, {}), "1": (1, SOURCES, {})}
    if root is not None:
        for view in ("view11", "view3", "view5"):
            src = dict(LLMVM_IMG=root / f"{view}.c4img", LLMVM_PREFIX=root / f"prefix_{view}.pkl",
                       LLMVM_CKPT=root / f"refck_{view}/frame00_read.pkl")
            if all(p.is_file() for p in src.values()):
                result[view] = (1, src, dict(FRREF_CACHE=root / "cache", FD_BUILD_TMP=root,
                                             LLMVM_PACE_DISPLAY="1", LLMVM_INPUT_MARGIN="131072"))
    return result


async def run(ws, mode, seconds):
    lead, sources, options = mode
    if not all(p.is_file() for p in sources.values()):
        await ws.send_str("Missing image or frame-zero cache. See play.py.")
        return
    name = time.strftime("web_%Y%m%d_%H%M%S_") + secrets.token_hex(5)
    out = RUNS / "play" / name
    folder = Path("/dev/shm/llmvm_live/w15") / name
    ws["folder"] = folder
    job = Path("/dev/shm/w15live") / name
    if folder.exists() or job.exists():
        raise FileExistsError(name)
    out.mkdir(parents=True, mode=0o700)
    print(name, "starting", flush=True)
    with (RUNS / "gpu_bench.lock").open("a") as lock:
        start = time.monotonic()
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                gpu = await free_gpu()
                if gpu is not None:
                    break
                fcntl.flock(lock, fcntl.LOCK_UN)
                state = "Waiting for a free GPU with 10 GiB available"
            except BlockingIOError:
                state = "Waiting for the shared GPU lock"
            waited = int(time.monotonic() - start)
            if waited >= 900:
                await ws.send_str("The GPUs are still busy. Try again later.")
                return
            await ws.send_str(f"{state} · {waited}s")
            await asyncio.sleep(2)
        env = dict(os.environ, PY=sys.executable, LOCKED="1", L=str(out),
                   LLMVM_FRESH_INPUT="1", LLMVM_EARLY_VIEW="0",
                   NS_FD_MORE_SLOTS="10", NS_FD_AHEAD="20",
                   LLMVM_PACE_DISPLAY="0",
                   **{k: str(v) for k, v in sources.items()})
        env.update({k: str(v) for k, v in options.items()})
        with (out / "driver.log").open("w") as log:
            driver = await asyncio.create_subprocess_exec(
                "bash", str(HERE.parent / "doom_netspeed/r15live/live.sh"),
                name, f"cuda:{gpu}", str(lead), str(seconds), "file",
                env=env, stdout=log, stderr=asyncio.subprocess.STDOUT,
                pass_fds=(lock.fileno(),), start_new_session=True)
        try:
            await stream(ws, folder, driver, gpu)
            summary = lp.read_json_if_present(folder, "summary.json") or {}
            if summary.get("first_bad") is not None:
                await ws.send_str("Rejected by the verifier. Session stopped.")
            elif summary.get("exact") and driver.returncode == 0:
                await ws.send_str("Session complete · every token accepted")
            else:
                await ws.send_str("Run ended without acceptance. See ~/c4_runs/play/" + name)
        finally:
            await finish(driver)
            # Retain both sets of run records, as in play.py. Avoid accumulating RGB in tmpfs.
            for source, dest in ((folder, "session"), (job, "job")):
                if source.exists():
                    await asyncio.to_thread(shutil.move, str(source), str(out / dest))
            print(name, "finished", driver.returncode, flush=True)


async def stream(ws, folder, driver, gpu):
    last, report, started = -1, -1, time.monotonic()
    while True:
        stopped = driver.returncode is not None
        pair = latest(folder, last)
        if pair:
            last, rgb = pair
            await asyncio.wait_for(ws.send_bytes(last.to_bytes(4, "big") + rgb), 3)
        elif last < 0:
            elapsed = int(time.monotonic() - started)
            if elapsed > report:
                await ws.send_str(f"Starting verifier on GPU {gpu} · {elapsed}s")
                report = elapsed
        if stopped:
            break
        await asyncio.sleep(.005)


async def inputs(ws):
    held = set()
    seq = 0
    async for msg in ws:
        if msg.type != WSMsgType.TEXT or msg.data == "stop":
            return
        keys = set(msg.data.split())
        if not keys <= KEYS:
            return
        folder = ws.get("folder")
        if folder and folder.is_dir() and keys != held:
            seq += 1
            lp.write_keys(folder, time.time(), seq, keys)
            held = keys


def tailscale_settings():
    """Return only the private device address, hostname and numeric owner ID."""
    status = json.loads(subprocess.check_output(["tailscale", "status", "--json"], timeout=5))
    me = status["Self"]
    host = me["DNSName"].rstrip(".")
    ip = next(a for a in me["TailscaleIPs"] if ipaddress.ip_address(a).version == 4)
    if (status["BackendState"] != "Running" or not me.get("UserID") or not host
            or me.get("Tags") or ipaddress.ip_address(ip) not in ipaddress.ip_network("100.64.0.0/10")):
        raise RuntimeError("An online user-owned Tailscale device is required")
    return ip, host, me["UserID"]


def same_owner(peer, owner):
    try:
        if ipaddress.ip_address(peer) not in ipaddress.ip_network("100.64.0.0/10"):
            return False
        data = subprocess.check_output(["tailscale", "whois", "--json", peer], timeout=4,
                                       stderr=subprocess.DEVNULL)
        node = json.loads(data)["Node"]
        return node["User"] == owner and not node.get("Tags")
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError):
        return False


def make_app(port, seconds=300, private=None, view_root=None):
    app = web.Application()
    owners = set()
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    async def origin(req):
        addr = req.transport.get_extra_info("sockname")[0]
        if addr == "127.0.0.1" and req.remote == addr and req.host in hosts:
            return "http://" + req.host
        if private and addr == private[0]:
            ip, host, owner = private
            allowed = {f"{h}:{port}" for h in (ip, host, host.split(".")[0])}
            if req.host in allowed and await asyncio.to_thread(same_owner, req.remote, owner):
                return "http://" + req.host
        raise web.HTTPForbidden()

    async def page(req):
        socket = (await origin(req)).replace("http", "ws", 1)
        views = modes(view_root)
        options = "".join(f'<option value="{key}">35 Hz target · {size}</option>'
                          for key, size in (("view3", "96×48"), ("view5", "160×80")) if key in views)
        full = '<option value="view11">Full · 320×200</option>' if "view11" in views else ""
        html = ((HERE / "browser.html").read_text()
                .replace("<!--full-->", full).replace("<!--views-->", options))
        return web.Response(text=html, content_type="text/html",
                            headers={"Cache-Control": "no-store", "X-Frame-Options": "DENY",
                                     "Content-Security-Policy": "default-src 'self'; script-src 'unsafe-inline'; "
                                     f"style-src 'unsafe-inline'; connect-src 'self' {socket}; "
                                     "frame-ancestors 'none'; base-uri 'none'"})

    async def play(req):
        if req.headers.get("Origin") != await origin(req):
            raise web.HTTPForbidden()
        mode = modes(view_root).get(req.query.get("lead", "0"))
        if mode is None:
            raise web.HTTPBadRequest()
        ws = web.WebSocketResponse(heartbeat=12, max_msg_size=256, compress=True)
        await ws.prepare(req)
        if owners:
            await ws.send_str("Another tab is playing or finishing. Try again shortly.")
            await ws.close()
            return ws
        owners.add(ws)
        try:
            worker = asyncio.create_task(run(ws, mode, seconds))
            reader = asyncio.create_task(inputs(ws))
            try:
                await asyncio.wait((reader, worker), return_when=asyncio.FIRST_COMPLETED)
            finally:
                for task in (reader, worker):
                    if not task.done():
                        task.cancel()
                results = await asyncio.gather(reader, worker, return_exceptions=True)
                for result in results:
                    if isinstance(result, Exception):
                        print("Session error", repr(result), flush=True)
                        if not ws.closed:
                            await ws.send_str("Session interrupted. Check the local run log.")
                await ws.close()
        finally:
            owners.discard(ws)
        return ws

    async def shutdown(_):
        for ws in list(owners):
            await ws.close(code=1001)

    app.router.add_get("/", page)
    app.router.add_get("/play", play)
    app.on_shutdown.append(shutdown)
    return app


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8791)
    p.add_argument("--seconds", type=int, choices=range(5, 601), default=300, metavar="5..600")
    p.add_argument("--tailscale", action="store_true", help="Also accept the owner’s Tailscale devices")
    p.add_argument("--view-root", type=Path, help="Trusted local directory with alternate game images and caches")
    a = p.parse_args()
    private = tailscale_settings() if a.tailscale else None
    hosts = ["127.0.0.1", private[0]] if private else ["127.0.0.1"]
    web.run_app(make_app(a.port, a.seconds, private, a.view_root.resolve() if a.view_root else None), host=hosts, port=a.port, access_log=None)
