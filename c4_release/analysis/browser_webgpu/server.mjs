// server.mjs — WORKSTATION-GPU run mode for the doom page.
//
// Runs the exact browser engine (wasm draft bd_draft_span + WGSL min-flop
// verify kernel cellw.wgsl — the same loop as web/webgpu.html) NATIVELY on
// the workstation's RTX A5000 under Deno's Dawn WebGPU, and streams the
// rendered frames to the browser:
//
//   GET  /stream      WebSocket upgrade:
//                       server -> client : BINARY RGBA frames (320*200*4,
//                         PLAYPAL-mapped server-side) + TEXT JSON status ~1 Hz
//                       client -> server : TEXT JSON {"t":0|1,"k":keycode}
//                         (the same [type,keycode] pairs the page produces)
//   GET  /status      tiny JSON: fps, steps verified, mismatches, frame, ...
//   GET  /healthz     liveness
//   GET  /frame.png   POLL FALLBACK: PNG of the latest frame (for clients
//                       without WebSocket; poll at ~5 fps)
//
// Sessions: the FIRST connected WebSocket owns the keyboard; later sockets
// are view-only (counted as viewers in /status).
//
// Run:   deno run --allow-all server.mjs
// Binds:  100.109.9.126:8790 (tailscale; the linode nginx proxies /doom/run/)

import { readFileSync } from "node:fs";
import { C4Doom } from "./web/c4vm.js";

const HOST = "100.109.9.126";
const PORT = 8790;
const K = 1 << 16;                 // drafted+verified steps per GPU dispatch (same as the page)
const STATUS_INTERVAL_MS = 1000;   // text status cadence on the socket

const HERE = new URL(".", import.meta.url).pathname;

// ---------------------------------------------------------------------------
// minimal PNG encoder (poll fallback) using CompressionStream("deflate")
// ---------------------------------------------------------------------------
const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();
function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}
function pngChunk(type, data) {
  const out = new Uint8Array(12 + data.length);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, data.length);
  out.set(new TextEncoder().encode(type), 4);
  out.set(data, 8);
  dv.setUint32(8 + data.length, crc32(out.subarray(4, 8 + data.length)));
  return out;
}
async function encodePNG(rgba, w, h) {
  const raw = new Uint8Array((w * 4 + 1) * h);   // filter 0 per scanline
  for (let y = 0; y < h; y++) {
    raw.set(rgba.subarray(y * w * 4, (y + 1) * w * 4), y * (w * 4 + 1) + 1);
  }
  const cs = new CompressionStream("deflate");
  const idat = new Uint8Array(
    await new Response(new Blob([raw]).stream().pipeThrough(cs)).arrayBuffer());
  const ihdr = new Uint8Array(13);
  const dv = new DataView(ihdr.buffer);
  dv.setUint32(0, w); dv.setUint32(4, h);
  ihdr[8] = 8; ihdr[9] = 6;                        // 8-bit RGBA
  const parts = [
    new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]),
    pngChunk("IHDR", ihdr), pngChunk("IDAT", idat),
    pngChunk("IEND", new Uint8Array(0)),
  ];
  const png = new Uint8Array(parts.reduce((a, p) => a + p.length, 0));
  let off = 0;
  for (const p of parts) { png.set(p, off); off += p.length; }
  return png;
}

// ---------------------------------------------------------------------------
// the engine: wasm draft + WGSL verify (identical to webgpu.html's loop)
// ---------------------------------------------------------------------------
function parseImage(bytes) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const ncode = dv.getUint32(8, true);
  const memSize = dv.getUint32(24, true);
  const code = new Uint32Array(ncode * 2);
  let off = 32;
  for (let i = 0; i < ncode; i++) {
    code[i * 2] = bytes[off];
    code[i * 2 + 1] = dv.getUint32(off + 1, true) >>> 0;
    off += 9;
  }
  return { code, ncode, memSize };
}

const stats = {
  fps: 0, frame: 0, verified: 0, mismatches: 0, dispatches: 0, badStep: -1,
  stepsPerSec: 0, halted: false, uptimeS: 0, viewers: 0,
};
const inputQueue = [];       // pending [type, keycode] pairs from the owner
const sockets = new Set();   // live WS sessions: {socket, owner}
let lastFrameRGBA = null;    // for the PNG poll fallback

function broadcast(data) {
  for (const s of sockets) {
    try { s.socket.send(data); } catch { /* onclose will reap */ }
  }
}

async function main() {
  // ---- GPU init ----
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();
  const wgsl = readFileSync(HERE + "cellw.wgsl", "utf8");
  const module = device.createShaderModule({ code: wgsl });
  const pipeline = device.createComputePipeline(
    { layout: "auto", compute: { module, entryPoint: "verifyStep" } });
  const bind = pipeline.getBindGroupLayout(0);

  // ---- wasm draft VM ----
  let vm = await C4Doom.load(
    new Uint8Array(readFileSync(HERE + "web/browser_doom.wasm")));
  const image = new Uint8Array(readFileSync(HERE + "web/doom_interactive_level32.c4img"));
  const wad = new Uint8Array(readFileSync(HERE + "web/doom1.wad"));
  vm.init(image, wad);
  const img = parseImage(image);
  let w = vm.w;

  // ---- PLAYPAL (server-side palette-index -> RGB conversion) ----
  const palette = JSON.parse(readFileSync(HERE + "web/playpal.json", "utf8"));

  // ---- GPU buffers ----
  const B = GPUBufferUsage;
  const bufs = {
    code: device.createBuffer({ size: img.code.byteLength, usage: B.STORAGE | B.COPY_DST }),
    params: device.createBuffer({ size: 16, usage: B.STORAGE | B.COPY_DST }),
    rec: device.createBuffer({ size: K * 36, usage: B.STORAGE | B.COPY_DST }),
    ok: device.createBuffer({ size: K * 4, usage: B.STORAGE | B.COPY_SRC }),
    got: device.createBuffer({ size: K * 16, usage: B.STORAGE | B.COPY_SRC }),
    okRead: device.createBuffer({ size: K * 4, usage: B.MAP_READ | B.COPY_DST }),
    gotRead: device.createBuffer({ size: K * 16, usage: B.MAP_READ | B.COPY_DST }),
  };
  device.queue.writeBuffer(bufs.code, 0, img.code);
  // MAP_WRITE ring for record uploads (see verifySpan)
  const recRing = (() => {
    const N = 8;
    const ring = [...Array(N)].map(() =>
      device.createBuffer({ size: K * 36, usage: B.MAP_WRITE | B.COPY_SRC }));
    let i = 0;
    return {
      async next(byteLen) {
        const buf = ring[i = (i + 1) % N];
        await buf.mapAsync(GPUMapMode.WRITE);
        return { buf, view: new Uint8Array(buf.getMappedRange(), 0, byteLen) };
      },
    };
  })();
  let gpu = {
    device, pipeline, bind, bufs, ncode: img.ncode, recPtr: w.bd_alloc(K * 36),
    spanPre: { pc: Number(w.bd_pc()) >>> 0, ax: Number(w.bd_ax()) >>> 0,
               sp: Number(w.bd_sp()) >>> 0, bp: Number(w.bd_bp()) >>> 0 },
  };

  async function verifySpan() {
    const drafted = w.bd_draft_span(gpu.recPtr, BigInt(K));
    if (drafted === 0) return 0;
    const rec = new Uint32Array(w.memory.buffer, gpu.recPtr, drafted * 9);
    const b = gpu.bufs;
    gpu.device.queue.writeBuffer(b.params, 0, new Uint32Array(
      [drafted, gpu.ncode, gpu.spanPre.pc, gpu.spanPre.ax, gpu.spanPre.sp, gpu.spanPre.bp]));
    // upload via a MAP_WRITE ring (queue.writeBuffer staging LEAKS natively
    // in this Deno/Dawn build at ~2.4MB/dispatch -> oom); 8 reused staging
    // buffers with natural GPU backpressure.
    const st = await recRing.next(drafted * 36);
    st.view.set(new Uint8Array(rec.buffer, rec.byteOffset, drafted * 36));
    st.buf.unmap();
    const enc = gpu.device.createCommandEncoder();
    enc.copyBufferToBuffer(st.buf, 0, b.rec, 0, drafted * 36);
    const pass = enc.beginComputePass();
    pass.setPipeline(gpu.pipeline);
    pass.setBindGroup(0, gpu.device.createBindGroup({ layout: gpu.bind, entries: [
      { binding: 0, resource: { buffer: b.params } },
      { binding: 1, resource: { buffer: b.code } },
      { binding: 2, resource: { buffer: b.rec } },
      { binding: 3, resource: { buffer: b.ok } },
      { binding: 4, resource: { buffer: b.got } },
    ] }));
    pass.dispatchWorkgroups(Math.ceil(drafted / 256));
    pass.end();
    enc.copyBufferToBuffer(b.ok, 0, b.okRead, 0, drafted * 4);
    enc.copyBufferToBuffer(b.got, 0, b.gotRead, 0, drafted * 16);
    gpu.device.queue.submit([enc.finish()]);
    stats.dispatches++;
    await b.okRead.mapAsync(GPUMapMode.READ);
    const ok = new Uint8Array(b.okRead.getMappedRange().slice(0));
    b.okRead.unmap();
    let badIdx = -1;
    for (let s = 0; s < drafted; s++) if (ok[s * 4]) { badIdx = s; break; }
    if (badIdx >= 0) {
      stats.mismatches++;
      if (stats.badStep < 0) stats.badStep = stats.verified + badIdx;
      stats.verified += badIdx + 1;      // draft truth adopted (span aborted)
    } else {
      stats.verified += drafted;
    }
    const e = (drafted - 1) * 9;
    gpu.spanPre = { pc: rec[e + 4], ax: rec[e + 5], sp: rec[e + 6], bp: rec[e + 7] };
    return drafted;
  }

  async function runToNextFrameVerified() {
    for (;;) {
      const ran = await verifySpan();
      const fb = vm.scanFrame();
      if (fb || !ran || vm.halted()) return fb;
    }
  }

  function toRGBA(fb) {
    const out = new Uint8Array(fb.length * 4);
    for (let i = 0; i < fb.length; i++) {
      const p = palette[fb[i]];
      out[i * 4] = p[0]; out[i * 4 + 1] = p[1]; out[i * 4 + 2] = p[2]; out[i * 4 + 3] = 255;
    }
    return out;
  }

  const statusObj = () => ({
    ...stats, frameCount: vm.frameCount, cycle: vm.cycle(), t: Date.now(),
  });

  // ---- HTTP + WS server ----
  const t0 = performance.now();
  let fpsFrames = 0, lastFpsT = performance.now();
  let lastSteps = 0, lastStepT = performance.now(), statusTimer = 0;

  const handler = (req) => {
    const url = new URL(req.url);
    if (url.pathname === "/healthz") return new Response("ok");
    if (url.pathname === "/status") {
      return new Response(JSON.stringify(statusObj()),
        { headers: { "content-type": "application/json", "cache-control": "no-store" } });
    }
    if (url.pathname === "/frame.png") {
      if (!lastFrameRGBA) return new Response("no frame yet", { status: 503 });
      return encodePNG(lastFrameRGBA, 320, 200).then((png) =>
        new Response(png, { headers: { "content-type": "image/png", "cache-control": "no-store" } }));
    }
    if (url.pathname === "/stream" &&
        req.headers.get("upgrade")?.toLowerCase() === "websocket") {
      const { socket, response } = Deno.upgradeWebSocket(req);
      const session = { socket, owner: ![...sockets].some((s) => s.owner) };
      sockets.add(session);
      stats.viewers = sockets.size;
      socket.onmessage = (ev) => {
        if (!session.owner) return;
        try {
          const m = JSON.parse(ev.data);
          if (m && typeof m.t === "number" && typeof m.k === "number") {
            inputQueue.push([m.t & 1, m.k & 0xff]);
          } else if (m && m.ctl === "tps" && typeof m.v === "number") {
            // adjustable tic pacing from the page (0 = run flat-out)
            tps = Math.max(0, m.v);
            console.log(`[doom-run] tps set to ${tps}`);
          }
        } catch { /* ignore malformed */ }
      };
      socket.onclose = (ev) => {
        console.log(`[doom-run] ws close code=${ev.code} reason=${ev.reason} clean=${ev.wasClean}`);
        sockets.delete(session);
        stats.viewers = sockets.size;
      };
      socket.onerror = (ev) => {
        console.log(`[doom-run] ws error: ${ev?.message ?? ev}`);
        sockets.delete(session);
        stats.viewers = sockets.size;
      };
      return response;
    }
    return new Response("doom-run server. GET /status /frame.png, WS /stream\n", { status: 404 });
  };

  // idleTimeout: upgraded WebSocket sessions must not be reaped by the
  // default 30 s idle check (frames flow every ~2.7 s but the connection
  // carries no new HTTP requests). Max is 65535 s.
  Deno.serve({ hostname: HOST, port: PORT, idleTimeout: 65535 }, handler);
  console.log(`[doom-run] http://${HOST}:${PORT} — engine booting (E1M1 boot ≈156M steps)`);

  // ---- panic recovery: bd_draft_span has a latent slice-OOB that fires after
  // long runs (Rust panic -> JS RuntimeError). Rather than dying (and dropping
  // every socket), catch it, record the failing span for the draft-consistency
  // work, and reboot the engine in place. The bug itself is the harness's prey.
  stats.draftPanics = [];
  async function resetEngine(panicInfo) {
    console.error("[doom-run] draft panic — recovering:", panicInfo);
    stats.draftPanics.push(panicInfo);
    if (stats.draftPanics.length > 10) stats.draftPanics.shift();
    vm = await C4Doom.load(new Uint8Array(readFileSync(HERE + "web/browser_doom.wasm")));
    vm.init(image, wad);
    w = vm.w;
    gpu.recPtr = w.bd_alloc(K * 36);
    gpu.spanPre = { pc: Number(w.bd_pc()) >>> 0, ax: Number(w.bd_ax()) >>> 0,
                    sp: Number(w.bd_sp()) >>> 0, bp: Number(w.bd_bp()) >>> 0 };
    stats.badStep = -1;
    stats.reboots = (stats.reboots ?? 0) + 1;
    console.log("[doom-run] engine rebooted — replaying boot sequence (~32 s to first frame)");
  }

  // ---- the game loop (same contract as the page loop) ----
  let tps = 0;              // 0 = uncapped; N = at most one tic per 1000/N ms
  let lastTicStart = 0;
  while (true) {
    if (vm.halted()) break;
    // tic pacing (settable from the page): wait out the interval before the next tic
    if (tps > 0) {
      const wait = 1000 / tps - (performance.now() - lastTicStart);
      if (wait > 0) await new Promise((r) => setTimeout(r, wait));
    }
    lastTicStart = performance.now();
    // drain input once per frame (the page's cadence: records + sentinel per tic)
    for (const [t, c] of inputQueue.splice(0)) vm.feedRecord(t, c);
    vm.feedSentinel();
    let fb;
    try {
      fb = await runToNextFrameVerified();
    } catch (err) {
      // the draft panicked mid-span: capture what we can, reboot the engine
      let cycleAt = -1;
      try { cycleAt = vm.cycle(); } catch {}
      await resetEngine({ t: Date.now(), cycle: cycleAt, K,
        spanPre: { ...gpu.spanPre }, msg: String(err).slice(0, 300) });
      continue;
    }
    if (fb) {
      stats.frame++;
      lastFrameRGBA = toRGBA(fb);
      broadcast(lastFrameRGBA);
      fpsFrames++;
    }

    const now = performance.now();
    if (now - lastFpsT >= 1000) {
      stats.fps = +(fpsFrames * 1000 / (now - lastFpsT)).toFixed(2);
      stats.stepsPerSec = Math.round((stats.verified - lastSteps) * 1000 / (now - lastStepT));
      stats.uptimeS = Math.round((now - t0) / 1000);
      fpsFrames = 0; lastSteps = stats.verified; lastFpsT = now; lastStepT = now;
    }
    if (now - statusTimer >= STATUS_INTERVAL_MS) {
      stats.halted = vm.halted();
      broadcast(JSON.stringify(statusObj()));
      statusTimer = now;
    }
    await new Promise((r) => setTimeout(r, 0));   // yield to the socket handlers
  }
  stats.halted = true;
  console.log("[doom-run] VM halted");
}

main().catch((e) => { console.error("FATAL", e); Deno.exit(1); });
