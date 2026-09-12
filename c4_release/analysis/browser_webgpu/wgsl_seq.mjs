// wgsl_seq.mjs — the FULL byte-exact E1M1 GATE on the WebGPU speculative loop:
// all 26 reference frames of doom_interactive_level32_ref.json (boot + the
// turn/forward/fire input sequence), every c4 op drafted by the native wasm
// recorder and VERIFIED by the WGSL min-flop cells. Zero mismatches + every
// frame SHA equal to the c4vm32.py reference == byte-exact.
//
// Run: deno run --allow-all wgsl_seq.mjs

import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { C4Doom } from "./web/c4vm.js";

const HERE = new URL(".", import.meta.url).pathname;

function parseImage(bytes) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const ncode = dv.getUint32(8, true);
  const code = new Uint32Array(ncode * 2);
  let off = 32;
  for (let i = 0; i < ncode; i++) {
    code[i * 2] = bytes[off];
    code[i * 2 + 1] = dv.getUint32(off + 1, true) >>> 0;
    off += 9;
  }
  return { code, ncode };
}

async function main() {
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();
  const module = device.createShaderModule({ code: readFileSync(HERE + "cellw.wgsl", "utf8") });
  const pipeline = device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "verifyStep" } });
  const bind = pipeline.getBindGroupLayout(0);

  const vm = await C4Doom.load(new Uint8Array(readFileSync(HERE + "web/browser_doom.wasm")));
  const image = new Uint8Array(readFileSync(HERE + "web/doom_interactive_level32.c4img"));
  vm.init(image, new Uint8Array(readFileSync(HERE + "web/doom1.wad")));
  const img = parseImage(image);
  const w = vm.w;
  const ref = JSON.parse(readFileSync(HERE + "web/doom_interactive_level32_ref.json", "utf8"));
  const inputs = new Map(ref.input.map(([f, recs]) => [f, recs]));

  const K = 65536;
  const codeBuf = device.createBuffer({ size: img.code.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(codeBuf, 0, img.code);
  const paramsBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const recBuf = device.createBuffer({ size: K * 36, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const okBuf = device.createBuffer({ size: K * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const gotBuf = device.createBuffer({ size: K * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const okRead = device.createBuffer({ size: K * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const gotRead = device.createBuffer({ size: K * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const recPtr = w.bd_alloc(K * 36);

  let spanPre = { pc: Number(w.bd_pc()) >>> 0, ax: Number(w.bd_ax()) >>> 0,
                  sp: Number(w.bd_sp()) >>> 0, bp: Number(w.bd_bp()) >>> 0 };
  let verified = 0, mismatches = 0, firstBad = null;

  // draft+verify ONE span; returns ops drafted (0 = halted)
  async function verifySpan() {
    const drafted = w.bd_draft_span(recPtr, BigInt(K));
    if (drafted === 0) return 0;
    const wasmRec = new Uint32Array(w.memory.buffer, recPtr, drafted * 9);
    device.queue.writeBuffer(paramsBuf, 0, new Uint32Array([
      drafted, img.ncode, spanPre.pc, spanPre.ax, spanPre.sp, spanPre.bp]));
    device.queue.writeBuffer(recBuf, 0, wasmRec);
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({ layout: bind, entries: [
      { binding: 0, resource: { buffer: paramsBuf } },
      { binding: 1, resource: { buffer: codeBuf } },
      { binding: 2, resource: { buffer: recBuf } },
      { binding: 3, resource: { buffer: okBuf } },
      { binding: 4, resource: { buffer: gotBuf } },
    ] }));
    pass.dispatchWorkgroups(Math.ceil(drafted / 256));
    pass.end();
    enc.copyBufferToBuffer(okBuf, 0, okRead, 0, drafted * 4);
    enc.copyBufferToBuffer(gotBuf, 0, gotRead, 0, drafted * 16);
    device.queue.submit([enc.finish()]);
    await okRead.mapAsync(GPUMapMode.READ);
    const ok = new Uint32Array(okRead.getMappedRange().slice(0));
    okRead.unmap();
    let badIdx = -1;
    for (let s = 0; s < drafted; s++) if (ok[s]) { badIdx = s; break; }
    if (badIdx >= 0) {
      mismatches++;
      await gotRead.mapAsync(GPUMapMode.READ);
      const g = new Uint32Array(gotRead.getMappedRange().slice(0));
      gotRead.unmap();
      const r = badIdx * 9;
      if (!firstBad) firstBad = { step: verified + badIdx, flags: wasmRec[r + 8],
        got: [g[badIdx * 4], g[badIdx * 4 + 1], g[badIdx * 4 + 2], g[badIdx * 4 + 3]].map(x => x >>> 0),
        want: [wasmRec[r + 4], wasmRec[r + 5], wasmRec[r + 6], wasmRec[r + 7]] };
      verified += badIdx + 1;
    } else {
      verified += drafted;
    }
    const e = (drafted - 1) * 9;
    spanPre = { pc: wasmRec[e + 4], ax: wasmRec[e + 5], sp: wasmRec[e + 6], bp: wasmRec[e + 7] };
    return drafted;
  }

  const t0 = performance.now();
  const results = [];
  for (let f = 0; f < ref.n_frames; f++) {
    const recs = inputs.get(f) ?? [];
    for (const [t, c] of recs) vm.feedRecord(t, c);
    vm.feedSentinel();
    let fb = null;
    for (;;) {
      const ran = await verifySpan();
      fb = vm.scanFrame();
      if (fb || !ran || vm.halted()) break;
    }
    const sha = fb ? createHash("sha256").update(fb).digest("hex") : null;
    const want = ref.frames[f].sha256;
    results.push({ frame: f, ok: sha === want, sha: sha?.slice(0, 16) });
    console.log(`frame ${f}: ${sha === want ? "OK " : "FAIL"} ${sha?.slice(0, 16)} (cycle ${vm.cycle()})`);
    if (sha !== want) break;
  }
  const dt = (performance.now() - t0) / 1000;
  const okAll = results.every(r => r.ok);
  console.log(JSON.stringify({ PASS: okAll && mismatches === 0, frames_ok: results.filter(r => r.ok).length,
    n_frames: ref.n_frames, mismatches, firstBad, verified,
    steps_per_s: Math.round(verified / dt), s: +dt.toFixed(1) }));
  Deno.exit(okAll && mismatches === 0 ? 0 : 1);
}

main().catch(e => { console.error("ERROR", e); Deno.exit(1); });
