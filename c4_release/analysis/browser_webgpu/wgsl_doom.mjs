// wgsl_doom.mjs — the WGSL VERIFIER wired into the speculative loop, driven by
// the genuine doom draft (browser_doom.wasm bd_step), under Deno's native
// WebGPU (node has no navigator.gpu; Deno 2.x ships Dawn).
//
// DRAFT   = web/c4vm.js (bd_step: the UNFOLDED per-op W32 interpreter; NO
//           folding anywhere). Per step we snapshot pre-regs + the four
//           possible memory reads (direct-gather: native pf_speculative
//           C4_DIRECT_CAM_BATCHED parity — reads are draft-resolved at the
//           step's own state), step the draft, snapshot post-regs.
// VERIFY  = cellw.wgsl: one GPU thread per drafted step recomputes the step's
//           register transition through the GENUINE min-flop fp32 cells from
//           the previous step's VERIFIED post-state; first divergence aborts
//           the span (rollback: the loop re-syncs on the draft's truth and
//           counts the mismatch — for the E1M1 gate the count must stay 0).
// GATE: 0 mismatches over N steps + frame0 SHA 615cc11b... == byte-exact.
//
// Run: deno run --allow-all wgsl_doom.mjs <steps> [--sha] [--k N] [--bench]

import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { C4Doom } from "./web/c4vm.js";

const HERE = new URL(".", import.meta.url).pathname;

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

const HOST = new Set([30, 31, 32, 33, 40, 41, 64, 65]);

async function main() {
  const args = Deno.args;
  const nSteps = parseInt(args.find(a => /^\d+$/.test(a)) ?? "1000000");
  const wantSha = args.includes("--sha");
  const K = args.includes("--k") ? parseInt(args[args.indexOf("--k") + 1]) : 16384;

  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();
  const wgsl = readFileSync(HERE + "cellw.wgsl", "utf8");
  const module = device.createShaderModule({ code: wgsl });
  const pipeline = device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "verifyStep" } });
  const bind = (pipeline.getBindGroupLayout(0));

  const vm = await C4Doom.load(new Uint8Array(readFileSync(HERE + "web/browser_doom.wasm")));
  const image = new Uint8Array(readFileSync(HERE + "web/doom_interactive_level32.c4img"));
  const wad = new Uint8Array(readFileSync(HERE + "web/doom1.wad"));
  vm.init(image, wad);
  const img = parseImage(image);
  const w = vm.w;

  const codeBuf = device.createBuffer({ size: img.code.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(codeBuf, 0, img.code);
  const paramsBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const recBuf = device.createBuffer({ size: K * 9 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const okBuf = device.createBuffer({ size: K * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const gotBuf = device.createBuffer({ size: K * 4 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const okRead = device.createBuffer({ size: K * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const gotRead = device.createBuffer({ size: K * 4 * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

  const rec = new Uint32Array(K * 9);
  let pc = Number(w.bd_pc()), ax = Number(w.bd_ax()),
      sp = Number(w.bd_sp()), bp = Number(w.bd_bp());
  let spanPre = { pc: pc >>> 0, ax: ax >>> 0, sp: sp >>> 0, bp: bp >>> 0 };
  const deref = (a) => {
    const addr = a >>> 0;
    if (addr + 4 > img.memSize) return 0;
    return Number(BigInt.asUintN(32, w.bd_deref_word(BigInt(addr))));
  };

  const recPtr = w.bd_alloc(K * 36);
  let verified = 0, mismatches = 0, firstBad = null;
  const t0 = performance.now();
  while (verified < nSteps && !vm.halted()) {
    const n = Math.min(K, nSteps - verified);
    // ---- DRAFT the span (native wasm recorder: bd_draft_span) ----
    const drafted = w.bd_draft_span(recPtr, BigInt(n));
    if (drafted === 0) break;
    const wasmRec = new Uint32Array(w.memory.buffer, recPtr, drafted * 9);
    // ---- VERIFY the span on the GPU ----
    // params: n_steps, code_len, pc0, ax0, sp0, bp0 (span-entry pre-state)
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
    enc.copyBufferToBuffer(gotBuf, 0, gotRead, 0, drafted * 4 * 4);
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
      if (!firstBad) firstBad = { step: verified + badIdx, op: wasmRec[r + 8],
        got: [g[badIdx * 4], g[badIdx * 4 + 1], g[badIdx * 4 + 2], g[badIdx * 4 + 3]].map(x => x >>> 0),
        want: [wasmRec[r + 4], wasmRec[r + 5], wasmRec[r + 6], wasmRec[r + 7]] };
      verified += badIdx + 1;   // draft truth already adopted by the recorder
    } else {
      verified += drafted;
    }
    // span-exit pre-state for the NEXT span = post-state of last DRAFTED step
    const e = (drafted - 1) * 9;
    spanPre = { pc: wasmRec[e + 4], ax: wasmRec[e + 5], sp: wasmRec[e + 6], bp: wasmRec[e + 7] };
    if (vm.halted()) break;
  }
  const dt = (performance.now() - t0) / 1000;
  const out = { steps: verified, mismatches, firstBad, s: +dt.toFixed(2),
                steps_per_s: Math.round(verified / dt), K };
  if (wantSha && !vm.halted()) {
    vm.feedSentinel();
    const fb = vm.runToNextFrame(4_000_000);
    out.frame0_sha256 = fb ? createHash("sha256").update(fb).digest("hex") : null;
    out.cycle = vm.cycle();
  }
  console.log(JSON.stringify(out));
}

main().catch(e => { console.error("ERROR", e); Deno.exit(1); });
