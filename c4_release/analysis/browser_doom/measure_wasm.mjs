// measure_wasm.mjs -- headless (node) measurement of the WASM c4 VM:
//   * raw step rate (M steps/s) over a warm slice,
//   * first-frame boot cycles + SHA (byte-exact gate vs c4vm.py),
//   * steady-state steps-per-frame and the implied fps,
// using the SAME web/c4vm.js glue the browser uses.
//
//   node measure_wasm.mjs <image.c4img> <doom1.wad> [nframes]
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { C4Doom } from "./web/c4vm.js";

const [, , imgPath, wadPath, nframesArg] = process.argv;
const image = new Uint8Array(readFileSync(imgPath));
const wad = new Uint8Array(readFileSync(wadPath));
const NF = parseInt(nframesArg || "16", 10);

const wasmBytes = new Uint8Array(readFileSync("./web/browser_doom.wasm"));
const vm = await C4Doom.load(wasmBytes);
vm.init(image, wad);

function sha(fb) {
  return createHash("sha256").update(Buffer.from(fb.buffer, fb.byteOffset, fb.length)).digest("hex");
}

// ---- raw step-rate warmup: time a fixed slice count ----
const t0 = process.hrtime.bigint();
let cyc0 = vm.cycle();
// step ~40M cycles (well into the boot render) and time it
let target = 40_000_000;
while (vm.cycle() < target && !vm.halted()) vm.step(2_000_000);
const t1 = process.hrtime.bigint();
const dt = Number(t1 - t0) / 1e9;
const cyc1 = vm.cycle();
const sps = (cyc1 - cyc0) / dt;
console.log(`RAW step rate: ${(cyc1 - cyc0).toLocaleString()} cycles in ${dt.toFixed(3)}s = ${(sps / 1e6).toFixed(1)}M steps/s`);

// ---- run frames, record SHA + steps-per-frame ----
let prev = vm.cycle();
const deltas = [];
const tf0 = process.hrtime.bigint();
for (let f = 0; f < NF; f++) {
  vm.feedSentinel();
  const fb = vm.runToNextFrame(1_000_000);
  if (!fb) {
    console.log(`(no frame ${f}; halted=${vm.halted()})`);
    break;
  }
  const c = vm.cycle();
  const d = c - prev;
  prev = c;
  deltas.push(d);
  console.log(`FRAME ${f} cycle=${c} dcycle=${d} sha256=${sha(fb)}`);
}
const tf1 = process.hrtime.bigint();
const dtf = Number(tf1 - tf0) / 1e9;

// steady deltas skip the boot frame
const steady = deltas.slice(4);
if (steady.length) {
  const avg = steady.reduce((a, b) => a + b, 0) / steady.length;
  console.log(`\nSTEADY steps/frame ~= ${Math.round(avg).toLocaleString()} (min=${Math.min(...steady).toLocaleString()} max=${Math.max(...steady).toLocaleString()})`);
  console.log(`Implied WASM fps at ${(sps / 1e6).toFixed(0)}M steps/s: ${(sps / avg).toFixed(1)} fps`);
}
console.log(`\nrendered ${deltas.length} frames wall=${dtf.toFixed(2)}s (incl boot) = ${(deltas.length / dtf).toFixed(1)} fps observed (node, single-thread, frame-scan overhead included)`);
