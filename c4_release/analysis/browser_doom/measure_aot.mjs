// measure_aot.mjs -- headless (node/V8) measurement + byte-exact check of the
// AOT-compiled c4 Doom WASM module (browser_doom_aot.wasm).
//
//   node measure_aot.mjs [nframes] [ref.json]
//
// Boots E1M1, feeds the SAME scripted input as build_interactive_image.py, and
// prints per-frame cycle + SHA-256 (byte-exact gate vs c4vm32.py) + steady fps.
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { C4DoomAOT } from "./web/aot.js";

const NF = parseInt(process.argv[2] || "26", 10);
const refPath = process.argv[3] || "./doom_interactive_level32_ref.json";
const wadPath = "./web/doom1.wad";

const wasm = new Uint8Array(readFileSync("./web/browser_doom_aot.wasm"));
const meta = JSON.parse(readFileSync("./web/browser_doom_aot.meta.json", "utf8"));
const wad = new Uint8Array(readFileSync(wadPath));

const t0 = process.hrtime.bigint();
const vm = await C4DoomAOT.load(wasm, meta, wad);
const t1 = process.hrtime.bigint();
console.log(`AOT compile+instantiate: ${(Number(t1 - t0) / 1e6).toFixed(1)} ms; ${meta.nchunks} chunks, ${meta.N} blocks`);

function sha(fb) { return createHash("sha256").update(Buffer.from(fb.buffer, fb.byteOffset, fb.length)).digest("hex"); }

// scripted input matching build_interactive_image.py DEFAULT_INPUT
const RIGHT = 0xae, LEFT = 0xac, UP = 0xad, FIRE = 157;
const sched = {
  8: [[0, RIGHT]], 12: [[1, RIGHT]],
  13: [[0, UP]], 17: [[1, UP]],
  18: [[0, LEFT]], 21: [[1, LEFT]],
  22: [[0, FIRE]], 23: [[1, FIRE]],
};

const ref = (() => { try { return JSON.parse(readFileSync(refPath, "utf8")); } catch { return null; } })();
const refMap = {};
if (ref) for (const e of ref.frames) refMap[e.frame] = e.sha256;

// ---- raw step-rate warmup ----
const w0 = process.hrtime.bigint();
const cyc0 = vm.cycle();
while (vm.cycle() < 40_000_000 && !vm.halted()) vm.step(2_000_000);
const w1 = process.hrtime.bigint();
const wdt = Number(w1 - w0) / 1e9;
const sps = (vm.cycle() - cyc0) / wdt;
console.log(`RAW step rate: ${(vm.cycle() - cyc0).toLocaleString()} cycles in ${wdt.toFixed(3)}s = ${(sps / 1e6).toFixed(1)}M steps/s`);

// ---- run frames with scripted input, record SHA + steps/frame ----
// CRITICAL: 5M-ALIGNED slices from cycle 0, input fed only after the previous
// frame is detected -- exactly mirroring run_reference in
// build_interactive_image.py. Doom polls stdin via getchar (returns -1 when
// empty), so WHEN stdin bytes land relative to pause points is semantically
// visible; unaligned slicing changes the frames. The AOT now stops at EXACT
// cycle counts (per-op budget check), like c4vm32.py max_cycles.
function runAlignedScan() {
  while (!vm.halted() && vm.cycle() < 4_000_000_000) {
    const target = (Math.floor(vm.cycle() / 5_000_000) + 1) * 5_000_000;
    vm.step(target - vm.cycle());
    if (vm.cycle() !== target) console.log(`  NOTE overshoot: cycle=${vm.cycle()} target=${target}`);
    const fb = vm.scanFrame();
    if (fb) return fb;
  }
  return vm.scanFrame();
}
let prev = vm.cycle();
const deltas = [];
let ok = true, idle = null, moved = 0;
const tf0 = process.hrtime.bigint();
for (let f = 0; f < NF; f++) {
  if (sched[f]) for (const [ty, code] of sched[f]) vm.feedRecord(ty, code);
  vm.feedSentinel();
  const fb = runAlignedScan();
  if (!fb) { console.log(`(no frame ${f}; halted=${vm.halted()})`); break; }
  const c = vm.cycle();
  const d = c - prev; prev = c; deltas.push(d);
  const h = sha(fb);
  const rh = refMap[f];
  const match = rh ? (h === rh) : null;
  if (match === false) ok = false;
  if (f === 7) idle = h;
  if (f >= 8 && idle && h !== idle) moved++;
  console.log(`FRAME ${String(f).padStart(2)} cycle=${c} dcycle=${d} sha=${h.slice(0, 16)} ${match === null ? "" : match ? "MATCH" : `MISMATCH(ref=${rh.slice(0, 16)})`}`);
}
const tf1 = process.hrtime.bigint();
const dtf = Number(tf1 - tf0) / 1e9;

const steady = deltas.slice(4);
if (steady.length) {
  const avg = steady.reduce((a, b) => a + b, 0) / steady.length;
  console.log(`\nSTEADY steps/frame ~= ${Math.round(avg).toLocaleString()} (min=${Math.min(...steady).toLocaleString()} max=${Math.max(...steady).toLocaleString()})`);
  console.log(`Implied AOT fps at ${(sps / 1e6).toFixed(0)}M steps/s: ${(sps / avg).toFixed(1)} fps`);
}
console.log(`rendered ${deltas.length} frames wall=${dtf.toFixed(2)}s (incl frame-scan) = ${(deltas.length / dtf).toFixed(1)} fps observed`);
if (ref) {
  console.log(`\nBYTE-EXACT vs c4vm32.py: ${ok ? "ALL MATCH" : "MISMATCH"}; input-driven distinct frames: ${moved} -> ${moved >= 6 ? "INPUT DRIVES VIEW" : "weak"}`);
  process.exit(ok ? 0 : 1);
}
