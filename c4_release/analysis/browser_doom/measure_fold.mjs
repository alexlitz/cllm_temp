// measure_fold.mjs -- headless (node/V8) measurement of the WASM c4 VM WITH the
// render-superinstruction FOLD + host-present, on the playable E1M1 image.
//
// Reports, over a steady slice (boot excluded):
//   * raw fold step-rate (M steps/s),
//   * steady steps-per-frame and the implied fps,
//   * WALL-CLOCK frames/sec (the honest browser fps: wall time / frames),
//   * the per-frame framebuffer SHA (byte-exact gate vs c4vm32.py; the host-
//     presented framebuffer is byte-identical to the decoded hex frame).
//
//   node measure_fold.mjs <image.c4img> <doom1.wad> [nframes]
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { C4Doom } from "./web/c4vm.js";

const [, , imgPath, wadPath, nframesArg] = process.argv;
const image = new Uint8Array(readFileSync(imgPath));
const wad = new Uint8Array(readFileSync(wadPath));
const NF = parseInt(nframesArg || "26", 10);

const wasmBytes = new Uint8Array(readFileSync("./web/browser_doom.wasm"));
const vm = await C4Doom.load(wasmBytes);
vm.init(image, wad);
vm.setFoldPresent(true);

function sha(fb) {
  return createHash("sha256").update(Buffer.from(fb.buffer, fb.byteOffset, fb.length)).digest("hex");
}

// scripted input matching doom_interactive_level32_ref.json: idle, turn-right,
// forward, turn-left, fire.  frame -> [(type,code)] fed BEFORE that tic.
const RIGHT = 0xae, LEFT = 0xac, UP = 0xad, FIRE = 157;
const SCHED = {
  8: [[0, RIGHT]], 12: [[1, RIGHT]],
  13: [[0, UP]], 17: [[1, UP]],
  18: [[0, LEFT]], 21: [[1, LEFT]],
  22: [[0, FIRE]], 23: [[1, FIRE]],
};

// ---- run frames with fold + host-present; time each; record SHA ----
let prevCycle = vm.cycle();
const deltas = [];
const frameShas = [];
const frameWallMs = [];
for (let f = 0; f < NF; f++) {
  for (const [ty, code] of (SCHED[f] || [])) vm.feedRecord(ty, code);
  vm.feedSentinel();
  const t0 = process.hrtime.bigint();
  const fb = vm.runToNextPresent(2_000_000);
  const t1 = process.hrtime.bigint();
  if (!fb) { console.log(`(no frame ${f}; halted=${vm.halted()})`); break; }
  const c = vm.cycle();
  deltas.push(c - prevCycle);
  prevCycle = c;
  frameShas.push(sha(fb));
  frameWallMs.push(Number(t1 - t0) / 1e6);
  console.log(`FRAME ${f} cycle=${c} dcycle=${(c - prevCycle + deltas[deltas.length - 1]).toLocaleString()} wall=${frameWallMs[f].toFixed(1)}ms sha256=${frameShas[f]}`);
}

// ---- steady analysis (skip boot frame 0 + settle frames 1-4) ----
const steadyIdx = [];
for (let i = 5; i < deltas.length; i++) steadyIdx.push(i);
if (steadyIdx.length) {
  const steadyDeltas = steadyIdx.map(i => deltas[i]);
  const steadyWall = steadyIdx.map(i => frameWallMs[i]);
  const avgSteps = steadyDeltas.reduce((a, b) => a + b, 0) / steadyDeltas.length;
  const avgWall = steadyWall.reduce((a, b) => a + b, 0) / steadyWall.length;
  const sumWall = steadyWall.reduce((a, b) => a + b, 0);
  console.log(`\nSTEADY (frames 5..${deltas.length - 1}, boot excluded):`);
  console.log(`  steps/frame  ~= ${Math.round(avgSteps).toLocaleString()} (min=${Math.min(...steadyDeltas).toLocaleString()} max=${Math.max(...steadyDeltas).toLocaleString()})`);
  console.log(`  wall/frame   ~= ${avgWall.toFixed(1)} ms`);
  console.log(`  IMPLIED FPS  = ${(steadyDeltas.length / (sumWall / 1000)).toFixed(1)} fps  (wall-clock: ${steadyDeltas.length} frames in ${(sumWall / 1000).toFixed(3)}s)`);
  const sps = avgSteps / (avgWall / 1000);
  console.log(`  fold step-rate ~= ${(sps / 1e6).toFixed(0)}M logical steps/s`);
}
export { frameShas };
