// Single-thread bench of the browser draft pieces (node): the fast pass (mirror) alone, then one
// expander expanding every round (the per-step proposal rate one expander worker can reach),
// and the sequential wasm draft for comparison.  Untrusted side only; nothing verified.
//   node gates/bench_fast_expand.mjs IMG STEPS
// *[draft -- AI-written, pending review]*
import { readFileSync } from "node:fs";
import { loadC4img, translate } from "../web/program.js";
import { FastPass, Expander } from "../web/fast_wasm.js";
import { Draft } from "../web/draft_wasm.js";
import { batchForFrame } from "../web/doom_io.js";
const [imgPath, stepsS] = process.argv.slice(2);
const maxSteps = Number(stepsS || 300e6);
const img = loadC4img(new Uint8Array(readFileSync(imgPath)));
const prog = translate(img, true);
const files = new Map([["doom1.wad", new Uint8Array(readFileSync(new URL("../../browser_webgpu/web/doom1.wad", import.meta.url)))]]);
const S = 32, K = 8192;
const fp = await FastPass.create(prog, img, files, "script", batchForFrame, true);
const cks = [];
let t0 = performance.now(), done = 0;
while (done < maxSteps) {
  const c = fp.run(cks.length, S, K, maxSteps - done, false);
  const n = new DataView(c.buffer).getFloat64(0, true); // placeholder, replaced below
  cks.push(c);
  done = fp.steps(0);
  if (c.length === 0) break;
}
const tf = (performance.now() - t0) / 1000;
console.log(`fast pass: ${done} steps in ${tf.toFixed(2)} s = ${(done / tf / 1e6).toFixed(1)}M steps/s (mirror ${fp.steps(1)}, interpreted ${fp.steps(2)}), ${cks.length} rounds`);
const x = new Expander(prog, img, files, "script", batchForFrame, true);
t0 = performance.now();
let ns = 0;
for (const c of cks) { const r = x.expand(c); ns += r.n; }
const te = (performance.now() - t0) / 1000;
console.log(`one expander, every round: ${ns} steps in ${te.toFixed(2)} s = ${(ns / te / 1e6).toFixed(1)}M steps/s`);
const d = new Draft(prog, img, files, "script", batchForFrame);
t0 = performance.now();
let nd = 0;
while (nd < done) { const r = d.runRound(S, K, done - nd); nd += r.n; if (!r.n) break; }
const td = (performance.now() - t0) / 1000;
console.log(`sequential wasm draft: ${nd} steps in ${td.toFixed(2)} s = ${(nd / td / 1e6).toFixed(1)}M steps/s`);
