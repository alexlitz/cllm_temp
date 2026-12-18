// Node driver for the web pipeline (same modules as the page, worker_threads instead of
// Web Workers).  Compares verified frames with the committed hashes.
//   node gates/run_node.mjs --mode e1m1 --frames 12 --workers 6 --json results/x.json
//   node gates/run_node.mjs --mode title --workers 6 --json results/title.json
//   ... --tamper reg@123456   (negative control: must be REJECTED)
import { Worker } from "node:worker_threads";
import { readFileSync, writeFileSync } from "node:fs";
import os from "node:os";
import { Pipeline } from "../web/pipeline.js";

const args = Object.fromEntries(process.argv.slice(2).reduce((a, x, i, arr) => {
  if (x.startsWith("--")) a.push([x.slice(2), arr[i + 1] && !arr[i + 1].startsWith("--") ? arr[i + 1] : "1"]);
  return a;
}, []));
const here = new URL("..", import.meta.url).pathname;
const mode = args.mode || "e1m1";
// --img / --ref: another E1M1 image and its reference (e.g. the faithful image
// ../doom_fidelity/doom_fidelity.c4img with ../doom_fidelity/results/fidelity_script26_ref.json)
const imgPath = args.img ? args.img : mode === "title" ? here + "../web_canonical/web/doom_title.c4img"
  : here + "../browser_webgpu/web/doom_interactive_level32.c4img";
const toAB = (b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
const img = toAB(readFileSync(imgPath));
const wad = toAB(readFileSync(here + "../browser_webgpu/web/doom1.wad"));
const ref = JSON.parse(readFileSync(args.ref || here + "../browser_webgpu/web/doom_interactive_level32_ref.json"));
const want = new Map(ref.frames.map((f) => [f.frame !== undefined ? f.frame : f.k, f.sha256]));
const spawn = () => {
  const w = new Worker(new URL("../web/worker.js", import.meta.url));
  const o = { postMessage: (m, t) => w.postMessage(m, t), terminate: () => w.terminate(), onmessage: null };
  w.on("message", (m) => o.onmessage && o.onmessage(m));
  w.on("error", (e) => { console.error("worker error", e); process.exit(2); });
  return o;
};
const t0 = Date.now();
const frames = [];
const p = new Pipeline({
  spawn, imgBytes: img, wadBytes: wad, mode, workers: Number(args.workers || 4),
  K: Number(args.K || 8192), S: Number(args.S || 32), cells: args.cells || "sel", draft: args.draft || "wasm",
  expanders: Number(args.expanders || 3), rule: args.rule || "c0c7", input: args.input || "script",
  lead: args.lead !== undefined ? Number(args.lead) : Infinity,
  tamper: args.tamper || "", maxSteps: args.steps ? Number(args.steps) : Infinity,
  maxFrames: args.frames ? Number(args.frames) : Infinity,
  onFrame: (f) => {
    const eq = mode === "e1m1" ? (want.has(f.k) ? want.get(f.k) === f.sha256 : null) : null;
    frames.push({ k: f.k, sha256: f.sha256, lineSha256: f.lineSha256, equalsCommitted: eq,
      acceptedSteps: f.acceptedSteps, wallS: +(f.wallMs / 1000).toFixed(2) });
    console.log(`frame ${f.k} sha ${f.sha256.slice(0, 16)} line ${f.lineSha256.slice(0, 8)} ` +
      `committed ${eq} at ${f.acceptedSteps} steps, ${(f.wallMs / 1000).toFixed(1)} s`);
  },
  onStats: (s) => {
    if (!args.quiet && Math.random() < 0.02)
      console.log(`  accepted ${s.accepted.toLocaleString()} drafted ${s.drafted.toLocaleString()} ` +
        `${(s.acceptedPerS / 1e6).toFixed(2)}M steps/s`);
  },
});
const s = await p.start();
const out = {
  what: "node worker_threads run of analysis/doom_realtime/web (WebAssembly draft + WebAssembly llmvm-fp64 step verifier, sound rule C0-C7)", draft: args.draft || "wasm",
  mode, workers: Number(args.workers || 4), K: p.o.K, S: p.o.S, cells: p.o.cells, tamper: p.o.tamper || null,
  drafted: s.drafted, acceptedSteps: s.accepted, allAccepted: s.allAccepted, rejected: s.rejected,
  haltVerified: s.haltVerified, ioSteps: s.ioSteps, stdoutBytes: s.stdoutBytes, stdoutSha256: s.stdoutSha256,
  frames, framesEqualCommitted: frames.filter((f) => f.equalsCommitted === true).length,
  framesWithCommitted: frames.filter((f) => f.equalsCommitted !== null).length,
  wallS: (Date.now() - t0) / 1000, pipelineWallS: s.wallMs / 1000, acceptedStepsPerS: s.acceptedPerS,
  draftCpuS: s.draftMs / 1000, textTail: s.textTail, rule: p.o.rule, expanders: p.par ? p.o.expanders : 0,
  orchBusyS: s.orchMs / 1000, fastCpuS: s.fastMs / 1000, expandCpuMaxS: s.expandMs / 1000, fastSteps: s.fastSteps, draftError: s.draftError,
  img: imgPath, verifiedFpsAfterFirst: frames.length > 1 ? (frames.length - 1) / (frames[frames.length - 1].wallS - frames[0].wallS) : null,
  host: { node: process.version, cpus: os.cpus().length, loadavg: os.loadavg(), time: new Date().toISOString() },
};
if (mode === "title") {
  out.titleLineSha256 = frames.map((f) => f.lineSha256);
  out.titleGate = { lineSha_2e883404: frames.some((f) => f.lineSha256.startsWith("2e883404")),
    stdoutSha_f2a03561: s.stdoutSha256.startsWith("f2a03561"), haltVerified: s.haltVerified,
    steps_97552051: s.accepted === 97552051 };
}
console.log(JSON.stringify(Object.assign({}, out, { frames: frames.length }), null, 1));
if (args.json) writeFileSync(args.json, JSON.stringify(out, null, 1));
process.exit(0);
