// worker.js -- one Web Worker (browser) / worker_thread (node): the draft or a verifier.
// *[draft -- AI-written, pending review]*
import { loadC4img, translate } from "./program.js";
import { Draft as JsDraft } from "./draft.js";
import { batchForFrame } from "./doom_io.js";

// Browser: the WebAssembly modules load with top-level await, and a message that arrives
// before self.onmessage is set would be lost -- so buffer from the first moment and import
// the wasm-backed modules dynamically.
const early = [];
let post, onMsg;
if (typeof self !== "undefined" && typeof self.postMessage === "function" && typeof window === "undefined") {
  self.onmessage = (e) => early.push(e.data);
  post = (m, t) => self.postMessage(m, t || []);
  onMsg = (f) => { self.onmessage = (e) => f(e.data); for (const m of early.splice(0)) f(m); };
} else {
  const { parentPort } = await import("node:worker_threads");
  post = (m, t) => parentPort.postMessage(m, t || []);
  onMsg = (f) => parentPort.on("message", f);
}

const { Draft: WasmDraft } = await import("./draft_wasm.js");
const { Verifier } = await import("./verifier.js"); // WebAssembly (doom_rt.wasm)

let role = null, draft = null, ver = null, cfg = null;
let inputLog = new Map();
let waiting = null; // draft: pending 'run' while waiting for an input batch
const queue = []; // verifier: messages waiting for input batches
let tVerify = 0, tDraft = 0;

function logFn(k) { return cfg.interactive === "script" ? batchForFrame(k) : inputLog.get(k); }

function doRun(m) {
  const t0 = performance.now();
  const r = draft.runRound(cfg.S, cfg.K, m.maxSteps);
  tDraft += performance.now() - t0;
  const tr = [r.states.buffer, r.dAddr.buffer, r.dVal.buffer, r.dOff.buffer, r.segLen.buffer];
  for (const o of r.outs) tr.push(o.buffer);
  post({ type: "round", round: r, draftMs: tDraft, draftSteps: draft.steps }, tr);
  if (r.needInput !== null) { waiting = r.needInput; post({ type: "need", k: r.needInput }); }
}

function verifyMsg(m) {
  if (m.type === "verify") {
    const t0 = performance.now();
    const res = ver.verify(m.round, m.r === 0);
    tVerify += performance.now() - t0;
    const tr = res.stdout.map((b) => b.buffer);
    // hand the (now unused) states buffer back for the draft to reuse
    const rb = m.round.states && m.round.states.buffer;
    if (rb && rb.byteLength >= (1 << 16)) tr.push(rb);
    post({ type: "result", r: m.r, res, verifyMs: tVerify, recycle: rb && rb.byteLength >= (1 << 16) ? rb : null }, tr);
  } else if (m.type === "apply") {
    ver.apply(m.round);
  }
}
function pump() {
  while (queue.length) {
    const m = queue[0];
    if (m.type === "verify" && !ver.hasInputsThrough(m.round.endExt)) return;
    queue.shift();
    verifyMsg(m);
  }
}

onMsg((m) => {
  if (m.type === "init") {
    cfg = m;
    role = m.role;
    const img = loadC4img(new Uint8Array(m.imgBytes));
    const prog = translate(img, m.signed);
    const files = new Map([["doom1.wad", new Uint8Array(m.wadBytes)]]);
    if (m.input0) inputLog.set(0, Array.from(m.input0));
    if (role === "draft") draft = m.draft === "js" ? new JsDraft(prog, img, files, m.interactive, logFn) : new WasmDraft(prog, img, files, m.interactive, logFn);
    else {
      ver = new Verifier({ prog, img, files, interactive: m.interactive, cells: m.cells, K: m.K });
      if (m.input0) ver.addInput(0, m.input0);
    }
    post({ type: "ready", role, nTranslated: prog.n });
  } else if (m.type === "input") {
    if (role === "draft") {
      inputLog.set(m.k, Array.from(m.bytes));
      if (draft && draft.addInput) draft.addInput(m.k, m.bytes);
      if (waiting === m.k) { waiting = null; }
    } else { ver.addInput(m.k, m.bytes); pump(); }
  } else if (m.type === "run") {
    if (waiting !== null) return; // the orchestrator re-sends run after the input
    doRun(m);
  } else if (m.type === "verify" || m.type === "apply") {
    queue.push(m);
    pump();
  } else if (m.type === "recycle") {
    if (draft && draft.recycle) draft.recycle(m.buf);
  } else if (m.type === "stats") {
    post({ type: "stats", tVerify, tDraft });
  }
});
