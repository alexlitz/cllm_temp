// Single-thread speeds in node: the WebAssembly draft (and the JS draft) alone, and one
// WebAssembly verifier alone on pre-drafted rounds.  *[draft -- AI-written, pending review]*
//   node gates/bench_wasm.mjs --mode e1m1 --steps 60000000
import { readFileSync } from "node:fs";
import os from "node:os";
import { loadC4img, translate } from "../web/program.js";
import { Draft as WasmDraft } from "../web/draft_wasm.js";
import { Draft as JsDraft } from "../web/draft.js";
import { Verifier } from "../web/verifier.js";
import { batchForFrame } from "../web/doom_io.js";
const args = Object.fromEntries(process.argv.slice(2).reduce((a, x, i, arr) => { if (x.startsWith("--")) a.push([x.slice(2), arr[i + 1]]); return a; }, []));
const here = new URL("..", import.meta.url).pathname;
const mode = args.mode || "e1m1", N = Number(args.steps || 60000000);
const u8 = (b) => new Uint8Array(b.buffer, b.byteOffset, b.byteLength);
const img = loadC4img(u8(readFileSync(mode === "title" ? here + "../web_canonical/web/doom_title.c4img" : here + "../browser_webgpu/web/doom_interactive_level32.c4img")));
const prog = translate(img, mode === "e1m1");
const files = new Map([["doom1.wad", u8(readFileSync(here + "../browser_webgpu/web/doom1.wad"))]]);
const inter = mode === "e1m1" ? "script" : false;
const out = { mode, steps: N, loadavg: os.loadavg() };
for (const [name, D] of [["wasm", WasmDraft], ["js", JsDraft]]) {
  const d = new D(prog, img, files, inter, (k) => batchForFrame(k));
  const rounds = [];
  let t = 0; const t0 = performance.now();
  while (t < N) { const r = d.runRound(32, 8192, N - t); if (!r.n) break; t += r.n; if (name === "wasm") rounds.push(r); if (r.halted) break; }
  out["draft_" + name + "_stepsPerS"] = t / ((performance.now() - t0) / 1000);
  if (name === "wasm") {
    const v = new Verifier({ prog, img, files, interactive: inter, cells: "sel", K: 8192 });
    let acc = 0, prev = null; const t1 = performance.now();
    for (let i = 0; i < rounds.length; i++) {
      const r = rounds[i];
      if (prev) { r.start = prev.s; r.ext0 = prev.e; }
      prev = { s: Array.from(r.states.subarray(4 * r.n - 4, 4 * r.n)), e: r.endExt };
      const res = v.verify(r, i === 0); acc += res.prefix; if (res.why) { out.rejected = res.why; break; }
    }
    out.verify_wasm_stepsPerS = acc / ((performance.now() - t1) / 1000);
    out.verify_wasm_accepted = acc;
  }
}
out.rssMB = process.memoryUsage().rss / 1e6;
console.log(JSON.stringify(out));
