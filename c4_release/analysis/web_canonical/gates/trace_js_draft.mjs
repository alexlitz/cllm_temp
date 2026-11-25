// Same digest as gates/trace_python_draft.py for the JS draft (web/draft.js); compares.
import { readFileSync, writeFileSync, existsSync } from "node:fs";
import { createHash } from "node:crypto";
import { loadC4img, translate } from "../web/program.js";
import { Draft } from "../web/draft.js";
import { batchForFrame } from "../web/doom_io.js";
const here = new URL("..", import.meta.url).pathname;
const [mode, Ns] = process.argv.slice(2);
const N = Number(Ns);
const img = loadC4img(readFileSync(mode === "title" ? here + "web/doom_title.c4img" : here + "../browser_webgpu/web/doom_interactive_level32.c4img"));
const prog = translate(img, mode === "e1m1");
const files = new Map([["doom1.wad", new Uint8Array(readFileSync(here + "../browser_webgpu/web/doom1.wad"))]]);
const d = new Draft(prog, img, files, mode === "e1m1" ? "script" : false, (k) => batchForFrame(k));
const h = createHash("sha256"), so = createHash("sha256");
let done = 0;
while (done < N) {
  const r = d.runRound(32, 8192, N - done);
  h.update(new Uint8Array(r.states.buffer, 0, 16 * r.n));
  for (const o of r.outs) so.update(o);
  done += r.n;
  if (r.n === 0 || r.halted) break;
}
const rep = { mode, steps: done, states_sha256: h.digest("hex"), stdout_sha256: so.digest("hex") };
const pf = here + `results/trace_python_draft_${mode}_${N}.json`;
if (existsSync(pf)) { const p = JSON.parse(readFileSync(pf)); rep.python = p; rep.equal = p.states_sha256 === rep.states_sha256 && p.steps === rep.steps && p.stdout_sha256 === rep.stdout_sha256; }
console.log(JSON.stringify(rep, null, 1));
writeFileSync(here + `results/trace_js_draft_${mode}_${N}.json`, JSON.stringify(rep, null, 1));
