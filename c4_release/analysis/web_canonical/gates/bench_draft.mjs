import { readFileSync } from "node:fs";
import { loadC4img, translate } from "../web/program.js";
import { Draft } from "../web/draft.js";
import { Verifier } from "../web/verifier.js";
import { batchForFrame } from "../web/doom_io.js";
const here = new URL("..", import.meta.url).pathname;
const mode = process.argv[2] || "e1m1";
const N = Number(process.argv[3] || 20e6);
const img = loadC4img(readFileSync(mode === "title" ? here + "web/doom_title.c4img" : here + "../browser_webgpu/web/doom_interactive_level32.c4img"));
const prog = translate(img, mode === "e1m1");
const files = new Map([["doom1.wad", new Uint8Array(readFileSync(here + "../browser_webgpu/web/doom1.wad"))]]);
const inter = mode === "e1m1" ? "script" : false;
const d = new Draft(prog, img, files, inter, (k) => batchForFrame(k));
const v = new Verifier({ prog, img, files, interactive: inter, cells: process.argv[4] || "sel" });
let td = 0, tv = 0, done = 0, r = 0;
while (done < N) {
  let t = performance.now();
  const rd = d.runRound(32, 8192, N - done);
  td += performance.now() - t;
  t = performance.now();
  const res = v.verify(rd, r === 0);
  tv += performance.now() - t;
  if (res.why) { console.log("REJECT", res.why); break; }
  done += rd.n; r++; if (rd.n === 0 || rd.halted) break;
}
console.log(`steps ${done} draft ${(done / td / 1e3).toFixed(2)}M/s verify ${(done / tv / 1e3).toFixed(2)}M/s`);
