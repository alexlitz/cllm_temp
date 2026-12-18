// Dump the program the PAGE translates (web/program.js translate, signed for E1M1) in
// doom_rt --dump-prog format (u32 n; n x (i32 op, u32 imm)), for aot/gen_mirror.py.
//   node gates/dump_prog_js.mjs IMG.c4img OUT.bin [--unsigned]
// *[draft -- AI-written, pending review]*
import { readFileSync, writeFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { loadC4img, translate } from "../web/program.js";
const [imgPath, out] = process.argv.slice(2);
const t = translate(loadC4img(new Uint8Array(readFileSync(imgPath))), !process.argv.includes("--unsigned"));
const b = Buffer.alloc(4 + 8 * t.n);
b.writeUInt32LE(t.n, 0);
for (let i = 0; i < t.n; i++) { b.writeInt32LE(t.ops[i], 4 + 8 * i); b.writeUInt32LE(t.imms[i] >>> 0, 8 + 8 * i); }
writeFileSync(out, b);
console.log(`${t.n} instructions -> ${out} sha256 ${createHash("sha256").update(b).digest("hex")}`);
