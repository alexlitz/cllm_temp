// Gate: the JS translation (web/program.js) == the Python translation, by sha256.
import { readFileSync, writeFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { loadC4img, translate, translationBytes } from "../web/program.js";
const here = new URL("..", import.meta.url).pathname;
const ref = JSON.parse(readFileSync(here + "results/translation_reference.json"));
const sha = (b) => createHash("sha256").update(b).digest("hex");
const out = {};
let ok = true;
for (const [name, file, signed] of [["title", "web/doom_title.c4img", false],
                                     ["e1m1", "../browser_webgpu/web/doom_interactive_level32.c4img", true]]) {
  const bytes = readFileSync(here + file);
  const img = loadC4img(bytes);
  const t = translate(img, signed);
  const r = { c4img_sha256: sha(bytes), translated: t.n, translated_sha256: sha(translationBytes(t)) };
  r.equal = r.c4img_sha256 === ref[name].c4img_sha256 && r.translated === ref[name].translated &&
            r.translated_sha256 === ref[name].translated_sha256;
  ok = ok && r.equal;
  out[name] = r;
}
out.verdict = ok ? "PASS" : "FAIL";
console.log(JSON.stringify(out, null, 1));
writeFileSync(here + "results/gate_translation.json", JSON.stringify(out, null, 1));
process.exit(ok ? 0 : 1);
