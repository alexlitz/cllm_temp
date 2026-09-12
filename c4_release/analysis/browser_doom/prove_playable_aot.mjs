// prove_playable_aot.mjs -- HEADLESS playability proof for the AOT engine in
// web/fly.html: drives a LIVE key sequence through the exact path the page
// uses (feedRecord + runToNextFrameAligned) and proves:
//   * first frame byte-exact (SHA 615cc11b) vs c4vm32.py,
//   * the key sequence DRIVES the view (idle frames -> distinct frames),
//   * distinct turn-right vs turn-left frames (the view actually turns).
//
//   node prove_playable_aot.mjs
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { C4DoomAOT } from "./web/aot.js";

const vm = await C4DoomAOT.load(
  new Uint8Array(readFileSync("./web/browser_doom_aot.wasm")),
  JSON.parse(readFileSync("./web/browser_doom_aot.meta.json", "utf8")),
  new Uint8Array(readFileSync("./web/doom1.wad")));
const sha = (fb) => createHash("sha256").update(Buffer.from(fb.buffer, fb.byteOffset, fb.length)).digest("hex");

// LIVE keys (same as fly.html KEYMAP): hold RIGHT 4 tics, release, idle,
// hold LEFT 3 tics, release, hold UP 3 tics + FIRE 1 tic.
const RIGHT = 0xae, LEFT = 0xac, UP = 0xad, FIRE = 0x80 + 0x1d;
const SCRIPT = {
  8:  [[0, RIGHT]], 9: [], 10: [], 11: [],
  12: [[1, RIGHT]],
  14: [[0, LEFT]], 15: [], 16: [],
  17: [[1, LEFT]],
  18: [[0, UP]], 19: [], 20: [[0, FIRE]],
  21: [[1, UP], [1, FIRE]],
};

const shas = [];
for (let f = 0; f < 26; f++) {
  for (const [ty, code] of (SCRIPT[f] || [])) vm.feedRecord(ty, code);
  vm.feedSentinel();
  const fb = vm.runToNextFrameAligned();
  if (!fb) { console.log(`(no frame ${f})`); break; }
  shas.push(sha(fb));
}
const first = shas[0];
const idle = shas[7];
const distinct = shas.filter((s, i) => i >= 8 && s !== idle).length;
const uniq = new Set(shas).size;
const right = shas[11], left = shas[16];
console.log(`first-frame SHA : ${first}`);
console.log(`  byte-exact 615cc11b : ${first.startsWith("615cc11b") ? "YES" : "NO"}`);
console.log(`idle (frame 7)  : ${idle.slice(0, 16)}`);
console.log(`frames driven distinct from idle (frame >=8): ${distinct} / 18`);
console.log(`total distinct frame SHAs: ${uniq} / 26`);
console.log(`turn-right frame 11 != turn-left frame 16 : ${right !== left ? "YES" : "NO"}`);
console.log(distinct >= 6 && right !== left && first.startsWith("615cc11b")
  ? "PLAYABLE: live keys drive the AOT view (byte-exact first frame)." : "WEAK");
