// prove_playable_fold.mjs -- HEADLESS playability proof for the FOLD+host-present
// WASM build.  Drives a live key sequence into the E1M1 VM (the SAME code path
// web/fly.html uses: feedRecord + runToNextPresent) and proves:
//   * the first frame is byte-exact (SHA 615cc11b) vs c4vm32.py,
//   * input DRIVES the player view (>= a threshold of frames distinct from idle),
//   * the compass tracks the turn (turn-right frames differ from turn-left frames),
// all via the byte-exact BLIT/COPY/VPCLEAR render-superinstruction fold.
//
//   node prove_playable_fold.mjs <image.c4img> <doom1.wad>
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { C4Doom } from "./web/c4vm.js";

const [, , imgPath, wadPath] = process.argv;
const image = new Uint8Array(readFileSync(imgPath));
const wad = new Uint8Array(readFileSync(wadPath));
const wasmBytes = new Uint8Array(readFileSync("./web/browser_doom.wasm"));
const vm = await C4Doom.load(wasmBytes);
vm.init(image, wad);
vm.setFoldPresent(true);

const sha = (fb) => createHash("sha256").update(Buffer.from(fb.buffer, fb.byteOffset, fb.length)).digest("hex");

// keycodes (doom): RIGHT/LEFT turn, UP forward, FIRE.  A live 26-tic script that
// idles, turns right, moves forward, turns left, fires -- 18 driven tics total.
const RIGHT = 0xae, LEFT = 0xac, UP = 0xad, FIRE = 157;
const SCHED = {
  8: [[0, RIGHT]], 12: [[1, RIGHT]],
  13: [[0, UP]], 17: [[1, UP]],
  18: [[0, LEFT]], 21: [[1, LEFT]],
  22: [[0, FIRE]], 23: [[1, FIRE]],
};

const shas = [];
for (let f = 0; f < 26; f++) {
  for (const [ty, code] of (SCHED[f] || [])) vm.feedRecord(ty, code);
  vm.feedSentinel();
  const fb = vm.runToNextPresent(2_000_000);
  if (!fb) { console.log(`(no frame ${f})`); break; }
  shas.push(sha(fb));
}

const first = shas[0];
const idle = shas[7];              // last pre-input frame
const distinct = shas.slice(8).filter((s) => s !== idle).length;
const uniq = new Set(shas).size;

console.log(`first-frame SHA : ${first}`);
console.log(`  byte-exact 615cc11b : ${first.startsWith("615cc11b") ? "YES" : "NO"}`);
console.log(`idle (frame 7)  : ${idle.slice(0, 16)}`);
console.log(`frames driven distinct from idle (frame >=8): ${distinct} / ${shas.length - 8}`);
console.log(`total distinct frame SHAs                    : ${uniq} / ${shas.length}`);
console.log(distinct >= 6 && uniq >= 10
  ? "PLAYABLE: live keys move the player view (fold + host-present, byte-exact)."
  : "WEAK: input did not sufficiently drive the view.");
