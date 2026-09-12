// aligned_interp.mjs -- interpreter alone, 5M-ALIGNED slices from cycle 0,
// feed input only after the previous frame is detected -- exactly like
// run_reference in build_interactive_image.py.
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { C4Doom } from "./web/c4vm.js";

const vm = await C4Doom.load(new Uint8Array(readFileSync("./web/browser_doom.wasm")));
vm.init(new Uint8Array(readFileSync("./doom_interactive_level32.c4img")),
        new Uint8Array(readFileSync("./web/doom1.wad")));
const w = vm.w;
const sha = (fb) => createHash("sha256").update(Buffer.from(fb.buffer, fb.byteOffset, fb.length)).digest("hex");

const RIGHT = 0xae, LEFT = 0xac, UP = 0xad, FIRE = 157;
const SCHED = { 8: [[0, RIGHT]], 12: [[1, RIGHT]], 13: [[0, UP]], 17: [[1, UP]],
                18: [[0, LEFT]], 21: [[1, LEFT]], 22: [[0, FIRE]], 23: [[1, FIRE]] };
const NF = parseInt(process.argv[2] || "12", 10);

for (let f = 0; f < NF; f++) {
  for (const [ty, c] of (SCHED[f] || [])) vm.feedRecord(ty, c);
  vm.feedSentinel();
  let got = null;
  while (!w.bd_halted() && w.bd_cycle() < 4_000_000_000n) {
    // run to next 5M-aligned boundary, exactly
    const target = (BigInt(Math.floor(Number(w.bd_cycle()) / 5_000_000)) + 1n) * 5_000_000n;
    const ran = w.bd_step(target - w.bd_cycle());
    if (Number(w.bd_cycle()) !== Number(target)) console.log(`  NOTE overshoot: cycle=${w.bd_cycle()} target=${target}`);
    got = vm.scanFrame();
    if (got) break;
  }
  if (!got) { console.log(`(no frame ${f})`); break; }
  console.log(`FRAME ${String(f).padStart(2)} cycle=${w.bd_cycle()} sha=${sha(got).slice(0, 16)}`);
}
