// compare_aot_interp.mjs -- co-run AOT vs the (byte-exact proven) interpreter
// WASM on identical scripted input; after each slice compare pc/sp/bp/ax/halt
// and stdout bytes; bisect to the first divergent step.
//
//   node compare_aot_interp.mjs [sliceCycles]
import { readFileSync } from "node:fs";
import { C4DoomAOT } from "./web/aot.js";
import { C4Doom } from "./web/c4vm.js";

const SLICE = parseInt(process.argv[2] || "10000", 10);
import { createHash } from "node:crypto";
const shahex = (b) => b ? createHash("sha256").update(b).digest("hex").slice(0, 16) : "null";

const interp = await C4Doom.load(
  new Uint8Array(readFileSync("./web/browser_doom.wasm")));
interp.init(new Uint8Array(readFileSync("./web/doom_interactive_level32.c4img")),
            new Uint8Array(readFileSync("./web/doom1.wad")));

const aot = await C4DoomAOT.load(
  new Uint8Array(readFileSync("./web/browser_doom_aot.wasm")),
  JSON.parse(readFileSync("./web/browser_doom_aot.meta.json", "utf8")),
  new Uint8Array(readFileSync("./web/doom1.wad")));

const w = interp.w;
const interpState = () => [Number(w.bd_pc()), Number(w.bd_sp()) >>> 0, Number(w.bd_bp()) >>> 0,
                           Number(w.bd_ax()) | 0, w.bd_halted(), interp.stdoutLen === undefined ? 0 : 0];
// stdout length
function interpStdout() {
  const p = w.bd_stdout_ptr(), l = w.bd_stdout_len();
  return new Uint8Array(w.memory.buffer, p, l);
}

const RIGHT = 0xae, LEFT = 0xac, UP = 0xad, FIRE = 157;
const sched = {
  8: [[0, RIGHT]], 12: [[1, RIGHT]],
  13: [[0, UP]], 17: [[1, UP]],
  18: [[0, LEFT]], 21: [[1, LEFT]],
  22: [[0, FIRE]], 23: [[1, FIRE]],
};

let frame = 0;
function feedOne() {
  if (sched[frame]) for (const [ty, code] of sched[frame]) { interp.feedRecord(ty, code); aot.feedRecord(ty, code); }
  interp.feedSentinel(); aot.feedSentinel();
}

function eq8(a, b) { if (a.length !== b.length) return false; for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false; return true; }

feedOne();
let cyc = 0;
const NFRAMES = 10;
outer:
for (frame = 0; frame < NFRAMES; frame++) {
  if (frame > 0) feedOne();
  // run one frame: step both, compare each slice
  for (;;) {
    const i0 = Number(w.bd_cycle());
    const a0 = aot.cycle();
    interp.step(SLICE);
    aot.step(SLICE);
    const ci0 = Number(w.bd_cycle()), ca = aot.cycle();
    if (ca > ci0) interp.step(ca - ci0);
    const ci = Number(w.bd_cycle());
    if (ci !== ca) { console.log(`CYCLE DIVERGE @ interp=${ci} aot=${ca} (frame ${frame})`); break outer; }
    const si = [Number(w.bd_pc()), Number(w.bd_sp()) >>> 0, Number(w.bd_bp()) >>> 0, Number(w.bd_ax()) | 0, w.bd_halted()];
    const sa = [aot.e.gPC.value >>> 0, aot.sp(), aot.e.gBP.value >>> 0, aot.ax(), aot.halted() ? 1 : 0];
    if (si[1] !== sa[1] || si[2] !== sa[2] || si[3] !== sa[3] || si[4] !== sa[4]) {
      console.log(`REG DIVERGE @cyc=${ci} frame=${frame} interp(pc,sp,bp,ax,halt)=${si} aot(pc,sp,bp,ax,halt)=${sa}`);
      break outer;
    }
    if (!eq8(interpStdout(), Uint8Array.from(aot.stdout))) {
      console.log(`STDOUT DIVERGE @cyc=${ci} frame=${frame} ilen=${interpStdout().length} alen=${aot.stdoutLen}`);
      // find first differing byte
      const A = interpStdout(), B = Uint8Array.from(aot.stdout);
      const n = Math.min(A.length, B.length);
      for (let k = 0; k <= n; k++) {
        if (k === n || A[k] !== B[k]) {
          console.log(`  first diff at stdout byte ${k} (of ${n}); interp=0x${(A[k]||0).toString(16)} aot=0x${(B[k]||0).toString(16)}`);
          console.log(`  interp ctx: ${Buffer.from(A.slice(Math.max(0,k-32), k+32)).toString("latin1")}`);
          console.log(`  aot    ctx: ${Buffer.from(B.slice(Math.max(0,k-32), k+32)).toString("latin1")}`);
          break;
        }
      }
      break outer;
    }
    if (w.bd_halted()) { console.log("both halted"); break outer; }
    // frame boundary: does interp have a new complete hex line? crude: check stdout newline growth
    const A = interpStdout();
    if (A.length >= 128001 * (frame + 1)) { // next frame decoded; move to next
      const fb = interp.scanFrame();
      const fb2 = aot.scanFrame();
      const h = fb ? Buffer.from(fb).toString("hex").length : 0;
      
      // cheap sha via crypto at top
      console.log(`frame ${frame}: interp sha=${shahex(fb)} aot sha=${shahex(fb2)} cyc=${ci}`);
      break;
    }
  }
}
console.log("done (or stopped)");
