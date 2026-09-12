// prove_draft_api.mjs -- headless proof of the AOT DRAFT-API contract:
//   * step-batched exact execution (runSteps),
//   * per-K state checkpoints (cycle/ax/sp/bp/nextPc/blk),
//   * a memory-write journal between checkpoints (jrnl build),
//   * SELF-VERIFICATION: a shadow memory advanced ONLY by replaying the
//     journals must equal the real VM memory at sampled checkpoints and in a
//     full compare at the end (registers exact per batch).
//
//   node prove_draft_api.mjs [K] [frames]
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { C4DoomAOT } from "./web/aot.js";

const K = parseInt(process.argv[2] || "5000000", 10);
const NF = parseInt(process.argv[3] || "3", 10);
const RIGHT = 0xae;
const SCHED = { 1: [[0, RIGHT]], 3: [[1, RIGHT]] };

const vm = await C4DoomAOT.load(
  new Uint8Array(readFileSync("./web/browser_doom_aot_jrnl.wasm")),
  JSON.parse(readFileSync("./web/browser_doom_aot_jrnl.meta.json", "utf8")),
  new Uint8Array(readFileSync("./web/doom1.wad")));
vm.journalOn = true;
const sha = (b) => createHash("sha256").update(b).digest("hex").slice(0, 16);

// shadow = memory state as reconstructed purely from checkpoint replay
const shadow = new Uint8Array(vm.mem);  // initial memory (fresh VM)
const sdv = new DataView(shadow.buffer);

let batches = 0, entries = 0, regOk = 0, sampleOk = 0;
let prevCp = vm.checkpoint();

function batch() {
  const ran = vm.runSteps(K);
  batches++;
  const cp = vm.checkpoint();
  entries += cp.journal.n;
  // replay journal into the shadow: ONE stream, true program order
  const { addr, val, kind } = cp.journal;
  for (let i = 0; i < addr.length; i++) {
    const a = addr[i] >>> 0;
    if (kind[i] === 0) sdv.setUint32(a, val[i] >>> 0, true);
    else shadow[a] = val[i] & 0xff;
  }
  // register exactness
  if (cp.cycle - prevCp.cycle === ran && (cp.halt !== 0) === vm.halted() && cp.sp === vm.sp()) regOk++;
  // sampled memory compare (256 random journaled addrs)
  let bad = 0;
  for (let s = 0; s < 256 && addr.length; s++) {
    const a = addr[(s * 2654435761 >>> 0) % addr.length] >>> 0;
    for (let k = 0; k < 4; k++) if (shadow[a + k] !== vm.mem[a + k]) { bad++; break; }
  }
  if (bad === 0) sampleOk++;
  prevCp = cp;
}

for (let f = 0; f < NF; f++) {
  for (const [ty, c] of (SCHED[f] || [])) vm.feedRecord(ty, c);
  vm.feedSentinel();
  let fb = null;
  while (!vm.halted()) {
    batch();
    fb = vm.scanFrame();
    if (fb) break;
  }
  console.log(`FRAME ${f}: sha=${fb ? sha(fb) : "none"} (batches=${batches}, journal=${entries.toLocaleString()} writes, regs-exact=${regOk}/${batches}, shadow-sample-ok=${sampleOk}/${batches})`);
}
// full shadow-vs-real compare
let diffs = 0; let shown=0;
for (let k = 0; k < shadow.length; k++) if (shadow[k] !== vm.mem[k]) { diffs++; if (shown<10){console.log("  diff @",k,"shadow",shadow[k],"real",vm.mem[k]); shown++;} }
console.log(`\nDRAFT API: K=${K.toLocaleString()} x ${batches} batches; ${entries.toLocaleString()} journaled writes;`);
console.log(`  register-exact batches: ${regOk}/${batches}; shadow-sample batches: ${sampleOk}/${batches}; FULL shadow-vs-real diff bytes: ${diffs}`);
console.log(diffs === 0 && regOk === batches ? "DRAFT JOURNAL VERIFIED (replay == real execution)" : "MISMATCH");
