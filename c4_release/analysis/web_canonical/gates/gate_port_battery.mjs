// Differential battery, part 2 (JS side): the JS port of the llmvm-fp64 step
// (web/fp64_step.js: stepAll = literal all-candidate one-hot commit, stepSel = selected
// candidate only) on the same N cases as the package run in gates/port_battery.py.
// Every output (PC, AX, SP, BP, the write's address / value / active / byte flag, halt)
// must be bit-identical (===) to the package's.
import { readFileSync, writeFileSync } from "node:fs";
import { Fp64Lane, divmodCandidates } from "../web/fp64_step.js";
const here = new URL("..", import.meta.url).pathname;
const rd = (f) => { const b = readFileSync(here + "results/port_battery_" + f + ".f64"); return new Float64Array(b.buffer, b.byteOffset, b.byteLength / 8); };
const inp = rd("in"), words = rd("words"), out = rd("out");
const N = inp.length / 6;
const ops = new Int32Array(N), imms = new Float64Array(N);
for (let b = 0; b < N; b++) { ops[b] = inp[6 * b]; imms[b] = inp[6 * b + 1]; }
const prog = { ops, imms, n: N };
const T32 = 4294967296;
function run(mode) {
  let bad = 0, firstBad = null;
  const perOp = new Map();
  for (let b = 0; b < N; b++) {
    const m = new Map();
    for (let j = 0; j < 4; j++) { const a = words[8 * b + 2 * j]; if (a >= 0) m.set(a, words[8 * b + 2 * j + 1]); }
    let wrote = null;
    const mem = {
      read(q) { const a = (Math.round(q) % T32 + T32) % T32; return m.has(a) ? m.get(a) : 0; },
      write(a, v, isByte) { wrote = [a, v, isByte ? 1 : 0]; },
    };
    // rhe for the read address: Python uses round-half-even then & MASK
    mem.read = (q) => { const f = Math.floor(q), d = q - f; let r = d < 0.5 ? f : d > 0.5 ? f + 1 : (f % 2 === 0 ? f : f + 1); r = r - T32 * Math.floor(r / T32); return m.has(r) ? m.get(r) : 0; };
    const lane = new Fp64Lane(prog, mem);
    lane.PC = inp[6 * b + 2]; lane.AX = inp[6 * b + 3]; lane.SP = inp[6 * b + 4]; lane.BP = inp[6 * b + 5];
    if (mode === "all") lane.stepAll(); else lane.stepSel();
    const o = out.subarray(9 * b, 9 * b + 9);
    let ok = lane.PC === o[0] && lane.AX === o[1] && lane.SP === o[2] && lane.BP === o[3] &&
      (lane.halted ? 1 : 0) === o[8];
    const pyWrote = o[6] > 0.5;
    if (pyWrote !== (wrote !== null)) ok = false;
    else if (pyWrote) ok = ok && wrote[0] === o[4] && wrote[1] === o[5] && wrote[2] === o[7];
    const op = ops[b];
    const e = perOp.get(op) || [0, 0]; e[0]++; if (!ok) e[1]++; perOp.set(op, e);
    if (!ok) { bad++; if (!firstBad) firstBad = { case: b, op, js: [lane.PC, lane.AX, lane.SP, lane.BP, wrote], py: Array.from(o) }; }
  }
  return { cases: N, mismatches: bad, firstBad, perOp: Object.fromEntries([...perOp].sort((a, b) => a[0] - b[0])) };
}
const rAll = run("all"), rSel = run("sel");
// DIV/MOD cell vs exact integer division, random + edge operands (JS Math.log/exp)
let dmBad = 0, dmN = 0;
const edges = [0, 1, 2, 3, 7, 10, 255, 256, 65535, 65536, 2 ** 31 - 1, 2 ** 31, 2 ** 32 - 1, 2 ** 32 - 2, 46341, 3037000499 % T32];
let seed = 12345;
const rnd = () => { seed = (Math.imul(seed, 1103515245) + 12345) >>> 0; const hi = seed; seed = (Math.imul(seed, 1103515245) + 12345) >>> 0; return (hi * 65536 + (seed >>> 16)) % T32; };
const check = (a, b) => {
  dmN++;
  const [q, r] = divmodCandidates(a, b);
  const eq = b === 0 ? (q === 0 && r === 0) : (q === Math.floor(a / b) && r === a % b);
  if (!eq) dmBad++;
};
for (const a of edges) for (const b of edges) check(a, b);
for (let b = 1; b <= 4096; b++) { check(T32 - 1, b); check(T32 - b, b); check(b * 977 % T32, b); }
for (let k = 0; k < 32; k++) for (let j = 0; j < 64; j++) { check(rnd(), 2 ** k); check(2 ** k * (j + 1) % T32, 2 ** k); }
for (let i = 0; i < 2000000; i++) { const a = rnd(), b = i % 3 === 0 ? (rnd() % 65536) : rnd(); check(a, b); }
const verdict = rAll.mismatches === 0 && rSel.mismatches === 0 && dmBad === 0 ? "PASS" : "FAIL";
const res = { what: "JS port of the llmvm-fp64 step vs the package's CleverVM.step (Fp64WholeFullISAVM) on random single-step cases; DIV/MOD cell vs exact division",
  stepAll: rAll, stepSel: rSel, divmod: { cases: dmN, mismatches: dmBad }, verdict, node: process.version };
console.log(JSON.stringify({ verdict, stepAll: rAll.mismatches, stepSel: rSel.mismatches, cases: N, divmod: res.divmod, firstBad: rAll.firstBad || rSel.firstBad }, null, 1));
writeFileSync(here + "results/gate_port_battery.json", JSON.stringify(res, null, 1));
process.exit(verdict === "PASS" ? 0 : 1);
