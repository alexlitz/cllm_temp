// Negative controls in node: each tampered draft must be REJECTED, at a prefix no later
// than the tampered step, by the predicted check.  (The browser runs the same tampers via
// ?tamper=... -- gates/headless_gate.py.)
import { execFileSync } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
const here = new URL("..", import.meta.url).pathname;
const cases = [
  ["title", "boot@0", 2000000, "C0_boot"],
  ["title", "reg@1234567", 3000000, "C1_step_regs"],
  ["title", "mem@1500000", 3000000, "C3_seam_mem"],
  ["title", "memnew@1500000", 3000000, "C3_seam_mem"],
  ["title", "out@100", 3000000, "C3_seam_io"],
  ["e1m1", "inbyte@20000", 3000000, "C3_seam_io"],
  ["e1m1", "reg@2500000", 3000000, "C1_step_regs"],
];
const out = [];
let ok = true;
for (const [mode, tamper, steps, expect] of cases) {
  const j = here + `results/tamper_wasm_${mode}_${tamper.replace("@", "_")}.json`;
  execFileSync("node", [here + "gates/run_node.mjs", "--mode", mode, "--workers", "3", "--steps", String(steps),
    "--tamper", tamper, "--quiet", "--json", j], { stdio: "ignore" });
  const r = JSON.parse(readFileSync(j));
  const at = Number(tamper.split("@")[1]);
  // accepted prefix: for C1 no later than the tampered step; for a seam check no later than
  // the end of the segment holding the tampered claim (its steps' registers are honest)
  const limit = expect.startsWith("C3") ? at - (at % r.K) + r.K : at;
  const pass = !r.allAccepted && !!r.rejected && r.rejected.check === expect && r.acceptedSteps <= limit;
  ok = ok && pass;
  out.push({ mode, tamper, expect, rejected: r.rejected, acceptedSteps: r.acceptedSteps, limit, pass });
  console.log(mode, tamper, "->", r.rejected && r.rejected.check, "accepted", r.acceptedSteps, pass ? "PASS" : "FAIL");
}
writeFileSync(here + "results/tamper_node_wasm.json", JSON.stringify({ verdict: ok ? "PASS" : "FAIL", cases: out }, null, 1));
console.log(ok ? "PASS" : "FAIL");
process.exit(ok ? 0 : 1);
