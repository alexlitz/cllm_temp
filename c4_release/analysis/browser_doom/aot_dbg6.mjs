// Hand-build a minimal module: trampoline+1 chunk with 1 block that just does a JSR-like store, to isolate.
import { readFileSync } from "node:fs";
// Instead: test the REAL module but call chunk 0 directly? chunk fns not exported.
// Test: does run(2n) advance? (2 cycles: op0 JSR then main ENT)
const wasm = new Uint8Array(readFileSync("./web/browser_doom_aot.wasm"));
const meta = JSON.parse(readFileSync("./web/browser_doom_aot.meta.json","utf8"));
const memory = new WebAssembly.Memory({ initial: meta.total_pages, maximum: meta.total_pages });
const { instance } = await WebAssembly.instantiate(wasm, { env: { memory, syscall:()=>{}, malc:()=>{} } });
const e = instance.exports;
e.gSP.value = meta.stack_top; e.gBP.value = meta.stack_top;
// Try run with budget 0 (should immediately return since cyc>=0)
try { const r=e.run(0n); console.log("run(0) ret", Number(r), "cyc", Number(e.gCYC.value)); }catch(x){console.log("run(0) TRAP",x.message);}
