import { readFileSync } from "node:fs";
const wasm = new Uint8Array(readFileSync("./web/browser_doom_aot_dbg.wasm"));
const meta = JSON.parse(readFileSync("./web/browser_doom_aot_dbg.meta.json","utf8"));
const memory = new WebAssembly.Memory({ initial: meta.total_pages, maximum: meta.total_pages });
const { instance } = await WebAssembly.instantiate(wasm, { env: { memory, syscall:()=>{}, malc:()=>{} } });
const e = instance.exports;
console.log("exports:", Object.keys(e));
console.log("gSP before:", e.gSP.value, "type", typeof e.gSP.value);
e.gSP.value = meta.stack_top;
e.gBP.value = meta.stack_top;
console.log("gSP after set:", e.gSP.value);
// run 1 op
try { e.run(1n); console.log("ran 1: cyc", Number(e.gCYC.value), "pc", e.gPC.value>>>0, "sp", e.gSP.value>>>0, "blk", e.gBLK.value); }
catch(err){ console.log("TRAP:", err.message, "pc", e.gPC.value>>>0, "sp", e.gSP.value>>>0, "blk", e.gBLK.value, "cyc", Number(e.gCYC.value)); }
