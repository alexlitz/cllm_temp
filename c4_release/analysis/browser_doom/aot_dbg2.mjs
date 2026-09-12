import { readFileSync } from "node:fs";
import { C4DoomAOT } from "./web/aot.js";
const wasm = new Uint8Array(readFileSync("./web/browser_doom_aot_dbg.wasm"));
const meta = JSON.parse(readFileSync("./web/browser_doom_aot_dbg.meta.json","utf8"));
const wad = new Uint8Array(readFileSync("./web/doom1.wad"));
const vm = await C4DoomAOT.load(wasm, meta, wad);
try {
  vm.e.run(BigInt(2000));
  console.log("no trap; cyc=", Number(vm.e.gCYC.value), "pc=", vm.e.gPC.value>>>0, "halt=", vm.e.gHALT.value);
} catch(err){
  console.log("TRAP:", err.message, "last op idx(pc/8)=", (vm.e.gPC.value>>>0)/8, "pc=", vm.e.gPC.value>>>0, "sp=", vm.e.gSP.value>>>0, "ax=", vm.e.gAX.value>>>0, "blk=", vm.e.gBLK.value, "cyc=", Number(vm.e.gCYC.value));
}
