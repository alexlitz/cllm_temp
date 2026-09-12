import { readFileSync } from "node:fs";
import { C4DoomAOT } from "./web/aot.js";
const wasm = new Uint8Array(readFileSync("./web/browser_doom_aot.wasm"));
const meta = JSON.parse(readFileSync("./web/browser_doom_aot.meta.json","utf8"));
const wad = new Uint8Array(readFileSync("./web/doom1.wad"));
const vm = await C4DoomAOT.load(wasm, meta, wad);
// run in tiny slices and print state each time; catch trap
let prev={blk:0,cyc:0,sp:0};
for (let s=0;s<100;s++){
  try {
    const before={blk:vm.e.gBLK.value, cyc:Number(vm.e.gCYC.value), sp:vm.e.gSP.value>>>0, ax:vm.e.gAX.value>>>0, pc:vm.e.gPC.value>>>0};
    vm.e.run(BigInt(before.cyc + 1000));
    const after={blk:vm.e.gBLK.value, cyc:Number(vm.e.gCYC.value), sp:vm.e.gSP.value>>>0, ax:vm.e.gAX.value>>>0, pc:vm.e.gPC.value>>>0};
    console.log(`slice ${s}: cyc ${before.cyc}->${after.cyc} blk ${before.blk}->${after.blk} sp=${after.sp} ax=${after.ax} pc=${after.pc} halt=${vm.e.gHALT.value} stdout=${vm.stdoutLen}`);
    if (after.cyc===before.cyc && vm.e.gHALT.value===0){ console.log("STALL"); break; }
    if (vm.e.gHALT.value) { console.log("HALT exit="+vm.e.gEXIT.value); break; }
  } catch(err){
    console.log(`TRAP at slice ${s}: ${err.message}`);
    console.log(`  last spilled: blk=${vm.e.gBLK.value} cyc=${Number(vm.e.gCYC.value)} sp=${vm.e.gSP.value>>>0} ax=${vm.e.gAX.value>>>0} pc=${vm.e.gPC.value>>>0}`);
    break;
  }
}
