import { readFileSync } from "node:fs";
const wasm = new Uint8Array(readFileSync("./web/browser_doom_aot.wasm"));
const meta = JSON.parse(readFileSync("./web/browser_doom_aot.meta.json","utf8"));
const memory = new WebAssembly.Memory({ initial: meta.total_pages, maximum: meta.total_pages });
const { instance } = await WebAssembly.instantiate(wasm, { env: { memory, syscall:()=>{}, malc:()=>{} } });
const e = instance.exports;
const mem = new Uint8Array(memory.buffer);
// check data segment landed at data_base
let nz=0; for(let k=0;k<meta.n_code*0+35280;k++) if(mem[meta.data_base+k]) nz++;
console.log("nonzero data bytes at data_base:", nz, "of 35280");
// check blockmap landed at map_base: blockmap[1] should be block idx of op 1
const dv=new DataView(memory.buffer);
console.log("blockmap[op0]=",dv.getInt32(meta.map_base+0*4,true), "blockmap[op1]=",dv.getInt32(meta.map_base+1*4,true), "blockmap[op572851]=",dv.getInt32(meta.map_base+572851*4,true));
