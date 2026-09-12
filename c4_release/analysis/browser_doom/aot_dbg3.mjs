import { readFileSync } from "node:fs";
const meta = JSON.parse(readFileSync("./web/browser_doom_aot_dbg.meta.json","utf8"));
console.log("total_pages", meta.total_pages, "=", meta.total_pages*65536, "bytes");
console.log("stack_top", meta.stack_top, "mem_size", meta.mem_size, "map_base", meta.map_base);
const memory = new WebAssembly.Memory({ initial: meta.total_pages, maximum: meta.total_pages });
console.log("actual buffer bytes:", memory.buffer.byteLength);
// try a store at stack_top-8
const dv=new DataView(memory.buffer);
try{ dv.setUint32(meta.stack_top-8, 42, true); console.log("store at stack_top-8 OK"); }catch(e){console.log("store fail",e.message);}
