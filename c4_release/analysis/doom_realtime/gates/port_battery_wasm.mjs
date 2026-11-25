// The port battery on the WebAssembly build (doom_rt.wasm), same cases as the native one.
// *[draft -- AI-written, pending review]*
import { readFileSync, writeFileSync } from "node:fs";
import { E, put, free, outBytes } from "../web/rt_wasm.js";
const here = new URL("..", import.meta.url).pathname;
const rd = (f) => readFileSync(here + "../web_canonical/results/port_battery_" + f + ".f64");
const [i, w, o] = ["in", "words", "out"].map((f) => put(new Uint8Array(rd(f))));
const v = E.battery_run(i[0], i[1] / 8, w[0], w[1] / 8, o[0], o[1] / 8);
const j = new TextDecoder().decode(outBytes());
console.log(j);
writeFileSync(here + "results/gate_port_battery_wasm.json", j);
process.exit(v ? 0 : 1);
