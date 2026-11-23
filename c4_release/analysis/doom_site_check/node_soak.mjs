// node_soak.mjs — run the browser demo's WASM VM (browser_doom.wasm via
// c4vm.js, the same files the page loads) for many frames in node and record
// frames, VM cycle count, wasm linear-memory size and process RSS.
//   node node_soak.mjs [seconds] [mode=present|plain] [maxCycles]
import { readFileSync, writeFileSync } from "node:fs";
// DOOM_JS selects which c4vm.js to drive (default: the fixed browser_doom copy;
// "../browser_webgpu/web/c4vm.js" is the unmodified copy the WebGPU page uses).
const { C4Doom } = await import(process.env.DOOM_JS || "../browser_doom/web/c4vm.js");
const W = new URL("../browser_webgpu/web/", import.meta.url).pathname;
const secs = Number(process.argv[2] || 120);
const mode = process.argv[3] || "present";
const cap = Number(process.argv[4] || 4e9);          // the page's default cap is 4e9
const out = process.argv[5] || null;
const input = process.argv[6] || "keys";      // keys | idle
const WASM = process.env.DOOM_WASM || "../browser_doom/web/browser_doom.wasm";
const vm = await C4Doom.load(readFileSync(WASM));
vm.init(new Uint8Array(readFileSync(W + "doom_interactive_level32.c4img")),
        new Uint8Array(readFileSync(W + "doom1.wad")));
const KEYS = [0xad, 0xae, 0xac, 157, 0xaf, 32];
const t0 = Date.now();
let frames = 0, nulls = 0, next = 0, err = null;
const rows = [];
const snap = () => {
  const r = { t_s: (Date.now() - t0) / 1000, frames, cycle: vm.cycle(), halted: vm.halted(),
              wasm_mem_mib: vm.w.memory.buffer.byteLength / 1048576,
              rss_mib: process.memoryUsage().rss / 1048576,
              stdout_len: vm.w.bd_stdout_len() };
  rows.push(r); console.log(JSON.stringify(r));
};
try {
  while ((Date.now() - t0) / 1000 < secs && !vm.halted()) {
    const k = KEYS[Math.floor(frames / 40) % KEYS.length];
    if (input === "keys" && frames % 40 === 0) vm.feedRecord(0, k);
    if (input === "keys" && frames % 40 === 20) vm.feedRecord(1, k);
    vm.feedSentinel();
    const fb = mode === "present" ? vm.runToNextPresent(2000000, cap) : vm.runToNextFrame(1000000, cap);
    if (fb) frames++; else { nulls++; if (nulls > 3) break; }
    if ((Date.now() - t0) / 1000 >= next) { snap(); next += 10; }
  }
} catch (e) { err = String(e) + " | pc=" + (() => { try { return vm.w.bd_pc(); } catch (_) { return "?"; } })(); }
snap();
const res = { js: process.env.DOOM_JS || "../browser_doom/web/c4vm.js", wasm: WASM, mode, input, cycle_cap: cap, frames, null_returns: nulls, error: err, rows };
console.log(JSON.stringify({ mode, cap, frames, nulls, err, final: rows[rows.length - 1] }));
if (out) writeFileSync(out, JSON.stringify(res, null, 1));
