// rt_wasm.js -- loads doom_rt.wasm (the Rust port of fp64_step.js + verifier.js + doom_io.js
// + draft.js, crate analysis/doom_realtime) once per worker / process, and the wire format
// shared by verifier.js and draft_wasm.js.  *[draft -- AI-written, pending review]*
const url = new URL("./doom_rt.wasm", import.meta.url);
let bytes;
if (url.protocol === "file:") {
  const fs = await import("node:fs");
  bytes = fs.readFileSync(url);
} else {
  const r = await fetch(url);
  if (!r.ok) throw new Error("fetch doom_rt.wasm: " + r.status);
  bytes = new Uint8Array(await r.arrayBuffer());
}
const mod = await WebAssembly.compile(bytes);
const inst = await WebAssembly.instantiate(mod, {});
export const E = inst.exports;
const enc = new TextEncoder(), dec = new TextDecoder();

export const mem8 = () => new Uint8Array(E.memory.buffer);
// copy a typed array (any element type) into fresh wasm memory; returns [ptr, byteLength]
export function put(ta) {
  const u8 = ta instanceof Uint8Array ? ta : new Uint8Array(ta.buffer, ta.byteOffset, ta.byteLength);
  const p = E.rt_alloc(u8.length);
  mem8().set(u8, p);
  return [p, u8.length];
}
export function free(pn) { E.rt_free(pn[0], pn[1]); }
export function outBytes() { const p = E.rt_out_ptr(), n = E.rt_out_len(); return mem8().slice(p, p + n); }
// a view (no copy) of OUT: valid until the next call into the module
export function outView() { const p = E.rt_out_ptr(), n = E.rt_out_len(); return new Uint8Array(E.memory.buffer, p, n); }
export function errString() { const p = E.rt_err_ptr(), n = E.rt_err_len(); return dec.decode(mem8().slice(p, p + n)); }

// --- files registry (one per worker) ---
const fileHandles = new WeakMap();
export function filesHandle(files) {
  let h = fileHandles.get(files);
  if (h !== undefined) return h;
  h = E.files_new();
  for (const [name, data] of files) {
    const a = put(enc.encode(name)), b = put(data instanceof Uint8Array ? data : new Uint8Array(data));
    E.files_add(h, a[0], a[1], b[0], b[1]);
    free(a); free(b);
  }
  fileHandles.set(files, h);
  return h;
}
export function progArgs(prog, img) {
  const ops = put(prog.ops instanceof Int32Array ? prog.ops : Int32Array.from(prog.ops));
  const imms = put(prog.imms instanceof Float64Array ? prog.imms : Float64Array.from(prog.imms));
  const data = put(img.data instanceof Uint8Array ? img.data : new Uint8Array(img.data));
  return { ops, imms, data };
}
export const interMode = (x) => (x === "keys" ? 2 : x ? 1 : 0);

// --- round wire format (see src/wasm.rs) ---
// writes straight into a region of wasm memory [p, p+n) (no wasm call may happen meanwhile)
class W {
  constructor(p, n) { this.b = E.memory.buffer; this.p = p; this.dv = new DataView(this.b, p, n); this.u8 = new Uint8Array(this.b, p, n); this.i = 0; }
  f64(x) { this.dv.setFloat64(this.i, x, true); this.i += 8; }
  u32(x) { this.dv.setUint32(this.i, x >>> 0, true); this.i += 4; }
  arr32(ta) { this.u32(ta.length); this.u8.set(new Uint8Array(ta.buffer, ta.byteOffset, 4 * ta.length), this.i); this.i += 4 * ta.length; }
  bytes(u8) { this.u32(u8.length); this.u8.set(u8, this.i); this.i += (u8.length + 3) & ~3; }
}
const isInt = Number.isInteger;
const okArr = (a, lo, hi) => { for (let k = 0; k < a.length; k++) { const x = a[k]; if (!isInt(x) || x < lo || x > hi) return false; } return true; };
// typed copy of an integer array; null if not representable exactly (the round is then rejected)
function typed(a, T, lo, hi) {
  if (a instanceof T) return a;
  if (!a || typeof a.length !== "number" || !okArr(a, lo, hi)) return null;
  return T.from(a);
}
// encodes the round into freshly allocated wasm memory; returns [ptr, size] (free() it), or
// null if the message cannot be represented (=> C7_shape)
export function encodeRound(m) {
  if (!m || !Array.isArray(m.segExt) || !Array.isArray(m.outs) || typeof m.ext0 !== "string" || typeof m.endExt !== "string") return null;
  if (!m.start || m.start.length !== 4 || !isInt(m.n)) return null;
  const states = typed(m.states, Uint32Array, 0, 4294967295);
  const segLen = typed(m.segLen, Int32Array, -2147483648, 2147483647);
  const dOff = typed(m.dOff, Int32Array, -2147483648, 2147483647);
  const dAddr = typed(m.dAddr, Uint32Array, 0, 4294967295);
  const dVal = typed(m.dVal, Uint8Array, 0, 255);
  if (!states || !segLen || !dOff || !dAddr || !dVal) return null;
  const outs = [];
  for (const o of m.outs) { const t = typed(o, Uint8Array, 0, 255); if (!t) return null; outs.push(t); }
  const exts = [];
  for (const s of m.segExt) { if (typeof s !== "string") return null; exts.push(enc.encode(s)); }
  const e0 = enc.encode(m.ext0), e1 = enc.encode(m.endExt);
  let size = 48 + 4 * 5 + 4 * (states.length + segLen.length + dOff.length + dAddr.length) + ((dVal.length + 3) & ~3) + 8 + 8;
  for (const o of outs) size += 4 + ((o.length + 3) & ~3);
  for (const s of exts) size += 4 + ((s.length + 3) & ~3);
  size += ((e0.length + 3) & ~3) + ((e1.length + 3) & ~3);
  const p = E.rt_alloc(size);
  const w = new W(p, size);
  for (let k = 0; k < 4; k++) w.f64(Number(m.start[k]));
  w.f64(m.n); w.u32(m.halted ? 1 : 0); w.u32(m.needInput === null || m.needInput === undefined ? 0 : m.needInput + 1);
  w.arr32(states); w.arr32(segLen); w.arr32(dOff); w.arr32(dAddr); w.bytes(dVal);
  w.u32(outs.length); for (const o of outs) w.bytes(o);
  w.u32(exts.length); for (const s of exts) w.bytes(s);
  w.bytes(e0); w.bytes(e1);
  return [p, size];
}
class R {
  constructor(u8) { this.u8 = u8; this.dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength); this.i = 0; }
  f64() { const x = this.dv.getFloat64(this.i, true); this.i += 8; return x; }
  u32() { const x = this.dv.getUint32(this.i, true); this.i += 4; return x; }
  arr32(T) { const n = this.u32(); const t = new T(n); new Uint8Array(t.buffer).set(this.u8.subarray(this.i, this.i + 4 * n)); this.i += 4 * n; return t; }
  bytes() { const n = this.u32(); const t = this.u8.slice(this.i, this.i + n); this.i += (n + 3) & ~3; return t; }
  str() { return dec.decode(this.bytes()); }
  // [u32 cnt][u32 ptr]: a word array still in wasm memory (draft_run output), copied once
  ref32(T, pool) {
    const n = this.u32(), p = this.u32();
    // a recycled buffer if one is large enough (fresh 4 MB buffers cost page faults)
    let buf = null;
    if (pool) for (let k = 0; k < pool.length; k++) if (pool[k].byteLength >= 4 * n) { buf = pool.splice(k, 1)[0]; break; }
    const t = buf ? new T(buf, 0, n) : new T(n);
    t.set(new T(E.memory.buffer, p, n));
    return t;
  }
}
export function decodeRound(u8, byRef = false, pool = null) {
  const r = new R(u8);
  const start = [r.f64(), r.f64(), r.f64(), r.f64()];
  const n = r.f64(), halted = r.u32() !== 0, ni = r.u32();
  const states = byRef ? r.ref32(Uint32Array, pool) : r.arr32(Uint32Array);
  const segLen = r.arr32(Int32Array), dOff = r.arr32(Int32Array);
  const dAddr = byRef ? r.ref32(Uint32Array) : r.arr32(Uint32Array);
  const dVal = r.bytes();
  const no = r.u32(); const outs = []; for (let k = 0; k < no; k++) outs.push(r.bytes());
  const ns = r.u32(); const segExt = []; for (let k = 0; k < ns; k++) segExt.push(r.str());
  const ext0 = r.str(), endExt = r.str();
  return { start, ext0, states, segLen, segExt, outs, dAddr, dVal, dOff, endExt, halted, needInput: ni === 0 ? null : ni - 1, n };
}
export function decodeRes(u8) {
  const r = new R(u8);
  const res = { prefix: r.f64(), n: r.f64(), why: null, ioSteps: r.f64(), haltVerified: r.u32() !== 0, stdout: [] };
  if (r.u32()) { const seg = r.u32(), step = r.f64(), check = r.str(); res.why = { check, seg, step }; }
  const nc = r.u32();
  for (let k = 0; k < nc; k++) res.stdout.push(r.bytes());
  return res;
}
export { enc };
