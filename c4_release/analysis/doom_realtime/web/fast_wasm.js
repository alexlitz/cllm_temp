// fast_wasm.js -- the checkpoint-parallel UNTRUSTED draft in the browser (src/mirror.rs via
// src/wasm.rs): the FAST PASS (web/doom_fast.wasm = this crate + the compiled E1M1 mirror,
// aot/gen_mirror.py --wasm) and the EXPANDERS (web/doom_rt.wasm, the recording draft resumed
// from checkpoints).  Nothing here is trusted: the expanded rounds go to the unchanged
// verifiers, rule C0-C7.  *[draft -- AI-written, pending review]*
import { E, put, free, filesHandle, progArgs, interMode, decodeRound, outView, errString } from "./rt_wasm.js";

const enc = new TextEncoder(), dec = new TextDecoder();
export { ckptHeader } from "./ckpt.js";

// ---- doom_fast.wasm: its own instance (own memory), loaded only by the fast-pass worker ----
async function loadFast() {
  const url = new URL("./doom_fast.wasm", import.meta.url);
  let bytes;
  if (url.protocol === "file:") {
    const fs = await import("node:fs");
    bytes = fs.readFileSync(url);
  } else {
    const r = await fetch(url);
    if (!r.ok) throw new Error("fetch doom_fast.wasm: " + r.status);
    bytes = new Uint8Array(await r.arrayBuffer());
  }
  return (await WebAssembly.instantiate(await WebAssembly.compile(bytes), {})).exports;
}

function helpers(X) {
  const mem8 = () => new Uint8Array(X.memory.buffer);
  const put2 = (ta) => {
    const u8 = ta instanceof Uint8Array ? ta : new Uint8Array(ta.buffer, ta.byteOffset, ta.byteLength);
    const p = X.rt_alloc(u8.length); mem8().set(u8, p); return [p, u8.length];
  };
  const free2 = (pn) => X.rt_free(pn[0], pn[1]);
  const outCopy = () => { const p = X.rt_out_ptr(), n = X.rt_out_len(); return mem8().slice(p, p + n); };
  const err = () => { const p = X.rt_err_ptr(), n = X.rt_err_len(); return dec.decode(mem8().slice(p, p + n)); };
  const files = (fs) => {
    const h = X.files_new();
    for (const [name, data] of fs) {
      const a = put2(enc.encode(name)), b = put2(data instanceof Uint8Array ? data : new Uint8Array(data));
      X.files_add(h, a[0], a[1], b[0], b[1]); free2(a); free2(b);
    }
    return h;
  };
  return { put2, free2, outCopy, err, files };
}

export class FastPass {
  static async create(prog, img, files, interactive, inputLog, useMirror) {
    const X = await loadFast();
    return new FastPass(X, prog, img, files, interactive, inputLog, useMirror);
  }
  constructor(X, prog, img, files, interactive, inputLog, useMirror) {
    this.X = X; const H = this.H = helpers(X);
    if (useMirror && !X.fast_has_mirror()) throw new Error("doom_fast.wasm has no linked mirror");
    if (useMirror && X.fast_mirror_n() !== prog.n)
      throw new Error(`the mirror in doom_fast.wasm is for a program of ${X.fast_mirror_n()} instructions; this image translates to ${prog.n} (rebuild with build_wasm_mirror.sh)`);
    const ops = H.put2(prog.ops instanceof Int32Array ? prog.ops : Int32Array.from(prog.ops));
    const imms = H.put2(prog.imms instanceof Float64Array ? prog.imms : Float64Array.from(prog.imms));
    const data = H.put2(img.data instanceof Uint8Array ? img.data : new Uint8Array(img.data));
    const in0 = interactive === "keys" ? inputLog(0) : null;
    const b = H.put2(Uint8Array.from(in0 || []));
    this.h = X.fast_new(ops[0], imms[0], prog.n, img.dataBase >>> 0, data[0], data[1], img.stackTop >>> 0,
      (img.memSize || 0) >>> 0, H.files(files), interMode(interactive), b[0], b[1], in0 ? 1 : 0, useMirror ? 1 : 0);
    H.free2(ops); H.free2(imms); H.free2(data); H.free2(b);
    if (this.h === 0xffffffff) throw new Error("fast pass: " + H.err());
  }
  addInput(k, bytes) { const b = this.H.put2(Uint8Array.from(bytes)); this.X.fast_add_input(this.h, k, b[0], b[1]); this.H.free2(b); }
  // c1p = false: a checkpoint (Uint8Array, wire format); true: a rule-C1' Round message
  run(r, nSeg, K, maxSteps, c1p) {
    const st = this.X.fast_run(this.h, r, nSeg, K, maxSteps === Infinity ? -1 : maxSteps, c1p ? 1 : 0);
    if (st !== 0) throw new Error(this.H.err());
    const b = this.H.outCopy();
    return c1p ? decodeRound(b, false) : b;
  }
  steps(which) { return this.X.fast_steps(this.h, which); }
}

export class Expander {
  constructor(prog, img, files, interactive, inputLog, check) {
    const a = progArgs(prog, img);
    const in0 = interactive === "keys" ? inputLog(0) : null;
    const b = put(Uint8Array.from(in0 || []));
    this.h = E.exp_new(a.ops[0], a.imms[0], prog.n, img.dataBase >>> 0, a.data[0], a.data[1], img.stackTop >>> 0,
      (img.memSize || 0) >>> 0, filesHandle(files), interMode(interactive), b[0], b[1], in0 ? 1 : 0);
    free(a.ops); free(a.imms); free(a.data); free(b);
    if (check === false) E.exp_set_check(this.h, 0);
    this.pool = [];
  }
  recycle(buf) { if (buf && buf.byteLength && this.pool.length < 64) this.pool.push(buf); }
  addInput(k, bytes) { const b = put(Uint8Array.from(bytes)); E.exp_add_input(this.h, k, b[0], b[1]); free(b); }
  apply(ck) { const b = put(ck); const st = E.exp_apply(this.h, b[0], b[1]); free(b); if (st !== 0) throw new Error(errString()); }
  expand(ck) {
    const b = put(ck); const st = E.exp_expand(this.h, b[0], b[1]); free(b);
    if (st !== 0) throw new Error(errString());
    return decodeRound(outView(), true, this.pool);
  }
}
