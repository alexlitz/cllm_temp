// verifier.js -- the sound speculate-and-verify of draft segments with the llmvm-fp64 step,
// running as WebAssembly: doom_rt.wasm is the Rust port (analysis/doom_realtime/src/
// verifier.rs, fp64.rs, io.rs) of web_canonical/web/verifier.js + fp64_step.js + doom_io.js,
// C0-C7 exactly as fixed on fix/spec-verifier-soundness.  Same interface as the JS class.
// *[draft -- AI-written, pending review]*
import { E, put, free, filesHandle, progArgs, interMode, encodeRound, decodeRes, outBytes, enc } from "./rt_wasm.js";

export class Verifier {
  // cells: "sel" (selected-candidate evaluation) | "all" (every candidate + one-hot commit)
  constructor({ prog, img, files, interactive, cells, K, rule }) {
    this.prog = prog; this.interactive = interactive; this.K = K; this.cells = cells || "sel";
    const a = progArgs(prog, img);
    this.h = E.ver_new(a.ops[0], a.imms[0], prog.n, img.dataBase >>> 0, a.data[0], a.data[1], img.stackTop >>> 0,
      (img.memSize || 0) >>> 0, filesHandle(files), interMode(interactive), this.cells === "all" ? 1 : 0, K === undefined ? 0 : K);
    free(a.ops); free(a.imms); free(a.data);
    // rule C1' (segment-granular; opt-in, DOOM_MIRROR_DRAFT.md §11); default rule C0-C7
    if (rule === "c1p") E.ver_set_c1p(this.h, 1);
  }
  get verifiedSteps() { return E.ver_verified_steps(this.h); }
  addInput(k, bytes) { const b = put(Uint8Array.from(bytes)); E.ver_add_input(this.h, k, b[0], b[1]); free(b); }
  hasInputsThrough(ext) {
    if (this.interactive !== "keys") return true;
    const b = put(enc.encode(ext)); const r = E.ver_has_inputs_through(this.h, b[0], b[1]); free(b); return r !== 0;
  }
  apply(msg) {
    const { dAddr, dVal } = msg;
    if (!dAddr.length) return;
    const a = put(dAddr instanceof Uint32Array ? dAddr : Uint32Array.from(dAddr));
    const v = put(dVal instanceof Uint8Array ? dVal : Uint8Array.from(dVal));
    E.ver_apply(this.h, a[0], v[0], dAddr.length);
    free(a); free(v);
  }
  verify(msg, round0) {
    const wire = encodeRound(msg);
    if (wire === null) return { prefix: 0, n: msg && msg.n, why: { check: "C7_shape", seg: 0, step: 0 }, ioSteps: 0, haltVerified: false, stdout: [] };
    E.ver_verify(this.h, wire[0], wire[1], round0 ? 1 : 0);
    free(wire);
    const res = decodeRes(outBytes());
    res.n = msg.n;
    return res;
  }
  free() { E.ver_free(this.h); }
}
