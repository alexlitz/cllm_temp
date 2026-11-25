// draft_wasm.js -- the UNTRUSTED draft as WebAssembly (analysis/doom_realtime/src/draft.rs,
// a port of draft.js with flat memory and word-deduplicated store sets).  Same interface as
// draft.js's Draft for the worker: runRound(nSeg, K, maxSteps) -> round message, .steps,
// plus addInput(k, bytes) for keyboard batches.  *[draft -- AI-written, pending review]*
import { E, put, free, filesHandle, progArgs, interMode, decodeRound, outView, errString } from "./rt_wasm.js";

export class Draft {
  constructor(prog, img, files, interactive, inputLog) {
    const a = progArgs(prog, img);
    const in0 = interactive === "keys" ? inputLog(0) : null;
    const b = put(Uint8Array.from(in0 || []));
    this.h = E.draft_new(a.ops[0], a.imms[0], prog.n, img.dataBase >>> 0, a.data[0], a.data[1], img.stackTop >>> 0,
      (img.memSize || 0) >>> 0, filesHandle(files), interMode(interactive), b[0], b[1], in0 ? 1 : 0);
    free(a.ops); free(a.imms); free(a.data); free(b);
    this.steps = 0;
    this.pool = [];
  }
  // a states buffer the verifier is done with (trusted plumbing; contents are overwritten)
  recycle(buf) { if (buf && buf.byteLength && this.pool.length < 64) this.pool.push(buf); }
  addInput(k, bytes) { const b = put(Uint8Array.from(bytes)); E.draft_add_input(this.h, k, b[0], b[1]); free(b); }
  runRound(nSeg, K, maxSteps) {
    const st = E.draft_run(this.h, nSeg, K, maxSteps === Infinity ? -1 : maxSteps);
    if (st !== 0) throw new Error(errString());
    this.steps = E.draft_steps(this.h);
    return decodeRound(outView(), true, this.pool);
  }
}
