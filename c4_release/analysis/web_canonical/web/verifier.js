// verifier.js -- sound speculate-and-verify of draft segments with the llmvm-fp64 step.
// *[draft -- AI-written, pending review]*
//
// The checks are those of analysis/speculation_all/doom/doom_verify.py (C0-C6, the
// sound rule of docs/FIX_SPECVERIFY_AND_OWNFORWARD.md as adapted for Doom), run per
// segment of K draft steps:
//   C0  round 0 starts from the boot state THIS code builds from the program image
//       (registers 0, 0, stack_top, stack_top; data segment at data_base; boot seam state)
//   C1  after every step, the lane's (PC, AX, SP, BP) == the draft's proposal
//   C2  segment i+1 is seeded with the draft's state after segment i, which C1 checks for
//       segment i (by construction); across rounds the orchestrator chains the same way
//   C3  memory: the lane's end memory == base_{i+1} := base_i overwritten by the draft's
//       byte delta D_i, checked on every byte in keys(lane stores) | keys(D_i) (exact,
//       full memory); I/O: the lane's printed bytes == the draft's, and the lane's
//       external state (open files + offsets, next fd, host input/frame state) == the next
//       segment's proposed seed
//   C4  the op at every pre-state PC is one the lane executes (code range, op set)
//   C5  a halt claim must be a fetched HALT executed by the lane at the last step
//   C6  canonical state: registers integral in [0, 2^32), SP/BP <= 2^32-8; every address
//       the selected op reads or writes in [0, 2^32-8]
// Accepted = the verified prefix: the steps before the first failed check.
//
// Lane steps are fp64_step.js (the package's step in JS doubles).  I/O ops are executed
// per lane by doom_io.js (driver-side boundary code, as in the Python verifiers).

import { Fp64Lane, rhe, u32i, HI_OK } from "./fp64_step.js";
import { PagedMem } from "./mem.js";
import { DoomIO, IO_OPS, bootExt, batchForFrame, parseExt } from "./doom_io.js";

const POP_OPS = new Uint8Array(64);
for (let o = 14; o <= 29; o++) POP_OPS[o] = 1;
POP_OPS[11] = 1; POP_OPS[12] = 1;

class GrowU32 {
  constructor(cap) { this.a = new Uint32Array(cap); this.n = 0; }
  grow() { const b = new Uint32Array(this.a.length * 2); b.set(this.a); this.a = b; }
}

// lane memory: base pages written in place, with an undo log of (address, old byte)
class LaneMem {
  constructor(pm) {
    this.pm = pm;
    this.ua = new GrowU32(1 << 16);
    this.uv = new Uint8Array(1 << 16);
    this.bad = false;
  }
  _set(a, v) {
    const pg = this.pm.page(a >>> 16), o = a & 0xffff;
    const ua = this.ua;
    if (ua.n === ua.a.length) { ua.grow(); const nv = new Uint8Array(ua.a.length); nv.set(this.uv); this.uv = nv; }
    ua.a[ua.n] = a; this.uv[ua.n] = pg[o]; ua.n++;
    pg[o] = v;
  }
  read(q) {
    const a = ((q >>> 0) === q) ? q : u32i(rhe(q));
    return this.pm.word(a);
  }
  write(addr, val, isByte) {
    const a = ((addr >>> 0) === addr) ? addr : u32i(rhe(addr));
    const v = ((val >>> 0) === val) ? val : u32i(rhe(val));
    if (a > HI_OK) this.bad = true;
    if (isByte) { this._set(a, v & 0xff); return; }
    this._set(a, v & 0xff);
    this._set((a + 1) % 4294967296, (v >>> 8) & 0xff);
    this._set((a + 2) % 4294967296, (v >>> 16) & 0xff);
    this._set((a + 3) % 4294967296, (v >>> 24) & 0xff);
  }
  // the I/O boundary's view (doom_verify._LaneShim / _LaneFacade)
  loadWord(addr, io) {
    const a = u32i(rhe(addr));
    if (a > HI_OK) io.bad = true;
    return this.pm.word(a);
  }
  writeBytes(addr, bytes, io) {
    const a = u32i(addr);
    for (let i = 0; i < bytes.length; i++) this._set((a + i) % 4294967296, bytes[i]);
    if (bytes.length && !(a + bytes.length - 1 <= HI_OK)) io.bad = true;
  }
  writeWord(addr, v, io) {
    const a = u32i(addr);
    for (let i = 0; i < 4; i++) this._set((a + i) % 4294967296, Math.floor(v / 2 ** (8 * i)) & 0xff);
    if (a > HI_OK) io.bad = true;
  }
}

const dom = (x) => (x >>> 0) === x && x <= HI_OK;

export class Verifier {
  // cells: "sel" (selected-candidate evaluation) | "all" (every candidate + one-hot commit)
  constructor({ prog, img, files, interactive, cells, K }) {
    this.prog = prog; this.files = files; this.interactive = interactive;
    this.K = K;                 // segment length bound (trusted config); undefined = unbounded
    this.cells = cells || "sel";
    this.pm = new PagedMem();
    this.pm.writeBytesRaw(img.dataBase, img.data);
    this.mem = new LaneMem(this.pm);
    this.lane = new Fp64Lane(prog, this.mem);
    this.log = new Map();
    this.inputLog = (k) => (interactive === "script" ? batchForFrame(k) : this.log.get(k));
    this.bootRegs = [0, 0, img.stackTop, img.stackTop];
    this._bootExt = null;
    const ok = new Uint8Array(256);
    for (let o = 0; o < 30; o++) ok[o] = 1;
    for (const o of [34, 35, 36, 37, 38, 39]) ok[o] = 1;
    for (const o of IO_OPS) ok[o] = 1;
    this.pcOk = new Uint8Array(prog.n);
    for (let i = 0; i < prog.n; i++) { const o = prog.ops[i]; this.pcOk[i] = o >= 0 && o < 256 ? ok[o] : 0; }
    this.stamps = new Array(65536).fill(null);
    this.gen = 2;
    this.verifiedSteps = 0;
  }
  bootExt() {
    if (this._bootExt === null) this._bootExt = bootExt(!!this.interactive, this.inputLog);
    return this._bootExt;
  }
  addInput(k, bytes) { this.log.set(k, Array.from(bytes)); }
  hasInputsThrough(ext) {
    if (this.interactive !== "keys") return true;
    const { hs } = parseExt(ext);
    // a lane can only need batches 0..frames (owed holds frame indices <= frames)
    for (let k = 0; k <= hs.frames; k++) if (!this.log.has(k)) return false;
    return true;
  }
  _stamp(a) {
    const p = a >>> 16;
    let s = this.stamps[p];
    if (s === null) { s = new Int32Array(65536); this.stamps[p] = s; }
    return s;
  }

  // apply a round verified elsewhere: base <- base (+) D_0 (+) ... (+) D_{S-1}
  apply(msg) {
    const { dAddr, dVal } = msg;
    const pm = this.pm;
    for (let k = 0; k < dAddr.length; k++) pm.setByte(dAddr[k], dVal[k]);
  }

  _shapeOk(msg) {
    const { states, segLen, segExt, outs, dAddr, dVal, dOff, n } = msg;
    if (!segLen || !dOff || !states || !dAddr || !dVal || !outs || !segExt) return false;
    const S = segLen.length;
    if (S < 1 || !Number.isInteger(n) || n < 1) return false;
    if (outs.length !== S || segExt.length !== S || dOff.length !== S + 1) return false;
    if (states.length < 4 * n || dVal.length !== dAddr.length) return false;   // draft buffers may be longer
    let sum = 0;
    for (let i = 0; i < S; i++) {
      const L = segLen[i];
      if (!Number.isInteger(L) || L < 1 || (this.K !== undefined && L > this.K)) return false;
      sum += L;
    }
    if (sum !== n) return false;
    if (dOff[0] !== 0 || dOff[S] !== dAddr.length) return false;
    for (let i = 0; i < S; i++) if (!(dOff[i] <= dOff[i + 1])) return false;
    return true;
  }

  verify(msg, round0) {
    const { states, segLen, segExt, outs, dAddr, dVal, dOff, endExt, halted } = msg;
    const prog = this.prog, lane = this.lane, mem = this.mem, n = prog.n;
    const ops = prog.ops, imms = prog.imms, pcOk = this.pcOk;
    const S = segLen.length;
    const res = { prefix: 0, n: msg.n, why: null, ioSteps: 0, haltVerified: false, stdout: [] };
    // C7 shape (trusted): the round's layout is draft-supplied, so it is checked before
    // anything is accepted.  n == sum(segLen), every segment 1..K steps, states holds
    // at least n proposals (only the first n are read), and dOff partitions the WHOLE
    // delta (dOff[0] = 0, nondecreasing,
    // dOff[S] = dAddr.length) -- the orchestrator composes all of dAddr for the other
    // verifier threads, so an entry outside every segment's range would reach their memory
    // unchecked; and n != sum(segLen) let a round be accepted for more steps than the
    // orchestrator chains from (a replay).  [fix/spec-verifier-soundness; the JS analogues
    // of proof jobs ca-verify-pipe-label-cex / ca-verify-e1m1-shortround-cex,
    // gates/soundness_node.mjs]
    if (!this._shapeOk(msg)) {
      res.why = { check: "C7_shape", seg: 0, step: 0 };
      return res;
    }
    if (round0) {
      const b = this.bootRegs;
      const s = msg.start;
      if (s[0] !== b[0] || s[1] !== b[1] || s[2] !== b[2] || s[3] !== b[3] || msg.ext0 !== this.bootExt()) {
        res.why = { check: "C0_boot", seg: 0, step: 0 };
        return res;
      }
    }
    const useAll = this.cells === "all";
    let base = 0;
    for (let i = 0; i < S; i++) {
      const L = segLen[i];
      const seed = i === 0 ? msg.start : [states[4 * (base - 1)], states[4 * (base - 1) + 1],
        states[4 * (base - 1) + 2], states[4 * (base - 1) + 3]];
      const extSeed = i === 0 ? msg.ext0 : segExt[i];
      const extNext = i < S - 1 ? segExt[i + 1] : endExt;
      lane.PC = seed[0]; lane.AX = seed[1]; lane.SP = seed[2]; lane.BP = seed[3];
      lane.halted = false;
      mem.ua.n = 0;
      let io = null;
      let failT = -1, why = null;
      for (let t = 0; t < L; t++) {
        const pPC = lane.PC, pAX = lane.AX, pSP = lane.SP, pBP = lane.BP;
        const preHalted = lane.halted;
        mem.bad = false;
        if (useAll) lane.stepAll(); else lane.stepSel();
        const op = lane.op;
        let bad = mem.bad;
        if (op >= 0 && IO_OPS.has(op) && !preHalted && lane.alive) {
          if (io === null) io = new DoomIO(this.files, extSeed, !!this.interactive, this.inputLog);
          const ax = u32i(rhe(pAX));
          const imm = u32i(imms[rhe(pPC)]);
          const sp = rhe(pSP);
          io.bad = false;
          let newAx;
          try {
            newAx = io.dispatch(op, ax, imm, sp, mem);
          } catch (e) {
            failT = t; why = "C4_io_error:" + (e && e.message);
            break;
          }
          lane.AX = newAx; lane.SP = sp; lane.PC = pPC + 1.0; lane.BP = pBP;
          if (io.bad) bad = true;
          res.ioSteps++;
        }
        // ---- checks for step t ----
        const inr = pPC >= 0 && pPC < n && Math.round(pPC) === pPC;
        const c4 = inr && pcOk[pPC] === 1;
        const opc = inr ? ops[pPC] : -1;
        const PC = lane.PC, AX = lane.AX, SP = lane.SP, BP = lane.BP;
        // (x >>> 0) === x  <=>  x integral and in [0, 2^32)
        let c6 = (PC >>> 0) === PC && (AX >>> 0) === AX && (SP >>> 0) === SP && (BP >>> 0) === BP &&
          SP <= HI_OK && BP <= HI_OK;
        if (opc >= 0) {
          if (opc < 64 && POP_OPS[opc] && !dom(pSP)) c6 = false;
          else if ((opc === 9 || opc === 10) && !dom(pAX)) c6 = false;
          else if (opc === 8 && !(dom(pBP) && dom(pBP + 4))) c6 = false;
        }
        if (bad) c6 = false;
        const w = 4 * (base + t);
        // with c6 the registers are integral, so rhe(x) == x; without c6 the step fails
        // with C6 (or C4) whatever c1 says, so comparing x directly gives the same verdict
        const c1 = PC === states[w] && AX === states[w + 1] && SP === states[w + 2] && BP === states[w + 3];
        if (!(c1 && c4 && c6)) {
          failT = t;
          why = !c4 ? "C4_lane_op" : !c6 ? "C6_canonical" : "C1_step_regs";
          break;
        }
      }
      if (failT >= 0) {
        res.prefix += failT;
        res.why = { check: why, seg: i, step: base + failT };
        return res;
      }
      // C5: a halt claim must be the lane's own fetched HALT at the round's last step
      if (halted && i === S - 1) {
        if (!(lane.halted && lane.op === 38)) {
          res.prefix += L;
          res.why = { check: "C5_halt", seg: i, step: base + L };
          return res;
        }
        res.haltVerified = true;
      }
      // C3 memory: lane end memory == base_i (+) D_i on keys(lane) | keys(D_i)
      const G = (this.gen += 2), GS = G + 1;
      let c3 = true;
      for (let k = dOff[i]; k < dOff[i + 1] && c3; k++) {
        const a = dAddr[k];
        if (this.pm.getByte(a) !== dVal[k]) c3 = false;
        this._stamp(a)[a & 0xffff] = G;
      }
      if (c3) {
        const ua = mem.ua.a, uv = mem.uv, un = mem.ua.n;
        for (let j = 0; j < un; j++) {
          const a = ua[j];
          const st = this._stamp(a);
          const s = st[a & 0xffff];
          if (s === G || s === GS) continue;
          st[a & 0xffff] = GS;
          if (this.pm.getByte(a) !== uv[j]) { c3 = false; break; } // changed, not in D_i
        }
      }
      // C3 external: printed bytes and seam state
      const laneOut = io ? io.stdout.view() : new Uint8Array(0);
      const laneExt = io ? io.ext() : extSeed;
      const dOut = outs[i];
      let c3x = laneExt === extNext && laneOut.length === dOut.length;
      if (c3x) for (let k = 0; k < laneOut.length; k++) if (laneOut[k] !== dOut[k]) { c3x = false; break; }
      if (!(c3 && c3x)) {
        res.prefix += L;
        res.why = { check: !c3 ? "C3_seam_mem" : "C3_seam_io", seg: i, step: base + L };
        return res;
      }
      res.prefix += L;
      res.stdout.push(laneOut.slice());
      base += L;
    }
    this.verifiedSteps += res.prefix;
    return res;
  }
}
