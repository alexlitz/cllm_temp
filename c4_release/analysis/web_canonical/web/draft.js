// draft.js -- the UNTRUSTED draft: a plain integer interpreter of the translated Doom
// stream in the machine's ISA semantics (4-byte slots, unsigned DIV/MOD, shift counts
// saturating at 32, ADJ/ENT SP arithmetic unmasked), over plain bytes.
// *[draft -- AI-written, pending review]*
//
// Nothing it produces is trusted: per step it proposes (PC, AX, SP, BP), per segment
// the bytes it stored, the bytes it printed and the external seam state.  The
// verifier (verifier.js) recomputes every step with the llmvm-fp64 step (fp64_step.js).

import { PagedMem } from "./mem.js";
import { DoomIO, IO_OPS, InputPending, bootExt } from "./doom_io.js";

const T32 = 4294967296;
const u32 = (x) => ((x >>> 0) === x ? x : x - T32 * Math.floor(x / T32));

class Grow32 {
  constructor(cap = 4096) { this.a = new Uint32Array(cap); this.n = 0; }
  push(v) {
    if (this.n === this.a.length) { const b = new Uint32Array(this.a.length * 2); b.set(this.a); this.a = b; }
    this.a[this.n++] = v;
  }
}

export class Draft {
  constructor(prog, img, files, interactive, inputLog) {
    this.prog = prog;
    this.mem = new PagedMem();
    this.mem.writeBytesRaw(img.dataBase, img.data);
    this.PC = 0; this.AX = 0; this.SP = img.stackTop; this.BP = img.stackTop;
    this.halted = false;
    this.inputLog = inputLog;
    this.io = new DoomIO(files, bootExt(interactive, inputLog), interactive, inputLog);
    this.delta = new Grow32(1 << 20);
    this.dval = new Uint8Array(1 << 20);
    this.steps = 0;
    const self = this;
    this.ioMem = {
      loadWord(a) { return self.mem.word(u32(Math.round(a))); },
      writeBytes(a, bytes) {
        a = u32(a);
        for (let i = 0; i < bytes.length; i++) { const x = (a + i) % T32; self.mem.setByte(x, bytes[i]); self.delta.push(x); }
      },
      writeWord(a, v) { self.ww(u32(a), v); },
    };
  }
  ww(a, v) {
    const m = this.mem;
    const off = a & 0xffff;
    if (off <= 0xfffc) {
      const pg = m.page(a >>> 16);
      pg[off] = v & 0xff; pg[off + 1] = (v >>> 8) & 0xff; pg[off + 2] = (v >>> 16) & 0xff; pg[off + 3] = (v >>> 24) & 0xff;
      const d = this.delta;
      if (d.n + 4 > d.a.length) { const b = new Uint32Array(d.a.length * 2); b.set(d.a); d.a = b; }
      d.a[d.n] = a; d.a[d.n + 1] = a + 1; d.a[d.n + 2] = a + 2; d.a[d.n + 3] = a + 3; d.n += 4;
    } else {
      for (let i = 0; i < 4; i++) { const x = (a + i) % T32; m.setByte(x, (v >>> (8 * i)) & 0xff); this.delta.push(x); }
    }
  }
  wb(a, v) { this.mem.setByte(a, v & 0xff); this.delta.push(a); }

  ext() { return this.io.ext(); }

  _fillVals(lo, hi) {
    if (this.dval.length < this.delta.a.length) { const b = new Uint8Array(this.delta.a.length); b.set(this.dval); this.dval = b; }
    const da = this.delta.a, dv = this.dval, mem = this.mem;
    for (let k = lo; k < hi; k++) dv[k] = mem.getByte(da[k]);
  }

  // Advance up to nSeg segments of K steps (fewer at halt / input wait / maxSteps).
  // Returns the round message (buffers are transferable).
  runRound(nSeg, K, maxSteps) {
    const ops = this.prog.ops, imms = this.prog.imms, n = this.prog.n;
    const limit = Math.min(nSeg * K, maxSteps);
    // proposals are u32: a non-canonical lane value can never equal one (C1/C6 reject)
    const states = new Uint32Array(4 * limit);
    const segLen = [], segExt = [], outs = [], dOff = [0];
    this.delta.n = 0;
    const start = [this.PC, this.AX, this.SP, this.BP];
    let t = 0, needInput = null;
    const mem = this.mem;
    let PC = this.PC, AX = this.AX, SP = this.SP, BP = this.BP;
    let halted = this.halted;
    while (t < limit && !halted && needInput === null) {
      // open a segment
      segExt.push(this.io.ext());
      const out0 = this.io.stdout.len;
      const tEnd = Math.min(t + K, limit);
      const t0 = t;
      for (; t < tEnd; t++) {
        const idx = PC;
        if (!(idx >= 0 && idx < n && idx === Math.floor(idx))) { halted = true; break; }
        const op = ops[idx], imm = imms[idx];
        let nPC = PC + 1;
        switch (op) {
          case 0: AX = u32(BP + 4 * imm); break;
          case 1: AX = imm; break;
          case 2: nPC = imm; break;
          case 3: SP = SP - 4; this.ww(u32(SP), u32(PC + 1)); nPC = imm; break;
          case 4: if (AX === 0) nPC = imm; break;
          case 5: if (AX !== 0) nPC = imm; break;
          case 6: { this.ww(u32(SP - 4), u32(BP)); BP = SP - 4; SP = BP - 4 * imm; break; }
          case 7: SP = SP + 4 * imm; break;
          case 8: { const nb = mem.word(u32(BP)); nPC = mem.word(u32(BP + 4)); SP = BP + 8; BP = nb; break; }
          case 9: AX = mem.word(u32(AX)); break;
          case 10: { const b = mem.word(u32(AX)) & 0xff; AX = b >= 128 ? b - 256 + T32 : b; break; }
          case 11: { const d = mem.word(u32(SP)); SP += 4; this.ww(d, AX); break; }
          case 12: { const d = mem.word(u32(SP)); SP += 4; this.wb(d, AX & 0xff); break; }
          case 13: SP = SP - 4; this.ww(u32(SP), AX); break;
          case 14: case 15: case 16: case 17: case 18: case 19: case 20: case 21: case 22:
          case 23: case 24: case 25: case 26: case 27: case 28: case 29: {
            const v = mem.word(u32(SP)); SP += 4;
            switch (op) {
              case 14: AX = (v | AX) >>> 0; break;
              case 15: AX = (v ^ AX) >>> 0; break;
              case 16: AX = (v & AX) >>> 0; break;
              case 17: AX = v === AX ? 1 : 0; break;
              case 18: AX = v !== AX ? 1 : 0; break;
              case 19: AX = (v | 0) < (AX | 0) ? 1 : 0; break;
              case 20: AX = (v | 0) > (AX | 0) ? 1 : 0; break;
              case 21: AX = (v | 0) <= (AX | 0) ? 1 : 0; break;
              case 22: AX = (v | 0) >= (AX | 0) ? 1 : 0; break;
              case 23: AX = AX >= 32 ? 0 : (v << AX) >>> 0; break;
              case 24: AX = AX >= 32 ? ((v | 0) < 0 ? 0xffffffff : 0) : ((v | 0) >> AX) >>> 0; break;
              case 25: AX = (v + AX) >>> 0; break;
              case 26: AX = (v - AX) >>> 0; break;
              case 27: AX = Math.imul(v, AX) >>> 0; break;
              case 28: AX = AX === 0 ? 0 : Math.floor(v / AX); break;
              case 29: AX = AX === 0 ? 0 : v % AX; break;
            }
            break;
          }
          case 38: halted = true; break;
          default:
            if (IO_OPS.has(op)) {
              let r;
              try {
                r = this.io.dispatch(op, AX, imm, SP, this.ioMem);
              } catch (e) {
                if (e instanceof InputPending) { needInput = e.frame; break; }
                throw e;
              }
              AX = r;
            } else if (op >= 40) { nPC = 0; SP = 0; BP = 0; AX = 0; }
            // 34..37, 39: no-op
        }
        if (needInput !== null) break;
        PC = nPC;
        const s = 4 * t;
        states[s] = PC; states[s + 1] = AX; states[s + 2] = SP; states[s + 3] = BP;
        if (halted) { t++; break; }
      }
      const L = t - t0;
      if (L === 0) { segExt.pop(); break; }
      segLen.push(L);
      outs.push(this.io.stdout.view().slice(out0));
      // byte delta: every address stored in this segment (dOff range) -- values are read
      // at the segment end below, i.e. the segment's final byte at that address
      dOff.push(this.delta.n);
      this._fillVals(dOff[dOff.length - 2], this.delta.n);
      if (this.io.stdout.len > (1 << 20)) this.io.stdout.clear();
    }
    this.PC = PC; this.AX = AX; this.SP = SP; this.BP = BP; this.halted = halted;
    this.steps += t;
    return {
      start, ext0: segExt.length ? segExt[0] : this.io.ext(),
      states, segLen: Int32Array.from(segLen), segExt,
      outs, dAddr: this.delta.a.slice(0, this.delta.n), dVal: this.dval.slice(0, this.delta.n), dOff: Int32Array.from(dOff),
      endExt: this.io.ext(), halted, needInput, n: t,
    };
  }
}
