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
  // Registers are int32 bit patterns inside the loop (stored to the Uint32Array as u32).
  // Where the machine's SP arithmetic is unmasked (ADJ/ENT), the draft wraps mod 2^32;
  // the two differ only where the machine leaves the canonical domain, which C6 rejects.
  runRound(nSeg, K, maxSteps) {
    const ops = this.prog.ops, n = this.prog.n;
    if (!this.imm32) this.imm32 = Int32Array.from(this.prog.imms, (x) => x | 0);
    const imm32 = this.imm32;
    const limit = Math.min(nSeg * K, maxSteps);
    const states = new Uint32Array(4 * limit);
    const segLen = [], segExt = [], outs = [], dOff = [0];
    this.delta.n = 0;
    const start = [this.PC, this.AX, this.SP, this.BP];
    let t = 0, needInput = null;
    const mem = this.mem, pages = mem.pages;
    const rd = (a) => {
      const off = a & 0xffff, pg = pages[a >>> 16];
      if (off <= 0xfffc) return pg === null ? 0 : (pg[off] | (pg[off + 1] << 8) | (pg[off + 2] << 16) | (pg[off + 3] << 24));
      return mem.word(a >>> 0) | 0;
    };
    let PC = this.PC | 0, AX = this.AX | 0, SP = this.SP | 0, BP = this.BP | 0;
    let halted = this.halted;
    while (t < limit && !halted && needInput === null) {
      segExt.push(this.io.ext());
      const out0 = this.io.stdout.len;
      const tEnd = Math.min(t + K, limit);
      const t0 = t;
      for (; t < tEnd; t++) {
        if ((PC >>> 0) >= n) { halted = true; break; }
        const op = ops[PC], imm = imm32[PC];
        let nPC = PC + 1;
        switch (op) {
          case 0: AX = (BP + (imm << 2)) | 0; break;
          case 1: AX = imm; break;
          case 2: nPC = imm; break;
          case 3: SP = (SP - 4) | 0; this.ww(SP >>> 0, (PC + 1) >>> 0); nPC = imm; break;
          case 4: if (AX === 0) nPC = imm; break;
          case 5: if (AX !== 0) nPC = imm; break;
          case 6: this.ww((SP - 4) >>> 0, BP >>> 0); BP = (SP - 4) | 0; SP = (BP - (imm << 2)) | 0; break;
          case 7: SP = (SP + (imm << 2)) | 0; break;
          case 8: { const nb = rd(BP); nPC = rd((BP + 4) | 0); SP = (BP + 8) | 0; BP = nb; break; }
          case 9: AX = rd(AX); break;
          case 10: { const b = rd(AX) & 0xff; AX = b >= 128 ? b - 256 : b; break; }
          case 11: { const d = rd(SP); SP = (SP + 4) | 0; this.ww(d >>> 0, AX >>> 0); break; }
          case 12: { const d = rd(SP); SP = (SP + 4) | 0; this.wb(d >>> 0, AX & 0xff); break; }
          case 13: SP = (SP - 4) | 0; this.ww(SP >>> 0, AX >>> 0); break;
          case 14: AX = rd(SP) | AX; SP = (SP + 4) | 0; break;
          case 15: AX = rd(SP) ^ AX; SP = (SP + 4) | 0; break;
          case 16: AX = rd(SP) & AX; SP = (SP + 4) | 0; break;
          case 17: AX = rd(SP) === AX ? 1 : 0; SP = (SP + 4) | 0; break;
          case 18: AX = rd(SP) !== AX ? 1 : 0; SP = (SP + 4) | 0; break;
          case 19: AX = rd(SP) < AX ? 1 : 0; SP = (SP + 4) | 0; break;
          case 20: AX = rd(SP) > AX ? 1 : 0; SP = (SP + 4) | 0; break;
          case 21: AX = rd(SP) <= AX ? 1 : 0; SP = (SP + 4) | 0; break;
          case 22: AX = rd(SP) >= AX ? 1 : 0; SP = (SP + 4) | 0; break;
          case 23: AX = (AX >>> 0) >= 32 ? 0 : rd(SP) << AX; SP = (SP + 4) | 0; break;
          case 24: { const v = rd(SP); AX = (AX >>> 0) >= 32 ? v >> 31 : v >> AX; SP = (SP + 4) | 0; break; }
          case 25: AX = (rd(SP) + AX) | 0; SP = (SP + 4) | 0; break;
          case 26: AX = (rd(SP) - AX) | 0; SP = (SP + 4) | 0; break;
          case 27: AX = Math.imul(rd(SP), AX); SP = (SP + 4) | 0; break;
          case 28: { const d = AX >>> 0; AX = d === 0 ? 0 : ((rd(SP) >>> 0) / d) | 0; SP = (SP + 4) | 0; break; }
          case 29: { const d = AX >>> 0; AX = d === 0 ? 0 : ((rd(SP) >>> 0) % d) | 0; SP = (SP + 4) | 0; break; }
          case 38: halted = true; break;
          default:
            if (IO_OPS.has(op)) {
              let r;
              try {
                r = this.io.dispatch(op, AX >>> 0, imm >>> 0, SP >>> 0, this.ioMem);
              } catch (e) {
                if (e instanceof InputPending) { needInput = e.frame; break; }
                throw e;
              }
              AX = r | 0;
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
      // at the segment end, i.e. the segment's final byte at that address
      dOff.push(this.delta.n);
      this._fillVals(dOff[dOff.length - 2], this.delta.n);
      if (this.io.stdout.len > (1 << 20)) this.io.stdout.clear();
    }
    this.PC = PC >>> 0; this.AX = AX >>> 0; this.SP = SP >>> 0; this.BP = BP >>> 0; this.halted = halted;
    this.steps += t;
    return {
      start, ext0: segExt.length ? segExt[0] : this.io.ext(),
      states, segLen: Int32Array.from(segLen), segExt,
      outs, dAddr: this.delta.a.slice(0, this.delta.n), dVal: this.dval.slice(0, this.delta.n), dOff: Int32Array.from(dOff),
      endExt: this.io.ext(), halted, needInput, n: t,
    };
  }
}
