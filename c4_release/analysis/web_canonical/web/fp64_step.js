// fp64_step.js -- the llmvm-fp64 machine's step, ported to JavaScript doubles.
// *[draft -- AI-written, pending review]*
//
// Source of truth: hf_release/c4-vm-minflop/c4vm_minflop (the llmvm-fp64 package):
//   vm_runtime.CleverVM.step / _step_candidates   fetch, one-hot decode, per-op candidates,
//                                                 one-hot commit, halt/freeze
//   vm_fullisa.FullISACleverVM._step_candidates    pop-op SP, OR/AND/XOR, SHL/SHR, MUL, DIV/MOD,
//                                                 32-bit LI / SI
//   fp64_whole.Fp64WholeFullISAVM                  sec.653 log-sink DIV/MOD, sec.593 direct MUL on
//                                                 16-bit halves, vectorised bit-explosion bitwise
// Every value is one IEEE-754 binary64 number, as in the package (torch.float64 on CPU).
// The package's own exact shortcuts are ported as they are: `.round().to(int64)` integer
// steps inside DIV/MOD, MUL and bitwise; torch.round is round-half-to-even (rhe below).
//
// Two evaluation orders, selected per lane:
//   stepAll  -- literally the package: EVERY op's candidate (PC, SP, BP, AX, write addr,
//               value, active) is computed from the shared reads, then committed as
//               sum_k onehot[k] * candidate_k (k = 0..39 in order).
//   stepSel  -- only the candidate the one-hot selects is computed.  Equal to stepAll
//               because the one-hot is exactly {0,1} and every candidate is a finite
//               double (0 * finite = 0, x + 0 = x); gated equal step-for-step
//               (gates/gate_port_*.mjs).  This is an evaluation-order shortcut of this
//               port, not of the package; the page labels it.
//
// Memory is NOT the package's CAM: like the Python Doom verifiers (doom_verify.py
// LayeredByteMem), a read at q returns the little-endian word of bytes q..q+3 -- the
// value the DRIVER-SIDE byte-coherent shim (bytecam.py) keeps in the package's cell --
// and a store writes 4 bytes, or 1 byte when the decode one-hot selects SC (the shim's
// store-width bit, ShimmedFp64VM.step).

export const NUM_OPS = 40;
export const T32 = 4294967296;
export const HI_OK = 4294967295 - 8; // doom_verify LO_OK..HI_OK address domain (C6)

// powers of two as exact doubles (== torch.pow(2.0, n) on CPU for integer n 0..32,
// checked in gates/gate_port_battery.mjs; the package clamps the exponent to 32)
const POW2 = new Float64Array(64);
for (let i = 0; i < 64; i++) POW2[i] = 2 ** i;
const POW16 = new Float64Array(8);
for (let j = 0; j < 8; j++) POW16[j] = 16 ** j;

// torch.round: round half to even
export function rhe(x) {
  const f = Math.floor(x);
  const d = x - f;
  if (d < 0.5) return f;
  if (d > 0.5) return f + 1;
  return (f % 2 === 0) ? f : f + 1;
}
// int64 `& 0xFFFFFFFF` of an integral double (two's complement for negatives)
export function u32i(v) { return v - T32 * Math.floor(v / T32); }
// vm_runtime.fp_mask(x, 2^32-1) and fp_mask(x, 0xFF):  x - m * floor(x / m)
export function fpm32(x) {
  // fast path returns exactly what the formula returns for an integral x in (0, 2^32)
  if ((x >>> 0) === x && x !== 0) return x;
  return x - T32 * Math.floor(x / T32);
}
export function fpm8(x) { return x - 256 * Math.floor(x / 256); }

function silu(x) { return x / (1 + Math.exp(-x)); }
// the per-bit product's silu only ever sees S*bit with bit in {0, 1}: evaluate the same
// expression once for each (memoisation of a pure function, not an approximation)
const SILU_S0 = silu(1.0e6 * 0), SILU_S1 = silu(1.0e6 * 1);

// fp64_whole.reciprocal_logsink_batched for one lane
export function reciprocalLogsink(b) {
  const m = u32i(rhe(b) - 1);
  let mx = -Infinity;
  const logv = [0, 0, 0, 0, 0, 0, 0, 0];
  for (let j = 0; j < 8; j++) {
    const d = Math.floor(m / POW16[j]) % 16;
    const lv = d > 0 ? Math.log(POW16[j] * d) : -1e30;
    logv[j] = lv;
    if (lv > mx) mx = lv;
  }
  if (mx < 0) mx = 0; // clamp(min=0)
  const e0 = Math.exp(-mx);
  let s = 0;
  for (let j = 0; j < 8; j++) s += Math.exp(logv[j] - mx);
  return e0 / (e0 + s);
}

// fp64_whole.divmod_logsink_batched (C4_OPT_MAGIC_FOLD on, the package default) for one
// lane -> [q, r]; then Fp64WholeFullISAVM._divmod_candidates' zero rule and masks.
export function divmodCandidates(v, d) {
  const a = fpm32(v), b = fpm32(d);
  const recip = reciprocalLogsink(b);
  const qf = a * recip;
  let q = rhe(qf);
  q = rhe(q);
  const ai = rhe(a), bi = rhe(b);
  let qi = rhe(q);
  const hi = qi * bi;
  if (hi > ai) q = q - 1;
  if (hi + bi <= ai) q = q + 1;
  qi = rhe(q);
  let r = ai - qi * bi;
  if (b === 0) { q = 0; r = ai; }
  r = u32i(r);
  if (b === 0) { q = 0; r = 0; } // _divmod_candidates: d == 0 -> (0, 0)
  return [fpm32(q), fpm32(r)];
}

// fp64_whole.mul_direct_halves
export function mulCandidate(v, d) {
  const ai = u32i(rhe(fpm32(v)));
  const bi = u32i(rhe(fpm32(d)));
  const al = ai % 65536, ah = Math.floor(ai / 65536) % 65536;
  const bl = bi % 65536, bh = Math.floor(bi / 65536) % 65536;
  const pll = al * bl, plh = al * bh, phl = ah * bl;
  const low = pll + (plh + phl) * 65536;
  return fpm32(u32i(rhe(low)));
}

// Fp64WholeFullISAVM._bitwise_candidates (C4_OPT_MUL_LEAN on, the default):
// per-bit product silu(S*a)*b/S, OR = a+b-p, AND = p, XOR = a+b-2p, place-value sum.
export function bitwiseCandidates(v, d, out) {
  const ai = u32i(rhe(fpm32(v)));
  const bi = u32i(rhe(fpm32(d)));
  const S = 1.0e6;
  let sor = 0, sand = 0, sxor = 0;
  for (let i = 0; i < 32; i++) {
    const ab = Math.floor(ai / POW2[i]) % 2;
    const bb = Math.floor(bi / POW2[i]) % 2;
    const prod = (ab === 1 ? SILU_S1 : SILU_S0) * bb / S; // == silu(S * ab) * bb / S
    sor += (1.0 * ab + 1.0 * bb + -1.0 * prod) * POW2[i];
    sand += (0.0 * ab + 0.0 * bb + 1.0 * prod) * POW2[i];
    sxor += (1.0 * ab + 1.0 * bb + -2.0 * prod) * POW2[i];
  }
  out[0] = fpm32(sor); out[1] = fpm32(sand); out[2] = fpm32(sxor);
  return out;
}

// FullISACleverVM._shift_candidates at mask 2^32-1 (width_bits = 32)
function pow2c(n) {
  const e = n > 32 ? 32 : n; // torch.clamp(n, max=32)
  return (e >= 0 && e === Math.floor(e)) ? POW2[e] : Math.pow(2, e);
}
export function shlCandidate(v, n) { return fpm32(v * pow2c(n)); }
export function shrCandidate(v, n) {
  const vs = v >= 2147483648 ? v - 4294967296 : v;
  return fpm32(Math.floor(vs / pow2c(n)));
}

// ---------------------------------------------------------------------------------
// One lane.  `mem` provides read(q) -> word (q already a double; the memory rounds),
// write(addrDouble, valDouble, isByte).  Registers are doubles.  `prog` = {ops, imms, n}.
// After step(): this.op = fetched op (or -1 if PC out of range), this.alive.
// ---------------------------------------------------------------------------------
const OP = {
  LEA: 0, IMM: 1, JMP: 2, JSR: 3, BZ: 4, BNZ: 5, ENT: 6, ADJ: 7, LEV: 8, LI: 9, LC: 10,
  SI: 11, SC: 12, PSH: 13, OR: 14, XOR: 15, AND: 16, EQ: 17, NE: 18, LT: 19, GT: 20,
  LE: 21, GE: 22, SHL: 23, SHR: 24, ADD: 25, SUB: 26, MUL: 27, DIV: 28, MOD: 29,
  HALT: 38,
};
export { OP };

export class Fp64Lane {
  constructor(prog, mem) {
    this.ops = prog.ops; this.imms = prog.imms; this.n = prog.n;
    this.mem = mem;
    this.PC = 0; this.AX = 0; this.SP = 0; this.BP = 0;
    this.halted = false;
    this.op = -1; this.alive = false;
    this._bw = new Float64Array(3);
  }

  _fetch() {
    const idx = rhe(this.PC);
    const inRange = idx >= 0 && idx < this.n;
    const safe = idx < 0 ? 0 : (idx > this.n - 1 ? this.n - 1 : idx);
    return [this.ops[safe], this.imms[safe], inRange];
  }

  // ---- the package's literal evaluation: all candidates + one-hot commit ----
  stepAll() {
    const [opv, imm, inRange] = this._fetch();
    const op = opv; // op_f: exact small integer
    this.op = inRange ? op : -1;
    const PC = this.PC, SP = this.SP, BP = this.BP, AX = this.AX;
    const mem = this.mem;
    const pcNext = PC + 1.0;
    const stk = mem.read(SP);
    const liv = mem.read(AX);
    const levBp = mem.read(BP);
    const levPc = mem.read(BP + 4.0);
    const nPC = new Float64Array(NUM_OPS), nSP = new Float64Array(NUM_OPS);
    const nBP = new Float64Array(NUM_OPS), nAX = new Float64Array(NUM_OPS);
    const wA = new Float64Array(NUM_OPS), wV = new Float64Array(NUM_OPS);
    const wAct = new Float64Array(NUM_OPS);
    for (let k = 0; k < NUM_OPS; k++) { nPC[k] = pcNext; nSP[k] = SP; nBP[k] = BP; nAX[k] = AX; }
    // vm_runtime.CleverVM._step_candidates
    nAX[OP.IMM] = fpm32(imm);
    nAX[OP.LEA] = fpm32(BP + 4.0 * imm);
    nSP[OP.PSH] = SP - 4.0; wA[OP.PSH] = SP - 4.0; wV[OP.PSH] = fpm32(AX); wAct[OP.PSH] = 1;
    nAX[OP.LI] = fpm8(liv); // overridden below (mask != MASK8)
    const lcB = fpm8(liv);
    nAX[OP.LC] = fpm32(lcB >= 128.0 ? lcB - 256.0 : lcB);
    for (const o of [OP.SI, OP.SC]) { nSP[o] = SP + 4.0; wA[o] = stk; wV[o] = fpm8(AX); wAct[o] = 1; }
    nSP[OP.ADD] = SP + 4.0; nSP[OP.SUB] = SP + 4.0;
    nAX[OP.ADD] = fpm32(stk + AX);
    nAX[OP.SUB] = fpm32(stk - AX);
    for (let o = OP.EQ; o <= OP.GE; o++) nSP[o] = SP + 4.0;
    const sign = 2147483648.0;
    const vs = stk >= sign ? stk - 2.0 * sign : stk;
    const axs = AX >= sign ? AX - 2.0 * sign : AX;
    nAX[OP.EQ] = stk === AX ? 1 : 0;
    nAX[OP.NE] = stk !== AX ? 1 : 0;
    nAX[OP.LT] = vs < axs ? 1 : 0;
    nAX[OP.GT] = vs > axs ? 1 : 0;
    nAX[OP.LE] = vs <= axs ? 1 : 0;
    nAX[OP.GE] = vs >= axs ? 1 : 0;
    nPC[OP.JMP] = imm;
    nPC[OP.BZ] = AX === 0.0 ? imm : pcNext;
    nPC[OP.BNZ] = AX !== 0.0 ? imm : pcNext;
    nSP[OP.JSR] = SP - 4.0; nPC[OP.JSR] = imm; wA[OP.JSR] = SP - 4.0;
    wV[OP.JSR] = fpm32(PC + 1.0); wAct[OP.JSR] = 1;
    const entSp = SP - 4.0;
    nBP[OP.ENT] = entSp; nSP[OP.ENT] = entSp - 4.0 * imm; wA[OP.ENT] = SP - 4.0;
    wV[OP.ENT] = fpm32(BP); wAct[OP.ENT] = 1;
    nSP[OP.ADJ] = SP + 4.0 * imm;
    nBP[OP.LEV] = levBp; nPC[OP.LEV] = levPc; nSP[OP.LEV] = BP + 8.0;
    // vm_fullisa.FullISACleverVM._step_candidates (+ Fp64Whole overrides)
    for (let o = OP.OR; o <= OP.MOD; o++) {
      if (o >= OP.EQ && o <= OP.GE) continue;
      if (o === OP.ADD || o === OP.SUB) continue;
      nSP[o] = SP + 4.0;
    }
    // pop_ops = OR, AND, XOR, SHL, SHR, MUL, DIV, MOD
    const v = fpm32(stk), axm = fpm32(AX);
    bitwiseCandidates(v, axm, this._bw);
    nAX[OP.OR] = this._bw[0]; nAX[OP.AND] = this._bw[1]; nAX[OP.XOR] = this._bw[2];
    nAX[OP.SHL] = shlCandidate(v, AX);
    nAX[OP.SHR] = shrCandidate(v, AX);
    const dm = divmodCandidates(v, axm);
    nAX[OP.DIV] = dm[0]; nAX[OP.MOD] = dm[1];
    nAX[OP.MUL] = mulCandidate(v, axm);
    nAX[OP.LI] = fpm32(liv);
    wV[OP.SI] = fpm32(AX);
    // one-hot commit: sum_k onehot[k] * cand[k]
    let pc = 0, sp = 0, bp = 0, ax = 0, wa = 0, wv = 0, wact = 0;
    for (let k = 0; k < NUM_OPS; k++) {
      const h = (op === k) ? 1 : 0;
      pc += h * nPC[k]; sp += h * nSP[k]; bp += h * nBP[k]; ax += h * nAX[k];
      wa += h * wA[k]; wv += h * wV[k]; wact += h * wAct[k];
    }
    const isHalt = op === OP.HALT;
    const alive = !this.halted && inRange;
    this.alive = alive;
    const isByte = op === OP.SC;
    if (alive) { this.PC = pc; this.SP = sp; this.BP = bp; this.AX = ax; }
    const act = wact * (alive ? 1 : 0);
    if (act > 0.5) mem.write(wa, wv, isByte);
    else if (mem.noWrite) mem.noWrite();
    this.halted = this.halted || (isHalt && !this.halted) || !inRange;
  }

  // ---- selected-candidate evaluation (equal to stepAll; see header) ----
  stepSel() {
    const idx = rhe(this.PC);
    const inRange = idx >= 0 && idx < this.n;
    if (this.halted || !inRange) {
      // CleverVM.step: frozen lane; registers unchanged, no write
      this.op = inRange ? this.ops[idx] : -1;
      this.alive = false;
      this.halted = true;
      if (this.mem.noWrite) this.mem.noWrite();
      return;
    }
    const op = this.ops[idx], imm = this.imms[idx];
    this.op = op; this.alive = true;
    const mem = this.mem;
    const PC = this.PC, SP = this.SP, BP = this.BP, AX = this.AX;
    let nPC = PC + 1.0, nSP = SP, nBP = BP, nAX = AX;
    switch (op) {
      case 0: nAX = fpm32(BP + 4.0 * imm); break; // LEA
      case 1: nAX = fpm32(imm); break; // IMM
      case 2: nPC = imm; break; // JMP
      case 3: nSP = SP - 4.0; nPC = imm; mem.write(SP - 4.0, fpm32(PC + 1.0), false); break; // JSR
      case 4: nPC = AX === 0.0 ? imm : PC + 1.0; break; // BZ
      case 5: nPC = AX !== 0.0 ? imm : PC + 1.0; break; // BNZ
      case 6: { const e = SP - 4.0; nBP = e; nSP = e - 4.0 * imm; mem.write(SP - 4.0, fpm32(BP), false); break; } // ENT
      case 7: nSP = SP + 4.0 * imm; break; // ADJ
      case 8: nBP = mem.read(BP); nPC = mem.read(BP + 4.0); nSP = BP + 8.0; break; // LEV
      case 9: nAX = fpm32(mem.read(AX)); break; // LI (32-bit)
      case 10: { const b = fpm8(mem.read(AX)); nAX = fpm32(b >= 128.0 ? b - 256.0 : b); break; } // LC
      case 11: nSP = SP + 4.0; mem.write(mem.read(SP), fpm32(AX), false); break; // SI
      case 12: nSP = SP + 4.0; mem.write(mem.read(SP), fpm8(AX), true); break; // SC
      case 13: nSP = SP - 4.0; mem.write(SP - 4.0, fpm32(AX), false); break; // PSH
      case 14: case 15: case 16: { // OR XOR AND
        nSP = SP + 4.0;
        bitwiseCandidates(fpm32(mem.read(SP)), fpm32(AX), this._bw);
        nAX = op === 14 ? this._bw[0] : (op === 16 ? this._bw[1] : this._bw[2]);
        break;
      }
      case 17: case 18: case 19: case 20: case 21: case 22: { // EQ NE LT GT LE GE
        nSP = SP + 4.0;
        const v = mem.read(SP);
        if (op === 17) nAX = v === AX ? 1 : 0;
        else if (op === 18) nAX = v !== AX ? 1 : 0;
        else {
          const vs = v >= 2147483648.0 ? v - 4294967296.0 : v;
          const as = AX >= 2147483648.0 ? AX - 4294967296.0 : AX;
          nAX = op === 19 ? (vs < as ? 1 : 0) : op === 20 ? (vs > as ? 1 : 0)
            : op === 21 ? (vs <= as ? 1 : 0) : (vs >= as ? 1 : 0);
        }
        break;
      }
      case 23: nSP = SP + 4.0; nAX = shlCandidate(fpm32(mem.read(SP)), AX); break; // SHL
      case 24: nSP = SP + 4.0; nAX = shrCandidate(fpm32(mem.read(SP)), AX); break; // SHR
      case 25: nSP = SP + 4.0; nAX = fpm32(mem.read(SP) + AX); break; // ADD
      case 26: nSP = SP + 4.0; nAX = fpm32(mem.read(SP) - AX); break; // SUB
      case 27: nSP = SP + 4.0; nAX = mulCandidate(fpm32(mem.read(SP)), fpm32(AX)); break; // MUL
      case 28: case 29: { // DIV MOD
        nSP = SP + 4.0;
        const dm = divmodCandidates(fpm32(mem.read(SP)), fpm32(AX));
        nAX = op === 28 ? dm[0] : dm[1];
        break;
      }
      default:
        if (op >= NUM_OPS || op < 0) { nPC = 0; nSP = 0; nBP = 0; nAX = 0; } // all-zero one-hot
        // 30..39 (OPEN READ CLOS PRTF MALC FREE MSET MCMP HALT NOP): default candidate
        break;
    }
    if (mem.noWrite && !(op === 3 || op === 6 || op === 11 || op === 12 || op === 13)) mem.noWrite();
    this.PC = nPC; this.SP = nSP; this.BP = nBP; this.AX = nAX;
    if (op === 38) this.halted = true;
  }
}
