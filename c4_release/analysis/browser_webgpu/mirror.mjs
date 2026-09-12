// mirror.mjs — a BYTE-FOR-BYTE JS mirror of cell.wgsl's verifyMain (the min-flop
// fp32 half-limb cell), for node-side byte-exactness gating of the algorithm.
//
// The WGSL kernel does all arithmetic in f32; every value on the datapath is an
// exact integer < 2^17, so the same ops in JS f64 (Math.floor etc.) produce the
// IDENTICAL integers — this mirror is byte-exact to the python cell AND to the
// WGSL cell by the exactness argument. It is the executable specification the
// WGSL port is checked against line-by-line (same structure, same op order).
//
// Run: node mirror.mjs <journal.json> [--corrupt N] [--bench]

import { readFileSync } from "node:fs";

const H = 65536.0;
const EMPTY = 0xFFFFFFFF;

const fold16 = (x) => x - H * Math.floor(x / H);

function add32(ahi, alo, bhi, blo) {
  const lo = alo + blo;
  const carry = Math.floor(lo / H);
  return [fold16(ahi + bhi + carry), lo - carry * H];
}
function sub32(ahi, alo, bhi, blo) {
  let lo = alo - blo;
  const borrow = lo < 0 ? 1.0 : 0.0;
  lo = lo + borrow * H;
  return [fold16(ahi - bhi - borrow), lo];
}
function addK(ahi, alo, k) {
  return add32(ahi, alo, (k >>> 16) & 0xffff, k & 0xffff);
}

// §593 SwiGLU bit/byte product (see cell.wgsl / clever_fp32_fullops.swiglu_mul593)
const silu = (x) => x / (1.0 + Math.exp(-x));
const mul593 = (a, b) => (silu(4096.0 * a) + silu(-4096.0 * a)) * b / 4096.0;

function peelBit(x, k) {
  const f = Math.floor(x / (1 << k));
  return f - 2.0 * Math.floor(f / 2.0);
}
function bitSerial16(a, b, c1, c2, c3) {
  let acc = 0.0;
  for (let k = 0; k < 16; k++) {
    const ak = peelBit(a, k), bk = peelBit(b, k);
    acc += (c1 * ak + c2 * bk + c3 * mul593(ak, bk)) * (1 << k);
  }
  return acc;
}
function limbMul(ahi, alo, bhi, blo) {
  const hlo = Math.floor(fold16(alo) / 256.0);
  const hhi = Math.floor(fold16(ahi) / 256.0);
  const al = [fold16(alo) - 256.0 * hlo, hlo, fold16(ahi) - 256.0 * hhi, hhi];
  const wblo = Math.floor(fold16(blo) / 256.0);
  const wbhi = Math.floor(fold16(bhi) / 256.0);
  const bl = [fold16(blo) - 256.0 * wblo, wblo, fold16(bhi) - 256.0 * wbhi, wbhi];
  const cols = new Array(8).fill(0.0);
  for (let i = 0; i < 4; i++)
    for (let j = 0; j < 4; j++)
      cols[i + j] += mul593(al[i], bl[j]);
  const bytes = new Array(8);
  let carry = 0.0;
  for (let p = 0; p < 8; p++) {
    const v = cols[p] + carry;
    const c = Math.floor(v / 256.0);
    bytes[p] = v - 256.0 * c;
    carry = c;
  }
  return [bytes[2] + 256.0 * bytes[3], bytes[0] + 256.0 * bytes[1]];
}
function divMod(vhi0, vlo0, dhi, dlo) {
  const vhi = fold16(vhi0), vlo = fold16(vlo0);
  let qh = 0.0, ql = 0.0, rh = 0.0, rl = 0.0;
  for (let i = 0; i < 32; i++) {
    const bit = i < 16 ? peelBit(vhi, 15 - i) : peelBit(vlo, 31 - i);
    const lo2 = rl * 2.0 + bit;
    const carry = Math.floor(lo2 / H);
    rl = lo2 - carry * H;
    rh = fold16(rh * 2.0 + carry);
    const qlo2 = ql * 2.0;
    const qc = Math.floor(qlo2 / H);
    ql = qlo2 - qc * H;
    qh = fold16(qh * 2.0 + qc);
    const ge = (rh > dhi) || (rh === dhi && rl >= dlo);
    if (ge) {
      let lo = rl - dlo;
      const borrow = lo < 0 ? 1.0 : 0.0;
      rh = rh - dhi - borrow;
      rl = lo + borrow * H;
      ql += 1.0;
    }
  }
  if (dhi === 0.0 && dlo === 0.0) return [0, 0, 0, 0];
  return [qh, ql, rh, rl];
}
function pow2Halves(n) {
  let p = Math.pow(2.0, Math.min(Math.max(n, 0.0), 31.0));
  if (n >= 32.0) p = 0.0;
  return [Math.floor(p / H), fold16(p)];
}
function shrHalves(vhi, vlo, n) {
  const hi = fold16(vhi), lo = fold16(vlo);
  const neg = hi >= 32768.0;
  let magh = hi, magl = lo;
  if (neg) { const r = sub32(0.0, 0.0, hi, lo); magh = r[0]; magl = r[1]; }
  const d = pow2Halves(n);
  const q0 = divMod(magh, magl, d[0], d[1]);
  const dm1 = sub32(d[0], d[1], 0.0, 1.0);
  const adj = add32(magh, magl, dm1[0], dm1[1]);
  const qn = divMod(adj[0], adj[1], d[0], d[1]);
  if (neg) { const nr = sub32(0.0, 0.0, qn[0], qn[1]); return [fold16(nr[0]), fold16(nr[1])]; }
  return [q0[0], q0[1]];
}

const split = (v) => [(v >>> 16) & 0xffff, v & 0xffff];
const join = (hi, lo) => (((hi >>> 0) << 16) | (lo >>> 0)) >>> 0;

// open-addressing CAM (same probe sequence as the shader)
class CAM {
  constructor(cap) {
    this.cap = cap;
    this.keys = new Uint32Array(cap).fill(EMPTY);
    this.vals = new Uint32Array(cap);
    this.mask = cap - 1;
  }
  hash(k) { let h = Math.imul(k >>> 0, 2654435761) >>> 0; h = (h ^ (h >>> 16)) & this.mask; return h; }
  read(addr) {
    if (addr === EMPTY) return 0;
    let i = this.hash(addr);
    for (;;) {
      const k = this.keys[i];
      if (k === EMPTY) return 0;
      if (k === addr) return this.vals[i];
      i = (i + 1) & this.mask;
    }
  }
  write(addr, val) {
    if (addr === EMPTY) return;
    let i = this.hash(addr);
    for (;;) {
      const k = this.keys[i];
      if (k === EMPTY) { this.keys[i] = addr; this.vals[i] = val; return; }
      if (k === addr) { this.vals[i] = val; return; }
      i = (i + 1) & this.mask;
    }
  }
}

// ---- the verify step loop (mirror of verifyMain) ----
// entry: {code (u32 array [op,immHi,immLo]*), code_len, pc0, sp0, bp0, ax0,
//         mem (Map/obj addr->u32), targets ([[pc,ax,sp,bp,flags], ...])}
export function verifyEntry(entry, opts = {}) {
  const corruptAt = opts.corruptAt ?? -1;
  const memCap = opts.memCap ?? 1 << 18;
  const cam = new CAM(memCap);
  const src = entry.mem instanceof Map ? entry.mem : (entry.mem ?? entry.mem_init ?? {});
  const mem = entry.mem instanceof Map ? entry.mem : Object.entries(src)
      .map(([k, v]) => [Number(k) >>> 0, v >>> 0]);
  if (entry.mem instanceof Map) { for (const [k, v] of mem) cam.write(k, v); }
  else { for (const [k, v] of mem) cam.write(k, v); }
  let [PChi, PClo] = split(entry.pc0 >>> 0);
  let [SPhi, SPlo] = split(entry.sp0 >>> 0);
  let [BPhi, BPlo] = split((entry.bp0 ?? entry.sp0) >>> 0);
  let [AXhi, AXlo] = split((entry.ax0 ?? 0) >>> 0);
  let accepted = 0, memWrites = 0;
  const targets = entry.targets;
  const code = entry.code, codeLen = entry.code_len;

  for (let step = 0; step < targets.length; step++) {
    const t = targets[step];
    if (t[4] & 1) {  // HOST step: driver override (is_file semantics)
      [PChi, PClo] = split(t[0]); [AXhi, AXlo] = split(t[1]);
      [SPhi, SPlo] = split(t[2]); [BPhi, BPlo] = split(t[3]);
      accepted = step + 1;
      continue;
    }
    const pcInt = join(PChi, PClo);
    if (pcInt >= codeLen) break;
    const ci = pcInt * 3;
    const op = code[ci];
    const immH = code[ci + 1], immL = code[ci + 2];

    const stkV = cam.read(join(SPhi, SPlo));
    const stk = split(stkV);
    const li = split(cam.read(join(AXhi, AXlo)));
    const levBp = split(cam.read(join(BPhi, BPlo)));
    const bp4 = addK(BPhi, BPlo, 4);
    const levPc = split(cam.read(join(bp4[0], bp4[1])));

    const d1 = add32(immH, immL, immH, immL);
    const f4 = add32(d1[0], d1[1], d1[0], d1[1]);
    const pcNext = addK(PChi, PClo, 1);

    let nPc = pcNext;
    let nSp = [SPhi, SPlo];
    let nBp = [BPhi, BPlo];
    let nAx = [AXhi, AXlo];
    let wa = 0, wv = 0, wact = false, isHalt = false;
    const axm = [fold16(AXhi), fold16(AXlo)];
    const stkm = [fold16(stk[0]), fold16(stk[1])];

    switch (op) {
    case 1: nAx = [fold16(immH), fold16(immL)]; break;                       // IMM
    case 0: { const r = add32(BPhi, BPlo, f4[0], f4[1]);                     // LEA
      nAx = [fold16(r[0]), fold16(r[1])]; break; }
    case 13: { const r = sub32(SPhi, SPlo, 0.0, 4.0);                        // PSH
      nSp = r; wa = join(r[0], r[1]); wv = join(axm[0], axm[1]); wact = true; break; }
    case 9: nAx = [fold16(li[0]), fold16(li[1])]; break;                     // LI
    case 10: { const b = li[1] - 256.0 * Math.floor(li[1] / 256.0);          // LC
      if (b >= 128.0) nAx = [65535.0, H - (256.0 - b)];
      else nAx = [0.0, b];
      break; }
    case 11: case 12: { nSp = addK(SPhi, SPlo, 4);                           // SI/SC
      wa = stkV;
      if (op === 11) wv = join(axm[0], axm[1]);
      else wv = (axm[1] - 256.0 * Math.floor(axm[1] / 256.0)) >>> 0;
      wact = true; break; }
    case 25: case 26: { nSp = addK(SPhi, SPlo, 4);                           // ADD/SUB
      const r = op === 25 ? add32(stkm[0], stkm[1], axm[0], axm[1])
                          : sub32(stkm[0], stkm[1], axm[0], axm[1]);
      nAx = [fold16(r[0]), fold16(r[1])]; break; }
    case 17: case 18: case 19: case 20: case 21: case 22: {                  // EQ..GE
      nSp = addK(SPhi, SPlo, 4);
      const eq = stkm[0] === axm[0] && stkm[1] === axm[1];
      const vNeg = stkm[0] >= 32768.0, aNeg = axm[0] >= 32768.0;
      const geu = (stkm[0] > axm[0]) || (stkm[0] === axm[0] && stkm[1] >= axm[1]);
      const ge = vNeg !== aNeg ? !vNeg : geu;
      let res = 0.0;
      if (op === 17) res = eq ? 1 : 0;
      else if (op === 18) res = eq ? 0 : 1;
      else if (op === 19) res = ge ? 0 : 1;
      else if (op === 20) res = (ge && !eq) ? 1 : 0;
      else if (op === 21) res = (!ge || eq) ? 1 : 0;
      else res = ge ? 1 : 0;
      nAx = [0.0, res]; break; }
    case 2: nPc = [immH, immL]; break;                                       // JMP
    case 4: case 5: { const z = axm[0] === 0.0 && axm[1] === 0.0;            // BZ/BNZ
      const take = op === 5 ? !z : z;
      if (take) nPc = [immH, immL]; break; }
    case 3: { const r = sub32(SPhi, SPlo, 0.0, 4.0);                         // JSR
      nSp = r; nPc = [immH, immL];
      wa = join(r[0], r[1]); wv = join(pcNext[0], pcNext[1]); wact = true; break; }
    case 6: { const r = sub32(SPhi, SPlo, 0.0, 4.0);                         // ENT
      nBp = r;
      const r2 = sub32(r[0], r[1], f4[0], f4[1]);
      nSp = r2;
      wa = join(r[0], r[1]); wv = join(fold16(BPhi), fold16(BPlo)); wact = true; break; }
    case 7: nSp = add32(SPhi, SPlo, f4[0], f4[1]); break;                    // ADJ
    case 8: { nBp = levBp; nPc = levPc; nSp = addK(BPhi, BPlo, 8); break; }  // LEV
    case 14: case 15: case 16: {                                             // OR/XOR/AND
      nSp = addK(SPhi, SPlo, 4);
      let c1 = 0.0, c2 = 0.0, c3 = 0.0;
      if (op === 14) { c1 = 1; c2 = 1; c3 = -1; }
      else if (op === 15) { c1 = 1; c2 = 1; c3 = -2; }
      else c3 = 1;
      nAx = [fold16(bitSerial16(stkm[0], axm[0], c1, c2, c3)),
             fold16(bitSerial16(stkm[1], axm[1], c1, c2, c3))];
      break; }
    case 23: { nSp = addK(SPhi, SPlo, 4);                                    // SHL
      const n = Math.min(axm[1], 63.0);
      const p2 = pow2Halves(n);
      const r = limbMul(stkm[0], stkm[1], p2[0], p2[1]);
      nAx = [fold16(r[0]), fold16(r[1])]; break; }
    case 24: { nSp = addK(SPhi, SPlo, 4);                                    // SHR
      const n = Math.min(axm[1], 63.0);
      const r = shrHalves(stkm[0], stkm[1], n);
      nAx = [fold16(r[0]), fold16(r[1])]; break; }
    case 27: { nSp = addK(SPhi, SPlo, 4);                                    // MUL
      const r = limbMul(stkm[0], stkm[1], axm[0], axm[1]);
      nAx = [fold16(r[0]), fold16(r[1])]; break; }
    case 28: case 29: { nSp = addK(SPhi, SPlo, 4);                           // DIV/MOD
      const q = divMod(stkm[0], stkm[1], axm[0], axm[1]);
      if (op === 28) nAx = [fold16(q[0]), fold16(q[1])];
      else nAx = [fold16(q[2]), fold16(q[3])];
      break; }
    case 38: isHalt = true; break;                                           // HALT
    default: break;                                                          // NOP/blank
    }

    if (wact) { cam.write(wa, wv); memWrites++; }
    PChi = nPc[0]; PClo = nPc[1];
    SPhi = nSp[0]; SPlo = nSp[1];
    BPhi = nBp[0]; BPlo = nBp[1];
    AXhi = nAx[0]; AXlo = nAx[1];

    let want = [t[0], t[1], t[2], t[3]];
    if (step === corruptAt) want[1] = (want[1] ^ 0x5a5a) >>> 0;  // negative control
    const gotPc = join(PChi, PClo);
    const gotAx = join(fold16(AXhi), fold16(AXlo));
    const gotSp = join(fold16(SPhi), fold16(SPlo));
    const gotBp = join(fold16(BPhi), fold16(BPlo));
    let bad = gotPc !== want[0] || gotAx !== want[1] || gotSp !== want[2] || gotBp !== want[3];
    if (isHalt) bad = gotAx !== want[1];
    if (bad) {
      return { accepted, badStep: step, got: [gotPc, gotAx, gotSp, gotBp],
               want, memWrites };
    }
    accepted = step + 1;
  }
  return { accepted, badStep: -1, memWrites };
}

// ---- CLI ----
if (process.argv[1] && process.argv[1].endsWith("mirror.mjs")) {
  const args = process.argv.slice(2);
  const path = args[0];
  const corrupt = args.includes("--corrupt") ? parseInt(args[args.indexOf("--corrupt") + 1]) : -1;
  const bench = args.includes("--bench");
  const J = JSON.parse(readFileSync(path, "utf8"));
  const t0 = process.hrtime.bigint();
  const r = verifyEntry(J, { corruptAt: corrupt });
  const dt = Number(process.hrtime.bigint() - t0) / 1e9;
  if (bench) {
    // re-run for steady-state step rate
    const t1 = process.hrtime.bigint();
    for (let i = 0; i < 3; i++) verifyEntry(J, {});
    const dt2 = Number(process.hrtime.bigint() - t1) / 1e9;
    console.log(JSON.stringify({ ...r, n_steps: J.n_steps, s: +dt2.toFixed(3),
      steps_per_s: Math.round((3 * J.n_steps) / dt2) }));
  } else {
    console.log(JSON.stringify({ name: J.name, n_steps: J.n_steps, ...r,
      PASS: r.accepted === J.n_steps }));
  }
}
