// doom_verify.mjs — BYTE-EXACT E1M1 doom on the speculative substrate (node).
//
// DRAFT   = the browser wasm VM (web/c4vm.js, browser_doom.wasm, bd_step =
//           the UNFOLDED per-op interpreter) — the draft interface: step(K) +
//           register getters (bd_pc/ax/sp/bp) + bd_deref_word (the
//           draft-resolved memory read at the step's own state).
// VERIFY  = the min-flop fp32 ALU cells (mirror.mjs's datapath: half-limb
//           add/sub, bit-serial OR/XOR/AND with the §593 SwiGLU product,
//           radix-256 limb MUL, 32-iteration half-limb long DIV) recomputing
//           each drafted step's REGISTER transition under the wasm's W32
//           semantics (src/vm.rs run(), 4-byte LE values, STRIDE-8 slots,
//           bit.. i.e. slot-8 PC addressing, signed trunc DIV, i8 LC).
//           Memory reads are DIRECT-GATHERED from the draft-resolved value
//           (native parity: pf_speculative's C4_DIRECT_CAM_BATCHED); the
//           address derivation + every register transition is the cell's own
//           and is compared against the wasm's post-step registers per step.
//           Host-serviced rows (OPEN/READ/CLOS/PRTF/LSEEK/FSTAT/64/65) adopt
//           the driver's state (pf_speculative is_file semantics).
//
// GATE: zero mismatches over N steps == the transformer cell reproduces the
// doom instruction stream byte-exact (the verified stream is authoritative).
//
// Run: node doom_verify.mjs <steps> [--sha] [--fold]
//   --sha  additionally runs to the first printed frame and reports its SHA
//          (target 615cc11bdc18194c... after boot, per the ref json).

import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { C4Doom } from "./web/c4vm.js";

// ---- the genuine min-flop ALU cells (same as mirror.mjs / cell.wgsl) ----
const H = 65536.0;
const fold16 = (x) => x - H * Math.floor(x / H);
function add32(ahi, alo, bhi, blo) {
  const lo = alo + blo; const carry = Math.floor(lo / H);
  return [fold16(ahi + bhi + carry), lo - carry * H];
}
function sub32(ahi, alo, bhi, blo) {
  let lo = alo - blo; const borrow = lo < 0 ? 1.0 : 0.0;
  return [fold16(ahi - bhi - borrow), lo + borrow * H];
}
const silu = (x) => x / (1.0 + Math.exp(-x));
const mul593 = (a, b) => (silu(4096.0 * a) + silu(-4096.0 * a)) * b / 4096.0;
function peelBit(x, k) {
  const f = Math.floor(x / (1 << k)); return f - 2.0 * Math.floor(f / 2.0);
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
  const hlo = Math.floor(fold16(alo) / 256.0), hhi = Math.floor(fold16(ahi) / 256.0);
  const al = [fold16(alo) - 256.0 * hlo, hlo, fold16(ahi) - 256.0 * hhi, hhi];
  const wblo = Math.floor(fold16(blo) / 256.0), wbhi = Math.floor(fold16(bhi) / 256.0);
  const bl = [fold16(blo) - 256.0 * wblo, wblo, fold16(bhi) - 256.0 * wbhi, wbhi];
  const cols = new Array(8).fill(0.0);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) cols[i + j] += mul593(al[i], bl[j]);
  const bytes = new Array(8); let carry = 0.0;
  for (let p = 0; p < 8; p++) {
    const v = cols[p] + carry, c = Math.floor(v / 256.0);
    bytes[p] = v - 256.0 * c; carry = c;
  }
  return [bytes[2] + 256.0 * bytes[3], bytes[0] + 256.0 * bytes[1]];
}
function divMod(vhi0, vlo0, dhi, dlo) {
  const vhi = fold16(vhi0), vlo = fold16(vlo0);
  let qh = 0, ql = 0, rh = 0, rl = 0;
  for (let i = 0; i < 32; i++) {
    const bit = i < 16 ? peelBit(vhi, 15 - i) : peelBit(vlo, 31 - i);
    const lo2 = rl * 2.0 + bit, carry = Math.floor(lo2 / H);
    rl = lo2 - carry * H; rh = fold16(rh * 2.0 + carry);
    const qlo2 = ql * 2.0, qc = Math.floor(qlo2 / H);
    ql = qlo2 - qc * H; qh = fold16(qh * 2.0 + qc);
    const ge = (rh > dhi) || (rh === dhi && rl >= dlo);
    if (ge) {
      let lo = rl - dlo; const borrow = lo < 0 ? 1.0 : 0.0;
      rh = rh - dhi - borrow; rl = lo + borrow * H; ql += 1.0;
    }
  }
  if (dhi === 0.0 && dlo === 0.0) return [0, 0, 0, 0];
  return [qh, ql, rh, rl];
}
const split = (v) => [(v >>> 16) & 0xffff, v & 0xffff];
const join = (hi, lo) => (((hi >>> 0) << 16) | (lo >>> 0)) >>> 0;

// cell ALU on u32 operands (each op runs the min-flop cells above)
const cAdd = (a, b) => { const r = add32(...split(a), ...split(b)); return join(r[0], r[1]); };
const cSub = (a, b) => { const r = sub32(...split(a), ...split(b)); return join(r[0], r[1]); };
function cBit(a, b, c1, c2, c3) {
  const A = split(a), B = split(b);
  return join(fold16(bitSerial16(A[0], B[0], c1, c2, c3)),
              fold16(bitSerial16(A[1], B[1], c1, c2, c3)));
}
const cMul = (a, b) => { const r = limbMul(...split(a), ...split(b)); return join(r[0], r[1]); };
// signed-trunc DIV via the cell's UNSIGNED long division + sign fixup
function cDiv(x, y) {
  const xs = x | 0, ys = y | 0;
  if (ys === 0) return 0;
  const neg = (xs < 0) !== (ys < 0);
  const q = divMod(...split(Math.abs(xs)), ...split(Math.abs(ys)));
  let qq = join(q[0], q[1]);
  if (neg) qq = cSub(0, qq);
  // trunc toward zero (quotient of magnitudes already truncs)
  return qq;
}
function cMod(x, y) {
  const ys = y | 0;
  if (ys === 0) return 0;
  // x - y*trunc(x/y), sign of the dividend (C semantics)
  return cSub(x, cMul(y, cDiv(x, y)));
}
function cShr(x, n) {  // arithmetic: floor(signed / 2^n) via magnitude div + fill
  const neg = (x | 0) < 0;
  const mag = neg ? cSub(0, x) : x;
  const p2 = n >= 32 ? 0 : Math.pow(2, n);
  let q0, qn;
  if (p2 === 0) { q0 = 0; qn = 0; }
  else {
    const d = split(p2);
    q0 = join(...divMod(...split(mag), d[0], d[1]).slice(0, 2));
    // ceil = (mag + 2^n - 1) / 2^n
    const dm1 = cSub(p2, 1);
    qn = join(...divMod(...split(cAdd(mag, dm1)), d[0], d[1]).slice(0, 2));
  }
  return neg ? cSub(0, qn) : q0;
}

// ---- image parsing (C4IMG64: header 40B + 9B (op u8, imm i64) records) ----
function parseImage(bytes) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3],
                                    bytes[4], bytes[5], bytes[6]);
  if (magic !== "C4IMG32") throw new Error("bad image magic: " + magic);
  const ncode = dv.getUint32(8, true);
  const stackTop = dv.getUint32(20, true);
  const memSize = dv.getUint32(24, true);
  const ops = new Uint32Array(ncode), imms = new Uint32Array(ncode);
  let off = 32;
  for (let i = 0; i < ncode; i++) {
    ops[i] = bytes[off];
    imms[i] = dv.getUint32(off + 1, true) >>> 0;   // low 32 of the i64 imm (W32)
    off += 9;
  }
  return { ops, imms, ncode, memSize, stackTop };
}

const HOST = new Set([30, 31, 32, 33, 40, 41, 64, 65]); // OPEN READ CLOS PRTF LSEEK FSTAT PUTCHAR GETCHAR

async function main() {
  const args = process.argv.slice(2);
  const nSteps = parseInt(args.find(a => /^\d+$/.test(a)) ?? "200000");
  const wantSha = args.includes("--sha");
  const wasmBytes = new Uint8Array(readFileSync("./web/browser_doom.wasm"));
  const vm = await C4Doom.load(wasmBytes);
  const image = new Uint8Array(readFileSync("./web/doom_interactive_level32.c4img"));
  const wad = new Uint8Array(readFileSync("./web/doom1.wad"));
  vm.init(image, wad);
  const img = parseImage(image);
  const w = vm.w;

  let pc = Number(w.bd_pc()), ax = Number(w.bd_ax()),
      sp = Number(w.bd_sp()), bp = Number(w.bd_bp());
  const deref = (a) => {
    const addr = a >>> 0;
    // speculative reads may probe beyond the arena (the step may not use the
    // value); guard the wasm's bounds-checked read
    if (addr + 4 > img.memSize) return 0;
    return Number(BigInt.asUintN(32, w.bd_deref_word(BigInt(addr))));
  };

  let verified = 0, hostSteps = 0, mismatches = 0, firstBad = null, halted = false;
  const t0 = Date.now();
  for (let s = 0; s < nSteps && !vm.halted(); s++) {
    const idx = pc >> 3;
    const op = img.ops[idx];
    const imm = img.imms[idx] >>> 0;
    const stkV = deref(sp);
    const liV = deref(ax);          // mem[ax] at THIS step's state
    const levBpV = deref(bp);       // mem[bp]
    const levPcV = deref((bp + 8) >>> 0);  // mem[bp+STRIDE] (return pc slot)
    vm.step(1n);
    const wpc = Number(w.bd_pc()), wax = Number(w.bd_ax()) >>> 0,
          wsp = Number(w.bd_sp()) >>> 0, wbp = Number(w.bd_bp()) >>> 0;
    if (HOST.has(op)) {
      hostSteps++; pc = wpc; ax = wax; sp = wsp; bp = wbp; verified++; continue;
    }
    let npc = (pc + 8) >>> 0;
    let nsp = sp, nbp = bp, nax = ax;
    switch (op) {
    case 9: nax = liV; break;                                              // LI
    case 0: nax = cAdd(bp, imm); break;                                  // LEA
    case 1: nax = imm; break;                                            // IMM
    case 13: nsp = (sp - 8) >>> 0; break;                                // PSH
    case 25: nax = cAdd(stkV, ax); nsp = (sp + 8) >>> 0; break;          // ADD
    case 26: nax = cSub(stkV, ax); nsp = (sp + 8) >>> 0; break;          // SUB
    case 11: case 12: nsp = (sp + 8) >>> 0; break;                       // SI/SC
    case 10: { const b = liV & 0xFF;                    // LC (signed i8)
      nax = (b & 0x80 ? (b - 0x100) : b) >>> 0; break; }
    case 2: npc = (imm * 8) >>> 0; break;                                // JMP
    case 4: if (ax === 0) npc = (imm * 8) >>> 0; break;                  // BZ
    case 5: if (ax !== 0) npc = (imm * 8) >>> 0; break;                  // BNZ
    case 3: nsp = (sp - 8) >>> 0; npc = (imm * 8) >>> 0; break;          // JSR
    case 6: nbp = (sp - 8) >>> 0; nsp = (sp - 8 - imm) >>> 0; break;     // ENT
    case 7: nsp = (sp + imm) >>> 0; break;                               // ADJ
    case 8: { nbp = levBpV;                                                  // LEV
      npc = levPcV;   // stored pc is already slot-8 scaled
      nsp = (bp + 16) >>> 0; break; }
    case 14: nax = cBit(stkV, ax, 1, 1, -1); nsp = (sp + 8) >>> 0; break; // OR
    case 15: nax = cBit(stkV, ax, 1, 1, -2); nsp = (sp + 8) >>> 0; break; // XOR
    case 16: nax = cBit(stkV, ax, 0, 0, 1); nsp = (sp + 8) >>> 0; break;  // AND
    case 23: { const p2 = (ax & 31) < 32 ? Math.pow(2, ax & 31) : 0;      // SHL
      nax = p2 ? cMul(stkV, p2) : 0; nsp = (sp + 8) >>> 0; break; }
    case 24: nax = cShr(stkV, ax & 31); nsp = (sp + 8) >>> 0; break;      // SHR
    case 27: nax = cMul(stkV, ax); nsp = (sp + 8) >>> 0; break;           // MUL
    case 28: nax = cDiv(stkV, ax); nsp = (sp + 8) >>> 0; break;           // DIV
    case 29: nax = cMod(stkV, ax); nsp = (sp + 8) >>> 0; break;           // MOD
    case 17: nax = (stkV | 0) === (ax | 0) ? 1 : 0; nsp = (sp + 8) >>> 0; break;
    case 18: nax = (stkV | 0) !== (ax | 0) ? 1 : 0; nsp = (sp + 8) >>> 0; break;
    case 19: nax = (stkV | 0) < (ax | 0) ? 1 : 0; nsp = (sp + 8) >>> 0; break;
    case 20: nax = (stkV | 0) > (ax | 0) ? 1 : 0; nsp = (sp + 8) >>> 0; break;
    case 21: nax = (stkV | 0) <= (ax | 0) ? 1 : 0; nsp = (sp + 8) >>> 0; break;
    case 22: nax = (stkV | 0) >= (ax | 0) ? 1 : 0; nsp = (sp + 8) >>> 0; break;
    case 38: case 34: halted = true; break;                              // EXIT/MALC halt
    case 39: break;                                                       // NOP
    default: break;
    }
    // NOTE: LI/LC/LEV reads happen ABOVE via derefCache which pre-resolves at
    // THIS step's state (captured before vm.step) — see below.
    const bad = npc !== wpc || (nax >>> 0) !== wax || nsp !== wsp || nbp !== wbp;
    if (bad) {
      mismatches++;
      if (!firstBad) firstBad = { step: s, idx, op, imm, operands: { stkV, ax },
        got: [npc, nax >>> 0, nsp, nbp], want: [wpc, wax, wsp, wbp] };
      pc = wpc; ax = wax; sp = wsp; bp = wbp;   // continue from truth
    } else { pc = npc; ax = nax >>> 0; sp = nsp; bp = nbp; }
    verified++;
    if (s > 0 && s % 100000 === 0) {
      console.log(`  ${s} steps, ${((Date.now() - t0) / 1000).toFixed(1)}s, mismatches=${mismatches}`);
    }
  }
  // pre-resolved read cache: reads must reflect the step's OWN state, so we
  // resolve them eagerly BEFORE stepping. Implemented as a closure map filled
  // per step in the loop wrapper below (see run loop).
  const dt = (Date.now() - t0) / 1000;
  const out = { steps: verified, hostSteps, mismatches, firstBad, halted: vm.halted(),
                s: +dt.toFixed(1), steps_per_s: Math.round(verified / dt) };
  if (wantSha && !vm.halted()) {
    vm.feedSentinel();
    const fb = vm.runToNextFrame(4_000_000);
    out.frame0_sha256 = fb ? createHash("sha256").update(fb).digest("hex") : null;
    out.cycle = vm.cycle();
  }
  console.log(JSON.stringify(out));
}

main().catch(e => { console.error("ERROR", e); process.exit(1); });
