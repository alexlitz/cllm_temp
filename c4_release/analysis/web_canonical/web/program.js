// program.js -- load a C4IMG32 Doom image and translate it to the machine ISA.
// *[draft -- AI-written, pending review]*
//
// DRIVER-SIDE code (not part of any model): a line-for-line port of
//   analysis/speculation_all/doom/vendor/translate.py      translate_doom        (title image)
//   c4_min/doom_indefinite/translate_signed.py            translate_doom_signed (looping E1M1 image)
// The translation is the same instruction-stream rewrite the Python verifiers use
// (8-byte-slot doom ABI -> the machine's 4-byte slots; signed DIV/MOD bridged to the
// machine's unsigned DIV/MOD by helper routines in the machine's own ISA).  Gated equal
// to the Python output by sha256 over (op, imm & 0xffffffff) pairs
// (gates/gate_translation.mjs vs results/translation_reference.json).

export const MASK = 0xffffffff;
export const TWO32 = 4294967296;

const LEA = 0, IMM = 1, JMP = 2, JSR = 3, BZ = 4, BNZ = 5, ENT = 6, ADJ = 7, LEV = 8;
const SI = 11, SC = 12, PSH = 13, LT = 19, SUB = 26, DIV = 28, MOD = 29;
const OPEN = 30, READ = 31, CLOS = 32, PRTF = 33, MALC = 34, EXIT = 38;
const LSEEK = 40, FSTAT = 41, GETCHAR = 64, PUTCHAR = 65;
const SYSCALL_OPS = new Set([OPEN, READ, CLOS, PRTF, LSEEK, FSTAT, GETCHAR, PUTCHAR]);
const isPopOp = (op) => (op >= 14 && op <= 29) || op === SI || op === SC;

export function loadC4img(bytes) {
  const b = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const magic = String.fromCharCode(...b.subarray(0, 7));
  if (magic !== "C4IMG32" || b[7] !== 0) throw new Error("not a C4IMG32 image");
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  const u32 = (o) => dv.getUint32(o, true);
  const nCode = u32(8), nData = u32(12), dataBase = u32(16), stackTop = u32(20);
  const memSize = u32(24), nArgc = u32(28);
  let off = 32;
  const ops = new Int32Array(nCode);
  const imms = new Float64Array(nCode); // signed int64 imm (exact: |imm| < 2^53 here)
  for (let i = 0; i < nCode; i++) {
    let op = dv.getInt8(off + 9 * i);
    if (op < 0) op += 256;
    ops[i] = op;
    imms[i] = Number(dv.getBigInt64(off + 9 * i + 1, true));
  }
  off += 9 * nCode;
  const data = b.slice(off, off + nData);
  off += nData;
  const argcAt = new Map();
  for (let i = 0; i < nArgc; i++) argcAt.set(u32(off + 8 * i), u32(off + 8 * i + 4));
  if (off + 8 * nArgc !== b.length) throw new Error("trailing bytes in image");
  return { ops, imms, data, argcAt, dataBase, stackTop, memSize, nCode };
}

function floorDiv4(v) { return Math.floor(v / 4); }

// signed helper routines of translate_signed.helper(op, base)
function signedHelper(op, base) {
  const L = [];
  const e = (o, i = 0) => L.push([o, i]);
  const X = 3, Y = 2, N = -1, Q = -2;
  const negSlot = (slot) => { e(LEA, slot); e(PSH); e(IMM, 0); e(PSH); e(LEA, slot); e(9); e(SUB); e(SI); };
  e(ENT, 1);
  e(LEA, N); e(PSH); e(IMM, 0); e(SI);
  e(LEA, X); e(9); e(PSH); e(IMM, 0); e(LT); e(BZ, "L1");
  negSlot(X);
  e(LEA, N); e(PSH); e(IMM, 1); e(SI);
  const labels = { L1: L.length };
  e(LEA, Y); e(9); e(PSH); e(IMM, 0); e(LT); e(BZ, "L2");
  negSlot(Y);
  if (op === DIV) { e(LEA, N); e(PSH); e(IMM, 1); e(PSH); e(LEA, N); e(9); e(SUB); e(SI); }
  labels.L2 = L.length;
  e(LEA, X); e(9); e(PSH); e(LEA, Y); e(9); e(op);
  e(PSH);
  e(LEA, N); e(9); e(BZ, "L3");
  e(IMM, 0); e(PSH); e(LEA, Q); e(9); e(SUB); e(8 /* LEV */);
  labels.L3 = L.length;
  e(LEA, Q); e(9); e(8 /* LEV */);
  return L.map(([o, i]) => [o, typeof i === "string" ? base + labels[i] : i]);
}

// signed=false: translate.translate_doom ; signed=true: translate_signed.translate_doom_signed
export function translate(img, signed) {
  const { ops, imms, argcAt } = img;
  const n = ops.length;
  const tlen = (i) => {
    const op = ops[i];
    if (op === PSH) return 2;
    if (op === JSR) return 4;
    if (signed && (op === DIV || op === MOD)) return 3;
    if (!signed && (op === LEA || op === ENT || op === ADJ)) return 1;
    if (isPopOp(op)) return 2;
    return 1;
  };
  const start = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) start[i + 1] = start[i] + tlen(i);
  const outOp = [], outImm = [], src = [];
  const emit = (op, imm, s) => { outOp.push(op); outImm.push(imm); src.push(s); };
  let sdivAt = 0, smodAt = 0, sdiv = null, smod = null;
  if (signed) {
    sdivAt = start[n];
    sdiv = signedHelper(DIV, sdivAt);
    smodAt = sdivAt + sdiv.length;
    smod = signedHelper(MOD, smodAt);
  }
  for (let i = 0; i < n; i++) {
    const op = ops[i], imm = imms[i], s = i;
    if (op === PSH) { emit(PSH, 0, -1); emit(PSH, 0, s); }
    else if (op === JSR) { emit(PSH, 0, -1); emit(PSH, 0, -1); emit(JSR, start[imm], s); emit(ADJ, 2, -1); }
    else if (op === LEA || op === ENT || op === ADJ) {
      if (signed && imm % 4 !== 0) throw new Error("unaligned imm");
      emit(op, floorDiv4(imm), s);
    }
    else if (signed && (op === DIV || op === MOD)) {
      emit(PSH, 0, -1); emit(JSR, op === DIV ? sdivAt : smodAt, s); emit(ADJ, 3, -1);
    }
    else if (isPopOp(op)) { emit(op, imm, s); emit(ADJ, 1, -1); }
    else if (op === LEV) emit(LEV, 0, s);
    else if (op === JMP || op === BZ || op === BNZ) emit(op, start[imm], s);
    else if (SYSCALL_OPS.has(op)) emit(op, argcAt.has(i) ? argcAt.get(i) : 0, s);
    else if (op === MALC) emit(EXIT, imm, s);
    else emit(op, imm, s);
  }
  if (signed) {
    if (outOp.length !== sdivAt) throw new Error("translation length mismatch");
    for (const [o, i] of sdiv.concat(smod)) emit(o, i, -1);
  }
  const N = outOp.length;
  const tops = new Int32Array(N);
  const timm = new Float64Array(N); // the machine's CodeCAM imm: float(imm & 0xffffffff)
  for (let k = 0; k < N; k++) {
    tops[k] = outOp[k];
    const v = outImm[k];
    timm[k] = v - TWO32 * Math.floor(v / TWO32);
  }
  return { ops: tops, imms: timm, src: Int32Array.from(src), n: N };
}

// sha256 over (op u32le, imm u32le) pairs -- the same digest export_images.py writes.
export function translationBytes(t) {
  const buf = new Uint8Array(8 * t.n);
  const dv = new DataView(buf.buffer);
  for (let k = 0; k < t.n; k++) {
    dv.setUint32(8 * k, t.ops[k] & 0xff, true);
    dv.setUint32(8 * k + 4, t.imms[k] >>> 0, true);
  }
  return buf;
}
