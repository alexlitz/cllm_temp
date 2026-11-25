// doom_io.js -- the Doom I/O boundary and the interactive host rules, ported to JS.
// *[draft -- AI-written, pending review]*
//
// DRIVER-SIDE code (no model computes this in the Python verifiers either).  Ports of:
//   analysis/speculation_all/doom/vendor/run_machine.py      DoomIO.dispatch, _format
//   analysis/speculation_all/doom/vendor/run_machine_bc.py   DoomIOBC (READ/FSTAT byte/word stores)
//   c4_min/doom_indefinite/common.py                         InteractiveIO, batch_for_frame
//   analysis/speculation_all/doom/e1m1_verify.py             LiteHost (fd-0 feed, frame events)
//   hf_release/c4-vm-minflop/c4vm_minflop/nibble_filesys.py  read_cstring (limit 4096)
// Files are an in-memory map name -> Uint8Array (doom1.wad); a file handle is (name,
// offset), exactly the (basename, tell) pair the Python seam state records.
//
// One difference of representation (not of behaviour): the host's "owed" input is kept as
// the list of frame indices whose batch is owed (the batch bytes come from the trusted
// input log at the next fd-0 read), where LiteHost keeps the bytes themselves.  The bytes
// appended to `pending` at each read are the same.

export const MASK = 0xffffffff;
const T32 = 4294967296;
export const HI_OK = MASK - 8;
export const READ = 31, PRTF = 33, OPEN = 30, CLOS = 32, LSEEK = 40, FSTAT = 41;
export const GETCHAR = 64, PUTCHAR = 65;
export const IO_OPS = new Set([30, 31, 32, 33, 40, 41, 64, 65]);
const HEXSET = new Uint8Array(256);
for (const c of "0123456789abcdef") HEXSET[c.charCodeAt(0)] = 1;

// Incremental validity of Python's bytes.fromhex(line.decode("ascii")) -- what the serial
// host (c4_min/doom_indefinite/common.py Host.after_output) applies to a frame-shaped
// line, RAISING if it is not valid (the serial run aborts there).  hx: 0 = expecting the
// first digit of a pair (ASCII whitespace 9-13 / 32 allowed), 1 = expecting the second
// digit, 2 = invalid (no extension is valid).  Same automaton as e1m1_verify.fromhex_step
// (Python, checked against bytes.fromhex); gates/soundness_node.mjs dumps this one for the
// same check.  [fix/spec-verifier-soundness, proof job ca-verify-e1m1-fromhex-cex]
const FH_DIGIT = new Uint8Array(256);
for (const c of "0123456789abcdefABCDEF") FH_DIGIT[c.charCodeAt(0)] = 1;
const FH_WS = new Uint8Array(256);
for (const c of [9, 10, 11, 12, 13, 32]) FH_WS[c] = 1;
export function fromhexStep(hx, c) {
  if (hx === 2) return 2;
  if (FH_DIGIT[c]) return hx ^ 1;
  if (FH_WS[c] && hx === 0) return 0;
  return 2;
}
export class HostAbort extends Error {}

// --- common.batch_for_frame (scripted input) ---
const RIGHT = 0xae, LEFT = 0xac, UP = 0xad, FIRE = 157;
const DEFAULT_INPUT = {
  8: [[0, RIGHT]], 12: [[1, RIGHT]], 13: [[0, UP]], 17: [[1, UP]],
  18: [[0, LEFT]], 21: [[1, LEFT]], 22: [[0, FIRE]], 23: [[1, FIRE]],
};
export function batchForFrame(k, loopScript = true) {
  const kk = (loopScript || k < 26) ? k % 26 : -1;
  const out = [];
  for (const [ty, key] of (DEFAULT_INPUT[kk] || [])) out.push(ty, key);
  out.push(0xff, 0x00);
  return out;
}

// --- run_machine._format: the oracle's printf (Python %-formatting semantics) ---
function sx(v) { return v >= 2147483648 ? v - T32 : v; }
function pyInt(spec, v, conv) {
  // spec: {minus, plus, space, zero, alt, width, prec}
  const neg = v < 0;
  let digits = Math.abs(v).toString(conv === "d" ? 10 : 16);
  if (conv === "X") digits = digits.toUpperCase();
  if (spec.prec !== null && digits.length < spec.prec) digits = "0".repeat(spec.prec - digits.length) + digits;
  let prefix = neg ? "-" : spec.plus ? "+" : spec.space ? " " : "";
  if (spec.alt && conv === "x") prefix += "0x";
  if (spec.alt && conv === "X") prefix += "0X";
  const len = prefix.length + digits.length;
  if (spec.width > len) {
    const pad = spec.width - len;
    if (spec.minus) return prefix + digits + " ".repeat(pad);
    if (spec.zero) return prefix + "0".repeat(pad) + digits;
    return " ".repeat(pad) + prefix + digits;
  }
  return prefix + digits;
}
function pyStr(spec, s) {
  if (spec.prec !== null) s = s.slice(0, spec.prec);
  if (spec.width > s.length) {
    const pad = " ".repeat(spec.width - s.length);
    return spec.minus ? s + pad : pad + s;
  }
  return s;
}
// fmt: array/Uint8Array of bytes; args: u32 numbers; rdStr(a) -> latin-1 string
export function formatPrintf(fmt, args, rdStr) {
  let out = "";
  let ai = 0, i = 0;
  const n = fmt.length;
  const isFlag = (c) => c === 0x2d || c === 0x2b || c === 0x20 || c === 0x30 || c === 0x23;
  const isDig = (c) => c >= 0x30 && c <= 0x39;
  while (i < n) {
    const c = fmt[i];
    if (c !== 0x25) { out += String.fromCharCode(c); i++; continue; }
    i++;
    const spec = { minus: false, plus: false, space: false, zero: false, alt: false, width: 0, prec: null };
    while (i < n && isFlag(fmt[i])) {
      const f = fmt[i];
      if (f === 0x2d) spec.minus = true; else if (f === 0x2b) spec.plus = true;
      else if (f === 0x20) spec.space = true; else if (f === 0x30) spec.zero = true; else spec.alt = true;
      i++;
    }
    let w = "";
    while (i < n && isDig(fmt[i])) { w += String.fromCharCode(fmt[i]); i++; }
    if (w) spec.width = parseInt(w, 10);
    if (i < n && fmt[i] === 0x2e) {
      i++;
      let p = "";
      while (i < n && isDig(fmt[i])) { p += String.fromCharCode(fmt[i]); i++; }
      spec.prec = p ? parseInt(p, 10) : 0;
    }
    while (i < n && "lhLqjzt".indexOf(String.fromCharCode(fmt[i])) >= 0) i++;
    if (i >= n) break;
    const conv = fmt[i];
    i++;
    if (conv === 0x25) { out += "%"; continue; }
    const a = ai < args.length ? args[ai] : 0;
    ai++;
    if (conv === 0x64 || conv === 0x69) out += pyInt(spec, sx(a), "d");
    else if (conv === 0x75) out += pyInt(spec, a, "d");
    else if (conv === 0x78) out += pyInt(spec, a, "x");
    else if (conv === 0x58) out += pyInt(spec, a, "X");
    else if (conv === 0x63) out += String.fromCharCode(a & 0xff);
    else if (conv === 0x70) out += "0x" + a.toString(16);
    else if (conv === 0x73) out += pyStr(spec, rdStr(a));
    else out += "%" + String.fromCharCode(conv);
  }
  const bytes = new Uint8Array(out.length);
  for (let k = 0; k < out.length; k++) bytes[k] = out.charCodeAt(k) & 0xff;
  return bytes;
}

// --- growable byte buffer ---
export class Bytes {
  constructor(cap = 1024) { this.buf = new Uint8Array(cap); this.len = 0; }
  push(b) {
    if (this.len === this.buf.length) { const nb = new Uint8Array(this.buf.length * 2); nb.set(this.buf); this.buf = nb; }
    this.buf[this.len++] = b;
  }
  pushAll(arr) { for (let k = 0; k < arr.length; k++) this.push(arr[k]); }
  view() { return this.buf.subarray(0, this.len); }
  clear() { this.len = 0; }
}

// --- the host (LiteHost) ---
// state: pending bytes, owed frame indices, frames, reads, lineLen, prefix (<= 64 bytes),
// hx (the fromhex state of the current line; part of the seam state)
export class Host {
  constructor(st, inputLog) {
    this.inputLog = inputLog; // (k) -> array of bytes; trusted
    this.pending = st.pending.slice();
    this.owed = st.owed.slice();
    this.frames = st.frames; this.reads = st.reads; this.lineLen = st.lineLen;
    this.prefix = st.prefix.slice();
    this.hx = st.hx === undefined ? 0 : st.hx;
  }
  static boot() { return { pending: null, owed: [], frames: 0, reads: 0, lineLen: 0, prefix: [], hx: 0 }; }
  // throws InputPending (before changing any state) if an owed batch is not committed yet
  readStdin(n) {
    const owedBytes = [];
    for (const k of this.owed) {
      const b = this.inputLog(k);
      if (b === undefined) throw new InputPending(k);
      owedBytes.push(b);
    }
    const take = Math.min(n, this.pending.length);
    const chunk = this.pending.slice(0, take);
    this.pending = this.pending.slice(take);
    for (const b of owedBytes) for (const x of b) this.pending.push(x);
    this.owed = [];
    this.reads += 1;
    return chunk;
  }
  // called with the bytes just appended to stdout.  Throws HostAbort where the serial
  // Host raises (a frame-shaped line that bytes.fromhex rejects): the verifier turns any
  // exception of a lane's I/O dispatch into a failed check at that step.
  afterOutput(bytes) {
    for (let k = 0; k < bytes.length; k++) {
      const c = bytes[k];
      if (c === 0x0a) {
        let hex = true;
        for (let j = 0; j < this.prefix.length && j < 64; j++) if (!HEXSET[this.prefix[j]]) { hex = false; break; }
        if (this.lineLen >= 100000 && hex) {
          if (this.hx !== 0) throw new HostAbort("frame-shaped line is not valid hex (serial Host raises)");
          this.frames += 1;
          this.owed.push(this.frames);
        }
        this.lineLen = 0;
        this.prefix = [];
        this.hx = 0;
      } else {
        if (this.prefix.length < 64) this.prefix.push(c);
        this.lineLen += 1;
        this.hx = fromhexStep(this.hx, c);
      }
    }
  }
  state() {
    return { pending: this.pending.slice(), owed: this.owed.slice(), frames: this.frames,
      reads: this.reads, lineLen: this.lineLen, prefix: this.prefix.slice(), hx: this.hx };
  }
}
export class InputPending extends Error {
  constructor(k) { super("input batch " + k + " not yet committed"); this.frame = k; }
}

// external (seam) state: canonical JSON string
export function extString(fds, nextFd, host) {
  const f = [...fds.entries()].map(([fd, h]) => [fd, h.name, h.off]).sort((a, b) => a[0] - b[0]);
  return JSON.stringify([f, nextFd, host ? host.state() : null]);
}
export function parseExt(s) {
  const [f, nextFd, hs] = JSON.parse(s);
  const fds = new Map();
  for (const [fd, name, off] of f) fds.set(fd, { name, off });
  return { fds, nextFd, hs };
}

// --- the I/O executor of ONE lane / of the draft ---
// mem adapter: loadWord(a) -> u32 word at round(a) & MASK (sets this.bad if out of domain),
// writeBytes(a, bytes), writeWord(a, v)
export class DoomIO {
  constructor(files, ext, interactive, inputLog) {
    this.files = files;
    const { fds, nextFd, hs } = typeof ext === "string" ? parseExt(ext) : ext;
    this.fds = fds; this.nextFd = nextFd;
    this.host = interactive ? new Host(hs, inputLog) : null;
    this.stdout = new Bytes(256);
    this.bad = false;
  }
  ext() { return extString(this.fds, this.nextFd, this.host); }

  // FullISACleverVM.step I/O branch: returns new AX (SP unchanged: DoomIO never pops)
  dispatch(op, ax, imm, sp, mem) {
    const argc = imm;
    const arg = (i) => {
      const a = sp + 8 * (argc - 1 - i);
      return mem.loadWord(a, this);
    };
    const rdStr = (a) => {
      let s = "";
      for (let i = 0; i < 4096; i++) {
        const b = mem.loadWord(a + i, this) & 0xff;
        if (b === 0) break;
        s += String.fromCharCode(b);
      }
      return s;
    };
    if (op === READ && this.host) {
      if (arg(0) === 0) {
        const chunk = this.host.readStdin(arg(2));
        mem.writeBytes(arg(1), chunk, this);
        return chunk.length;
      }
    }
    let r;
    if (op === READ) {
      const fd = arg(0), buf = arg(1), n = argc > 2 ? arg(2) : ax;
      const h = this.fds.get(fd);
      if (!h) return MASK;
      const data = this.files.get(h.name);
      const end = Math.min(data.length, h.off + n);
      const chunk = h.off < end ? data.subarray(h.off, end) : new Uint8Array(0);
      h.off += chunk.length;
      mem.writeBytes(buf, chunk, this);
      return chunk.length;
    } else if (op === FSTAT) {
      const fd = arg(0), st = arg(1);
      const h = this.fds.get(fd);
      if (!h) return MASK;
      mem.writeWord(st, this.files.get(h.name).length, this);
      return 0;
    } else if (op === OPEN) {
      // Python open(path) relative to the directory holding doom1.wad: "./doom1.wad" and
      // "doom1.wad" name the same file; the seam state records the basename
      let name = rdStr(arg(0));
      while (name.startsWith("./")) name = name.slice(2);
      if (name.indexOf("/") >= 0 || !this.files.has(name)) return MASK;
      const fd = this.nextFd;
      this.fds.set(fd, { name, off: 0 });
      this.nextFd = fd + 1;
      return fd;
    } else if (op === CLOS) {
      this.fds.delete(arg(0));
      return 0;
    } else if (op === LSEEK) {
      const fd = arg(0), off = sx(arg(1)), whence = arg(2);
      const h = this.fds.get(fd);
      if (!h) return MASK;
      const size = this.files.get(h.name).length;
      let pos;
      if (whence === 0) pos = off; else if (whence === 1) pos = h.off + off;
      else if (whence === 2) pos = size + off; else throw new Error("lseek whence " + whence);
      if (pos < 0) throw new Error("negative seek");
      h.off = pos;
      return pos;
    } else if (op === PRTF) {
      const fmtS = rdStr(arg(0));
      const fmt = new Uint8Array(fmtS.length);
      for (let k = 0; k < fmtS.length; k++) fmt[k] = fmtS.charCodeAt(k);
      const args = [];
      for (let k = 1; k < argc; k++) args.push(arg(k));
      const out = formatPrintf(fmt, args, rdStr);
      this.stdout.pushAll(out);
      if (this.host) this.host.afterOutput(out);
      r = out.length;
    } else if (op === PUTCHAR) {
      const a0 = arg(0);
      this.stdout.push(a0 & 0xff);
      if (this.host) this.host.afterOutput([a0 & 0xff]);
      r = a0;
    } else if (op === GETCHAR) {
      return MASK;
    } else {
      throw new Error("doom syscall " + op);
    }
    return r;
  }
}

// boot external state for a program run
export function bootExt(interactive, loopScriptLog) {
  const host = interactive ? new Host({ pending: loopScriptLog(0), owed: [], frames: 0, reads: 0,
    lineLen: 0, prefix: [], hx: 0 }, loopScriptLog) : null;
  return extString(new Map(), 3, host);
}
