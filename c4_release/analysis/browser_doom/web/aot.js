// aot.js -- browser/node glue for the AOT-compiled c4 Doom WASM module
// (browser_doom_aot.wasm, produced by aot_compile.py).
//
// The AOT module has an IMPORTED linear memory + two host imports (env.syscall,
// env.malc) and exports run(max_cycles:i64)->i64 (final cycle count).  Registers
// live in wasm globals (ax/sp/bp/blk/cyc/halt/exit/pc) which are NOT exported
// individually; instead run() reads/writes them internally and the JS side reads
// cyc/halt from the return value + a halt flag we mirror.  To read the c4 stack
// for syscalls we read the imported memory at global $sp -- but globals aren't
// exported.  So we mirror the ABI through a small convention: the AOT module
// exposes the register globals via exported globals is simplest.  Since the
// generated module does not export globals, we instead read what we need
// (sp, pc, ax, halt, cyc) from EXPORTED globals -- see aot_compile.py: we export
// them.  This file assumes exports: run, and globals gA/gSP/gBP/gBLK/gCYC/gHALT/
// gEXIT/gPC (WebAssembly.Global objects).
//
// Host services mirror lib.rs MemHost byte-for-byte: an in-memory WAD file
// (fd>=3), stdin (getchar), stdout (putchar), and a printf that matches Python's
// %-operator (the same behavior vm.rs ports).  The framebuffer is emitted by the
// c4 program as a 128000-hex PUTCHAR line into stdout, decoded exactly like c4vm.js.

const OPEN=30, READ=31, CLOS=32, PRTF=33, LSEEK=40, FSTAT=41, GETCHAR=64, PUTCHAR=65;
const STRIDE=8;
const MASK32=0xffffffff;

export class C4DoomAOT {
  constructor(instance, meta, memory) {
    this.e = instance.exports;
    this.meta = meta;
    this.memory = memory;
    this.mem = new Uint8Array(memory.buffer);
    this.dv = new DataView(memory.buffer);
    // host state
    this.stdout = [];            // array of bytes (grown as chunks)
    this.stdoutLen = 0;
    this.stdin = [];
    this.stdinPos = 0;
    this.files = [];             // {name, bytes, pos}
    this.scannedChunks = 0;      // frame scanner cursor (byte index into stdout flat)
    this.scanned = 0;
    this.frameCount = 0;
    this._flat = null;           // lazily flattened stdout for scanning
    // ---- draft API state ----
    this.journalOn = false;      // collect writes? (jrnl build only)
    this.jAddr = new Int32Array(1 << 20);  // combined store stream (growable)
    this.jVal = new Int32Array(1 << 20);
    this.jKind = new Int8Array(1 << 20);   // 0 = 4-byte LE store, 1 = byte store
    this.jLen = 0;
    this.jMark = 0;              // index of the last checkpoint's journal mark
  }

  // ---------- draft API: step-batched exec + checkpoints + write journal ----------
  // Contract (consumed by the WebGPU transformer verifier):
  //   runSteps(n)  : execute EXACTLY n c4 ops (exact-cycle stop; op i runs
  //                  iff its pre-cycle < stop). Returns cycles run (n unless
  //                  halted).
  //   checkpoint() : snapshot AFTER an exact stop -> {
  //       cycle, ax, sp, bp, blk, nextPc (byte-pc of the next op to execute:
  //                  gRES mid-block resume, else last syscall pc), halt, exit,
  //       journal: {addr: Int32Array, val: Int32Array, n} }
  //     journal = EVERY memory write since the PREVIOUS checkpoint, from the
  //     *_jrnl.wasm build, as ONE combined stream in TRUE PROGRAM ORDER:
  //     journal.addr/.val/.kind/.n with kind[k]==0 -> 4-byte little-endian
  //     store mem[addr..addr+3] = val(>>>0); kind[k]==1 -> 1-byte store
  //     mem[addr] = val & 0xff. Replay applies entries in order and is exact
  //     even when word and byte stores alias. The fast build never calls the
  //     journal imports -> empty arrays. Host-syscall writes (READ/FSTAT into
  //     memory) are journaled by the JS host too, so the journal is a
  //     COMPLETE record of every memory write between checkpoints.
  //   Re-verify recipe: memory+registers from checkpoint k-1, replay journal
  //   k-1..k in order -> must equal checkpoint k (registers exact, memory at
  //   journaled addrs exact). The draft trail is byte-exact vs c4vm32.py.
  _journal8(addr, val) { this._journalPush(addr, val & 0xff, 1); }
  _journal(addr, val)  { this._journalPush(addr, val | 0, 0); }
  _journalPush(addr, val, kind) {
    if (!this.journalOn) return;
    if (this.jLen === this.jAddr.length) {
      const na = new Int32Array(this.jAddr.length * 2);
      na.set(this.jAddr); this.jAddr = na;
      const nv = new Int32Array(this.jVal.length * 2);
      nv.set(this.jVal); this.jVal = nv;
      const nk = new Int8Array(this.jKind.length * 2);
      nk.set(this.jKind); this.jKind = nk;
    }
    this.jAddr[this.jLen] = addr | 0;
    this.jVal[this.jLen] = val | 0;
    this.jKind[this.jLen] = kind;
    this.jLen++;
  }
  runSteps(n) { return this.step(n); }
  checkpoint() {
    const e = this.e;
    const n = this.jLen - this.jMark;
    const cp = {
      cycle: this.cycle(),
      ax: e.gAX.value | 0,
      sp: e.gSP.value >>> 0,
      bp: e.gBP.value >>> 0,
      blk: e.gBLK.value | 0,
      nextPc: (e.gRES.value >>> 0) || (e.gPC.value >>> 0),
      halt: e.gHALT.value,
      exit: e.gEXIT.value,
      journal: { addr: this.jAddr.slice(this.jMark, this.jLen),
                 val: this.jVal.slice(this.jMark, this.jLen),
                 kind: this.jKind.slice(this.jMark, this.jLen), n },
    };
    this.jMark = this.jLen;
    return cp;
  }
  journalCount() { return this.jLen; }

  static async load(wasmBytes, meta, wadBytes) {
    const memory = new WebAssembly.Memory({ initial: meta.total_pages, maximum: meta.total_pages });
    const self = { ref: null };
    const imports = {
      env: {
        memory,
        syscall: (op, argc) => self.ref._syscall(op, argc),
        malc: () => { /* MALC halts; nothing to do here */ },
        journal: (addr, val) => self.ref._journal(addr, val),   // jrnl build only
        journal8: (addr, val) => self.ref._journal8(addr, val), // jrnl build only
      },
    };
    const { instance } = await WebAssembly.instantiate(wasmBytes, imports);
    const inst = new C4DoomAOT(instance, meta, memory);
    self.ref = inst;
    inst._loadImage(wadBytes);
    return inst;
  }

  _loadImage(wadBytes) {
    // data segment (program data at data_base) + blockmap are already baked into
    // the module as active data segments -> present after instantiate. We only
    // need to init registers: sp=bp=stack_top, blk=0, ax=cyc=halt=0.
    this.e.gSP.value = this.meta.stack_top | 0;
    this.e.gBP.value = this.meta.stack_top | 0;
    this.e.gBLK.value = 0;
    this.e.gAX.value = 0;
    this.e.gCYC.value = 0n;
    this.e.gHALT.value = 0;
    this.e.gPC.value = 0;
    if (this.e.gRES) this.e.gRES.value = -1;
    // register the WAD as an in-memory file (fd = 3 + index)
    if (wadBytes) this.files.push({ name: "doom1.wad", bytes: wadBytes, pos: 0 });
  }

  // ---------- register access ----------
  cycle() { return Number(this.e.gCYC.value); }
  halted() { return this.e.gHALT.value !== 0; }
  ax() { return this.e.gAX.value | 0; }
  sp() { return this.e.gSP.value >>> 0; }
  pc() { return this.e.gPC.value >>> 0; }

  // ---------- memory helpers (W32: 4-byte LE VALUE, STRIDE-8 stack) ----------
  _ld(addr) { return this.dv.getUint32(addr >>> 0, true); }
  _st(addr, v) { this.dv.setUint32(addr >>> 0, v >>> 0, true); }
  _cstr(addr) {
    let a = addr >>> 0, end = a;
    while (end < this.mem.length && this.mem[end] !== 0) end++;
    return this.mem.subarray(a, end);
  }

  // ---------- host syscall (mirrors lib.rs MemHost / vm.rs syscall) ----------
  // args at [sp], [sp+STRIDE], ...; argv[k] = ld(sp + STRIDE*(argc-1-k)).
  _syscall(op, argc) {
    const sp = this.sp();
    const argv = [];
    for (let k = 0; k < argc; k++) argv.push(this._ld((sp + STRIDE * (argc - 1 - k)) >>> 0));
    let r = 0;
    switch (op) {
      case OPEN: {
        const path = this._cstr(argv[0]);
        r = this._open(path); break;
      }
      case READ: {
        r = this._read(argv[0], argv[1] >>> 0, argv[2] >>> 0) >>> 0; break;
      }
      case CLOS: { r = this._close(argv[0]); break; }
      case PRTF: { r = this._printf(argv); break; }
      case LSEEK: { r = this._lseek(argv[0], argv[1] | 0, argv[2]) >>> 0; break; }
      case FSTAT: {
        const sz = this._fstatSize(argv[0]);
        if (sz === null) { r = MASK32; }
        else { this._st(argv[1], sz >>> 0); this._journal(argv[1], sz >>> 0); r = 0; }
        break;
      }
      case PUTCHAR: { this._putchar(argv[0] & 0xff); r = argv[0]; break; }
      case GETCHAR: { r = this._getchar(); break; }
      default: r = 0;
    }
    this.e.gAX.value = r | 0;
  }

  _fdIndex(fd) {
    if (fd < 3) return -1;
    const i = fd - 3;
    return i < this.files.length ? i : -1;
  }
  _pathMatches(name, req) {
    // match by basename suffix so "./doom1.wad" == "doom1.wad"
    const dec = new TextDecoder("latin1");
    const rq = dec.decode(req);
    return rq.endsWith(name) || name.endsWith(rq);
  }
  _open(pathBytes) {
    for (let i = 0; i < this.files.length; i++) {
      if (this._pathMatches(this.files[i].name, pathBytes)) {
        this.files[i].pos = 0;
        return 3 + i;
      }
    }
    return MASK32;
  }
  _read(fd, buf, n) {
    if (fd === 0) {
      const avail = this.stdin.length - this.stdinPos;
      const take = Math.min(n, Math.max(0, avail));
      for (let k = 0; k < take; k++) this.mem[(buf + k) >>> 0] = this.stdin[this.stdinPos + k];
      for (let k = 0; k < take; k++) this._journal8((buf + k) >>> 0, this.mem[(buf + k) >>> 0]);
      this.stdinPos += take;
      return take;
    }
    const i = this._fdIndex(fd);
    if (i < 0) return MASK32;
    const f = this.files[i];
    const avail = f.bytes.length - f.pos;
    const take = Math.min(n, Math.max(0, avail));
    this.mem.set(f.bytes.subarray(f.pos, f.pos + take), buf >>> 0);
    for (let k = 0; k < take; k++) this._journal8((buf + k) >>> 0, this.mem[(buf + k) >>> 0]);
    f.pos += take;
    return take;
  }
  _close(fd) { return 0; }
  _lseek(fd, off, whence) {
    const i = this._fdIndex(fd);
    if (i < 0) return MASK32;
    const f = this.files[i];
    let base = whence === 0 ? 0 : whence === 1 ? f.pos : whence === 2 ? f.bytes.length : 0;
    const np = base + off;
    if (np < 0) return MASK32;
    f.pos = np;
    return np;
  }
  _fstatSize(fd) {
    const i = this._fdIndex(fd);
    return i < 0 ? null : this.files[i].bytes.length;
  }
  _putchar(c) {
    this.stdout.push(c & 0xff);
    this.stdoutLen++;
    this._flat = null;
  }
  _getchar() {
    if (this.stdinPos < this.stdin.length) return this.stdin[this.stdinPos++];
    return MASK32;
  }

  // printf: matches Python's %-operator on latin-1, VALUE width = 32-bit (W32).
  // Ported from vm.rs::printf (which itself ports c4vm.py._printf).
  _printf(argv) {
    const fmt = this._cstr(argv[0]);
    let out = [];
    let ai = 1;
    let i = 0;
    const n = fmt.length;
    const isDigit = (c) => c >= 48 && c <= 57;
    while (i < n) {
      const c = fmt[i];
      if (c !== 37) { out.push(c); i++; continue; }   // '%'
      i++;
      let spec = [37];
      while (i < n && (fmt[i] === 45 || fmt[i] === 43 || fmt[i] === 32 || fmt[i] === 48 || fmt[i] === 35)) { spec.push(fmt[i]); i++; }
      while (i < n && isDigit(fmt[i])) { spec.push(fmt[i]); i++; }
      if (i < n && fmt[i] === 46) { spec.push(fmt[i]); i++; while (i < n && isDigit(fmt[i])) { spec.push(fmt[i]); i++; } }
      while (i < n && (fmt[i] === 108 || fmt[i] === 104 || fmt[i] === 76 || fmt[i] === 113 || fmt[i] === 106 || fmt[i] === 122 || fmt[i] === 116)) i++;
      if (i >= n) break;
      const conv = fmt[i]; i++;
      if (conv === 37) { out.push(37); continue; }
      const arg = ai < argv.length ? argv[ai] : 0; ai++;
      const s = this._parseSpec(spec);
      switch (conv) {
        case 100: case 105: { // d i  (signed 32-bit)
          const v = (arg | 0);
          this._fmtInt(out, s, BigInt(v), false); break;
        }
        case 117: { // u
          this._fmtInt(out, s, BigInt(arg >>> 0), true); break;
        }
        case 120: case 88: { // x X
          this._fmtHex(out, s, arg >>> 0, conv); break;
        }
        case 99: out.push(arg & 0xff); break;
        case 112: { // p -> 0x%x
          this._pushStr(out, "0x"); this._pushStr(out, (arg >>> 0).toString(16)); break;
        }
        case 115: { // s
          const sv = this._cstr(arg);
          this._fmtStr(out, s, sv); break;
        }
        default: out.push(37); out.push(conv);
      }
    }
    for (const b of out) this._putchar(b);
    return out.length;
  }
  _pushStr(out, str) { for (let k = 0; k < str.length; k++) out.push(str.charCodeAt(k)); }
  _parseSpec(spec) {
    let s = { left: false, plus: false, space: false, zero: false, alt: false, width: 0, prec: -1 };
    let i = 1;
    while (i < spec.length) {
      const c = spec[i];
      if (c === 45) s.left = true; else if (c === 43) s.plus = true; else if (c === 32) s.space = true;
      else if (c === 48) s.zero = true; else if (c === 35) s.alt = true; else break;
      i++;
    }
    let w = 0;
    while (i < spec.length && spec[i] >= 48 && spec[i] <= 57) { w = w * 10 + (spec[i] - 48); i++; }
    s.width = w;
    if (i < spec.length && spec[i] === 46) { i++; let p = 0; while (i < spec.length && spec[i] >= 48 && spec[i] <= 57) { p = p * 10 + (spec[i] - 48); i++; } s.prec = p; }
    return s;
  }
  _pad(out, s, sign, digits, zeroOk) {
    const bodyLen = sign.length + digits.length;
    if (bodyLen >= s.width) { for (const b of sign) out.push(b); for (const b of digits) out.push(b); return; }
    const pad = s.width - bodyLen;
    if (s.left) { for (const b of sign) out.push(b); for (const b of digits) out.push(b); for (let k = 0; k < pad; k++) out.push(32); }
    else if (s.zero && zeroOk) { for (const b of sign) out.push(b); for (let k = 0; k < pad; k++) out.push(48); for (const b of digits) out.push(b); }
    else { for (let k = 0; k < pad; k++) out.push(32); for (const b of sign) out.push(b); for (const b of digits) out.push(b); }
  }
  _fmtInt(out, s, val, unsigned) {
    const neg = !unsigned && val < 0n;
    let mag = neg ? -val : val;
    let dv = Array.from(mag.toString(), (ch) => ch.charCodeAt(0));
    if (s.prec >= 0) {
      if (dv.length < s.prec) { const z = new Array(s.prec - dv.length).fill(48); dv = z.concat(dv); }
      if (s.prec === 0 && mag === 0n) dv = [];
    }
    let sign = neg ? [45] : s.plus ? [43] : s.space ? [32] : [];
    this._pad(out, s, sign, dv, s.prec < 0);
  }
  _fmtHex(out, s, val, conv) {
    let str = (val >>> 0).toString(16);
    if (conv === 88) str = str.toUpperCase();
    let dv = Array.from(str, (ch) => ch.charCodeAt(0));
    if (s.prec >= 0) {
      if (dv.length < s.prec) { const z = new Array(s.prec - dv.length).fill(48); dv = z.concat(dv); }
      if (s.prec === 0 && val === 0) dv = [];
    }
    let prefix = [];
    if (s.alt && val !== 0) { prefix.push(48); prefix.push(conv); }
    this._pad(out, s, prefix, dv, s.prec < 0);
  }
  _fmtStr(out, s, sval) {
    let text = sval;
    if (s.prec >= 0) text = sval.subarray(0, Math.min(s.prec, sval.length));
    if (text.length >= s.width) { for (const b of text) out.push(b); return; }
    const pad = s.width - text.length;
    if (s.left) { for (const b of text) out.push(b); for (let k = 0; k < pad; k++) out.push(32); }
    else { for (let k = 0; k < pad; k++) out.push(32); for (const b of text) out.push(b); }
  }

  // ---------- run in bounded slices ----------
  // run() executes until halt OR cyc>=max. To bound a slice we pass an absolute
  // cycle budget (cyc + n).
  step(n) {
    if (this.halted()) return 0;
    const start = this.cycle();
    const target = BigInt(start + n);
    this.e.run(target);
    return this.cycle() - start;
  }

  // ---------- input ----------
  feedRecord(type, keycode) { this.stdin.push(type & 0xff); this.stdin.push(keycode & 0xff); }
  feedSentinel() { this.stdin.push(0xff); this.stdin.push(0x00); }

  // ---------- frame scanning (128000-hex line) ----------
  _flatStdout() {
    if (this._flat === null || this._flat.length !== this.stdout.length) {
      this._flat = Uint8Array.from(this.stdout);
    }
    return this._flat;
  }
  scanFrame() {
    const out = this._flatStdout();
    let i = this.scanned;
    const n = out.length;
    while (i < n) {
      let j = i;
      while (j < n && out[j] !== 10) j++;
      if (j >= n) return null;
      const lineLen = j - i;
      if (lineLen >= 100000 && this._isHex(out, i, 64)) {
        const fb = new Uint8Array(lineLen >> 1);
        let k = i;
        for (let p = 0; p < fb.length; p++) { fb[p] = (this._hx(out[k]) << 4) | this._hx(out[k + 1]); k += 2; }
        this.scanned = j + 1;
        this.frameCount++;
        return fb;
      }
      i = j + 1;
      this.scanned = i;
    }
    return null;
  }
  _isHex(buf, off, count) {
    for (let k = 0; k < count; k++) { const c = buf[off + k]; if (!((c >= 48 && c <= 57) || (c >= 97 && c <= 102))) return false; }
    return true;
  }
  _hx(c) { return c <= 57 ? c - 48 : c - 87; }

  // 5M-ALIGNED slices from cycle 0 with input fed only after the previous
  // frame is detected -- REQUIRED for byte-exact play (Doom polls getchar;
  // when stdin bytes land relative to pause points is semantically visible;
  // the c4vm32.py reference pauses at exact 5M-cycle boundaries). Feed your
  // records + sentinel BEFORE calling, once per frame.
  runToNextFrameAligned(maxCyclesTotal = 4_000_000_000) {
    while (!this.halted() && this.cycle() < maxCyclesTotal) {
      const target = (Math.floor(this.cycle() / 5_000_000) + 1) * 5_000_000;
      this.step(target - this.cycle());
      const fb = this.scanFrame();
      if (fb) return fb;
    }
    return this.scanFrame();
  }

  runToNextFrame(slice = 2_000_000, maxCyclesTotal = 4_000_000_000) {
    while (!this.halted() && this.cycle() < maxCyclesTotal) {
      const ran = this.step(slice);
      if (ran === 0) break;
      const fb = this.scanFrame();
      if (fb) return fb;
    }
    return this.scanFrame();
  }
}
