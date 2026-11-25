// pipeline.js -- orchestrates one draft worker and W verifier workers (browser or node).
// *[draft -- AI-written, pending review]*
//
// Trusted part: this file chains rounds (round r is seeded with round r-1's last proposed
// state and seam state, which round r-1's last segment checked), owns the input log
// (keyboard batches are committed here, never by the draft), accepts only the verified
// prefix, and scans ONLY the verified stdout (the lanes' own printed bytes) for frames.
// Frames are reported after the round that completed them is verified.

import { Sha256, sha256hex } from "./sha256.js";
import { batchForFrame } from "./doom_io.js";

const HEX = new Int8Array(256).fill(-1);
for (let i = 0; i < 10; i++) HEX[48 + i] = i;
for (let i = 0; i < 6; i++) HEX[97 + i] = 10 + i;
const HEXU = HEX.slice();                     // bytes.fromhex digits: also A-F
for (let i = 0; i < 6; i++) HEXU[65 + i] = 10 + i;
const FH_WS = new Uint8Array(256);
for (const c of [9, 10, 11, 12, 13, 32]) FH_WS[c] = 1;
// bytes.fromhex(line) (whitespace between pairs, upper/lower digits); null if it raises
function fromhexBytes(line) {
  const out = new Uint8Array(line.length >> 1);
  let m = 0, i = 0;
  while (i < line.length) {
    const c = line[i];
    if (FH_WS[c]) { i++; continue; }
    if (i + 1 >= line.length || HEXU[c] < 0 || HEXU[line[i + 1]] < 0) return null;
    out[m++] = (HEXU[c] << 4) | HEXU[line[i + 1]];
    i += 2;
  }
  return out.subarray(0, m);
}

export class Pipeline {
  // opts: spawn() -> {postMessage(m, transfer), onmessage=fn(data), terminate()},
  //       imgBytes, wadBytes (ArrayBuffer), mode ("title"|"e1m1"), workers, K, S, cells,
  //       input ("script"|"keys"), tamper (string), maxSteps, maxFrames, inFlight,
  //       onFrame(f), onStats(s), onDone(summary)
  constructor(opts) {
    this.o = Object.assign({ workers: 4, K: 8192, S: 32, cells: "sel", input: "script",
      tamper: "", maxSteps: Infinity, maxFrames: Infinity, inFlight: 0 }, opts);
    if (!this.o.inFlight) this.o.inFlight = 2 * this.o.workers + 2;
    this.signed = this.o.mode === "e1m1";
    this.interactive = this.o.mode === "e1m1" ? this.o.input : false;
    this.results = new Map();
    this.nextR = 0; this.consumeR = 0; this.inFlight = 0;
    this.drafted = 0; this.accepted = 0; this.ioSteps = 0;
    this.done = false; this.rejected = null; this.haltVerified = false; this.draftHalted = false;
    this.prevEnd = null;
    this.keys = []; this.log = new Map();
    this.line = new Uint8Array(140000); this.lineLen = 0;
    this.frames = []; this.stdoutHash = new Sha256(); this.stdoutLen = 0;
    this.titleLineShas = [];
    this.textTail = "";
    this.tamper = this._parseTamper(this.o.tamper);
    this.waitingInput = null;
  }
  _parseTamper(t) {
    if (!t) return null;
    const [kind, at] = t.split("@");
    return { kind, at: Number(at || 0), done: false };
  }

  async start() {
    const o = this.o;
    this.t0 = performance.now();
    const ready = [];
    const mk = (role) => {
      const w = o.spawn();
      ready.push(new Promise((res) => { w._ready = res; }));
      w.onmessage = (m) => this._onMsg(w, m);
      return w;
    };
    this.draft = mk("draft");
    this.vers = [];
    for (let i = 0; i < o.workers; i++) this.vers.push(mk("verify"));
    let input0 = null;
    if (this.interactive === "keys") { input0 = this._commitBatch(0); }
    const base = { type: "init", imgBytes: o.imgBytes, wadBytes: o.wadBytes, signed: this.signed,
      interactive: this.interactive, cells: o.cells, K: o.K, S: o.S, input0, draft: o.draft || "wasm" };
    this.draft.postMessage(Object.assign({ role: "draft" }, base));
    for (const v of this.vers) v.postMessage(Object.assign({ role: "verify" }, base));
    await Promise.all(ready);
    if (input0) for (const v of this.vers) v.postMessage({ type: "input", k: 0, bytes: input0 });
    this.tStart = performance.now();
    this._pumpDraft();
    return new Promise((res) => { this._resolve = res; });
  }

  keyEvent(type, code) { this.keys.push(type & 0xff, code & 0xff); }
  _commitBatch(k) {
    const b = this.interactive === "keys" ? this.keys.splice(0).concat([0xff, 0x00]) : batchForFrame(k);
    this.log.set(k, b);
    return b;
  }

  _pumpDraft() {
    if (this.done || this.draftHalted || this.waitingInput !== null) return;
    while (this.inFlight < this.o.inFlight && this.drafted < this.o.maxSteps && !this._draftBusy) {
      this._draftBusy = true;
      this.draft.postMessage({ type: "run", maxSteps: this.o.maxSteps - this.drafted });
    }
  }

  _applyTamper(r, rd) {
    const t = this.tamper;
    if (!t || t.done) return;
    const lo = this.drafted, hi = lo + rd.n;
    const segOf = (step) => { let b = lo; for (let i = 0; i < rd.segLen.length; i++) { if (step < b + rd.segLen[i]) return [i, b]; b += rd.segLen[i]; } return [-1, b]; };
    if (t.kind === "boot" && r === 0) { rd.start = [rd.start[0], 1, rd.start[2], rd.start[3]]; t.done = true; }
    else if (t.kind === "reg" && lo <= t.at && t.at < hi) { rd.states[4 * (t.at - lo) + 1] = (rd.states[4 * (t.at - lo) + 1] ^ 0x100) >>> 0; t.done = true; }
    else if (t.kind === "mem" && lo <= t.at && t.at < hi) {
      for (let [i] = segOf(t.at); i >= 0 && i < rd.segLen.length; i++) {
        if (rd.dOff[i + 1] > rd.dOff[i]) { const k = rd.dOff[i]; rd.dVal[k] = (rd.dVal[k] + 1) & 0xff; t.done = true; t.seg = i; break; }
      }
    } else if (t.kind === "memnew" && lo <= t.at && t.at < hi) {
      // a byte the draft never stored, appended to one segment's delta
      const [i] = segOf(t.at);
      const k = rd.dOff[i + 1];
      const nA = new Uint32Array(rd.dAddr.length + 1), nV = new Uint8Array(rd.dVal.length + 1);
      nA.set(rd.dAddr.subarray(0, k)); nV.set(rd.dVal.subarray(0, k));
      nA[k] = 0x00fffff0; nV[k] = 0x5a;
      nA.set(rd.dAddr.subarray(k), k + 1); nV.set(rd.dVal.subarray(k), k + 1);
      const nO = Int32Array.from(rd.dOff, (x, j) => (j > i ? x + 1 : x));
      rd.dAddr = nA; rd.dVal = nV; rd.dOff = nO; t.done = true;
    } else if (t.kind === "out" && lo <= t.at && t.at < hi) {
      const [i] = segOf(t.at);
      const o = rd.outs[i]; const n2 = new Uint8Array(o.length + 1); n2.set(o); n2[o.length] = 0x58; rd.outs[i] = n2; t.done = true;
    } else if (t.kind === "inbyte" && lo <= t.at && t.at < hi) {
      // wrong pending input byte in a segment's proposed seam state
      for (let [i] = segOf(t.at); i >= 1 && i < rd.segLen.length; i++) {
        const e = JSON.parse(rd.segExt[i]);
        if (e[2] && e[2].pending.length) { e[2].pending[0] ^= 1; rd.segExt[i] = JSON.stringify(e); t.done = true; break; }
      }
    }
    if (t.done) t.round = r;
  }

  // last-writer-wins composition of a round's byte deltas (exactly sequential application)
  _dedup(dAddr, dVal) {
    if (!this._st) { this._st = new Array(65536).fill(null); this._gen = 0; }
    const st = this._st, gen = ++this._gen, n = dAddr.length;
    const ua = new Uint32Array(n), uv = new Uint8Array(n);
    let m = 0;
    for (let k = n - 1; k >= 0; k--) {
      const a = dAddr[k], p = a >>> 16;
      let s = st[p];
      if (s === null) { s = new Int32Array(65536); st[p] = s; }
      if (s[a & 0xffff] === gen) continue;
      s[a & 0xffff] = gen;
      ua[m] = a; uv[m] = dVal[k]; m++;
    }
    return { a: ua.subarray(0, m), v: uv.subarray(0, m) };
  }

  _onMsg(w, m) {
    if (m.type === "ready") { w._ready(); return; }
    if (m.type === "need") {
      const b = this._commitBatch(m.k);
      for (const v of this.vers) v.postMessage({ type: "input", k: m.k, bytes: b });
      this.draft.postMessage({ type: "input", k: m.k, bytes: b });
      this.waitingInput = null;
      this._pumpDraft();
      return;
    }
    if (m.type === "round") {
      this._draftBusy = false;
      const rd = m.round;
      this.draftMs = m.draftMs;
      if (rd.n === 0 && rd.needInput === null) { this.draftHalted = true; this._maybeFinish(); return; }
      if (rd.n > 0) {
        const r = this.nextR++;
        // C2 across rounds: seed with the previous round's last proposed state / seam state
        if (this.prevEnd) { rd.start = this.prevEnd.state; rd.ext0 = this.prevEnd.ext; }
        this._applyTamper(r, rd);
        const L = rd.n;
        this.prevEnd = { state: [rd.states[4 * L - 4], rd.states[4 * L - 3], rd.states[4 * L - 2], rd.states[4 * L - 1]], ext: rd.endExt };
        this.drafted += L;
        if (rd.halted) this.draftHalted = true;
        const wi = r % this.vers.length;
        if (this.vers.length > 1) {
          // the other verifiers only need base_{next round} = base (+) D_0 (+) ... (+) D_{S-1};
          // computed HERE (trusted) from the claimed segment deltas: last write per address
          const u = this._dedup(rd.dAddr, rd.dVal);
          for (let i = 0; i < this.vers.length; i++) {
            if (i === wi) continue;
            this.vers[i].postMessage({ type: "apply", r, round: { dAddr: u.a.slice(), dVal: u.v.slice() } });
          }
        }
        const tr = [rd.states.buffer, rd.dAddr.buffer, rd.dVal.buffer, rd.dOff.buffer, rd.segLen.buffer];
        for (const o of rd.outs) tr.push(o.buffer);
        this.vers[wi].postMessage({ type: "verify", r, round: rd }, tr);
        this.inFlight++;
      }
      if (rd.needInput !== null) this.waitingInput = rd.needInput;
      this._pumpDraft();
      return;
    }
    if (m.type === "result") {
      if (m.recycle) this.draft.postMessage({ type: "recycle", buf: m.recycle }, [m.recycle]);
      this.results.set(m.r, m.res);
      this.verifyMs = Math.max(this.verifyMs || 0, m.verifyMs);
      this._consume();
      this.inFlight--;
      this._pumpDraft();
      this._maybeFinish();
    }
  }

  _consume() {
    while (this.results.has(this.consumeR) && !this.done) {
      const res = this.results.get(this.consumeR);
      this.results.delete(this.consumeR);
      this.accepted += res.prefix;
      this.ioSteps += res.ioSteps;
      for (const chunk of res.stdout) this._scan(chunk);
      if (res.haltVerified) this.haltVerified = true;
      if (res.why !== null || res.prefix < res.n) {
        this.rejected = Object.assign({ round: this.consumeR, acceptedSteps: this.accepted }, res.why || { check: "short" });
        this._finish();
        return;
      }
      this.consumeR++;
      if (this.o.onStats) this.o.onStats(this.stats());
      if (this.frames.length >= this.o.maxFrames) { this._finish(); return; }
    }
  }

  _scan(bytes) {
    this.stdoutHash.update(bytes);
    this.stdoutLen += bytes.length;
    for (let k = 0; k < bytes.length; k++) {
      const c = bytes[k];
      if (c === 0x0a) {
        const L = this.lineLen;
        if (L >= 100000) {
          let hex = true;
          for (let j = 0; j < 64; j++) if (HEX[this.line[j]] < 0) { hex = false; break; }
          if (hex && L <= this.line.length) this._frame(L);
        } else {
          this.textTail = (this.textTail + String.fromCharCode(...this.line.subarray(0, Math.min(L, 200))) + "\n").slice(-2000);
        }
        this.lineLen = 0;
      } else {
        if (this.lineLen < this.line.length) this.line[this.lineLen] = c;
        this.lineLen++;
      }
    }
  }
  _frame(L) {
    const line = this.line.subarray(0, L);
    // decoded as the serial host does (bytes.fromhex).  In e1m1 mode a line it rejects never
    // reaches here (the lane's host aborts -> the step is rejected); in title mode (no host)
    // such a line is reported with sha256 null.
    const px = fromhexBytes(line);
    const sha = px === null ? null : sha256hex(px);
    const withNl = new Uint8Array(L + 1); withNl.set(line); withNl[L] = 0x0a;
    const lineSha = sha256hex(withNl);
    const f = { k: this.frames.length, sha256: sha, lineSha256: lineSha, pixels: px,
      acceptedSteps: this.accepted, wallMs: performance.now() - this.tStart };
    this.frames.push({ k: f.k, sha256: sha, lineSha256: lineSha, acceptedSteps: f.acceptedSteps, wallMs: f.wallMs });
    if (this.o.onFrame) this.o.onFrame(f);
  }

  stats() {
    const ms = performance.now() - this.tStart;
    return { drafted: this.drafted, accepted: this.accepted, frames: this.frames.length,
      wallMs: ms, acceptedPerS: this.accepted / (ms / 1000), ioSteps: this.ioSteps,
      draftMs: this.draftMs, rejected: this.rejected, haltVerified: this.haltVerified };
  }

  _maybeFinish() {
    if (this.done) return;
    if ((this.draftHalted || this.drafted >= this.o.maxSteps) && this.consumeR === this.nextR && this.inFlight === 0) this._finish();
  }
  _finish() {
    if (this.done) return;
    this.done = true;
    const s = this.stats();
    s.stdoutBytes = this.stdoutLen;
    s.stdoutSha256 = this.stdoutHash.hex();
    s.frameList = this.frames;
    s.textTail = this.textTail;
    s.allAccepted = this.rejected === null && this.accepted === this.drafted;
    for (const w of [this.draft, ...this.vers]) w.terminate();
    if (this.o.onDone) this.o.onDone(s);
    if (this._resolve) this._resolve(s);
  }
}
