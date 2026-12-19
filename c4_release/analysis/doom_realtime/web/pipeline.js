// pipeline.js -- orchestrates the draft side and W verifier workers (browser or node).
// *[draft -- AI-written, pending review]*
//
// Draft side (untrusted), o.draft:
//   "wasm" / "js": one sequential recording draft worker (the original page);
//   "mirror": the checkpoint-parallel draft of DOOM_MIRROR_DRAFT.md §1-2 -- one FAST-PASS
//     worker (web/doom_fast.wasm: the compiled E1M1 mirror, emitting only round checkpoints)
//     and o.expanders EXPANDER workers (each re-runs the rounds it owns with the recording
//     draft from the checkpoint, and applies every other round's store set); this file
//     reorders the expanded rounds and hands them to the verifiers exactly as before;
//   "fast": the same with the fast pass on the interpreter alone (no mirror).
// o.rule: "c0c7" (default) or "c1p" (rule C1', segment-granular; opt-in: the fast pass's
// one-segment rounds go straight to the verifiers, no expanders).
//
// Trusted part: this file chains rounds (round r is seeded with round r-1's last proposed
// state and seam state, which round r-1's last segment checked), owns the input log
// (keyboard batches are committed here, never by the draft), accepts only the verified
// prefix, and scans ONLY the verified stdout (the lanes' own printed bytes) for frames.
// Frames are reported after the round that completed them is verified.

import { Sha256, sha256hex } from "./sha256.js";
import { batchForFrame } from "./doom_io.js";
import { ckptHeader } from "./ckpt.js";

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
      tamper: "", maxSteps: Infinity, maxFrames: Infinity, inFlight: 0, draft: "wasm", expanders: 3,
      rule: "c0c7", lead: Infinity }, Object.fromEntries(Object.entries(opts).filter(([, v]) => v !== undefined)));
    this.par = this.o.draft === "mirror" || this.o.draft === "fast";
    // keys mode: batch k is committed once frames 0..k-1-lead are checked.  lead >= 1: the round
    // that ends at the READ of batch k carries batch k's owed slot in its seam state, so the
    // verifier needs batch k committed to check that round (lead 0 would wait on itself).
    if (this.o.lead < 1) this.o.lead = 1;
    if (this.o.rule === "c1p") { if (!this.par) throw new Error("rule C1' needs the fast pass (draft=mirror)"); this.o.expanders = 0;
      // one segment per round, as the native C1' path (fast pass run_round(r, 1, K))
      this.o.K = this.o.K * this.o.S; this.o.S = 1; }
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
    // checkpoint-parallel draft state
    this.ckR = 0; this.fastDrafted = 0; this.fastBusy = false; this.expPending = 0;
    this.xrounds = new Map(); this.deliverR = 0; this.outR = 0;
    this.heldNeed = null; this.batchInfo = new Map(); this.fastMs = 0; this.expandMs = 0; this.fastSteps = null;
    this.ckTamper = this.tamper && this.tamper.kind.startsWith("ck") ? this.tamper : null;
    if (this.ckTamper) this.tamper = null;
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
      w.onmessage = (m) => { const t = performance.now(); this._onMsg(w, m); this.orchMs = (this.orchMs || 0) + performance.now() - t; };
      return w;
    };
    this.draft = mk(this.par ? "fast" : "draft");
    this.exps = [];
    if (this.par) for (let i = 0; i < o.expanders; i++) this.exps.push(mk("expand"));
    this.vers = [];
    for (let i = 0; i < o.workers; i++) this.vers.push(mk("verify"));
    let input0 = null;
    if (this.interactive === "keys") { input0 = this._commitBatch(0); }
    const base = { type: "init", imgBytes: o.imgBytes, wadBytes: o.wadBytes, signed: this.signed,
      interactive: this.interactive, cells: o.cells, K: o.K, S: o.S, input0, draft: o.draft || "wasm", rule: o.rule,
      noExpanderCheck: !!this.ckTamper };
    this.draft.postMessage(Object.assign({ role: this.par ? "fast" : "draft" }, base));
    for (const x of this.exps) x.postMessage(Object.assign({ role: "expand" }, base));
    for (const v of this.vers) v.postMessage(Object.assign({ role: "verify" }, base));
    await Promise.all(ready);
    if (input0) for (const v of this.vers) v.postMessage({ type: "input", k: 0, bytes: input0 });
    this.tStart = performance.now();
    this._pumpDraft();
    return new Promise((res) => { this._resolve = res; });
  }

  // t: the event's time (performance.now()), for the input-to-checked-frame latency
  keyEvent(type, code, t) {
    this.keys.push(type & 0xff, code & 0xff);
    (this.keyTimes || (this.keyTimes = [])).push(t === undefined ? performance.now() : t);
  }
  _commitBatch(k) {
    const b = this.interactive === "keys" ? this.keys.splice(0).concat([0xff, 0x00]) : batchForFrame(k);
    this.log.set(k, b);
    if (this.interactive === "keys") {
      // the READ of batch k happens at drafted step `at`; the first verified frame after it is
      // the first one that can show these keys
      const kt = (this.keyTimes || []).splice(0);
      this.batchInfo.set(k, { at: this.par ? this.fastDrafted : this.drafted, keyTimes: kt, commitT: performance.now(), nEvents: (b.length - 2) >> 1 });
    }
    return b;
  }
  // the committed input log (trusted): [[k, bytes], ...]
  inputLog() { return [...this.log.entries()].sort((a, b) => a[0] - b[0]); }

  _sendInput(k, b) {
    for (const v of this.vers) v.postMessage({ type: "input", k, bytes: b });
    for (const x of this.exps) x.postMessage({ type: "input", k, bytes: b });
    this.draft.postMessage({ type: "input", k, bytes: b });
  }
  // keys mode with o.lead finite: batch k is committed only once frame k - lead is verified
  _tryCommitHeld() {
    if (this.heldNeed === null) return;
    const k = this.heldNeed;
    if (this.interactive === "keys" && Number.isFinite(this.o.lead) && this.frames.length < k - this.o.lead) return;
    this.heldNeed = null;
    const b = this._commitBatch(k);
    this._sendInput(k, b);
    this.waitingInput = null;
    this._pumpDraft();
  }

  _pumpDraft() {
    if (this.done || this.draftHalted || this.waitingInput !== null) return;
    if (this.par) {
      while (!this.fastBusy && this.outR < this.o.inFlight && this.fastDrafted < this.o.maxSteps) {
        this.fastBusy = true;
        this.draft.postMessage({ type: "fastrun", r: this.ckR, maxSteps: this.o.maxSteps - this.fastDrafted });
      }
      return;
    }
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
    if (m.type === "drafterror") {
      // an untrusted-draft failure: nothing more is drafted; what is verified stays verified
      this.draftError = m.error; this.draftHalted = true;
      if (w._ready) w._ready();
      this.expPending = 0; this.xrounds.clear();
      this._maybeFinish(true);
      return;
    }
    if (m.type === "ckpt" || m.type === "c1pround") {
      this.fastBusy = false;
      this.fastMs = m.fastMs; this.fastSteps = { steps: m.fastSteps, mirror: m.mirSteps, interpreted: m.slowSteps };
      let n, halted, needInput, buf = null;
      if (m.type === "ckpt") {
        buf = new Uint8Array(m.buf);
        ({ n, halted, needInput } = ckptHeader(buf));
      } else ({ n, halted, needInput } = m.round);
      if (n === 0 && needInput === null) { this.draftHalted = true; this._maybeFinish(); return; }
      if (n > 0) {
        const r = this.ckR++;
        this.fastDrafted += n;
        this.outR++;
        if (m.type === "c1pround") this._takeRound(m.round);
        else {
          this._ckptTamper(r, buf);
          const E = this.exps.length, own = r % E;
          for (let j = 0; j < E; j++) if (j !== own) this.exps[j].postMessage({ type: "xapply", r, buf: this._ckApplyBuf(r, buf) }, []);
          this.expPending++;
          this.exps[own].postMessage({ type: "expand", r, buf: buf.buffer }, [buf.buffer]);
        }
      }
      if (halted) this.draftHalted = true;
      if (needInput !== null) { this.waitingInput = needInput; this.heldNeed = needInput; this._tryCommitHeld(); }
      this._pumpDraft();
      return;
    }
    if (m.type === "xround") {
      this.expandMs = Math.max(this.expandMs, m.expandMs);
      this.xrounds.set(m.r, m.round);
      while (this.xrounds.has(this.deliverR) && !this.done) {
        const rd = this.xrounds.get(this.deliverR);
        this.xrounds.delete(this.deliverR);
        this.deliverR++;
        this.expPending--;
        this._takeRound(rd);
      }
      this._pumpDraft();
      return;
    }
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
      this._takeRound(rd);
      if (rd.needInput !== null) this.waitingInput = rd.needInput;
      this._pumpDraft();
      return;
    }
    this._onResult(m);
  }

  // a negative control inside the untrusted draft: the checkpoint lies (the expanders' own
  // consistency check is off for these runs, so the lie reaches the verifiers)
  _ckptTamper(r, buf) {
    const t = this.ckTamper;
    if (!t || t.done || t.kind !== "ckreg" || r !== t.at) return;
    const h = ckptHeader(buf);
    const dv = new DataView(buf.buffer, buf.byteOffset);
    dv.setUint32(h.startOff + 8, dv.getUint32(h.startOff + 8, true) ^ 0x100, true); // start SP
    t.done = true; t.round = r;
  }
  _ckApplyBuf(r, buf) {
    const t = this.ckTamper;
    const c = buf.slice();
    if (t && t.kind === "ckmem" && r === t.at) {
      // every value of round r's store set ^= 1, as the other expanders apply it
      const h = ckptHeader(c);
      for (let i = 0; i < h.nVal; i++) c[h.dValOff + i] ^= 1;
      t.done = true; t.round = r;
    }
    return c.buffer;
  }

  _takeRound(rd) {
      if (rd.n > 0) {
        const r = this.nextR++;
        // C2 across rounds: seed with the previous round's last proposed state / seam state
        if (this.prevEnd) { rd.start = this.prevEnd.state; rd.ext0 = this.prevEnd.ext; }
        this._applyTamper(r, rd);
        const L = rd.n;
        // the last proposed state (rule C1': the last segment's claimed end state; states has 4
        // entries per segment there, 4 per step otherwise)
        const E4 = this.o.rule === "c1p" ? rd.states.length : 4 * L;
        this.prevEnd = { state: [rd.states[E4 - 4], rd.states[E4 - 3], rd.states[E4 - 2], rd.states[E4 - 1]], ext: rd.endExt };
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
  }

  _onResult(m) {
    if (m.type === "result") {
      if (m.recycle) {
        // the states buffer goes back to a draft-side worker for reuse
        const tgt = this.exps.length ? this.exps[m.r % this.exps.length] : this.draft;
        tgt.postMessage({ type: "recycle", buf: m.recycle }, [m.recycle]);
      }
      if (this.par) this.outR--;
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
      this._tryCommitHeld();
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
    // input-to-checked-frame latency: every key event whose batch was READ before this frame's
    // last step, and not yet shown in an earlier verified frame
    const now = performance.now();
    const lat = [];
    for (const [k, bi] of this.batchInfo) {
      if (bi.at < this.accepted) {
        for (const t of bi.keyTimes) lat.push(now - t);
        this.batchInfo.delete(k);
        f.batches = (f.batches || []).concat([k]);
      }
    }
    f.keyLatencyMs = lat;
    this.frames.push({ k: f.k, sha256: sha, lineSha256: lineSha, acceptedSteps: f.acceptedSteps, wallMs: f.wallMs, keyLatencyMs: lat, batches: f.batches || [] });
    if (this.o.onFrame) this.o.onFrame(f);
  }

  stats() {
    const ms = performance.now() - this.tStart;
    return { drafted: this.drafted, accepted: this.accepted, frames: this.frames.length,
      wallMs: ms, acceptedPerS: this.accepted / (ms / 1000), ioSteps: this.ioSteps,
      draftMs: this.draftMs, rejected: this.rejected, haltVerified: this.haltVerified,
      orchMs: this.orchMs || 0, fastMs: this.fastMs, expandMs: this.expandMs, fastSteps: this.fastSteps, draftError: this.draftError || null };
  }

  _maybeFinish() {
    if (this.done) return;
    if ((this.draftHalted || this.drafted >= this.o.maxSteps) && this.consumeR === this.nextR && this.inFlight === 0 && this.expPending === 0) this._finish();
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
    for (const w of [this.draft, ...this.exps, ...this.vers]) w.terminate();
    if (this.o.onDone) this.o.onDone(s);
    if (this._resolve) this._resolve(s);
  }
}
