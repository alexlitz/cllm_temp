// spec.mjs — the SPECULATIVE LOOP (mirrors c4_min/pf_speculative's contract):
//   DRAFT   = a fast plain-JS reference-ISA interpreter (zero transformer steps;
//             pf_speculative.draft_pf_program's role). Host-serviced ops
//             (OPEN/READ/CLOS/PRTF/MALC/... 64/65) go through a hostIO callback.
//   VERIFY  = the min-flop fp32 cell (mirror.mjs == cell.wgsl; in the browser
//             the WebGPU kernel runs the identical algorithm) re-executes each
//             drafted step genuinely and accepts only while its own committed
//             (pc, ax, sp, bp) equals the draft's. NEVER accepts on the draft
//             alone.
//   ROLLBACK = on mismatch, rewind BOTH machines to the last verified
//             checkpoint (registers + CAM image) and re-draft from there.
//
// The draft interface (step(K) + checkpoints + write journal) is what the
// browser doom wasm VM (web/c4vm.js) plugs into — same shape as the AOT engine.
//
// Run: node spec.mjs <journal.json> [K] [--fault N] [--bench]

import { readFileSync } from "node:fs";
import { verifyEntry } from "./mirror.mjs";

const HOST_OPS = new Set([30, 31, 32, 33, 34, 35, 36, 37, 64, 65]); // OPEN..MCMP + getchar/putchar

function toMap(m) {
  if (m instanceof Map) return m;
  const out = new Map();
  for (const [k, v] of Object.entries(m ?? {})) out.set(Number(k) >>> 0, v >>> 0);
  return out;
}

// ---- the DRAFT: plain reference-ISA interpreter (value-per-slot memory) ----
export class ReferenceDraft {
  constructor(codeArr, codeLen, sp0, memInit, hostIO) {
    this.code = codeArr;           // u32 [op, immHi, immLo]*
    this.codeLen = codeLen;
    this.pc = 0; this.ax = 0; this.sp = sp0 >>> 0; this.bp = sp0 >>> 0;
    this.mem = new Map();
    for (const [k, v] of Object.entries(memInit ?? {})) this.mem.set(Number(k) >>> 0, v >>> 0);
    this.hostIO = hostIO;          // async (op, regs, mem) => {ax, sp, bp, pc?}
    this.halted = false;
  }
  fetch() {
    const ci = this.pc * 3;
    return [this.code[ci], (this.code[ci + 1] << 16) | this.code[ci + 2]];
  }
  step() {
    if (this.halted) return;
    const [op, imm] = this.fetch();
    if (HOST_OPS.has(op)) {
      // driver-serviced: host overrides registers (is_file row semantics)
      const r = this.hostIO ? this.hostIO(op, this) : null;
      if (r) { this.ax = r.ax >>> 0; this.sp = r.sp >>> 0; this.bp = r.bp >>> 0;
               this.pc = (r.pc ?? (this.pc + 1)) >>> 0; }
      else this.pc = (this.pc + 1) >>> 0;
      return { host: true };
    }
    const s32 = (v) => { v >>>= 0; return v >= 0x80000000 ? v - 0x100000000 : v; };
    const rd = (a) => this.mem.get(a >>> 0) ?? 0;
    const wr = (a, v) => this.mem.set(a >>> 0, v >>> 0);
    const immS = s32(imm);
    switch (op) {
    case 0: this.ax = (this.bp + 4 * immS) >>> 0; break;                    // LEA
    case 1: this.ax = imm >>> 0; break;                                    // IMM
    case 2: this.pc = imm >>> 0; return {};                                 // JMP
    case 3: { this.sp = (this.sp - 4) >>> 0; wr(this.sp, this.pc + 1);      // JSR
      this.pc = imm >>> 0; return {}; }
    case 4: this.pc = this.ax === 0 ? imm >>> 0 : (this.pc + 1) >>> 0; return {}; // BZ
    case 5: this.pc = this.ax !== 0 ? imm >>> 0 : (this.pc + 1) >>> 0; return {}; // BNZ
    case 6: { wr((this.sp - 4) >>> 0, this.bp); this.sp = (this.sp - 4) >>> 0; // ENT
      this.bp = this.sp; this.sp = (this.sp - 4 * immS) >>> 0; break; }
    case 7: this.sp = (this.sp + 4 * immS) >>> 0; break;                   // ADJ
    case 8: { this.sp = this.bp; this.bp = rd(this.sp);                    // LEV
      this.pc = rd((this.sp + 4) >>> 0); this.sp = (this.sp + 8) >>> 0; return {}; }
    case 9: this.ax = rd(this.ax) >>> 0; break;                            // LI
    case 10: { const b = rd(this.ax) & 0xFF;                               // LC
      this.ax = (b & 0x80 ? b - 0x100 : b) >>> 0; break; }
    case 11: { const a = rd(this.sp); this.sp = (this.sp + 4) >>> 0;       // SI
      wr(a, this.ax); break; }
    case 12: { const a = rd(this.sp); this.sp = (this.sp + 4) >>> 0;       // SC
      wr(a, this.ax & 0xFF); break; }
    case 13: this.sp = (this.sp - 4) >>> 0; wr(this.sp, this.ax); break;   // PSH
    case 14: { const v = rd(this.sp); this.sp = (this.sp + 4) >>> 0;       // OR
      this.ax = ((v >>> 0) | (this.ax >>> 0)) >>> 0; break; }
    case 15: { const v = rd(this.sp); this.sp = (this.sp + 4) >>> 0;       // XOR
      this.ax = ((v >>> 0) ^ (this.ax >>> 0)) >>> 0; break; }
    case 16: { const v = rd(this.sp); this.sp = (this.sp + 4) >>> 0;       // AND
      this.ax = ((v >>> 0) & (this.ax >>> 0)) >>> 0; break; }
    case 17: case 18: case 19: case 20: case 21: case 22: {                // EQ..GE
      const v = s32(rd(this.sp)); this.sp = (this.sp + 4) >>> 0;
      const a = s32(this.ax);
      let r;
      if (op === 17) r = v === a; else if (op === 18) r = v !== a;
      else if (op === 19) r = v < a; else if (op === 20) r = v > a;
      else if (op === 21) r = v <= a; else r = v >= a;
      this.ax = r ? 1 : 0; break; }
    case 23: { const v = rd(this.sp); this.sp = (this.sp + 4) >>> 0;       // SHL
      // the MODEL's shift count is the full 16-bit low half clamped to 63
      // (python _pow2_halves) — NOT &31. n>=32 -> 0.
      const n = Math.min(this.ax & 0xffff, 63);
      this.ax = n < 32 ? ((v >>> 0) * Math.pow(2, n)) >>> 0 : 0;
      break; }
    case 24: { const v = rd(this.sp); this.sp = (this.sp + 4) >>> 0;       // SHR
      const n = Math.min(this.ax & 0xffff, 63);
      this.ax = n < 32 ? (Math.floor(s32(v) / Math.pow(2, n))) >>> 0 : 0;
      break; }
    case 25: { const v = rd(this.sp); this.sp = (this.sp + 4) >>> 0;       // ADD
      this.ax = ((v >>> 0) + (this.ax >>> 0)) >>> 0; break; }
    case 26: { const v = rd(this.sp); this.sp = (this.sp + 4) >>> 0;       // SUB
      this.ax = ((v >>> 0) - (this.ax >>> 0)) >>> 0; break; }
    case 27: { const v = rd(this.sp); this.sp = (this.sp + 4) >>> 0;       // MUL
      this.ax = Math.imul(v >>> 0, this.ax >>> 0) >>> 0; break; }
    case 28: { const v = rd(this.sp); this.sp = (this.sp + 4) >>> 0;       // DIV
      // the MODEL's divmod is UNSIGNED (restoring long division on halves)
      const a = this.ax >>> 0, d = v >>> 0;
      this.ax = (a === 0 ? 0 : Math.floor(d / a)) >>> 0; break; }
    case 29: { const v = rd(this.sp); this.sp = (this.sp + 4) >>> 0;       // MOD
      const a = this.ax >>> 0, d = v >>> 0;
      this.ax = (a === 0 ? 0 : d % a) >>> 0; break; }
    case 38: this.halted = true; this.pc = (this.pc + 1) >>> 0; return { halt: true }; // HALT (model advances pc)
    case 39: break;                                                        // NOP
    default: break;
    }
    this.pc = (this.pc + 1) >>> 0;
    return {};
  }
  checkpoint() {
    return { pc: this.pc, ax: this.ax, sp: this.sp, bp: this.bp,
             mem: new Map(this.mem), halted: this.halted };
  }
  restore(cp) {
    this.pc = cp.pc; this.ax = cp.ax; this.sp = cp.sp; this.bp = cp.bp;
    this.mem = new Map(cp.mem); this.halted = cp.halted;
  }
}

// ---- the speculative driver ----
export class Speculative {
  constructor(codeArr, codeLen, sp0, memInit, hostIO, opts = {}) {
    this.code = codeArr; this.codeLen = codeLen;
    this.sp0 = sp0; this.memInit = memInit;
    this.draft = new ReferenceDraft(codeArr, codeLen, sp0, memInit, hostIO);
    this.K = opts.K ?? 512;
    this.faultAt = opts.faultAt ?? -1;   // inject a draft fault at global step N
    this.stats = { steps: 0, verifies: 0, rollbacks: 0, accepted: 0, rejected: 0 };
    // the VERIFIER's own persistent state (checkpointed at span boundaries)
    this.vstate = { pc: 0, sp: sp0, bp: sp0, ax: 0, mem: memInit };
    this.journalMem = null;
  }

  // draft K steps, collecting per-step targets from the DRAFT's own state
  draftSpan(K) {
    const targets = [];
    for (let i = 0; i < K && !this.draft.halted; i++) {
      const r = this.draft.step();
      const host = !!(r && (r.host || r.halt));
      // fault injection (negative control): corrupt one draft register
      if (this.stats.steps + i === this.faultAt) this.draft.ax ^= 0x5a5a;
      targets.push([this.draft.pc, this.draft.ax, this.draft.sp, this.draft.bp,
                    r && r.host ? 1 : 0]);
      if (r && r.halt) break;
    }
    return targets;
  }

  // verify a drafted span through the genuine cell from the verifier checkpoint
  verifySpan(targets, vstate0) {
    const v = vstate0 ?? this.vstate;
    const entry = { code: this.code, code_len: this.codeLen,
                    pc0: v.pc, sp0: v.sp, bp0: v.bp, ax0: v.ax,
                    mem: v.mem, targets };
    return verifyEntry(entry);
  }

  // advance n steps speculative; returns final stats. The VERIFIED stream is
  // authoritative: accepted steps are the cell's own, not the draft's.
  async run(n) {
    let cp = this.draft.checkpoint();
    let cpSteps = 0;
    let vcp = { ...this.vstate, mem: new Map(toMap(this.vstate.mem)) };
    while (this.stats.steps < n && !this.draft.halted) {
      // snapshot the memory BEFORE drafting (the verifier must replay the span
      // from the span-entry image; the draft mutates its own map in flight)
      const memSnapshot = new Map(this.draft.mem);
      const vstate0 = { ...this.vstate, mem: memSnapshot };
      const targets = this.draftSpan(Math.min(this.K, n - this.stats.steps));
      if (!targets.length) break;
      this.stats.verifies++;
      const r = this.verifySpan(targets, vstate0);
      const nOk = r.accepted;
      this.stats.accepted += nOk;
      this.stats.steps += nOk;
      if (nOk < targets.length) {
        // MISMATCH: rollback BOTH machines to the last verified checkpoint and
        // re-draft (pf_speculative treats a mismatch as a genuine divergence;
        // here the loop recovers by re-drafting from the known-good state).
        this.stats.rollbacks++;
        this.stats.rejected += targets.length - nOk;
        this.stats.steps = cpSteps;          // rewind accounting to the checkpoint
        this.draft.restore(cp);
        this.vstate = { pc: vcp.pc, sp: vcp.sp, bp: vcp.bp, ax: vcp.ax, mem: vcp.mem };
        if (this.faultAt >= 0 && this.faultAt < this.stats.steps + this.K) {
          this.faultAt = -1;  // one-shot fault; after rollback the re-draft is clean
          continue;
        }
        // a persistent mismatch (draft bug) — surface it
        return { ok: false, at: this.stats.steps, ...r, stats: this.stats };
      }
      // span accepted: checkpoint = post-span states (VERIFIER's own state is
      // the authority; the draft agrees by the accept check)
      cp = this.draft.checkpoint();
      cpSteps = this.stats.steps;
      // advance verifier state to the span end (last target = post-state)
      const last = targets[targets.length - 1];
      this.vstate = { pc: last[0], sp: last[2], bp: last[3], ax: last[1],
                      mem: this.draft.mem };
      vcp = { ...this.vstate, mem: new Map(this.draft.mem) };
    }
    return { ok: true, stats: this.stats };
  }
}

// ---- CLI gate vs a python journal ----
if (process.argv[1] && process.argv[1].endsWith("spec.mjs")) {
  const args = process.argv.slice(2);
  const path = args[0];
  const K = args.find(a => /^\d+$/.test(a) && a !== path) ? parseInt(args.find(a => /^\d+$/.test(a) && a !== path)) : 512;
  const fault = args.includes("--fault") ? parseInt(args[args.indexOf("--fault") + 1]) : -1;
  const bench = args.includes("--bench");
  const J = JSON.parse(readFileSync(path, "utf8"));
  const sp = new Speculative(J.code, J.code_len, J.sp0, J.mem_init, null,
                             { K, faultAt: fault });
  const t0 = process.hrtime.bigint();
  const r = await sp.run(J.n_steps);
  const dt = Number(process.hrtime.bigint() - t0) / 1e9;
  const finalT = J.targets[J.n_steps - 1];
  const draftT = [sp.draft.pc, sp.draft.ax, sp.draft.sp, sp.draft.bp];
  const finalMatch = finalT.slice(0, 4).every((v, i) => v === draftT[i]);
  console.log(JSON.stringify({ name: J.name, ...r, dt_s: +dt.toFixed(3),
    steps_per_s: Math.round(sp.stats.steps / dt),
    finalRegistersMatchJournal: finalMatch,
    PASS: r.ok && sp.stats.steps === J.n_steps && finalMatch }));
}
