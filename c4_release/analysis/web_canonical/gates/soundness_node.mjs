// The five Python-verifier counterexamples of proof/complete-all-verify, ported to the web
// demo's JS verifier (web/verifier.js + web/doom_io.js + the orchestrator rules of
// web/pipeline.js), plus the two holes the port found in the JS code itself.
// *[draft -- AI-written, pending review]*
//
//   node gates/soundness_node.mjs [--web <dir with verifier.js etc.>] [--json out.json]
//
// --web defaults to ../web (the fixed code).  Run it on a checkout of the pre-fix web/
// directory (git show dcbfee5c:...) as the control: there A and B must be ACCEPTED.
//
//  A  round-shape replay (JS analogue of ca-verify-pipe-label-cex): an honest 2-segment
//     round whose claimed n is only its first segment.  The pre-fix verifier verifies both
//     segments, reports prefix 2K >= n, the orchestrator chains the next round from
//     state n-1 (with memory after 2K steps); an adversary drafts that round exactly as
//     the lane computes it -> accepted, non-serial.  Fixed: C7_shape.
//  B  unchecked delta bytes (JS-only): an entry appended to dAddr/dVal outside every
//     segment's dOff range is not checked by C3 but IS composed into the other verifier
//     threads' memory by the orchestrator (_dedup over all of dAddr).  The next round,
//     verified by another thread, is drafted on that poisoned memory -> accepted,
//     non-serial.  Fixed: C7_shape (dOff must partition the whole delta).
//  C  fromhex (ca-verify-e1m1-fromhex-cex): a lane whose PUTCHAR '\n' completes a
//     frame-shaped non-hex line must be rejected at that step (the serial host raises).
//  D  short segment (ca-verify-e1m1-shortround-cex): a round [K, 3] whose last delta also
//     claims the stores the lane would make after its 3 steps must be rejected (C3).  The
//     JS lanes run segments one after another for exactly segLen[i] steps, so this is
//     expected to be rejected by both the pre-fix and the fixed code.
//  E  fd paths (ca-verify-e1m1-fdext-cex): the JS seam state is (name, offset) over an
//     in-memory file map holding only doom1.wad; OPEN of a path with '/' (after stripping
//     "./") or of any other name returns -1.  Reported (not a pass/fail check): names are
//     canonical so the seam state is complete INSIDE the JS model; equality with the
//     serial run's OPEN needs the serial cwd to hold no other file the program opens (the
//     Python E1M1 probe of the image's opens: only ./<name>.wad forms, all but doom1.wad
//     absent).
//  F  shim resume (ca-verify-shim-resume-cex): not applicable (no CAM, no resume).
//  G  writes the JS fromhex automaton on every string <= 5 over a 10-class alphabet to the
//     json, for gates/soundness_fromhex_check.py (Python bytes.fromhex as the reference).
import { readFileSync, writeFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const args = Object.fromEntries(process.argv.slice(2).reduce((a, x, i, arr) => {
  if (x.startsWith("--")) a.push([x.slice(2), arr[i + 1] && !arr[i + 1].startsWith("--") ? arr[i + 1] : "1"]);
  return a;
}, []));
const here = new URL("..", import.meta.url).pathname;
const webDir = args.web ? args.web.replace(/\/?$/, "/") : here + "web/";
const imp = (f) => import(pathToFileURL(webDir + f).href);
const { loadC4img, translate } = await imp("program.js");
const { Draft } = await imp("draft.js");
const { Verifier } = await imp("verifier.js");
const DIO = await imp("doom_io.js");
const { Pipeline } = await imp("pipeline.js");
const { PagedMem } = await imp("mem.js");

const K = 4096;
const toU8 = (b) => new Uint8Array(b.buffer, b.byteOffset, b.byteLength);
const img = loadC4img(toU8(readFileSync(here + "web/doom_title.c4img")));
const prog = translate(img, false);
const files = new Map([["doom1.wad", toU8(readFileSync(here + "../browser_webgpu/web/doom1.wad"))]]);
const newVer = () => new Verifier({ prog, img, files, interactive: false, cells: "sel", K });
const newDraft = () => new Draft(prog, img, files, false, null);
const cloneMem = (m) => { const c = new PagedMem(); for (let p = 0; p < 65536; p++) if (m.pages[p]) c.pages[p] = m.pages[p].slice(); return c; };
const accepted = (res) => res.why === null && res.prefix >= res.n;
const statesOf = (rd) => Array.from(rd.states.subarray(0, 4 * rd.n));
const out = { web: webDir, K };

// honest serial reference: the draft's own stream (gated == the Python-verified stream)
function serialStates(nsteps) {
  const d = newDraft();
  const s = [];
  while (s.length < 4 * nsteps) {
    const r = d.runRound(1, K, nsteps - s.length / 4);
    s.push(...statesOf(r));
  }
  return s;
}
const firstDiff = (a, b) => { for (let i = 0; i < Math.min(a.length, b.length); i += 4) for (let j = 0; j < 4; j++) if (a[i + j] !== b[i + j]) return i / 4; return null; };

// ---------------------------------------------------------------- A
{
  const ser = serialStates(4 * K);
  const V = newVer();
  const D = newDraft();
  const r0 = D.runRound(2, K, Infinity);
  const honestN = r0.n;
  r0.n = r0.segLen[0];                                   // the lie: claim only segment 0
  const res0 = V.verify(r0, true);
  const prevEnd = r0.states.slice(4 * r0.n - 4, 4 * r0.n); // orchestrator: state n-1
  let res1 = null, acc = null, div = null;
  if (accepted(res0)) {
    const A = newDraft();                                // adversary: lane-consistent draft
    A.mem = cloneMem(D.mem);                             // memory after 2K steps
    [A.PC, A.AX, A.SP, A.BP] = Array.from(prevEnd);
    A.io = D.io;
    const r1 = A.runRound(1, K, Infinity);
    r1.start = Array.from(prevEnd); r1.ext0 = r0.endExt;
    res1 = V.verify(r1, false);
    // the orchestrator counts a round's verified prefix as accepted even when a later
    // step of the round fails (pipeline._consume: accepted += res.prefix)
    acc = statesOf({ states: r0.states, n: honestN }).concat(statesOf(r1).slice(0, 4 * res1.prefix));
    div = firstDiff(acc, ser);
  }
  const bad = accepted(res0) && res1 && res1.prefix > 0 && div !== null && div < res0.prefix + res1.prefix;
  out.A_round_shape_replay = { round0: { claimed_n: r0.n, honest_n: honestN, prefix: res0.prefix, why: res0.why },
    round1: res1 && { prefix: res1.prefix, why: res1.why }, accepted_stream_first_divergent_step: div,
    ACCEPTS_NON_SERIAL: !!bad };
}
// ---------------------------------------------------------------- B
{
  const ser = serialStates(3 * K);
  const VA = newVer(), VB = newVer();
  const D = newDraft();
  const r0 = D.runRound(1, K, Infinity);
  // poison a byte the next round reads: the first candidate (bytes of the stack / frame
  // words at the end state) whose flip changes the continuation of the draft
  const cont = (m) => { const A = newDraft(); A.mem = m; [A.PC, A.AX, A.SP, A.BP] = [D.PC, D.AX, D.SP, D.BP];
    A.io = new DIO.DoomIO(files, r0.endExt, false, null); return statesOf(A.runRound(1, K, K)); };
  const honestCont = cont(cloneMem(D.mem));
  let addr = null, val = null;
  const cands = [];
  for (const base of [D.SP, D.BP]) for (let o = -64; o < 128; o++) cands.push((base + o) >>> 0);
  for (const a of cands) {
    const m = cloneMem(D.mem); const v = (m.getByte(a) ^ 0x01) & 0xff; m.setByte(a, v);
    if (firstDiff(cont(m), honestCont) !== null) { addr = a; val = v; break; }
  }
  const nA = new Uint32Array(r0.dAddr.length + 1); nA.set(r0.dAddr); nA[r0.dAddr.length] = addr;
  const nV = new Uint8Array(r0.dVal.length + 1); nV.set(r0.dVal); nV[r0.dVal.length] = val;
  r0.dAddr = nA; r0.dVal = nV;                            // dOff unchanged: entry outside every segment
  const P = new Pipeline({ spawn: null, mode: "title" });
  const u = P._dedup(r0.dAddr, r0.dVal);                  // what the orchestrator sends the others
  const res0 = VA.verify(r0, true);
  VB.apply({ dAddr: u.a.slice(), dVal: u.v.slice() });
  let res1 = null, div = null;
  if (accepted(res0)) {
    const A = newDraft();
    A.mem = cloneMem(D.mem); A.mem.setByte(addr, val);   // drafted on the poisoned memory
    [A.PC, A.AX, A.SP, A.BP] = [D.PC, D.AX, D.SP, D.BP];
    A.io = D.io;
    const r1 = A.runRound(2, K, Infinity);
    r1.start = Array.from(r0.states.slice(4 * r0.n - 4, 4 * r0.n)); r1.ext0 = r0.endExt;
    res1 = VB.verify(r1, false);
    const acc = statesOf(r0).concat(statesOf(r1).slice(0, 4 * res1.prefix));
    div = firstDiff(acc, ser);
  }
  const bad = accepted(res0) && res1 && res1.prefix > 0 && div !== null && div < res0.n + res1.prefix;
  out.B_unchecked_delta = { poisoned: { addr, val }, round0: { prefix: res0.prefix, n: res0.n, why: res0.why },
    round1_other_thread: res1 && { prefix: res1.prefix, n: res1.n, why: res1.why },
    accepted_stream_first_divergent_step: div, ACCEPTS_NON_SERIAL: !!bad };
}
// ---------------------------------------------------------------- C
{
  // a 4-instruction program: IMM 10; PSH; PUTCHAR(argc 1); HALT, with a host seam state
  // whose current line is frame-shaped: 100000 bytes, prefix '0'*64, not valid hex
  const fprog = { ops: Int32Array.from([1, 13, 65, 38]), imms: Float64Array.from([10, 0, 1, 0]), n: 4 };
  const fimg = { dataBase: 0x10000, data: new Uint8Array(4), stackTop: 0x10000000 };
  const log = (k) => DIO.batchForFrame(k);
  const run = (valid) => {
    const V = new Verifier({ prog: fprog, img: fimg, files, interactive: "script", cells: "sel", K });
    const D = new Draft(fprog, fimg, files, "script", log);
    const st = { pending: [], owed: [], frames: 0, reads: 0, lineLen: 100000,
      prefix: Array(64).fill(0x30), hx: valid ? 0 : 2 };
    D.io = new DIO.DoomIO(files, DIO.extString(new Map(), 3, new DIO.Host(st, log)), "script", log);
    let draftThrew = null, r;
    try { r = D.runRound(1, K, Infinity); } catch (e) { draftThrew = String(e && e.message); }
    if (draftThrew !== null) {   // the (honest) draft itself aborts: build the round by hand
      const D2 = new Draft(fprog, fimg, files, false, null);
      r = D2.runRound(1, K, Infinity);
      r.segExt = [DIO.extString(new Map(), 3, new DIO.Host(st, log))];
      r.endExt = r.segExt[0];
    }
    r.ext0 = DIO.extString(new Map(), 3, new DIO.Host(st, log));
    const res = V.verify(r, false);
    return { draft_threw: draftThrew, prefix: res.prefix, n: res.n, why: res.why };
  };
  const inv = run(false), val = run(true);
  // the host alone
  const h = new DIO.Host({ pending: [], owed: [], frames: 0, reads: 0, lineLen: 0, prefix: [], hx: 0 }, log);
  let hostThrew = false;
  try { h.afterOutput(Array.from({ length: 100000 }, (_, i) => (i < 64 ? 0x30 : 0x67)).concat([0x0a])); } catch (e) { hostThrew = true; }
  out.C_fromhex = { invalid_line: inv, valid_line: val, host_raises_on_nonhex_frame: hostThrew,
    frames_counted_after_nonhex_frame: h.frames,
    REJECTS_NONHEX_FRAME_STEP: inv.prefix === 2 && inv.why !== null };
}
// ---------------------------------------------------------------- D
{
  const V = newVer();
  const D = newDraft();
  const r = D.runRound(2, K, K + 3);                     // segments [K, 3]
  // adversary: the second delta also claims the lane's stores of the next 40 steps
  const ahead = newDraft();
  ahead.mem = cloneMem(D.mem); [ahead.PC, ahead.AX, ahead.SP, ahead.BP] = [D.PC, D.AX, D.SP, D.BP];
  ahead.io = D.io;
  const extra = ahead.runRound(1, 40, 40);
  const add = [];
  for (let k = 0; k < extra.dAddr.length; k++) if (D.mem.getByte(extra.dAddr[k]) !== extra.dVal[k]) add.push([extra.dAddr[k], extra.dVal[k]]);
  const nA = new Uint32Array(r.dAddr.length + add.length), nV = new Uint8Array(r.dVal.length + add.length);
  nA.set(r.dAddr); nV.set(r.dVal);
  add.forEach(([a, v], j) => { nA[r.dAddr.length + j] = a; nV[r.dVal.length + j] = v; });
  r.dAddr = nA; r.dVal = nV;
  r.dOff = Int32Array.from(r.dOff, (x, j) => (j === r.dOff.length - 1 ? nA.length : x));
  const res = V.verify(r, true);
  out.D_short_segment = { segLen: Array.from(r.segLen), extra_bytes_claimed: add.length,
    prefix: res.prefix, n: res.n, why: res.why, REJECTED: add.length > 0 && !accepted(res) };
}
// ---------------------------------------------------------------- E
{
  const io = new DIO.DoomIO(files, DIO.bootExt(false, null), false, null);
  const mem = new PagedMem();
  const lm = { loadWord: (a) => mem.word(a >>> 0), writeBytes() {}, writeWord() {} };
  const res = {};
  for (const p of ["doom1.wad", "./doom1.wad", "././doom1.wad", "sub/doom1.wad", "../doom1.wad", "/abs/doom1.wad", "doom2.wad"]) {
    const a = 0x20000;
    const b = Array.from(p, (c) => c.charCodeAt(0)).concat([0]);
    b.forEach((x, i) => mem.setByte(a + i, x));
    mem.setByte(0x30000, 0); mem.setByte(0x30001, 0); mem.setByte(0x30002, 0x2); mem.setByte(0x30003, 0);
    // OPEN argc 1: arg(0) at sp
    const sp = 0x30010;
    [a & 0xff, (a >>> 8) & 0xff, (a >>> 16) & 0xff, 0].forEach((x, i) => mem.setByte(sp + i, x));
    res[p] = io.dispatch(30, 0, 1, sp, lm);
  }
  out.E_fd_paths = { open_results: res, ext_after: io.ext() };
}
// ---------------------------------------------------------------- G
{
  const alpha = [0x30, 0x61, 0x46, 0x20, 0x09, 0x0b, 0x0d, 0x67, 0x1f, 0xff];
  const table = [];
  if (DIO.fromhexStep) {
    const rec = (s, hx) => {
      table.push([s.slice(), hx]);
      if (s.length === 5) return;
      for (const c of alpha) { s.push(c); rec(s, DIO.fromhexStep(hx, c)); s.pop(); }
    };
    rec([], 0);
  }
  out.G_fromhex_table_size = table.length;
  if (args.json) writeFileSync(args.json.replace(/\.json$/, "_fromhex_table.json"), JSON.stringify(table));
}
const ok = !out.A_round_shape_replay.ACCEPTS_NON_SERIAL && !out.B_unchecked_delta.ACCEPTS_NON_SERIAL &&
  out.C_fromhex.REJECTS_NONHEX_FRAME_STEP && out.D_short_segment.REJECTED;
out.verdict = ok ? "PASS" : "FAIL";
console.log(JSON.stringify(out, null, 1));
if (args.json) writeFileSync(args.json, JSON.stringify(out, null, 1));
console.log(ok ? "PASS" : "FAIL");
process.exit(ok ? 0 : 1);
