//! Sound speculate-and-verify of draft segments with the llmvm-fp64 step; a line-for-line
//! port of web/verifier.js (as fixed on fix/spec-verifier-soundness: C7 shape check,
//! fromhex host state, I/O exceptions -> failed step).  *[draft -- AI-written, pending review]*
//!
//!   C7  the round's draft-supplied layout is checked before anything is accepted
//!   C0  round 0 starts from the boot state THIS code builds from the program image
//!   C1  after every step, the lane's (PC, AX, SP, BP) == the draft's proposal
//!   C2  segment i+1 is seeded with the proposal after segment i (checked by C1); across
//!       rounds the orchestrator chains the same way
//!   C3  memory: lane end memory == base_i (+) D_i on keys(lane stores) | keys(D_i);
//!       I/O: the lane's printed bytes == the draft's, lane seam state == next proposal
//!   C4  the op at every pre-state PC is in range and one the lane executes
//!   C5  a halt claim must be the lane's own fetched HALT at the last step
//!   C6  registers integral in [0, 2^32), SP/BP <= 2^32-8; every address the selected op
//!       reads / writes in [0, 2^32-8]
//! Accepted = the verified prefix: the steps before the first failed check.

use crate::fp64::{bitwise_candidates, divmod_candidates, is_u32, mul_candidate, rhe, shl_candidate, shr_candidate, u32i, Lane, Prog, StepMem, HI_OK};
use crate::io::{boot_ext, is_io_op, DoomIO, Files, InputLog, IoMem};
use crate::mem::FlatMem;
use crate::program::Img;
use crate::Round;
use std::sync::Arc;

/// Lane memory: base pages written in place, with an undo log of (address, old byte)
/// packed as (address << 8) | old.
pub struct LaneMem {
    pub pm: FlatMem,
    pub undo: Vec<u64>,
    pub bad: bool,
}

impl LaneMem {
    #[inline(always)]
    fn set(&mut self, a: u32, v: u8) {
        let old = self.pm.replace(a, v);
        self.undo.push(((a as u64) << 8) | old as u64);
    }
    /// four bytes a..a+3 (mod 2^32), little-endian v: the same as four `set` calls in order
    #[inline(always)]
    fn set4(&mut self, a: u32, v: u32) {
        if let Some(old) = self.pm.replace4(a, v) {
            let a64 = (a as u64) << 8;
            self.undo.extend_from_slice(&[a64 | old[0] as u64, (a64 + 256) | old[1] as u64, (a64 + 512) | old[2] as u64, (a64 + 768) | old[3] as u64]);
        } else {
            self.set(a, v as u8);
            self.set(a.wrapping_add(1), (v >> 8) as u8);
            self.set(a.wrapping_add(2), (v >> 16) as u8);
            self.set(a.wrapping_add(3), (v >> 24) as u8);
        }
    }
}

#[inline(always)]
fn to_u32_index(x: f64) -> u32 {
    // the value JS uses as a u32 after `(x >>> 0) === x ? x : u32i(rhe(x))` -- an integral
    // double in [0, 2^32) or NaN (ToUint32(NaN) = 0)
    if x.is_nan() {
        0
    } else {
        x as u32
    }
}

impl StepMem for LaneMem {
    #[inline(always)]
    fn read(&mut self, q: f64) -> f64 {
        let a = if is_u32(q) { q } else { u32i(rhe(q)) };
        self.pm.word(to_u32_index(a)) as f64
    }
    #[inline(always)]
    fn write(&mut self, addr: f64, val: f64, is_byte: bool) {
        let a = if is_u32(addr) { addr } else { u32i(rhe(addr)) };
        let v = if is_u32(val) { val } else { u32i(rhe(val)) };
        if a > HI_OK {
            self.bad = true;
        }
        let a = to_u32_index(a);
        let v = to_u32_index(v);
        if is_byte {
            self.set(a, v as u8);
            return;
        }
        self.set4(a, v);
    }
}

impl IoMem for LaneMem {
    fn load_word(&mut self, addr: f64, bad: &mut bool) -> f64 {
        let a = u32i(rhe(addr));
        if a > HI_OK {
            *bad = true;
        }
        self.pm.word(to_u32_index(a)) as f64
    }
    fn write_bytes(&mut self, addr: f64, bytes: &[u8], bad: &mut bool) {
        let a = u32i(addr);
        let au = to_u32_index(a.trunc());
        for (i, &b) in bytes.iter().enumerate() {
            self.set(au.wrapping_add(i as u32), b);
        }
        if !bytes.is_empty() && !(a + bytes.len() as f64 - 1.0 <= HI_OK) {
            *bad = true;
        }
    }
    fn write_word(&mut self, addr: f64, v: f64, bad: &mut bool) {
        let a = u32i(addr);
        let au = to_u32_index(a.trunc());
        for i in 0..4u32 {
            self.set(au.wrapping_add(i), (((v / 2f64.powi(8 * i as i32)).floor() as u64) & 0xff) as u8);
        }
        if a > HI_OK {
            *bad = true;
        }
    }
}

/// LLMVM_VERIFY_DIFF's view of lane memory: reads as LaneMem, records the write, writes nothing
struct DiffMem<'a> {
    pm: &'a FlatMem,
    wrote: Option<(f64, f64, bool)>,
    bad: bool,
}
impl StepMem for DiffMem<'_> {
    fn read(&mut self, q: f64) -> f64 {
        let a = if is_u32(q) { q } else { u32i(rhe(q)) };
        self.pm.word(to_u32_index(a)) as f64
    }
    fn write(&mut self, addr: f64, val: f64, is_byte: bool) {
        let a = if is_u32(addr) { addr } else { u32i(rhe(addr)) };
        if a > HI_OK {
            self.bad = true;
        }
        self.wrote = Some((addr, val, is_byte));
    }
}

/// The registers' largest value that passes C6 (SP, BP) and the address domain: 2^32 - 9.
const HI_U: u32 = 4294967287;

/// One step of the canonical-integer fast path (an evaluation-order specialisation of
/// `Lane::step_sel` + the per-step checks C4/C6 of `Verifier::verify`; it decides nothing).
///
/// Pre-state: PC, AX, SP, BP are canonical (integral doubles in [0, 2^32), here held as u32),
/// the lane is not halted, PC < n.  Returns `None` when this step is not one the fast path
/// handles (an I/O op, HALT, an op outside 0..=29, mx / limb machines) or when the generic
/// step would fail a check (C6) -- in both cases NOTHING has been written and the caller
/// re-runs this same step with the generic code, which then reaches its own verdict.
/// Otherwise it returns the post-state and the step's one memory write, which are equal to
/// what `step_sel` computes for this pre-state:
///   * LEA/ADD/SUB: fpm32 of an exact sum (< 2^35 in magnitude) == the sum mod 2^32;
///   * IMM/JMP/JSR/BZ/BNZ: imm is the u32 value of the image's immediate (Prog.imms holds
///     imm mod 2^32 as an exact double); PC + 1 <= n;
///   * ENT/ADJ/PSH/JSR/LEV/pops: the unmasked SP/BP results are exact integers; the fast
///     path only proceeds when they are in [0, HI_U] (otherwise C6 fails in the generic step);
///   * LI/LC/SI/SC/LEV/pops read and write the same words/bytes through the same LaneMem;
///   * EQ..GE: (u32 as i32) comparisons == the signed fold v - 2^32 of the doubles;
///   * OR/XOR/AND, SHL/SHR, MUL, DIV/MOD: the SAME fp64 candidate functions on the same doubles.
/// Gated: the port battery (every canonical case also through this path) and a lockstep
/// differential against the generic loop on Doom rounds (`LLMVM_VERIFY_DIFF=1`).
#[inline(always)]
pub fn int_step<R: Fn(u32) -> u32>(rd: R, op: i32, imm: u32, pc: u32, ax: u32, sp: u32, bp: u32) -> Option<([u32; 4], Option<(u32, u32, bool)>)> {

    let npc = pc + 1; // pc < n < 2^32
    let f = |x: f64| -> Option<u32> {
        if is_u32(x) {
            Some(x as u32)
        } else {
            None
        }
    };
    Some(match op {
        0 => {
            if sp > HI_U || bp > HI_U {
                return None;
            }
            ([npc, bp.wrapping_add(imm.wrapping_mul(4)), sp, bp], None)
        }
        1 => {
            if sp > HI_U || bp > HI_U {
                return None;
            }
            ([npc, imm, sp, bp], None)
        }
        2 => {
            if sp > HI_U || bp > HI_U {
                return None;
            }
            ([imm, ax, sp, bp], None)
        }
        3 => {
            // nsp = sp - 4 (C6: >= 0 and <= HI); write word pc + 1 at sp - 4 (bad if > HI)
            if sp < 4 || sp - 4 > HI_U || bp > HI_U {
                return None;
            }
            ([imm, ax, sp - 4, bp], Some((sp - 4, npc, false)))
        }
        4 | 5 => {
            if sp > HI_U || bp > HI_U {
                return None;
            }
            let take = if op == 4 { ax == 0 } else { ax != 0 };
            ([if take { imm } else { npc }, ax, sp, bp], None)
        }
        6 => {
            // write bp at sp - 4; bp' = sp - 4; sp' = sp - 4 - 4 imm (exact, may be negative)
            if sp < 4 || sp - 4 > HI_U {
                return None;
            }
            let e = (sp - 4) as u64;
            let d = 4 * imm as u64;
            if d > e {
                return None;
            }
            ([npc, ax, (e - d) as u32, sp - 4], Some((sp - 4, bp, false)))
        }
        7 => {
            let s = sp as u64 + 4 * imm as u64;
            if s > HI_U as u64 || bp > HI_U {
                return None;
            }
            ([npc, ax, s as u32, bp], None)
        }
        8 => {
            // C6 domain: bp and bp + 4 <= HI; sp' = bp + 8 <= HI; bp' = mem[bp] <= HI
            if bp > HI_U - 8 {
                return None;
            }
            let nb = rd(bp);
            let np = rd(bp + 4);
            if nb > HI_U {
                return None;
            }
            ([np, ax, bp + 8, nb], None)
        }
        9 | 10 => {
            if ax > HI_U || sp > HI_U || bp > HI_U {
                return None;
            }
            let w = rd(ax);
            let v = if op == 9 { w } else { (w as u8) as i8 as i32 as u32 };
            ([npc, v, sp, bp], None)
        }
        11 | 12 => {
            // pop: sp <= HI (domain) and sp + 4 <= HI (post); target a = mem[sp] <= HI (bad)
            if sp > HI_U - 4 || bp > HI_U {
                return None;
            }
            let a = rd(sp);
            if a > HI_U {
                return None;
            }
            ([npc, ax, sp + 4, bp], Some((a, if op == 11 { ax } else { ax & 0xff }, op == 12)))
        }
        13 => {
            if sp < 4 || sp - 4 > HI_U || bp > HI_U {
                return None;
            }
            ([npc, ax, sp - 4, bp], Some((sp - 4, ax, false)))
        }
        14..=29 => {
            if sp > HI_U - 4 || bp > HI_U {
                return None;
            }
            let v = rd(sp);
            let nax = match op {
                25 => v.wrapping_add(ax),
                26 => v.wrapping_sub(ax),
                17 => (v == ax) as u32,
                18 => (v != ax) as u32,
                19 => ((v as i32) < (ax as i32)) as u32,
                20 => ((v as i32) > (ax as i32)) as u32,
                21 => ((v as i32) <= (ax as i32)) as u32,
                22 => ((v as i32) >= (ax as i32)) as u32,
                14 => f(bitwise_candidates(v as f64, ax as f64).0)?,
                16 => f(bitwise_candidates(v as f64, ax as f64).1)?,
                15 => f(bitwise_candidates(v as f64, ax as f64).2)?,
                23 => f(shl_candidate(v as f64, ax as f64))?,
                24 => f(shr_candidate(v as f64, ax as f64))?,
                27 => f(mul_candidate(v as f64, ax as f64))?,
                28 => f(divmod_candidates(v as f64, ax as f64).0)?,
                _ => f(divmod_candidates(v as f64, ax as f64).1)?, // 29
            };
            ([npc, nax, sp + 4, bp], None)
        }
        _ => return None,
    })
}

/// the fast path on/off (LLMVM_VERIFY_FAST=0 disables it; a performance switch only)
fn fast_on() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("LLMVM_VERIFY_FAST").map(|v| v != "0").unwrap_or(true))
}
/// LLMVM_VERIFY_DIFF=1: every fast-path step is also run by the generic step on a copy of the
/// lane and compared (a test mode; panics on the first difference)
fn diff_on() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("LLMVM_VERIFY_DIFF").map(|v| v == "1").unwrap_or(false))
}

/// LLMVM_PREFETCH=0 disables the software prefetch of the proposals (a hint, no semantics)
fn prefetch_on() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("LLMVM_PREFETCH").map(|v| v != "0").unwrap_or(true))
}

#[inline(always)]
fn dom(x: f64) -> bool {
    is_u32(x) && x <= HI_OK
}

#[derive(Clone, Debug)]
pub struct Why {
    pub check: String,
    pub seg: usize,
    pub step: usize,
}

#[derive(Clone, Debug)]
pub struct Res {
    pub prefix: usize,
    pub n: usize,
    pub why: Option<Why>,
    pub io_steps: u64,
    pub halt_verified: bool,
    pub stdout: Vec<Vec<u8>>,
}

pub struct Verifier {
    pub prog: Arc<Prog>,
    pub files: Files,
    pub log: InputLog,
    pub k: Option<usize>,
    pub cells_all: bool,
    pub mem: LaneMem,
    pub lane: Lane,
    pub boot_regs: [f64; 4],
    boot_ext: Option<String>,
    pub pc_ok: Vec<u8>,
    stamps: Vec<Option<&'static mut [u32]>>,
    gen: u32,
    pub verified_steps: u64,
    /// rule C1' (segment-granular; opt-in, docs/DOOM_MIRROR_DRAFT.md §11): `states` holds one
    /// claimed end state per segment instead of one proposal per step
    pub rule_c1p: bool,
    /// the fast path's view of the program: ops[pc] (or -1 where imm is not a u32 value, so
    /// the generic step runs it) and imm as u32
    fast_ops: Vec<i32>,
    imm_u: Vec<u32>,
    /// measurement only (vbench --vprof): [fast-path s, segment loop s (incl. fast), C3 memory s,
    /// -, generic steps, undo entries, claim bytes]
    pub prof: Option<[f64; 8]>,
}

/// stamp tables are zeroed when the segment generation reaches this (see C3 below);
/// DOOM_STAMP_RESET=N overrides it (the tamper gates use a small N so resets happen between
/// nearly every pair of segments)
fn stamp_reset_gen() -> u32 {
    static G: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *G.get_or_init(|| std::env::var("DOOM_STAMP_RESET").ok().and_then(|v| v.parse().ok()).filter(|&n: &u32| n >= 4).unwrap_or(4096))
}

const POP_OPS: [bool; 64] = {
    let mut t = [false; 64];
    let mut o = 14;
    while o <= 29 {
        t[o] = true;
        o += 1;
    }
    t[11] = true;
    t[12] = true;
    t
};

impl Verifier {
    pub fn new(prog: Arc<Prog>, img: &Img, files: Files, log: InputLog, cells_all: bool, k: Option<usize>) -> Verifier {
        // flat over [0, max(mem_size, stack_top) + 8): the image's whole address range; any
        // other address goes to the paged part (same byte semantics everywhere)
        let mut pm = FlatMem::new((img.mem_size as usize).max(img.stack_top as usize) + 8);
        pm.write_bytes_raw(img.data_base, &img.data);
        let mut ok = [0u8; 256];
        for o in 0..30 {
            ok[o] = 1;
        }
        for o in [34, 35, 36, 37, 38, 39] {
            ok[o] = 1;
        }
        for o in [30, 31, 32, 33, 40, 41, 64, 65] {
            ok[o] = 1;
        }
        if crate::macros::mx() {
            // the mx opcodes the machine executes (c4_min/mx/machine.py); 44 (STL) is not wired
            for o in [42, 43, 45, 62].into_iter().chain(46..=61).chain(66..=81) {
                ok[o] = 1;
            }
        }
        let pc_ok = prog.ops.iter().map(|&o| if (0..256).contains(&o) { ok[o as usize] } else { 0 }).collect();
        let mut stamps = Vec::with_capacity(65536);
        stamps.resize_with(65536, || None);
        let fast_ops = (0..prog.n).map(|k| if is_u32(prog.imms[k]) { prog.ops[k] } else { -1 }).collect();
        let imm_u = (0..prog.n).map(|k| if is_u32(prog.imms[k]) { prog.imms[k] as u32 } else { 0 }).collect();
        Verifier {
            fast_ops,
            imm_u,
            prof: None,
            prog,
            files,
            log,
            k,
            cells_all,
            mem: LaneMem { pm, undo: Vec::with_capacity(1 << 16), bad: false },
            lane: Lane::default(),
            boot_regs: [0.0, 0.0, img.stack_top as f64, img.stack_top as f64],
            boot_ext: None,
            pc_ok,
            stamps,
            gen: 2,
            verified_steps: 0,
            rule_c1p: false,
        }
    }
    /// computed on first use (as web/verifier.js: keys mode adds input batch 0 after construction)
    pub fn boot_ext(&mut self) -> String {
        if self.boot_ext.is_none() {
            self.boot_ext = Some(boot_ext(&self.log));
        }
        self.boot_ext.clone().unwrap()
    }
    pub fn add_input(&mut self, k: u32, bytes: Vec<u8>) {
        if let InputLog::Keys(m) = &mut self.log {
            m.insert(k, bytes);
        }
    }
    /// keys mode: a lane can only need batches 0..=frames of the round's end seam state
    pub fn has_inputs_through(&self, ext: &str) -> bool {
        let InputLog::Keys(m) = &self.log else { return true };
        match DoomIO::from_ext(self.files.clone(), ext, true) {
            Ok(io) => {
                let f = io.host.map(|h| h.frames).unwrap_or(0);
                (0..=f).all(|k| m.contains_key(&k))
            }
            Err(_) => true, // malformed: let verify() reject it
        }
    }
    #[inline(always)]
    fn stamp(&mut self, a: u32) -> &mut u32 {
        let p = (a >> 16) as usize;
        let s = unsafe { self.stamps.get_unchecked_mut(p) };
        if s.is_none() {
            *s = Some(crate::mem::zeroed_table());
        }
        unsafe { s.as_mut().unwrap().get_unchecked_mut((a & 0xffff) as usize) }
    }

    /// apply a round verified elsewhere: base <- base (+) D_0 (+) ... (+) D_{S-1}
    pub fn apply(&mut self, d_addr: &[u32], d_val: &[u8]) {
        for (k, &a) in d_addr.iter().enumerate() {
            self.mem.pm.set_byte(a, d_val[k]);
        }
    }

    pub fn shape_ok(&self, r: &Round) -> bool {
        let s = r.seg_len.len();
        if s < 1 || r.n < 1 {
            return false;
        }
        if r.outs.len() != s || r.seg_ext.len() != s || r.d_off.len() != s + 1 {
            return false;
        }
        let need_states = if self.rule_c1p { 4 * s } else { 4 * r.n };
        if r.states.len() < need_states || r.d_val.len() != r.d_addr.len() {
            return false;
        }
        let mut sum: u64 = 0;
        for &l in &r.seg_len {
            if l < 1 || self.k.map_or(false, |k| l as usize > k) {
                return false;
            }
            sum += l as u64;
        }
        if sum != r.n as u64 {
            return false;
        }
        if r.d_off[0] != 0 || r.d_off[s] < 0 || r.d_off[s] as usize != r.d_addr.len() {
            return false;
        }
        for i in 0..s {
            if !(r.d_off[i] <= r.d_off[i + 1]) {
                return false;
            }
        }
        true
    }

    /// Steps t0.. of the current segment on the canonical-integer fast path (`int_step`), as
    /// many as it handles; returns how many it ran.  Each one is exactly the generic loop's step
    /// with all its checks passing (C4, C6, and under rule C0-C7 the C1 compare with the
    /// proposal), so the generic loop continues from the returned step as if it had run them.
    fn fast_steps(&mut self, prog: &Prog, lane: &mut Lane, t0: usize, l: usize, prop: Option<(&[u32], usize)>) -> usize {
        if !(is_u32(lane.pc) && is_u32(lane.ax) && is_u32(lane.sp) && is_u32(lane.bp)) {
            return 0;
        }
        let (mut pc, mut ax, mut sp, mut bp) = (lane.pc as u32, lane.ax as u32, lane.sp as u32, lane.bp as u32);
        let n = prog.n as u32;
        let mut t = t0;
        let mut last_op = lane.op;
        let diff = diff_on();
        while t < l {
            if pc >= n {
                break;
            }
            let op = unsafe { *self.fast_ops.get_unchecked(pc as usize) };
            let imm = unsafe { *self.imm_u.get_unchecked(pc as usize) };
            let Some((r, w)) = int_step(|a| self.mem.pm.word(a), op, imm, pc, ax, sp, bp) else { break };
            if let Some((st, base)) = prop {
                let k = 4 * (base + t);
                if st.len() < k + 4 || r[0] != st[k] || r[1] != st[k + 1] || r[2] != st[k + 2] || r[3] != st[k + 3] {
                    break;
                }
            }
            if diff {
                let mut dl = Lane { pc: pc as f64, ax: ax as f64, sp: sp as f64, bp: bp as f64, halted: false, op: -1, alive: false };
                let mut dm = DiffMem { pm: &self.mem.pm, wrote: None, bad: false };
                dl.step_sel(prog, &mut dm);
                let ww = w.map(|(a, v, b)| (a as f64, if b { (v & 0xff) as f64 } else { v as f64 }, b));
                if !(dl.pc == r[0] as f64 && dl.ax == r[1] as f64 && dl.sp == r[2] as f64 && dl.bp == r[3] as f64 && dl.op == op && dl.alive && !dl.halted && !dm.bad && dm.wrote == ww) {
                    panic!("fast path != generic step at pc {pc} op {op}: fast {r:?} {w:?}, generic {:?} {:?}", (dl.pc, dl.ax, dl.sp, dl.bp, dl.halted), dm.wrote);
                }
            }
            if let Some((a, v, byte)) = w {
                if byte {
                    self.mem.set(a, v as u8);
                } else {
                    self.mem.set4(a, v);
                }
            }
            pc = r[0];
            ax = r[1];
            sp = r[2];
            bp = r[3];
            last_op = op;
            t += 1;
        }
        if t > t0 {
            *lane = Lane { pc: pc as f64, ax: ax as f64, sp: sp as f64, bp: bp as f64, halted: false, op: last_op, alive: true };
        }
        t - t0
    }

    pub fn verify(&mut self, r: &Round, round0: bool) -> Res {
        let mut res = Res { prefix: 0, n: r.n, why: None, io_steps: 0, halt_verified: false, stdout: Vec::new() };
        if !self.shape_ok(r) {
            res.why = Some(Why { check: "C7_shape".into(), seg: 0, step: 0 });
            return res;
        }
        if round0 {
            let b = self.boot_regs;
            let s = r.start;
            if s[0] != b[0] || s[1] != b[1] || s[2] != b[2] || s[3] != b[3] || r.ext0 != self.boot_ext() {
                res.why = Some(Why { check: "C0_boot".into(), seg: 0, step: 0 });
                return res;
            }
        }
        let prog = self.prog.clone();
        let n = prog.n as f64;
        let use_all = self.cells_all;
        let states = &r.states;
        let s_count = r.seg_len.len();
        let mut base = 0usize;
        for i in 0..s_count {
            let l = r.seg_len[i] as usize;
            let seed = if i == 0 {
                r.start
            } else {
                // C2: the previous segment's last proposed state (rule C1': its claimed end)
                let w = if self.rule_c1p { 4 * (i - 1) } else { 4 * (base - 1) };
                [states[w] as f64, states[w + 1] as f64, states[w + 2] as f64, states[w + 3] as f64]
            };
            let ext_seed: &str = if i == 0 { &r.ext0 } else { &r.seg_ext[i] };
            let ext_next: &str = if i < s_count - 1 { &r.seg_ext[i + 1] } else { &r.end_ext };
            let mut lane = Lane { pc: seed[0], ax: seed[1], sp: seed[2], bp: seed[3], halted: false, op: -1, alive: false };
            let t_seg = self.prof.as_ref().map(|_| std::time::Instant::now());
            self.mem.undo.clear();
            let mut io: Option<DoomIO> = None;
            let mut fail_t: Option<usize> = None;
            let mut why = "";
            let mut why_owned = String::new();
            let pf = prefetch_on();
            let fast = fast_on() && !use_all && crate::limb::machine() == 0 && !crate::macros::mx();
            let mut t = 0usize;
            while t < l {
                if fast && !lane.halted {
                    // the canonical-integer fast path runs every step it handles; it stops (with
                    // nothing written for that step) at the first one it does not, which the
                    // generic code below then runs and checks
                    let prop = if self.rule_c1p { None } else { Some((&states[..], base)) };
                    let tp = self.prof.as_ref().map(|_| std::time::Instant::now());
                    t += self.fast_steps(&prog, &mut lane, t, l, prop);
                    if let (Some(p), Some(tp)) = (self.prof.as_mut(), tp) {
                        p[0] += tp.elapsed().as_secs_f64();
                    }
                    if t >= l {
                        break;
                    }
                }
                if let Some(p) = self.prof.as_mut() {
                    p[4] += 1.0;
                }
                // performance hint only: pull the draft's proposals for a few steps ahead
                #[cfg(target_arch = "x86_64")]
                if pf && !self.rule_c1p {
                    unsafe {
                        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(states.as_ptr().wrapping_add(4 * (base + t) + 64) as *const i8);
                    }
                }
                let (ppc, pax, psp, pbp) = (lane.pc, lane.ax, lane.sp, lane.bp);
                let pre_halted = lane.halted;
                self.mem.bad = false;
                let mach = crate::limb::machine();
                if mach != 0 {
                    // LLMVM_MACHINE=fp32 | mixed (DOOM_REALTIME_2 §C)
                    lane.step_limb(&prog, &mut self.mem, mach == 2);
                } else if use_all {
                    lane.step_all(&prog, &mut self.mem);
                } else {
                    lane.step_sel(&prog, &mut self.mem);
                }
                let op = lane.op;
                let mut bad = self.mem.bad;
                if op >= 0 && is_io_op(op) && !pre_halted && lane.alive {
                    if io.is_none() {
                        match DoomIO::from_ext(self.files.clone(), ext_seed, self.log.interactive()) {
                            Ok(x) => io = Some(x),
                            Err(e) => {
                                fail_t = Some(t);
                                why_owned = format!("C4_io_error:{}", e.msg());
                                break;
                            }
                        }
                    }
                    let iox = io.as_mut().unwrap();
                    let ax = u32i(rhe(pax));
                    let imm = u32i(prog.imms[rhe(ppc) as usize]);
                    let sp = rhe(psp);
                    iox.bad = false;
                    match iox.dispatch(op, ax, imm, sp, &mut self.mem, &self.log) {
                        Ok(new_ax) => {
                            lane.ax = new_ax;
                            lane.sp = sp;
                            lane.pc = ppc + 1.0;
                            lane.bp = pbp;
                        }
                        Err(e) => {
                            fail_t = Some(t);
                            why_owned = format!("C4_io_error:{}", e.msg());
                            break;
                        }
                    }
                    if iox.bad {
                        bad = true;
                    }
                    res.io_steps += 1;
                }
                // ---- checks for step t ----
                let inr = ppc >= 0.0 && ppc < n && (ppc + 0.5).floor() == ppc;
                let c4 = inr && self.pc_ok[ppc as usize] == 1;
                let opc = if inr { prog.ops[ppc as usize] } else { -1 };
                let (pc, ax, sp, bp) = (lane.pc, lane.ax, lane.sp, lane.bp);
                let mut c6 = is_u32(pc) && is_u32(ax) && is_u32(sp) && is_u32(bp) && sp <= HI_OK && bp <= HI_OK;
                if opc >= 0 {
                    if opc < 64 && POP_OPS[opc as usize] && !dom(psp) {
                        c6 = false;
                    } else if (opc == 9 || opc == 10) && !dom(pax) {
                        c6 = false;
                    } else if opc == 8 && !(dom(pbp) && dom(pbp + 4.0)) {
                        c6 = false;
                    } else if crate::macros::mx() && (opc == 43 || opc == 45 || (66..=81).contains(&opc)) && !dom(u32i(pbp + 4.0 * prog.imms[ppc as usize])) {
                        // mx: the frame-local read mem[BP + 4 imm] (address mod 2^32, as the machine's CAM)
                        c6 = false;
                    }
                }
                if bad {
                    c6 = false;
                }
                // C1 (default rule): the lane's registers == the draft's proposal after every
                // step.  Rule C1' (opt-in): no per-step proposals; checked at the segment end.
                let c1 = self.rule_c1p || {
                    let w = 4 * (base + t);
                    pc == states[w] as f64 && ax == states[w + 1] as f64 && sp == states[w + 2] as f64 && bp == states[w + 3] as f64
                };
                if !(c1 && c4 && c6) {
                    fail_t = Some(t);
                    why = if !c4 {
                        "C4_lane_op"
                    } else if !c6 {
                        "C6_canonical"
                    } else {
                        "C1_step_regs"
                    };
                    break;
                }
                t += 1;
            }
            self.lane = lane;
            if self.rule_c1p && fail_t.is_none() {
                // C1': the lane's end registers == the segment's claimed end state
                let w = 4 * i;
                if !(lane.pc == states[w] as f64 && lane.ax == states[w + 1] as f64 && lane.sp == states[w + 2] as f64 && lane.bp == states[w + 3] as f64) {
                    fail_t = Some(l);
                    why = "C1p_end_regs";
                }
            }
            if let Some(ft) = fail_t {
                // rule C1': segment-granular, the failing segment is not accepted at all
                if !self.rule_c1p {
                    res.prefix += ft;
                }
                let check = if why_owned.is_empty() { why.to_string() } else { why_owned };
                res.why = Some(Why { check, seg: i, step: base + ft });
                return res;
            }
            // C5
            if r.halted && i == s_count - 1 {
                if !(lane.halted && lane.op == 38) {
                    if !self.rule_c1p {
                        res.prefix += l;
                    }
                    res.why = Some(Why { check: "C5_halt".into(), seg: i, step: base + l });
                    return res;
                }
                res.halt_verified = true;
            }
            // C3 memory
            let t_c3 = self.prof.as_ref().map(|_| std::time::Instant::now());
            if let (Some(p), Some(t0)) = (self.prof.as_mut(), t_seg) {
                p[1] += t0.elapsed().as_secs_f64();
                p[5] += self.mem.undo.len() as f64;
                p[6] += (r.d_off[i + 1] - r.d_off[i]) as f64;
            }
            self.gen = self.gen.wrapping_add(2);
            if self.gen >= stamp_reset_gen() {
                // every ~2k segments: all stamp tables back to zero (their pages are released,
                // so the tables' RSS is what the last ~2k segments touched, not 4 bytes for
                // every guest byte this verifier ever checked).  Stamps are only compared with
                // the current segment's g / g + 1, so zeroing between segments changes nothing.
                for t in self.stamps.iter_mut().flatten() {
                    crate::mem::release_table(t);
                }
                self.gen = 2;
            }
            let g = self.gen;
            let gs = g + 1;
            let mut c3 = true;
            let (lo, hi) = (r.d_off[i] as usize, r.d_off[i + 1] as usize);
            for k in lo..hi {
                let a = r.d_addr[k];
                if self.mem.pm.get_byte(a) != r.d_val[k] {
                    c3 = false;
                    break;
                }
                *self.stamp(a) = g;
            }
            if c3 {
                let un = self.mem.undo.len();
                for j in 0..un {
                    let e = self.mem.undo[j];
                    let a = (e >> 8) as u32;
                    let st = self.stamp(a);
                    let s = *st;
                    if s == g || s == gs {
                        continue;
                    }
                    *st = gs;
                    if self.mem.pm.get_byte(a) != e as u8 {
                        c3 = false;
                        break;
                    }
                }
            }
            // C3 external
            if let (Some(p), Some(t0)) = (self.prof.as_mut(), t_c3) {
                p[2] += t0.elapsed().as_secs_f64();
            }
            let (lane_out, lane_ext): (Vec<u8>, String) = match &io {
                Some(x) => (x.stdout.clone(), x.ext()),
                None => (Vec::new(), ext_seed.to_string()),
            };
            let c3x = lane_ext == ext_next && lane_out == r.outs[i];
            if !(c3 && c3x) {
                if !self.rule_c1p {
                    res.prefix += l;
                }
                res.why = Some(Why { check: if !c3 { "C3_seam_mem".into() } else { "C3_seam_io".into() }, seg: i, step: base + l });
                return res;
            }
            res.prefix += l;
            res.stdout.push(lane_out);
            base += l;
        }
        self.verified_steps += res.prefix as u64;
        res
    }
}
