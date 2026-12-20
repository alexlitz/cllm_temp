//! Checkpoint-parallel UNTRUSTED draft (native only).  *[draft -- AI-written, pending review]*
//!
//! The sequential draft (draft.rs, with or without the AOT library) records (pc, ax, sp, bp)
//! after every step, so one core has to produce every proposal.  Here the draft is split:
//!
//!  * the FAST PASS (one thread) runs the translated program through the compiled C
//!    "mirror" (aot/gen_mirror.py -> libmir_*.so) on the same flat memory, recording
//!    nothing per step.  Per round it emits a `Checkpoint`: the registers and seam state at
//!    the round start, the round's length, and the round's store set (word-deduplicated
//!    byte addresses + their values at the round end);
//!  * E EXPANDERS (threads) each keep their own copy of the draft memory.  Expander j owns
//!    the rounds r = j (mod E): it resumes the ordinary recording draft (draft.rs + AOT)
//!    from the round's checkpoint and produces the ordinary `Round` (per-step proposals,
//!    per-segment store sets, seam strings, stdout).  For every other round it applies the
//!    checkpoint's store set to its memory, so its memory is the draft memory at the start
//!    of each round it owns;
//!  * a reorder stage hands the Rounds to the trusted orchestrator in round order.
//!
//! None of this is trusted, and none of the verifier / orchestrator code changes: the
//! orchestrator receives the same `Round` messages as from the sequential draft and does
//! the same C2 chaining, delta composition and in-order acceptance (C0-C7).  A wrong
//! checkpoint can only make an expanded Round wrong, which the verifier rejects.
//!
//! On wasm32 (the browser build, src/wasm.rs) only FastPass / Expander / Checkpoint are used:
//! the threads, dlopen and affinity are native only, and the mirror is linked statically
//! (cargo feature `mirror_linked`, build_wasm_mirror.sh); the browser's orchestrator
//! (web/pipeline.js) plays the part of `spawn` with Web Workers.

use crate::draft::{to_int32, Delta, Draft};
use crate::fp64::Prog;
use crate::io::{is_io_op, DoomIO, Files, InputLog, IoErr, IoMem};
use crate::mem::FlatMem;
use crate::program::Img;
use crate::Round;
#[cfg(not(target_arch = "wasm32"))]
use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::ffi::{c_char, c_void, CString};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::mpsc::{channel, Receiver, Sender};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Mutex;
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

/// a clock that is inert on wasm32-unknown-unknown (Instant::now panics there)
#[cfg(target_arch = "wasm32")]
#[derive(Clone, Copy)]
struct Instant;
#[cfg(target_arch = "wasm32")]
impl Instant {
    fn now() -> Instant {
        Instant
    }
    fn elapsed(&self) -> std::time::Duration {
        std::time::Duration::ZERO
    }
}

#[repr(C)]
pub struct MS {
    pub pc: u32,
    pub ax: u32,
    pub sp: u32,
    pub bp: u32,
    pub mem: *mut u8,
    pub mem_len: u64,
    pub stamp: *mut u32,
    pub gen: u32,
    pub addrs: *mut u32,
    pub naddrs: u64,
    pub bud: i64,
    pub addr_cap: u64,
    pub out: *mut u8,
    pub nout: u64,
    pub out_cap: u64,
}
pub const MIR_NEAR: u32 = 0;
pub const MIR_SLOW: u32 = 1;
pub const MIR_NOENTRY: u32 = 3;
pub const MIR_OUTFULL: u32 = 4;
pub const MIR_ADDRFULL: u32 = 5;
/// the largest number of instructions in one mirror block (gen_mirror.py's chunk size)
const MAX_BLOCK: usize = 4096;

#[cfg(not(target_arch = "wasm32"))]
extern "C" {
    fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

#[derive(Clone, Copy)]
pub struct Mir {
    pub run: unsafe extern "C" fn(*mut MS) -> u32,
    pub n: u32,
    /// ABI 3 (gen_mirror.py --dirty): stores mark a dirty byte per 4 KiB page instead of a
    /// store set; checkpoints carry the dirty pages
    pub dirty: bool,
}
unsafe impl Send for Mir {}
#[cfg(feature = "mirror_linked")]
extern "C" {
    fn mir_run(s: *mut MS) -> u32;
    fn mir_n() -> u32;
    fn mir_abi() -> u32;
    fn mir_mx() -> u32;
}
impl Mir {
    /// the mirror linked into this module (browser build)
    #[cfg(feature = "mirror_linked")]
    pub fn linked() -> Result<Mir, String> {
        unsafe extern "C" fn run(s: *mut MS) -> u32 {
            mir_run(s)
        }
        let abi = unsafe { mir_abi() };
        if abi != 2 && abi != 3 {
            return Err("mirror ABI mismatch (rebuild with aot/gen_mirror.py)".into());
        }
        if (unsafe { mir_mx() } == 1) != crate::macros::mx() {
            return Err("linked mirror mx flag differs".into());
        }
        Ok(Mir { run, n: unsafe { mir_n() }, dirty: abi == 3 })
    }
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load(path: &str) -> Result<Mir, String> {
        unsafe {
            let c = CString::new(path).unwrap();
            let h = dlopen(c.as_ptr(), 2);
            if h.is_null() {
                return Err(format!("dlopen {path}: {:?}", std::ffi::CStr::from_ptr(dlerror())));
            }
            let r = dlsym(h, c"mir_run".as_ptr());
            let n = dlsym(h, c"mir_n".as_ptr());
            let abi = dlsym(h, c"mir_abi".as_ptr());
            if r.is_null() || n.is_null() || abi.is_null() {
                return Err("mirror symbols missing".into());
            }
            let abif: unsafe extern "C" fn() -> u32 = std::mem::transmute(abi);
            let abiv = abif();
            if abiv != 2 && abiv != 3 {
                return Err("mirror ABI mismatch (rebuild with aot/gen_mirror.py)".into());
            }
            let mxs = dlsym(h, c"mir_mx".as_ptr());
            let lib_mx = if mxs.is_null() { false } else { std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> u32>(mxs)() == 1 };
            if lib_mx != crate::macros::mx() {
                return Err(format!("mirror library mx={lib_mx} but LLMVM_MX={}", crate::macros::mx()));
            }
            let nf: unsafe extern "C" fn() -> u32 = std::mem::transmute(n);
            Ok(Mir { run: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut MS) -> u32>(r), n: nf(), dirty: abiv == 3 })
        }
    }
}

/// One round boundary of the fast pass (untrusted).
#[derive(Clone, Debug)]
pub struct Checkpoint {
    pub r: usize,
    pub n_seg: usize,
    pub k: usize,
    /// registers and seam state at the round start
    pub start: [u32; 4],
    pub halted0: bool,
    pub ext0: String,
    /// steps in the round, and the state after them
    pub n: u64,
    pub end: [u32; 4],
    pub halted: bool,
    pub need_input: Option<u32>,
    /// the round's store set (byte addresses, word-deduplicated) and the values at the end;
    /// in dirty-page mode only the bytes outside the flat array
    pub d_addr: Vec<u32>,
    pub d_val: Vec<u8>,
    /// dirty-page mode: (page index, the page's 4096 bytes at the round end)
    pub pages: Vec<(u32, Box<[u8]>)>,
    /// the round's stdout and the seam state at its end
    pub stdout: Vec<u8>,
    pub end_ext: String,
}

/// Rule C1' round of several segments: each checkpoint is one segment (run back to back
/// by the fast pass), so segment i claims checkpoint i's end state, seam state, stdout and
/// store set.  Untrusted.
pub fn c1p_round_from(cps: Vec<Checkpoint>) -> Round {
    let mut rd = Round { start: [cps[0].start[0] as f64, cps[0].start[1] as f64, cps[0].start[2] as f64, cps[0].start[3] as f64], ext0: cps[0].ext0.clone(), ..Default::default() };
    let total: usize = cps.iter().map(|c| c.d_addr.len() + 4096 * c.pages.len()).sum();
    rd.d_addr.reserve(total);
    rd.d_val.reserve(total);
    rd.states.reserve(4 * cps.len());
    rd.d_off.push(0);
    for cp in cps {
        rd.states.extend_from_slice(&cp.end);
        rd.seg_len.push(cp.n as i32);
        rd.seg_ext.push(cp.ext0);
        rd.outs.push(cp.stdout);
        for (pg, b) in &cp.pages {
            let o = (*pg as u32) << 12;
            for (j, &v) in b.iter().enumerate() {
                rd.d_addr.push(o + j as u32);
                rd.d_val.push(v);
            }
        }
        rd.d_addr.extend_from_slice(&cp.d_addr);
        rd.d_val.extend_from_slice(&cp.d_val);
        rd.d_off.push(rd.d_addr.len() as i32);
        rd.n += cp.n as usize;
        rd.end_ext = cp.end_ext;
        rd.halted = cp.halted;
        rd.need_input = cp.need_input;
    }
    rd
}

impl Checkpoint {
    /// The round as rule C1' (segment-granular; opt-in) takes it: one segment, the claimed
    /// end state instead of per-step proposals, the dirty pages (all their bytes) plus any
    /// out-of-flat bytes as the store-set claim.  Untrusted, like the checkpoint itself.
    pub fn to_c1p_round(&self) -> Round {
        let n = self.n as usize;
        let mut d_addr = Vec::with_capacity(self.d_addr.len() + 4096 * self.pages.len());
        let mut d_val = Vec::with_capacity(d_addr.capacity());
        for (pg, b) in &self.pages {
            let o = (*pg as u32) << 12;
            for (j, &v) in b.iter().enumerate() {
                d_addr.push(o + j as u32);
                d_val.push(v);
            }
        }
        d_addr.extend_from_slice(&self.d_addr);
        d_val.extend_from_slice(&self.d_val);
        let len = d_addr.len() as i32;
        Round {
            start: [self.start[0] as f64, self.start[1] as f64, self.start[2] as f64, self.start[3] as f64],
            ext0: self.ext0.clone(),
            states: self.end.to_vec(),
            seg_len: vec![n as i32],
            seg_ext: vec![self.ext0.clone()],
            outs: vec![self.stdout.clone()],
            d_addr,
            d_val,
            d_off: vec![0, len],
            end_ext: self.end_ext.clone(),
            halted: self.halted,
            need_input: self.need_input,
            n,
        }
    }
}

struct FpIoMem<'a> {
    mem: &'a mut FlatMem,
    delta: &'a mut Delta,
}
fn u32f(x: f64) -> u32 {
    let m = x - 4294967296.0 * (x / 4294967296.0).floor();
    if m.is_finite() {
        m as u32
    } else {
        0
    }
}
impl IoMem for FpIoMem<'_> {
    /// the draft's C-string read: a scan of the flat array when the whole window is inside it
    /// (load_word(a + i) is then the byte a + i), else the byte loop
    fn cstr(&mut self, a: f64, cap: usize, bad: &mut bool) -> Vec<u8> {
        if a >= 0.0 && a == a.trunc() && a < 4294967296.0 && (a as usize).saturating_add(cap) <= self.mem.flat.len() {
            let s = &self.mem.flat[a as usize..a as usize + cap];
            let n = s.iter().position(|&b| b == 0).unwrap_or(cap);
            return s[..n].to_vec();
        }
        crate::io::cstr_loop(self, a, cap, bad)
    }
    fn load_word(&mut self, a: f64, _bad: &mut bool) -> f64 {
        self.mem.word(u32f((a + 0.5).floor())) as f64
    }
    fn write_bytes(&mut self, a: f64, bytes: &[u8], _bad: &mut bool) {
        let a = u32f(a);
        for (i, &b) in bytes.iter().enumerate() {
            let x = a.wrapping_add(i as u32);
            self.mem.set_byte(x, b);
            self.delta.touch_byte(x);
        }
    }
    fn write_word(&mut self, a: f64, v: f64, _bad: &mut bool) {
        let a = u32f(a);
        let v = to_int32(v) as u32;
        for i in 0..4u32 {
            let x = a.wrapping_add(i);
            self.mem.set_byte(x, (v >> (8 * i)) as u8);
            self.delta.touch_byte(x);
        }
    }
}

/// The sequential fast pass: the mirror library + a one-step interpreter (draft.rs's
/// semantics) for the steps the C code does not execute.
pub struct FastPass {
    pub prog: Arc<Prog>,
    imm32: Vec<i32>,
    pub mem: FlatMem,
    pub pc: u32,
    pub ax: u32,
    pub sp: u32,
    pub bp: u32,
    pub halted: bool,
    pub io: DoomIO,
    pub log: InputLog,
    pub delta: Delta,
    pub mir: Option<Mir>,
    pub steps: u64,
    pub mir_steps: u64,
    pub slow_steps: u64,
    out: Vec<u8>,
    sdm: bool,
    /// dirty-page mode: one byte per 4 KiB page of the flat array
    dmap: Vec<u8>,
    /// seconds spent building checkpoints (scan + page copies / store-set values)
    pub ckpt_s: f64,
    pub ckpt_pages: u64,
    ext_cached: Option<String>,
    /// an I/O step or PUTCHAR bytes since `ext_cached` was computed (or the state was replaced)
    pub io_dirty: bool,
    /// end a round at the last block boundary that fits instead of interpreting the remainder
    /// (rounds may then be shorter than n_seg * k; used by the rule C1' drafts)
    pub block_aligned: bool,
}

enum One {
    /// a step was executed (and counted)
    Stepped,
    /// a HALT step was executed (counted); the draft stops
    HaltStep,
    /// the pc is out of range: the draft stops without a step
    PcOut,
    NeedInput(u32),
}

impl FastPass {
    pub fn new(prog: Arc<Prog>, img: &Img, files: Files, log: InputLog, mir: Option<Mir>) -> FastPass {
        // the same boot state as Draft::new
        let d = Draft::new(prog.clone(), img, files, log.clone());
        let Draft { mem, io, pc, ax, sp, bp, imm32, .. } = d;
        let fl = mem.flat.len();
        FastPass { prog, imm32, mem, pc, ax, sp, bp, halted: false, io, log, delta: Delta::new(fl), mir, steps: 0, mir_steps: 0, slow_steps: 0, out: vec![0u8; 1 << 16], sdm: crate::fp64::signed_divmod(), dmap: if mir.map_or(false, |m| m.dirty) { vec![0u8; (fl >> 12) + 2] } else { Vec::new() }, ckpt_s: 0.0, ckpt_pages: 0, ext_cached: None, io_dirty: true, block_aligned: false }
    }

    #[inline(always)]
    fn ww(mem: &mut FlatMem, delta: &mut Delta, a: u32, v: u32) {
        mem.set_word(a, v);
        delta.touch4(a);
    }

    /// one step, with draft.rs's semantics exactly (including I/O and halting)
    fn one(&mut self) -> Result<One, String> {
        let n = self.prog.n as u32;
        let (mut pc, mut ax, mut sp, mut bp) = (self.pc as i32, self.ax as i32, self.sp as i32, self.bp as i32);
        if (pc as u32) >= n {
            self.halted = true;
            return Ok(One::PcOut);
        }
        let op = self.prog.ops[pc as usize];
        let imm = self.imm32[pc as usize];
        let mem = &mut self.mem;
        let delta = &mut self.delta;
        macro_rules! rd {
            ($a:expr) => {
                mem.word(($a) as u32) as i32
            };
        }
        let mut npc = pc.wrapping_add(1);
        let mut halted = false;
        match op {
            0 => ax = bp.wrapping_add(imm.wrapping_shl(2)),
            1 => ax = imm,
            2 => npc = imm,
            3 => {
                sp = sp.wrapping_sub(4);
                Self::ww(mem, delta, sp as u32, pc.wrapping_add(1) as u32);
                npc = imm;
            }
            4 => {
                if ax == 0 {
                    npc = imm
                }
            }
            5 => {
                if ax != 0 {
                    npc = imm
                }
            }
            6 => {
                Self::ww(mem, delta, sp.wrapping_sub(4) as u32, bp as u32);
                bp = sp.wrapping_sub(4);
                sp = bp.wrapping_sub(imm.wrapping_shl(2));
            }
            7 => sp = sp.wrapping_add(imm.wrapping_shl(2)),
            8 => {
                let nb = rd!(bp);
                npc = rd!(bp.wrapping_add(4));
                sp = bp.wrapping_add(8).wrapping_add(imm.wrapping_shl(2));
                bp = nb;
            }
            9 => ax = rd!(ax),
            10 => {
                let b = rd!(ax) & 0xff;
                ax = if b >= 128 { b - 256 } else { b };
            }
            11 => {
                let d = rd!(sp);
                sp = sp.wrapping_add(4).wrapping_add(imm.wrapping_shl(2));
                Self::ww(mem, delta, d as u32, ax as u32);
            }
            12 => {
                let d = rd!(sp);
                sp = sp.wrapping_add(4).wrapping_add(imm.wrapping_shl(2));
                mem.set_byte(d as u32, (ax & 0xff) as u8);
                delta.touch_byte(d as u32);
            }
            13 => {
                sp = sp.wrapping_sub(4).wrapping_sub(imm.wrapping_shl(2));
                Self::ww(mem, delta, sp as u32, ax as u32);
            }
            // the mx machine (perf/doom-realtime-2 src/macros.rs; draft.rs semantics)
            42 => {
                sp = sp.wrapping_sub(12);
                Self::ww(mem, delta, sp as u32, pc.wrapping_add(1) as u32);
                npc = imm;
            }
            43 => ax = rd!(bp.wrapping_add(imm.wrapping_shl(2))),
            44 => Self::ww(mem, delta, bp.wrapping_add(imm.wrapping_shl(2)) as u32, ax as u32),
            45 => {
                ax = rd!(bp.wrapping_add(imm.wrapping_shl(2)));
                sp = sp.wrapping_sub(8);
                Self::ww(mem, delta, sp as u32, ax as u32);
            }
            46..=61 => {
                Self::ww(mem, delta, sp.wrapping_sub(8) as u32, ax as u32);
                ax = crate::draft::alu(op - 32, ax, imm, self.sdm)
            }
            62 => {
                ax = bp.wrapping_add(imm.wrapping_shl(2));
                sp = sp.wrapping_sub(8);
                Self::ww(mem, delta, sp as u32, ax as u32);
            }
            66..=81 => {
                let x = rd!(bp.wrapping_add(imm.wrapping_shl(2)));
                Self::ww(mem, delta, sp.wrapping_sub(8) as u32, ax as u32);
                ax = crate::draft::alu(op - 52, ax, x, self.sdm)
            }
            83 | 84 => {
                let a = bp.wrapping_add(imm.wrapping_shl(2));
                ax = if op == 83 { rd!(a).wrapping_add(1) } else { rd!(a).wrapping_sub(1) };
                Self::ww(mem, delta, a as u32, ax as u32);
            }
            85 => {
                let d = rd!(sp);
                sp = sp.wrapping_add(8);
                Self::ww(mem, delta, d as u32, ax as u32);
                npc = imm;
            }
            86 => {
                let b = rd!(rd!(sp).wrapping_add(ax)) & 0xff;
                ax = if b >= 128 { b - 256 } else { b };
                sp = sp.wrapping_add(8);
            }
            87 => {
                let b = rd!(ax.wrapping_add(rd!(bp.wrapping_add(imm.wrapping_shl(2))))) & 0xff;
                ax = if b >= 128 { b - 256 } else { b };
            }
            88..=111 => {
                let k = (imm as u32 >> 20) as i32;
                let k = if k >= 2048 { k - 4096 } else { k };
                let x = if op < 100 { rd!(bp.wrapping_add(k.wrapping_shl(2))) } else { k };
                let r = op - if op < 100 { 88 } else { 100 };
                ax = crate::draft::alu(17 + r / 2, ax, x, self.sdm);
                let take = if r % 2 == 0 { ax == 0 } else { ax != 0 };
                if take {
                    npc = imm & 0xfffff;
                }
            }
            14..=29 => {
                ax = crate::draft::alu(op, rd!(sp), ax, self.sdm);
                sp = sp.wrapping_add(4).wrapping_add(imm.wrapping_shl(2));
            }
            38 => halted = true,
            _ => {
                if is_io_op(op) {
                    self.io_dirty = true;
                    let mut im = FpIoMem { mem, delta };
                    match self.io.dispatch(op, ax as u32 as f64, imm as u32 as f64, sp as u32 as f64, &mut im, &self.log) {
                        Ok(r) => ax = to_int32(r),
                        Err(IoErr::InputPending(fr)) => return Ok(One::NeedInput(fr)),
                        Err(e) => return Err(format!("fast pass I/O error at PC {pc}: {}", e.msg())),
                    }
                } else if op >= 40 {
                    npc = 0;
                    sp = 0;
                    bp = 0;
                    ax = 0;
                }
            }
        }
        pc = npc;
        self.pc = pc as u32;
        self.ax = ax as u32;
        self.sp = sp as u32;
        self.bp = bp as u32;
        self.slow_steps += 1;
        if halted {
            self.halted = true;
            return Ok(One::HaltStep);
        }
        Ok(One::Stepped)
    }

    fn flush_out(&mut self, nout: usize) -> Result<(), String> {
        if nout > 0 {
            self.io_dirty = true;
        }
        for i in 0..nout {
            let b = self.out[i];
            self.io.putchar_byte(b).map_err(|e| format!("fast pass PUTCHAR: {}", e.msg()))?;
        }
        Ok(())
    }

    /// Advance one round of (up to) n_seg x k steps, exactly as Draft::run_round would
    /// (fewer at halt / input wait / max_steps).
    pub fn run_round(&mut self, r: usize, n_seg: usize, k: usize, max_steps: u64) -> Result<Checkpoint, String> {
        let limit = ((n_seg * k) as u64).min(max_steps);
        let start = [self.pc, self.ax, self.sp, self.bp];
        let halted0 = self.halted;
        // the seam string, cached while no I/O step and no PUTCHAR byte changed the I/O state
        let ext0 = match (&self.ext_cached, self.io_dirty) {
            (Some(e), false) => e.clone(),
            _ => self.io.ext(),
        };
        self.delta.new_segment();
        self.delta.addrs.clear();
        self.io.stdout.clear();
        let mut t = 0u64;
        let mut need_input = None;
        // halted at the start: the draft makes an empty round
        while t < limit && !self.halted && need_input.is_none() {
            if let Some(mir) = self.mir {
                self.delta.addrs.reserve(8 * MAX_BLOCK + (1 << 16));
                let cap = self.delta.addrs.capacity();
                let mut st = MS {
                    pc: self.pc,
                    ax: self.ax,
                    sp: self.sp,
                    bp: self.bp,
                    mem: self.mem.flat.as_mut_ptr(),
                    mem_len: self.mem.flat.len() as u64,
                    stamp: if mir.dirty { self.dmap.as_mut_ptr() as *mut u32 } else { self.delta.stamp.as_mut_ptr() },
                    gen: self.delta.gen,
                    addrs: self.delta.addrs.as_mut_ptr(),
                    naddrs: self.delta.addrs.len() as u64,
                    bud: (limit - t) as i64,
                    addr_cap: (cap - 8 * MAX_BLOCK - 64) as u64,
                    out: self.out.as_mut_ptr(),
                    nout: 0,
                    out_cap: self.out.len() as u64,
                };
                let rc = unsafe { (mir.run)(&mut st) };
                unsafe { self.delta.addrs.set_len(st.naddrs as usize) };
                let done = (limit - t) - st.bud as u64;
                t += done;
                self.mir_steps += done;
                self.pc = st.pc;
                self.ax = st.ax;
                self.sp = st.sp;
                self.bp = st.bp;
                self.flush_out(st.nout as usize)?;
                match rc {
                    MIR_ADDRFULL | MIR_OUTFULL => continue,
                    MIR_NEAR if self.block_aligned && t > 0 => {
                        // end the round at this block boundary (a shorter round; the shape
                        // allows any length <= K): no step-by-step remainder
                        break;
                    }
                    MIR_NEAR => {
                        // finish the round step by step (fewer steps than one block)
                        while t < limit {
                            match self.one()? {
                                One::Stepped => t += 1,
                                One::HaltStep => {
                                    t += 1;
                                    break;
                                }
                                One::PcOut => break,
                                One::NeedInput(f) => {
                                    need_input = Some(f);
                                    break;
                                }
                            }
                        }
                        continue;
                    }
                    _ => {} // MIR_SLOW / MIR_NOENTRY: one interpreted step
                }
            }
            if t >= limit {
                break;
            }
            match self.one()? {
                One::Stepped | One::HaltStep => t += 1,
                One::PcOut => {}
                One::NeedInput(f) => need_input = Some(f),
            }
        }
        self.steps += t;
        let tc = Instant::now();
        // copy out (exact size) and keep the buffer: a fresh 400 KB reservation per round costs
        // an mmap/munmap pair once the rounds are freed on other threads
        let mut d_addr = self.delta.addrs.clone();
        self.delta.addrs.clear();
        let mut pages = Vec::new();
        if !self.dmap.is_empty() {
            // the Rust-side steps (I/O, slow paths) kept a byte store set: fold its in-flat
            // addresses into the dirty map, keep the rest as bytes
            let fl = self.mem.flat.len() as u32;
            for &a in &d_addr {
                if a < fl {
                    self.dmap[(a >> 12) as usize] = 1;
                }
            }
            d_addr.retain(|&a| a >= fl);
            let flat_len = self.mem.flat.len();
            let dm = &mut self.dmap;
            let mut i = 0usize;
            while i + 8 <= dm.len() {
                let w = u64::from_le_bytes(dm[i..i + 8].try_into().unwrap());
                if w != 0 {
                    for b in 0..8 {
                        if dm[i + b] != 0 {
                            dm[i + b] = 0;
                            let o = (i + b) << 12;
                            if o < flat_len {
                                let e = (o + 4096).min(flat_len);
                                pages.push(((i + b) as u32, self.mem.flat[o..e].to_vec().into_boxed_slice()));
                            }
                        }
                    }
                }
                i += 8;
            }
            while i < dm.len() {
                if dm[i] != 0 {
                    dm[i] = 0;
                    let o = i << 12;
                    if o < flat_len {
                        let e = (o + 4096).min(flat_len);
                        pages.push((i as u32, self.mem.flat[o..e].to_vec().into_boxed_slice()));
                    }
                }
                i += 1;
            }
            self.ckpt_pages += pages.len() as u64;
        }
        let d_val: Vec<u8> = d_addr.iter().map(|&a| self.mem.get_byte(a)).collect();
        self.ckpt_s += tc.elapsed().as_secs_f64();
        let stdout = std::mem::take(&mut self.io.stdout);
        let end_ext = if self.io_dirty || self.ext_cached.is_none() { self.io.ext() } else { ext0.clone() };
        self.ext_cached = Some(end_ext.clone());
        self.io_dirty = false;
        Ok(Checkpoint { r, n_seg, k, start, halted0, ext0, n: t, end: [self.pc, self.ax, self.sp, self.bp], halted: self.halted, need_input, d_addr, d_val, pages, stdout, end_ext })
    }
}

/// An expander: the ordinary recording draft (draft.rs, + AOT) over its own copy of the draft
/// memory, resumed from checkpoints.
pub struct Expander {
    pub d: Draft,
    pub interactive: bool,
    pub check: bool,
    /// write the per-step proposals into a buffer that stays in this core's cache, then copy
    /// them out with non-temporal stores (a recycled buffer was last read by a verifier on
    /// another core: writing it in place costs a cross-core ownership transfer per line)
    pub local_states: bool,
    local: Vec<u32>,
}
impl Expander {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new(prog: Arc<Prog>, img: &Img, files: Files, log: InputLog, aot: Option<crate::aot::Aot>) -> Expander {
        let interactive = log.interactive();
        let mut d = Draft::new(prog, img, files, log);
        d.aot = aot;
        Expander { d, interactive, check: true, local_states: false, local: Vec::new() }
    }
    /// the browser's expander: the recording interpreter draft (no AOT library on wasm32)
    #[cfg(target_arch = "wasm32")]
    pub fn new(prog: Arc<Prog>, img: &Img, files: Files, log: InputLog) -> Expander {
        let interactive = log.interactive();
        let d = Draft::new(prog, img, files, log);
        Expander { d, interactive, check: true, local_states: false, local: Vec::new() }
    }
    /// a round this expander does not own: its store set, applied to the memory
    pub fn apply(&mut self, cp: &Checkpoint) {
        for (i, &a) in cp.d_addr.iter().enumerate() {
            self.d.mem.set_byte(a, cp.d_val[i]);
        }
        for (pg, bytes) in &cp.pages {
            let o = (*pg as usize) << 12;
            self.d.mem.flat[o..o + bytes.len()].copy_from_slice(bytes);
        }
    }
    /// a round it owns: resume the recording draft at the checkpoint and run the same steps
    pub fn expand(&mut self, cp: &Checkpoint) -> Result<Round, String> {
        let d = &mut self.d;
        d.pc = cp.start[0];
        d.ax = cp.start[1];
        d.sp = cp.start[2];
        d.bp = cp.start[3];
        d.halted = cp.halted0;
        d.io = DoomIO::from_ext(d.io.files.clone(), &cp.ext0, self.interactive).map_err(|e| format!("expander seam state: {}", e.msg()))?;
        d.invalidate_ext_cache();
        let mut out_buf: Option<Vec<u32>> = None;
        if self.local_states {
            out_buf = Some(d.pool.pop().unwrap_or_default());
            d.pool.push(std::mem::take(&mut self.local));
        }
        let mut rd = d.run_round(cp.n_seg, cp.k, cp.n)?;
        if let Some(mut ob) = out_buf {
            let n = rd.states.len();
            ob.clear();
            ob.reserve(n);
            unsafe {
                nt_copy(rd.states.as_ptr(), ob.as_mut_ptr(), n);
                ob.set_len(n);
            }
            self.local = std::mem::replace(&mut rd.states, ob);
        }
        // a round that ends at an input wait: the expander stops at the same step count
        // (before the READ); the wait itself is the fast pass's
        if rd.need_input.is_none() {
            rd.need_input = cp.need_input;
        }
        // (untrusted self-consistency of the draft; the verifier decides)
        if self.check && (rd.n as u64 != cp.n || [d.pc, d.ax, d.sp, d.bp] != cp.end || rd.halted != cp.halted || rd.need_input != cp.need_input) {
            return Err(format!("expander != fast pass at round {}: n {} vs {}, end {:?} vs {:?}", cp.r, rd.n, cp.n, [d.pc, d.ax, d.sp, d.bp], cp.end));
        }
        Ok(rd)
    }
}

/// copy n u32 with non-temporal (streaming) stores where possible
unsafe fn nt_copy(src: *const u32, dst: *mut u32, n: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_sfence, _mm_stream_si128};
        let mut i = 0usize;
        // align dst to 16 bytes
        while i < n && (dst.add(i) as usize) & 15 != 0 {
            *dst.add(i) = *src.add(i);
            i += 1;
        }
        while i + 4 <= n {
            let v = _mm_loadu_si128(src.add(i) as *const __m128i);
            _mm_stream_si128(dst.add(i) as *mut __m128i, v);
            i += 4;
        }
        while i < n {
            *dst.add(i) = *src.add(i);
            i += 1;
        }
        _mm_sfence();
    }
    #[cfg(not(target_arch = "x86_64"))]
    std::ptr::copy_nonoverlapping(src, dst, n);
}

#[cfg(not(target_arch = "wasm32"))]
/// Messages of the parallel draft to its consumer, in round order.
pub enum ParMsg {
    /// the expanded round, the fast pass's busy seconds for it, the expander's seconds
    Round(Round, f64, f64),
    /// keys mode: the fast pass waits for input batch k (sent as soon as it happens, not in
    /// round order)
    NeedInput(u32),
    /// keys mode: the draft rolled back to the boundary before the READ of batch k (first
    /// round r); it discarded `discarded` rounds it had produced; it now waits for
    /// DraftCtl::Restore with the boundary memory values at `addrs` (every address the fast
    /// pass wrote since the boundary)
    RolledBack { k: u32, r: usize, discarded: usize, addrs: Vec<u32> },
    End(Option<String>),
}

#[cfg(not(target_arch = "wasm32"))]
/// keys mode: control messages to the parallel draft (untrusted side)
pub enum DraftCtl {
    /// input batch k; `spec`: a speculative batch that may later be replaced (the draft keeps
    /// a snapshot of its state at the boundary)
    Input(u32, Vec<u8>, bool),
    /// the speculative batch k was committed unchanged: drop its snapshot
    Confirm(u32),
    /// batch k is `bytes`, not the speculated one: roll back to the boundary
    Rollback(u32, Vec<u8>),
    /// boundary memory values for the addresses of ParMsg::RolledBack
    Restore(Arc<Vec<(u32, u8)>>),
}

#[cfg(not(target_arch = "wasm32"))]
pub struct ParCfg {
    pub expanders: usize,
    pub max_steps: u64,
    pub pin_fast: Option<usize>,
    pub expander_cpus: Vec<usize>,
    /// verify that each expanded round's composed store set == the checkpoint's (untrusted
    /// self-check of the draft; off in timed runs)
    pub self_check: bool,
    /// keys mode: committed input batches (k, bytes); the fast pass waits at a READ whose
    /// batch is not yet committed and forwards each batch to the expanders
    pub inputs: Option<Receiver<DraftCtl>>,
    /// negative controls inside the untrusted draft (the checkpoint lies; the verifier must
    /// reject): "ckreg@R" (round R's checkpoint start SP ^= 0x100), "ckmem@R" (every value of
    /// round R's checkpoint store set ^= 1, as the other expanders apply it)
    pub ckpt_tamper: Option<(String, usize)>,
    /// the draft's own consistency check (expanded round end == checkpoint end); off for the
    /// negative controls, so that an inconsistent round reaches the verifier
    pub expander_check: bool,
    /// recycled per-step proposal buffers (handed back by the verifiers): fresh 4 MB buffers
    /// cost page faults in every expansion
    pub pool: Option<Arc<Mutex<Vec<Vec<u32>>>>>,
    /// see Expander::local_states
    pub local_states: bool,
    /// the expanders' seam-state string cache (draft.rs ext_cache; invalidated at every resume)
    pub ext_cache: bool,
}

#[derive(Default, Debug, Clone)]
pub struct ParStats {
    pub fast_busy_s: f64,
    pub fast_steps: u64,
    pub fast_mir_steps: u64,
    pub fast_slow_steps: u64,
    pub expand_busy_s: f64,
    pub apply_busy_s: f64,
    pub rounds: u64,
}

#[cfg(not(target_arch = "wasm32"))]
extern "C" {
    fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
}
#[cfg(not(target_arch = "wasm32"))]
pub fn set_affinity(cpus: &[usize]) -> bool {
    let mut m = [0u64; 16];
    for &c in cpus {
        m[c / 64] |= 1u64 << (c % 64);
    }
    unsafe { sched_setaffinity(0, std::mem::size_of_val(&m), m.as_ptr()) == 0 }
}

#[cfg(not(target_arch = "wasm32"))]
enum ExMsg {
    Own(Arc<Checkpoint>, u64),
    Other(Arc<Checkpoint>, u64),
    Input(u32, Vec<u8>),
    /// boundary memory values; batch k (replaced); batches > k forgotten
    Restore(Arc<Vec<(u32, u8)>>, u32),
}
#[cfg(not(target_arch = "wasm32"))]
enum RoMsg {
    Need(u32),
    /// the fast pass finished round r (busy seconds; last round?) or failed at round r
    Fast(usize, Result<(f64, bool), String>),
    /// an expander finished round r in draft epoch e (expander seconds)
    Expanded(usize, u64, Result<(Round, f64), String>),
    Rollback { k: u32, r: usize, epoch: u64, discarded: usize, addrs: Vec<u32> },
}

#[cfg(not(target_arch = "wasm32"))]
struct Snap {
    r: usize,
    regs: [u32; 4],
    halted: bool,
    io: DoomIO,
    done: u64,
}

#[cfg(not(target_arch = "wasm32"))]
/// Spawn the checkpoint-parallel draft.  `tokens`: one per round (flow control, as the
/// sequential draft thread); `shape`: (segments, K) of the next round.
#[allow(clippy::too_many_arguments)]
pub fn spawn(
    prog: Arc<Prog>,
    img_bytes: Arc<Vec<u8>>,
    files: Files,
    log: InputLog,
    mir: Option<Mir>,
    aot: Option<crate::aot::Aot>,
    cfg: ParCfg,
    tokens: Receiver<()>,
    mut shape: Box<dyn FnMut() -> (usize, usize) + Send>,
    stats: Arc<Mutex<ParStats>>,
) -> Receiver<ParMsg> {
    let e = cfg.expanders.max(1);
    let (out_tx, out_rx) = channel::<ParMsg>();
    let (ro_tx, ro_rx) = channel::<RoMsg>();
    let mut ex_tx: Vec<Sender<ExMsg>> = Vec::new();
    // rollbacks (new epoch, first discarded round), recorded by the fast pass before it tells
    // anyone: an expander skips a queued round of the discarded branch (its memory is then
    // restored at every address the fast pass wrote since the boundary anyway)
    let rbs_shared: Arc<Mutex<Vec<(u64, usize)>>> = Arc::new(Mutex::new(Vec::new()));
    for _j in 0..e {
        let rbs_x = rbs_shared.clone();
        let stale = move |r: usize, ep: u64| rbs_x.lock().unwrap().iter().any(|&(e2, b2)| e2 > ep && r >= b2);
        let (tx, rx) = channel::<ExMsg>();
        ex_tx.push(tx);
        let (prog, files, log, img_b) = (prog.clone(), files.clone(), log.clone(), img_bytes.clone());
        let ro = ro_tx.clone();
        let cpus = cfg.expander_cpus.clone();
        let stats = stats.clone();
        let self_check = cfg.self_check;
        let xcheck = cfg.expander_check;
        let pool = cfg.pool.clone();
        let local_states = cfg.local_states;
        let ext_cache = cfg.ext_cache;
        std::thread::spawn(move || {
            if !cpus.is_empty() {
                set_affinity(&cpus);
            }
            let img = crate::program::load_c4img(&img_b).unwrap();
            let mut x = Expander::new(prog, &img, files, log, aot);
            x.check = xcheck;
            x.local_states = local_states;
            x.d.ext_cache = ext_cache;
            drop(img);
            let mut dd = if self_check { Some(crate::pipeline::Dedup::new()) } else { None };
            while let Ok(m) = rx.recv() {
                match m {
                    ExMsg::Input(k, b) => {
                        if let InputLog::Keys(m) = &mut x.d.log {
                            m.insert(k, b);
                        }
                    }
                    ExMsg::Restore(vals, kb) => {
                        for &(a, v) in vals.iter() {
                            x.d.mem.set_byte(a, v);
                        }
                        if let InputLog::Keys(m) = &mut x.d.log {
                            m.retain(|&k2, _| k2 <= kb);
                        }
                    }
                    ExMsg::Other(cp, ep) => {
                        if stale(cp.r, ep) {
                            continue;
                        }
                        let t0 = Instant::now();
                        x.apply(&cp);
                        stats.lock().unwrap().apply_busy_s += t0.elapsed().as_secs_f64();
                    }
                    ExMsg::Own(cp, epoch) => {
                        if stale(cp.r, epoch) {
                            continue;
                        }
                        let t0 = Instant::now();
                        if x.d.pool.is_empty() {
                            if let Some(b) = pool.as_ref().and_then(|p| p.lock().unwrap().pop()) {
                                x.d.pool.push(b);
                            }
                        }
                        let mut r = x.expand(&cp);
                        if let (Ok(rd), true) = (&r, self_check && mir.map_or(false, |m| m.dirty)) {
                            // dirty-page mode: every page the expansion wrote is a checkpoint
                            // page, and the expander's pages == the checkpoint's
                            let set: std::collections::HashSet<u32> = cp.pages.iter().map(|p| p.0).collect();
                            let fl = x.d.mem.flat.len() as u32;
                            let bad_page = rd.d_addr.iter().find(|&&a| a < fl && !set.contains(&(a >> 12)));
                            let bad_bytes = cp.pages.iter().find(|(pg, b)| { let o = (*pg as usize) << 12; &x.d.mem.flat[o..o + b.len()] != &b[..] });
                            if bad_page.is_some() || bad_bytes.is_some() {
                                r = Err(format!("self-check: round {} dirty pages differ (unlisted write {:?}, page {:?})", cp.r, bad_page, bad_bytes.map(|p| p.0)));
                            }
                        } else if let (Ok(rd), Some(dd)) = (&r, dd.as_mut()) {
                            let a = dd.compose(&rd.d_addr, &rd.d_val);
                            let b = dd.compose(&cp.d_addr, &cp.d_val);
                            let mut pa: Vec<(u32, u8)> = a.0.into_iter().zip(a.1).collect();
                            let mut pb: Vec<(u32, u8)> = b.0.into_iter().zip(b.1).collect();
                            pa.sort_unstable();
                            pb.sort_unstable();
                            if pa != pb {
                                r = Err(format!("self-check: round {} store set: expanded {} entries vs checkpoint {}", cp.r, pa.len(), pb.len()));
                            }
                        }
                        let dt = t0.elapsed().as_secs_f64();
                        stats.lock().unwrap().expand_busy_s += dt;
                        if ro.send(RoMsg::Expanded(cp.r, epoch, r.map(|rd| (rd, dt)))).is_err() {
                            return;
                        }
                    }
                }
            }
        });
    }
    // fast pass
    {
        let ro = ro_tx.clone();
        let (prog, files, log, img_b) = (prog.clone(), files.clone(), log.clone(), img_bytes.clone());
        let stats = stats.clone();
        let max_steps = cfg.max_steps;
        let pin = cfg.pin_fast;
        let inputs = cfg.inputs;
        let ckt = cfg.ckpt_tamper.clone();
        let rbs_fp = rbs_shared.clone();
        std::thread::spawn(move || {
            if let Some(c) = pin {
                set_affinity(&[c]);
            }
            let img = crate::program::load_c4img(&img_b).unwrap();
            let mut fp = FastPass::new(prog, &img, files, log, mir);
            drop(img);
            let mut done = 0u64;
            let mut r = 0usize;
            let mut have_token = false;
            let mut sh = (0usize, 0usize);
            let mut epoch = 0u64;
            let mut snaps: BTreeMap<u32, Snap> = BTreeMap::new();
            let mut hist: std::collections::VecDeque<(usize, Arc<Checkpoint>)> = std::collections::VecDeque::new();
            // one control message; Err(()) = stop.  Ok(true) = state rolled back.
            macro_rules! handle {
                ($m:expr) => {{
                    let mut rolled = false;
                    match $m {
                        DraftCtl::Input(kb, b, spec) => {
                            for tx in &ex_tx {
                                let _ = tx.send(ExMsg::Input(kb, b.clone()));
                            }
                            if let InputLog::Keys(m) = &mut fp.log {
                                m.insert(kb, b);
                            }
                            if spec {
                                snaps.insert(kb, Snap { r, regs: [fp.pc, fp.ax, fp.sp, fp.bp], halted: fp.halted, io: fp.io.clone(), done });
                            }
                        }
                        DraftCtl::Confirm(kb) => {
                            snaps.remove(&kb);
                            let lo = snaps.values().map(|s| s.r).min();
                            while let Some((hr, _)) = hist.front() {
                                if lo.map_or(true, |lo| *hr < lo) {
                                    hist.pop_front();
                                } else {
                                    break;
                                }
                            }
                        }
                        DraftCtl::Rollback(kb, b) => {
                            let Some(sn) = snaps.remove(&kb) else { return };
                            let mut addrs: Vec<u32> = hist.iter().filter(|(hr, _)| *hr >= sn.r).flat_map(|(_, c)| c.d_addr.iter().copied()).collect();
                            addrs.sort_unstable();
                            addrs.dedup();
                            epoch += 1;
                            rbs_fp.lock().unwrap().push((epoch, sn.r));
                            let discarded = r - sn.r;
                            if ro.send(RoMsg::Rollback { k: kb, r: sn.r, epoch, discarded, addrs }).is_err() {
                                return;
                            }
                            // wait for the boundary values
                            let vals = loop {
                                match inputs.as_ref().unwrap().recv() {
                                    Ok(DraftCtl::Restore(v)) => break v,
                                    Ok(_) => {}
                                    Err(_) => return,
                                }
                            };
                            for &(a, v) in vals.iter() {
                                fp.mem.set_byte(a, v);
                            }
                            [fp.pc, fp.ax, fp.sp, fp.bp] = sn.regs;
                            fp.halted = sn.halted;
                            fp.io = sn.io;
                            fp.io_dirty = true;
                            if let InputLog::Keys(m) = &mut fp.log {
                                m.insert(kb, b.clone());
                                m.retain(|&k2, _| k2 <= kb);
                            }
                            snaps.retain(|&k2, _| k2 < kb);
                            hist.retain(|(hr, _)| *hr < sn.r);
                            r = sn.r;
                            done = sn.done;
                            for tx in &ex_tx {
                                let _ = tx.send(ExMsg::Restore(vals.clone(), kb));
                                let _ = tx.send(ExMsg::Input(kb, b.clone()));
                            }
                            rolled = true;
                        }
                        DraftCtl::Restore(_) => {}
                    }
                    rolled
                }};
            }
            loop {
                if !have_token {
                    loop {
                        match tokens.recv_timeout(std::time::Duration::from_millis(1)) {
                            Ok(()) => break,
                            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                            Err(_) => return,
                        }
                        if let Some(ctl) = inputs.as_ref() {
                            while let Ok(m) = ctl.try_recv() {
                                handle!(m);
                            }
                        }
                    }
                    sh = shape();
                }
                have_token = false;
                if let Some(ctl) = inputs.as_ref() {
                    while let Ok(m) = ctl.try_recv() {
                        handle!(m);
                    }
                }
                let (ns, k) = sh;
                let t0 = Instant::now();
                match fp.run_round(r, ns, k, max_steps - done) {
                    Ok(cp) if cp.n == 0 && cp.need_input.is_some() && inputs.is_some() => {
                        // keys mode: wait for the batch (or a rollback), then retry
                        let want = cp.need_input.unwrap();
                        if ro.send(RoMsg::Need(want)).is_err() {
                            return;
                        }
                        loop {
                            let Ok(m) = inputs.as_ref().unwrap().recv() else { return };
                            let rolled = handle!(m);
                            let have = matches!(&fp.log, InputLog::Keys(m) if m.contains_key(&want));
                            if rolled || have {
                                break;
                            }
                        }
                        have_token = true;
                        continue;
                    }
                    Ok(cp) => {
                        let dt = t0.elapsed().as_secs_f64();
                        {
                            let mut s = stats.lock().unwrap();
                            s.fast_busy_s += dt;
                            s.fast_steps = fp.steps;
                            s.fast_mir_steps = fp.mir_steps;
                            s.fast_slow_steps = fp.slow_steps;
                            s.rounds += 1;
                        }
                        done += cp.n;
                        let mut cp = cp;
                        if let Some((kind, tr)) = &ckt {
                            if *tr == r {
                                match kind.as_str() {
                                    "ckreg" => cp.start[2] ^= 0x100,
                                    "ckmem" => cp.d_val.iter_mut().for_each(|v| *v ^= 1),
                                    _ => {}
                                }
                            }
                        }
                        let end = (cp.n == 0 && cp.need_input.is_none()) || cp.halted || done >= max_steps || (cp.need_input.is_some() && inputs.is_none());
                        let cp = Arc::new(cp);
                        if !snaps.is_empty() {
                            hist.push_back((r, cp.clone()));
                        }
                        let owner = r % ex_tx.len();
                        for (j, tx) in ex_tx.iter().enumerate() {
                            let m = if j == owner { ExMsg::Own(cp.clone(), epoch) } else { ExMsg::Other(cp.clone(), epoch) };
                            if tx.send(m).is_err() {
                                return;
                            }
                        }
                        if ro.send(RoMsg::Fast(r, Ok((dt, end)))).is_err() {
                            return;
                        }
                        r += 1;
                        if end {
                            return;
                        }
                    }
                    Err(e) => {
                        let _ = ro.send(RoMsg::Fast(r, Err(e)));
                        return;
                    }
                }
            }
        });
    }
    drop(ro_tx);
    // reorder stage: expanded rounds in round order; the end / an error after the last good round
    std::thread::spawn(move || {
        let mut pend: BTreeMap<usize, Result<(Round, f64), String>> = BTreeMap::new();
        let mut fast_dt: BTreeMap<usize, f64> = BTreeMap::new();
        let mut next = 0usize;
        let mut end_at: Option<(usize, Option<String>)> = None;
        // rollbacks (epoch, first discarded round): a result of epoch e for round r is stale
        // if a later-epoch rollback discarded r
        let mut rbs: Vec<(u64, usize)> = Vec::new();
        loop {
            while let Some(x) = pend.remove(&next) {
                match x {
                    Ok((rd, edt)) => {
                        let fdt = fast_dt.remove(&next).unwrap_or(0.0);
                        if out_tx.send(ParMsg::Round(rd, fdt, edt)).is_err() {
                            return;
                        }
                    }
                    Err(e) => {
                        let _ = out_tx.send(ParMsg::End(Some(e)));
                        return;
                    }
                }
                next += 1;
            }
            if let Some((n_end, e)) = &end_at {
                if next >= *n_end {
                    let _ = out_tx.send(ParMsg::End(e.clone()));
                    return;
                }
            }
            match ro_rx.recv() {
                Ok(RoMsg::Need(k)) => {
                    if out_tx.send(ParMsg::NeedInput(k)).is_err() {
                        return;
                    }
                }
                Ok(RoMsg::Rollback { k, r, epoch, discarded, addrs }) => {
                    rbs.push((epoch, r));
                    pend.retain(|&r2, _| r2 < r);
                    fast_dt.retain(|&r2, _| r2 < r);
                    next = next.min(r);
                    if out_tx.send(ParMsg::RolledBack { k, r, discarded, addrs }).is_err() {
                        return;
                    }
                }
                Ok(RoMsg::Expanded(r, e, x)) => {
                    let stale = rbs.iter().any(|&(e2, r2)| e2 > e && r >= r2);
                    if !stale {
                        pend.insert(r, x);
                    }
                }
                Ok(RoMsg::Fast(r, Ok((dt, end)))) => {
                    fast_dt.insert(r, dt);
                    if end {
                        end_at = Some((r + 1, None));
                    }
                }
                Ok(RoMsg::Fast(r, Err(e))) => end_at = Some((r, Some(e))),
                Err(_) => {
                    let _ = out_tx.send(ParMsg::End(Some("parallel draft stopped".into())));
                    return;
                }
            }
        }
    });
    out_rx
}
