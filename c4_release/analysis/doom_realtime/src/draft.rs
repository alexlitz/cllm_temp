//! The UNTRUSTED draft: a plain integer interpreter of the translated Doom stream in the
//! machine's ISA semantics, over plain bytes; port of web/draft.js.  Nothing it produces is
//! trusted -- the verifier recomputes every step with the llmvm-fp64 step.
//! *[draft -- AI-written, pending review]*

use crate::fp64::Prog;
use crate::io::{boot_ext, is_io_op, DoomIO, Files, InputLog, IoErr, IoMem};
use crate::mem::{FlatMem, PagedMem};
use crate::program::Img;
use crate::Round;

/// JS ToInt32
#[inline(always)]
pub fn to_int32(x: f64) -> i32 {
    if !x.is_finite() {
        return 0;
    }
    let t = x.trunc();
    let m = t - 4294967296.0 * (t / 4294967296.0).floor();
    (m as u64 as u32) as i32
}
#[inline(always)]
fn u32f(x: f64) -> u32 {
    // draft.js u32(): (x >>> 0) === x ? x : x - 2^32 floor(x / 2^32); then used as an index (ToUint32)
    let m = x - 4294967296.0 * (x / 4294967296.0).floor();
    if m.is_finite() {
        m as u32
    } else {
        0
    }
}

/// The draft's per-segment store set D_i, deduplicated at 4-byte-word granularity: the
/// first store touching a word in a segment records all 4 byte addresses of that word (the
/// values are read at the segment end).  Recording an address the segment did not change
/// is harmless (its value is the base value; C3 accepts it).  Untrusted, like all of the
/// draft.
pub struct Delta {
    pub addrs: Vec<u32>,
    pub(crate) stamp: &'static mut [u32],
    pub(crate) gen: u32,
}
impl Delta {
    pub fn new(flat_len: usize) -> Delta {
        let n = flat_len / 4 + 1;
        let p = crate::mem::zeroed_region(4 * n) as *mut u32;
        Delta { addrs: Vec::with_capacity(1 << 16), stamp: unsafe { std::slice::from_raw_parts_mut(p, n) }, gen: 1 }
    }
    #[inline(always)]
    pub fn new_segment(&mut self) {
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.stamp.iter_mut().for_each(|x| *x = 0);
            self.gen = 1;
        }
    }
    #[inline(always)]
    fn mark(&mut self, w: usize) -> bool {
        match self.stamp.get_mut(w) {
            Some(s) => {
                if *s != self.gen {
                    *s = self.gen;
                    let a = (w as u32) << 2;
                    self.addrs.extend_from_slice(&[a, a + 1, a + 2, a + 3]);
                }
                true
            }
            None => false,
        }
    }
    #[inline(always)]
    pub fn touch_byte(&mut self, a: u32) {
        if !self.mark((a >> 2) as usize) {
            self.addrs.push(a);
        }
    }
    #[inline(always)]
    pub fn touch4(&mut self, a: u32) {
        let w = (a >> 2) as usize;
        if a <= 0xffff_fffc && w + 1 < self.stamp.len() {
            self.mark(w);
            if a & 3 != 0 {
                self.mark(w + 1);
            }
        } else {
            for i in 0..4u32 {
                self.touch_byte(a.wrapping_add(i));
            }
        }
    }
}

/// The machine ALU on int32 words: v op a (v = the left operand: the popped stack word, or
/// AX for the mx OPI/OPL forms).
#[inline(always)]
pub fn alu(op: i32, v: i32, ax: i32, sdm: bool) -> i32 {
    match op {
        14 => v | ax,
        15 => v ^ ax,
        16 => v & ax,
        17 => (v == ax) as i32,
        18 => (v != ax) as i32,
        19 => (v < ax) as i32,
        20 => (v > ax) as i32,
        21 => (v <= ax) as i32,
        22 => (v >= ax) as i32,
        23 => if (ax as u32) >= 32 { 0 } else { v.wrapping_shl(ax as u32) },
        24 => if (ax as u32) >= 32 { v >> 31 } else { v >> (ax as u32) },
        25 => v.wrapping_add(ax),
        26 => v.wrapping_sub(ax),
        27 => v.wrapping_mul(ax),
        28 => {
            if ax == 0 { 0 } else if sdm { v.wrapping_div(ax) } else { ((v as u32) / (ax as u32)) as i32 }
        }
        _ => {
            if ax == 0 { 0 } else if sdm { v.wrapping_rem(ax) } else { ((v as u32) % (ax as u32)) as i32 }
        }
    }
}

/// Diagnostic: which loads read a STALE word -- a word below SP that was popped (SP moved
/// above it) and not written since.  Such a read sees whatever an earlier push left there,
/// so a fusion that drops or moves pushes can change it.
pub struct DeadTrack {
    bits: Vec<u64>,
    pub hits: std::collections::HashMap<(u32, i64), u64>,
}
impl DeadTrack {
    pub fn new(words: usize) -> DeadTrack {
        DeadTrack { bits: vec![0; words / 64 + 1], hits: Default::default() }
    }
    #[inline]
    fn get(&self, w: u32) -> bool {
        self.bits.get((w >> 6) as usize).map(|b| b >> (w & 63) & 1 == 1).unwrap_or(false)
    }
    #[inline]
    fn set(&mut self, w: u32, v: bool) {
        if let Some(b) = self.bits.get_mut((w >> 6) as usize) {
            if v { *b |= 1 << (w & 63) } else { *b &= !(1 << (w & 63)) }
        }
    }
    fn live4(&mut self, a: u32) {
        self.set(a >> 2, false);
        self.set(a.wrapping_add(3) >> 2, false);
    }
    fn read4(&mut self, pc: u32, bp: u32, a: u32) {
        if self.get(a >> 2) || self.get(a.wrapping_add(3) >> 2) {
            *self.hits.entry((pc, a as i64 - bp as i64)).or_insert(0) += 1;
        }
    }
    /// one executed step: pre-state (pc, ax, sp, bp), post sp, the SI/SC target address
    #[allow(clippy::too_many_arguments)]
    pub fn step(&mut self, op: i32, imm: i32, pc: u32, ax: u32, sp: u32, bp: u32, nsp: u32, d: u32) {
        let lk = bp.wrapping_add((imm as u32).wrapping_shl(2));
        match op {
            8 => { self.read4(pc, bp, bp); self.read4(pc, bp, bp.wrapping_add(4)); }
            9 | 10 => self.read4(pc, bp, ax),
            43 | 45 | 66..=81 => self.read4(pc, bp, lk),
            _ => {}
        }
        // pops: everything between the old and the new SP is now stale
        if nsp > sp && nsp - sp < (1 << 24) {
            let mut a = sp & !3;
            while a < nsp {
                self.set(a >> 2, true);
                a += 4;
            }
        }
        match op {
            3 | 13 | 42 | 45 | 62 => self.live4(nsp),
            6 => self.live4(sp.wrapping_sub(4)),
            11 | 12 => self.live4(d),
            44 => self.live4(lk),
            46..=61 | 66..=81 => self.live4(sp.wrapping_sub(8)),
            _ => {}
        }
    }
}

pub struct Draft {
    pub prog: std::sync::Arc<Prog>,
    pub imm32: Vec<i32>,
    pub mem: FlatMem,
    pub pc: u32,
    pub ax: u32,
    pub sp: u32,
    pub bp: u32,
    pub halted: bool,
    pub io: DoomIO,
    pub log: InputLog,
    pub delta: Delta,
    pub steps: u64,
    /// optional AOT-compiled fast path for the same program (native only)
    #[cfg(not(target_arch = "wasm32"))]
    pub aot: Option<crate::aot::Aot>,
    pub aot_steps: u64,
    /// states buffers handed back by verifiers (reused: fresh 4 MB buffers cost page faults)
    pub pool: Vec<Vec<u32>>,
    /// optional profile (seconds): [AOT calls, seam-state strings, delta values, states alloc]
    pub prof: Option<[f64; 4]>,
    /// reuse the previous segment's seam-state string when no I/O op ran since (untrusted
    /// draft-side caching; the verifier checks every string as before)
    pub ext_cache: bool,
    /// optional diagnostic: stale-stack read tracker (interpreter path only)
    pub dead: Option<DeadTrack>,
    last_ext: Option<String>,
    io_gen: u64,
    last_ext_gen: u64,
}

struct DraftIoMem<'a> {
    mem: &'a mut FlatMem,
    delta: &'a mut Delta,
}
impl IoMem for DraftIoMem<'_> {
    fn load_word(&mut self, a: f64, _bad: &mut bool) -> f64 {
        // Math.round (half up) then u32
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

impl Draft {
    pub fn new(prog: std::sync::Arc<Prog>, img: &Img, files: Files, log: InputLog) -> Draft {
        let fl = (img.mem_size as usize).max(img.stack_top as usize) + 8;
        let mut mem = FlatMem::new(fl);
        mem.write_bytes_raw(img.data_base, &img.data);
        let io = DoomIO::from_ext(files, &boot_ext(&log), log.interactive()).expect("boot ext");
        let imm32 = prog.imms.iter().map(|&x| to_int32(x)).collect();
        Draft { prog, imm32, mem, pc: 0, ax: 0, sp: img.stack_top, bp: img.stack_top, halted: false, io, log, delta: Delta::new(fl), steps: 0, #[cfg(not(target_arch = "wasm32"))] aot: None, aot_steps: 0, pool: Vec::new(), prof: None, ext_cache: false, dead: None, last_ext: None, io_gen: 1, last_ext_gen: 0 }
    }
    /// a draft resumed from an arbitrary state (for adversarial tests)
    pub fn with_state(prog: std::sync::Arc<Prog>, mem: PagedMem, regs: [u32; 4], io: DoomIO, log: InputLog) -> Draft {
        let imm32 = prog.imms.iter().map(|&x| to_int32(x)).collect();
        let mem = FlatMem::from_paged(&mem, 1 << 29);
        Draft { prog, imm32, mem, pc: regs[0], ax: regs[1], sp: regs[2], bp: regs[3], halted: false, io, log, delta: Delta::new(1 << 29), steps: 0, #[cfg(not(target_arch = "wasm32"))] aot: None, aot_steps: 0, pool: Vec::new(), prof: None, ext_cache: false, dead: None, last_ext: None, io_gen: 1, last_ext_gen: 0 }
    }

    /// forget the cached seam-state string (after the I/O state was replaced from outside,
    /// e.g. a checkpoint-parallel expander resuming at a checkpoint)
    pub fn invalidate_ext_cache(&mut self) {
        self.last_ext = None;
        self.io_gen += 1;
    }

    #[inline(always)]
    fn ww(mem: &mut FlatMem, delta: &mut Delta, a: u32, v: u32) {
        mem.set_word(a, v);
        delta.touch4(a);
    }

    /// Advance up to n_seg segments of k steps (fewer at halt / input wait / max_steps).
    pub fn run_round(&mut self, n_seg: usize, k: usize, max_steps: u64) -> Result<Round, String> {
        let prog = self.prog.clone();
        let ops = &prog.ops;
        let n = prog.n as u32;
        let imm32 = &self.imm32;
        let limit = ((n_seg * k) as u64).min(max_steps) as usize;
        // (not zero-filled: every entry 0..4t is written before it is read; truncated to 4t)
        // (profiling only: Instant::now panics on wasm32-unknown-unknown)
        let tp = self.prof.map(|_| std::time::Instant::now());
        let mut states: Vec<u32> = self.pool.pop().unwrap_or_default();
        states.clear();
        states.reserve(4 * limit);
        #[allow(clippy::uninit_vec)]
        unsafe {
            states.set_len(4 * limit)
        };
        let mut seg_len = Vec::new();
        let mut seg_ext = Vec::new();
        let mut outs = Vec::new();
        let mut d_off = vec![0i32];
        self.delta.addrs.clear();
        let start = [self.pc as f64, self.ax as f64, self.sp as f64, self.bp as f64];
        let mut t = 0usize;
        let mut need_input: Option<u32> = None;
        let (mut pc, mut ax, mut sp, mut bp) = (self.pc as i32, self.ax as i32, self.sp as i32, self.bp as i32);
        let mut halted = self.halted;
        let sdm = crate::fp64::signed_divmod();
        let mut d_val: Vec<u8> = Vec::new();
        if let (Some(p), Some(tp)) = (self.prof.as_mut(), tp) {
            p[3] += tp.elapsed().as_secs_f64();
        }
        while t < limit && !halted && need_input.is_none() {
            let te = self.prof.map(|_| std::time::Instant::now());
            if self.ext_cache && self.last_ext_gen == self.io_gen {
                seg_ext.push(self.last_ext.clone().unwrap());
            } else {
                let e = self.io.ext();
                if self.ext_cache {
                    self.last_ext = Some(e.clone());
                    self.last_ext_gen = self.io_gen;
                }
                seg_ext.push(e);
            }
            if let (Some(p), Some(te)) = (self.prof.as_mut(), te) {
                p[1] += te.elapsed().as_secs_f64();
            }
            self.delta.new_segment();
            self.io.stdout.clear();
            let t_end = (t + k).min(limit);
            let t0 = t;
            {
                let mem = &mut self.mem;
                let delta = &mut self.delta;
                macro_rules! rd {
                    ($a:expr) => {
                        mem.word(($a) as u32) as i32
                    };
                }
                while t < t_end {
                    #[cfg(not(target_arch = "wasm32"))]
                    if let Some(aot) = self.aot {
                        // run the compiled draft until the budget or a step it does not handle
                        delta.addrs.reserve(8 * (t_end - t) + 16);
                        let mut st = crate::aot::St {
                            pc: pc as u32,
                            ax: ax as u32,
                            sp: sp as u32,
                            bp: bp as u32,
                            mem: mem.flat.as_mut_ptr(),
                            mem_len: mem.flat.len() as u64,
                            stamp: delta.stamp.as_mut_ptr(),
                            gen: delta.gen,
                            addrs: delta.addrs.as_mut_ptr(),
                            naddrs: delta.addrs.len() as u64,
                            states: states.as_mut_ptr(),
                            t: t as u64,
                            t_end: t_end as u64,
                        };
                        let ta = self.prof.map(|_| std::time::Instant::now());
                        let r = unsafe { (aot.run)(&mut st) };
                        if let (Some(p), Some(ta)) = (self.prof.as_mut(), ta) {
                            p[0] += ta.elapsed().as_secs_f64();
                        }
                        unsafe { delta.addrs.set_len(st.naddrs as usize) };
                        self.aot_steps += st.t - t as u64;
                        pc = st.pc as i32;
                        ax = st.ax as i32;
                        sp = st.sp as i32;
                        bp = st.bp as i32;
                        t = st.t as usize;
                        if r == crate::aot::AOT_BUDGET || t >= t_end {
                            break;
                        }
                    }
                    if (pc as u32) >= n {
                        halted = true;
                        break;
                    }
                    let pcu = pc as usize;
                    let op = unsafe { *ops.get_unchecked(pcu) };
                    let imm = unsafe { *imm32.get_unchecked(pcu) };
                    let mut npc = pc.wrapping_add(1);
                    let pre = if self.dead.is_some() { Some((ax, sp, bp, if op == 11 || op == 12 { rd!(sp) } else { 0 })) } else { None };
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
                        14..=29 => {
                            ax = alu(op, rd!(sp), ax, sdm);
                            sp = sp.wrapping_add(4).wrapping_add(imm.wrapping_shl(2));
                        }
                        42 => {
                            // JSRP (mx)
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
                            ax = alu(op - 32, ax, imm, sdm)
                        }
                        62 => {
                            ax = bp.wrapping_add(imm.wrapping_shl(2));
                            sp = sp.wrapping_sub(8);
                            Self::ww(mem, delta, sp as u32, ax as u32);
                        }
                        83 | 84 => {
                            // mx2 INCL / DECL (measurement only)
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
                            let r = (op - if op < 100 { 88 } else { 100 }) as i32;
                            ax = alu(17 + r / 2, ax, x, sdm);
                            let take = if r % 2 == 0 { ax == 0 } else { ax != 0 };
                            if take {
                                npc = imm & 0xfffff;
                            }
                        }
                        66..=81 => {
                            let x = rd!(bp.wrapping_add(imm.wrapping_shl(2)));
                            Self::ww(mem, delta, sp.wrapping_sub(8) as u32, ax as u32);
                            ax = alu(op - 52, ax, x, sdm)
                        }
                        38 => halted = true,
                        _ => {
                            if is_io_op(op) {
                                self.io_gen += 1;
                                let mut im = DraftIoMem { mem, delta };
                                match self.io.dispatch(op, ax as u32 as f64, imm as u32 as f64, sp as u32 as f64, &mut im, &self.log) {
                                    Ok(r) => ax = to_int32(r),
                                    Err(IoErr::InputPending(fr)) => {
                                        need_input = Some(fr);
                                    }
                                    Err(e) => return Err(format!("draft I/O error at PC {pc}: {}", e.msg())),
                                }
                                if need_input.is_some() {
                                    break;
                                }
                            } else if op >= 40 {
                                npc = 0;
                                sp = 0;
                                bp = 0;
                                ax = 0;
                            }
                        }
                    }
                    if let (Some(dt), Some((ax0, sp0, bp0, d0))) = (self.dead.as_mut(), pre) {
                        dt.step(op, imm, pc as u32, ax0 as u32, sp0 as u32, bp0 as u32, sp as u32, d0 as u32);
                    }
                    pc = npc;
                    let s = 4 * t;
                    unsafe {
                        *states.get_unchecked_mut(s) = pc as u32;
                        *states.get_unchecked_mut(s + 1) = ax as u32;
                        *states.get_unchecked_mut(s + 2) = sp as u32;
                        *states.get_unchecked_mut(s + 3) = bp as u32;
                    }
                    t += 1;
                    if halted {
                        break;
                    }
                }
            }
            let l = t - t0;
            if l == 0 {
                seg_ext.pop();
                break;
            }
            seg_len.push(l as i32);
            outs.push(std::mem::take(&mut self.io.stdout));
            let td = self.prof.map(|_| std::time::Instant::now());
            let lo = *d_off.last().unwrap() as usize;
            d_off.push(self.delta.addrs.len() as i32);
            for &a in &self.delta.addrs[lo..] {
                d_val.push(self.mem.get_byte(a));
            }
            if let (Some(p), Some(td)) = (self.prof.as_mut(), td) {
                p[2] += td.elapsed().as_secs_f64();
            }
        }
        self.pc = pc as u32;
        self.ax = ax as u32;
        self.sp = sp as u32;
        self.bp = bp as u32;
        self.halted = halted;
        self.steps += t as u64;
        states.truncate(4 * t);
        let ext0 = if !seg_ext.is_empty() { seg_ext[0].clone() } else { self.io.ext() };
        Ok(Round {
            start,
            ext0,
            states,
            seg_len,
            seg_ext,
            outs,
            d_addr: std::mem::take(&mut self.delta.addrs),
            d_val,
            d_off,
            end_ext: self.io.ext(),
            halted,
            need_input,
            n: t,
        })
    }
}

