//! GPU verifier: the llmvm-fp64 step + the per-segment checks of the sound rule on CUDA
//! lanes (gpu/gpu_verify.cu, loaded with dlopen), and the TRUSTED host side that decides
//! every verdict.  Native only.  *[draft -- AI-written, pending review]*
//!
//! One batch = whole rounds (all of their segments), one CUDA lane per segment.  Lane i reads
//! memory as base (+) D_0 (+) ... (+) D_{i-1}: the base is the GPU copy of memory before the
//! batch, and the D_j are the CLAIMED (untrusted) deltas of the batch's earlier segments.  This
//! is exactly what the CPU pipeline does (the other verifier threads apply claimed deltas
//! before checking later rounds); a claim is only relied on once its own segment is checked,
//! and the host accepts segments strictly in order, stopping at the first failure.
//!
//! Per segment the GPU computes every step with the fp64 step and checks C1, C4, C6 and the C3
//! memory equality; it records PUTCHAR bytes.  The host, in order, for every segment:
//!   - C7 shape and C0 boot (before launch), C2 seeds (the lanes are seeded from the proposals);
//!   - replays the lane's PUTCHAR bytes through the same DoomIO rules as the CPU verifier
//!     (`DoomIO::putchar_byte`) and checks C3 I/O (stdout bytes and seam state) and C5;
//!   - runs the UNCHANGED CPU verifier on every segment the GPU returned as NEED_HOST (any I/O op
//!     other than PUTCHAR, an address outside the flat array, own-write table overflow);
//!   - applies an accepted segment's delta to its own memory (the CPU verifier's memory, which
//!     the NEED_HOST segments run against).

use crate::io::DoomIO;
use crate::verifier::{Res, Verifier, Why};
use crate::Round;
use std::ffi::{c_char, c_void, CString};
use std::sync::Arc;
use std::time::Instant;

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct LaneIn {
    pub seed: [f64; 4],
    pub st_off: u64,
    pub len: u32,
    pub d_lo: u32,
    pub d_hi: u32,
    pub pad: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct LaneOut {
    pub status: i32,
    pub fail_t: u32,
    pub nput: u32,
    pub put_off: u32,
    pub last_op: i32,
    pub halted: i32,
}
pub const ST_OK: i32 = 0;
pub const ST_C1: i32 = 1;
pub const ST_C4: i32 = 2;
pub const ST_C6: i32 = 3;
pub const ST_C3MEM: i32 = 4;
pub const ST_HOST: i32 = 5;

extern "C" {
    fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

type FInfo = unsafe extern "C" fn(*mut c_char, i32) -> i32;
type FMemFree = unsafe extern "C" fn(*mut u64, *mut u64) -> i32;
type FSetDev = unsafe extern "C" fn(i32) -> i32;
type FBattery = unsafe extern "C" fn(*const f64, *const f64, *mut f64, i32, i32) -> i32;
type FDivmod = unsafe extern "C" fn(*const f64, *const f64, *mut f64, *mut f64, i32) -> i32;
type FInit = unsafe extern "C" fn(*const i32, *const f64, *const u8, i32, *const u8, u64, i32, u64, u32, i32, u32, u32) -> i32;
type FReadBase = unsafe extern "C" fn(u64, u64, *mut u8) -> i32;
type FSlot = unsafe extern "C" fn(i32) -> i32;
type FStage = unsafe extern "C" fn(i32, i32, u64, *const c_void, u64) -> i32;
type FLaunch = unsafe extern "C" fn(i32, i32, u64, u32, i32, i32) -> i32;
type FWait = unsafe extern "C" fn(i32, *mut c_void, i32, *mut u32, *mut u8, *mut u32, *mut f32) -> i32;
type FCalib = unsafe extern "C" fn(*mut f64, *mut f64, *mut f64) -> i32;
type FShutdown = unsafe extern "C" fn() -> i32;
type FReg = unsafe extern "C" fn(*mut c_void, u64) -> i32;

#[derive(Clone, Copy)]
pub struct Lib {
    pub info: FInfo,
    pub mem_free: FMemFree,
    pub set_device: FSetDev,
    pub battery: FBattery,
    pub divmod: FDivmod,
    pub init: FInit,
    pub read_base: FReadBase,
    pub slot_begin: FSlot,
    pub stage: FStage,
    pub slot_copied: FSlot,
    pub launch: FLaunch,
    pub wait: FWait,
    pub host_register: FReg,
    pub calib: FCalib,
    pub shutdown: FShutdown,
    /// rule C1' (segment-granular; opt-in) switch of the kernel (absent in older libraries)
    pub set_c1p: Option<FSetDev>,
    /// syscall argument spacing of the kernel's PUTCHAR (absent in older libraries: 8 only)
    pub set_slot: Option<unsafe extern "C" fn(f64) -> i32>,
}
unsafe impl Send for Lib {}

impl Lib {
    pub fn load(path: &str) -> Result<Lib, String> {
        unsafe {
            let c = CString::new(path).unwrap();
            let h = dlopen(c.as_ptr(), 2);
            if h.is_null() {
                return Err(format!("dlopen {path}: {:?}", std::ffi::CStr::from_ptr(dlerror())));
            }
            let sym = |n: &str| -> Result<*mut c_void, String> {
                let cn = CString::new(n).unwrap();
                let p = dlsym(h, cn.as_ptr());
                if p.is_null() {
                    Err(format!("missing symbol {n}"))
                } else {
                    Ok(p)
                }
            };
            Ok(Lib {
                info: std::mem::transmute::<*mut c_void, FInfo>(sym("gv_device_info")?),
                mem_free: std::mem::transmute::<*mut c_void, FMemFree>(sym("gv_mem_free")?),
                set_device: std::mem::transmute::<*mut c_void, FSetDev>(sym("gv_set_device")?),
                battery: std::mem::transmute::<*mut c_void, FBattery>(sym("gv_battery")?),
                divmod: std::mem::transmute::<*mut c_void, FDivmod>(sym("gv_divmod")?),
                init: std::mem::transmute::<*mut c_void, FInit>(sym("gv_init")?),
                read_base: std::mem::transmute::<*mut c_void, FReadBase>(sym("gv_read_base")?),
                slot_begin: std::mem::transmute::<*mut c_void, FSlot>(sym("gv_slot_begin")?),
                stage: std::mem::transmute::<*mut c_void, FStage>(sym("gv_stage")?),
                slot_copied: std::mem::transmute::<*mut c_void, FSlot>(sym("gv_slot_copied")?),
                launch: std::mem::transmute::<*mut c_void, FLaunch>(sym("gv_launch")?),
                wait: std::mem::transmute::<*mut c_void, FWait>(sym("gv_wait")?),
                host_register: std::mem::transmute::<*mut c_void, FReg>(sym("gv_host_register")?),
                calib: std::mem::transmute::<*mut c_void, FCalib>(sym("gv_calib")?),
                shutdown: std::mem::transmute::<*mut c_void, FShutdown>(sym("gv_shutdown")?),
                set_c1p: sym("gv_set_c1p").ok().map(|p| std::mem::transmute::<*mut c_void, FSetDev>(p)),
                set_slot: sym("gv_set_slot").ok().map(|p| std::mem::transmute::<*mut c_void, unsafe extern "C" fn(f64) -> i32>(p)),
            })
        }
    }
    /// (fp64 GFLOP/s achieved, dependent-load latency ns, random-load G/s) on this shared GPU
    pub fn calib(&self) -> (f64, f64, f64) {
        let (mut a, mut b, mut c) = (0.0, 0.0, 0.0);
        unsafe { (self.calib)(&mut a, &mut b, &mut c) };
        (a, b, c)
    }
    /// debug counters of a GV_COUNT build (steps, overlay view calls, bsearch iters, own-table probes, overlay hash probes)
    pub fn counts(&self, path: &str) -> Option<[u64; 8]> {
        unsafe {
            let c = CString::new(path).unwrap();
            let h = dlopen(c.as_ptr(), 2);
            let p = dlsym(h, c"gv_counts".as_ptr());
            if p.is_null() { return None; }
            let f: unsafe extern "C" fn(*mut u64) -> i32 = std::mem::transmute(p);
            let mut o = [0u64; 8];
            if f(o.as_mut_ptr()) == 0 { Some(o) } else { None }
        }
    }
    pub fn device_info(&self) -> String {
        let mut b = vec![0u8; 512];
        unsafe { (self.info)(b.as_mut_ptr() as *mut c_char, 512) };
        let n = b.iter().position(|&c| c == 0).unwrap_or(0);
        String::from_utf8_lossy(&b[..n]).to_string()
    }
}

/// free memory (MiB) per GPU from nvidia-smi (does not create a CUDA context)
pub fn nvidia_smi_free_mib() -> Vec<(i32, u64, u64)> {
    let o = std::process::Command::new("nvidia-smi").args(["--query-gpu=index,memory.free,utilization.gpu", "--format=csv,noheader,nounits"]).output();
    let mut v = Vec::new();
    if let Ok(o) = o {
        for l in String::from_utf8_lossy(&o.stdout).lines() {
            let f: Vec<&str> = l.split(',').map(|x| x.trim()).collect();
            if f.len() >= 3 {
                if let (Ok(i), Ok(m), Ok(u)) = (f[0].parse(), f[1].parse(), f[2].parse()) {
                    v.push((i, m, u));
                }
            }
        }
    }
    v
}

/// wait (up to max_wait_s) for a GPU with >= need_mib free; returns its index
pub fn wait_for_gpu(need_mib: u64, max_wait_s: f64, prefer: Option<i32>) -> Option<i32> {
    let t0 = Instant::now();
    loop {
        let v = nvidia_smi_free_mib();
        let mut best: Option<(i32, u64)> = None;
        for &(i, m, _u) in &v {
            if prefer.is_some_and(|p| p != i) {
                continue;
            }
            if m >= need_mib && best.is_none_or(|b| m > b.1) {
                best = Some((i, m));
            }
        }
        if let Some((i, _)) = best {
            return Some(i);
        }
        if t0.elapsed().as_secs_f64() > max_wait_s {
            return None;
        }
        eprintln!("waiting for a GPU with {need_mib} MiB free: {v:?}");
        std::thread::sleep(std::time::Duration::from_secs(20));
    }
}

#[derive(Clone, Copy, Debug)]
pub struct GpuCfg {
    pub max_lanes: usize,
    pub max_steps: usize,
    pub max_d: usize,
    pub tbits: i32,
    pub tcap: u32,
    pub put_cap: u32,
    pub block: i32,
    /// lane step evaluation: 0 = step_conv (default), 1 = step_all, 2 = step_sel
    pub cells: i32,
}

struct Pending {
    slot: usize,
    rounds: Vec<(usize, Arc<Round>, bool)>,
    lanes: Vec<LaneIn>,
    _d_addr: Vec<u32>,
    _d_val: Vec<u8>,
    nsteps: usize,
    pre_rej: Option<(usize, Res)>,
    t_submit: Instant,
}

#[derive(Default, Clone, Debug)]
pub struct GpuStats {
    pub batches: u64,
    pub lanes: u64,
    pub gpu_steps: u64,
    pub host_segs: u64,
    pub host_steps: u64,
    pub gpu_ms: f64,
    pub stage_s: f64,
    pub wait_s: f64,
    pub host_check_s: f64,
    pub host_status: [u64; 8],
}

pub struct GpuVerifier {
    pub lib: Lib,
    pub host: Verifier,
    pub cfg: GpuCfg,
    pending: std::collections::VecDeque<Pending>,
    next_slot: usize,
    pub stats: GpuStats,
    /// rounds whose batch has been decided (the caller may recycle their buffers)
    pub done_rounds: Vec<Arc<Round>>,
    lout: Vec<LaneOut>,
    put_t: Vec<u32>,
    put_b: Vec<u8>,
}

fn rej(res: &mut Res, check: &str, seg: usize, step: usize) {
    res.why = Some(Why { check: check.to_string(), seg, step });
}

impl GpuVerifier {
    /// `host` is a fresh CPU verifier (its memory is the boot image: C0's state); the GPU base
    /// is uploaded from it.
    /// as new_once, retrying for up to `wait_s` while the shared GPU's memory is taken
    pub fn new(lib: Lib, host: Verifier, cfg: GpuCfg) -> Result<GpuVerifier, String> {
        Self::new_retry(lib, host, cfg, 600.0)
    }
    pub fn new_retry(lib: Lib, host: Verifier, cfg: GpuCfg, wait_s: f64) -> Result<GpuVerifier, String> {
        let t0 = Instant::now();
        let mut host = Some(host);
        loop {
            match Self::new_once(lib, host.take().unwrap(), cfg) {
                Ok(g) => return Ok(g),
                Err((e, h)) => {
                    unsafe { (lib.shutdown)() };
                    if t0.elapsed().as_secs_f64() > wait_s {
                        return Err(e);
                    }
                    eprintln!("{e}; retrying in 15 s");
                    std::thread::sleep(std::time::Duration::from_secs(15));
                    host = Some(h);
                }
            }
        }
    }
    fn new_once(lib: Lib, host: Verifier, cfg: GpuCfg) -> Result<GpuVerifier, (String, Verifier)> {
        let prog = host.prog.clone();
        let flat: &[u8] = host.mem.pm.flat;
        let r = unsafe {
            (lib.init)(
                prog.ops.as_ptr(),
                prog.imms.as_ptr(),
                host.pc_ok.as_ptr(),
                prog.n as i32,
                flat.as_ptr(),
                flat.len() as u64,
                cfg.max_lanes as i32,
                cfg.max_steps as u64,
                cfg.max_d as u32,
                cfg.tbits,
                cfg.tcap,
                cfg.put_cap,
            )
        };
        if r != 0 {
            return Err(("gv_init failed (device memory)".into(), host));
        }
        // rule C1': the kernel compares only the lane's end state (host.rule_c1p decides)
        match lib.set_c1p {
            Some(f) => {
                if unsafe { f(host.rule_c1p as i32) } != 0 {
                    return Err(("gv_set_c1p failed".into(), host));
                }
            }
            None if host.rule_c1p => return Err(("GPU library has no rule C1' (rebuild gpu_verify.cu)".into(), host)),
            None => {}
        }
        // the compact translation's syscall argument spacing (io::arg_slot)
        let slot = crate::io::arg_slot();
        match lib.set_slot {
            Some(f) => {
                if unsafe { f(slot) } != 0 {
                    return Err(("gv_set_slot failed".into(), host));
                }
            }
            None if slot != 8.0 => return Err(("GPU library has no gv_set_slot (rebuild gpu_verify.cu)".into(), host)),
            None => {}
        }
        Ok(GpuVerifier {
            lib,
            host,
            cfg,
            pending: Default::default(),
            next_slot: 0,
            stats: GpuStats::default(),
            done_rounds: Vec::new(),
            lout: vec![LaneOut::default(); cfg.max_lanes],
            put_t: vec![0; cfg.max_steps],
            put_b: vec![0; cfg.max_steps],
        })
    }

    pub fn in_flight(&self) -> usize {
        self.pending.len()
    }

    /// enqueue a batch of consecutive rounds (round index, round) on the GPU.  Rounds that fail
    /// C7 / C0 are decided here (and nothing after them is launched).
    pub fn submit(&mut self, rounds: Vec<(usize, Arc<Round>)>) -> Result<(), String> {
        self.submit_mixed(rounds.into_iter().map(|(i, r)| (i, r, false)).collect())
    }

    /// as submit; rounds flagged `cpu` are verified elsewhere (a CPU verifier thread): they get no
    /// lanes and no verdict here, but their CLAIMED deltas take their place in the batch order
    /// (overlay for later lanes, host memory), exactly as the CPU threads apply other rounds'
    /// claims.  Their own verdicts come from the CPU verifier; the orchestrator accepts in order.
    pub fn submit_mixed(&mut self, rounds: Vec<(usize, Arc<Round>, bool)>) -> Result<(), String> {
        let t0 = Instant::now();
        let slot = self.next_slot;
        self.next_slot ^= 1;
        let mut lanes = Vec::new();
        let mut d_addr = Vec::new();
        let mut d_val = Vec::new();
        let mut nsteps = 0usize;
        let mut nstates = 0usize;
        let mut kept = Vec::new();
        let mut pre_rej = None;
        for (ri, r, cpu) in rounds {
            if !self.host.shape_ok(&r) {
                if cpu {
                    break; // the CPU verifier rejects it (C7); nothing after it is launched
                }
                let mut res = Res { prefix: 0, n: r.n, why: None, io_steps: 0, halt_verified: false, stdout: Vec::new() };
                rej(&mut res, "C7_shape", 0, 0);
                pre_rej = Some((ri, res));
                break;
            }
            if ri == 0 && !cpu {
                let b = self.host.boot_regs;
                let s = r.start;
                if s[0] != b[0] || s[1] != b[1] || s[2] != b[2] || s[3] != b[3] || r.ext0 != self.host.boot_ext() {
                    let mut res = Res { prefix: 0, n: r.n, why: None, io_steps: 0, halt_verified: false, stdout: Vec::new() };
                    rej(&mut res, "C0_boot", 0, 0);
                    pre_rej = Some((ri, res));
                    break;
                }
            }
            let c1p = self.host.rule_c1p;
            // offset of this round's first state (rule C0-C7: per step; C1': per segment)
            let so = nstates;
            let dof = d_addr.len() as u32;
            let mut base = 0usize;
            for i in 0..r.seg_len.len() {
                let l = r.seg_len[i] as usize;
                let seed = if i == 0 {
                    r.start
                } else {
                    let w = if c1p { 4 * (i - 1) } else { 4 * (base - 1) };
                    [r.states[w] as f64, r.states[w + 1] as f64, r.states[w + 2] as f64, r.states[w + 3] as f64]
                };
                let st = if c1p { so + i } else { so + base };
                lanes.push(LaneIn { seed, st_off: if cpu { 0 } else { st as u64 }, len: l as u32, d_lo: dof + r.d_off[i] as u32, d_hi: dof + r.d_off[i + 1] as u32, pad: cpu as u32 });
                base += l;
            }
            if !cpu {
                nstates += r.states.len() / 4;
            }
            d_addr.extend_from_slice(&r.d_addr);
            d_val.extend_from_slice(&r.d_val);
            if !cpu {
                nsteps += r.n; // CPU-verified rounds' proposals are not staged
            }
            kept.push((ri, r, cpu));
        }
        if lanes.len() > self.cfg.max_lanes || nsteps > self.cfg.max_steps || d_addr.len() > self.cfg.max_d {
            return Err(format!("batch over capacity: lanes {} steps {} deltas {}", lanes.len(), nsteps, d_addr.len()));
        }
        let lib = self.lib;
        unsafe {
            (lib.slot_begin)(slot as i32);
            if !lanes.is_empty() {
                let ok = (lib.stage)(slot as i32, 0, 0, lanes.as_ptr() as *const c_void, (lanes.len() * std::mem::size_of::<LaneIn>()) as u64) == 0;
                let mut off = 0u64;
                let mut ok2 = ok;
                for (_, r, cpu) in &kept {
                    let b = (r.states.len() * 4) as u64; // == 16 n (rule C1': 16 per segment)
                    if !*cpu {
                        ok2 &= (lib.stage)(slot as i32, 1, off, r.states.as_ptr() as *const c_void, b) == 0;
                        off += b;
                    }
                }
                ok2 &= (lib.stage)(slot as i32, 2, 0, d_addr.as_ptr() as *const c_void, (4 * d_addr.len()) as u64) == 0;
                ok2 &= (lib.stage)(slot as i32, 3, 0, d_val.as_ptr() as *const c_void, d_val.len() as u64) == 0;
                if !ok2 {
                    return Err("gv_stage failed".into());
                }
                if (lib.launch)(slot as i32, lanes.len() as i32, nsteps as u64, d_addr.len() as u32, self.cfg.cells, self.cfg.block) != 0 {
                    return Err("gv_launch failed".into());
                }
            }
        }
        self.stats.stage_s += t0.elapsed().as_secs_f64();
        self.stats.batches += 1;
        self.stats.lanes += lanes.len() as u64;
        self.pending.push_back(Pending { slot, rounds: kept, lanes, _d_addr: d_addr, _d_val: d_val, nsteps, pre_rej, t_submit: t0 });
        Ok(())
    }

    /// wait for the oldest batch and decide it (in order).  Returns (round index, Res) for
    /// every round of the batch, in order; the first rejected round is the last one returned.
    pub fn complete_oldest(&mut self) -> Result<Vec<(usize, Res)>, String> {
        let Some(p) = self.pending.pop_front() else { return Ok(Vec::new()) };
        let tw = Instant::now();
        let nl = p.lanes.len();
        if nl > 0 {
            let mut nput = 0u32;
            let mut ms = 0f32;
            let r = unsafe { (self.lib.wait)(p.slot as i32, self.lout.as_mut_ptr() as *mut c_void, nl as i32, self.put_t.as_mut_ptr(), self.put_b.as_mut_ptr(), &mut nput, &mut ms) };
            if r != 0 {
                return Err("gv_wait failed".into());
            }
            self.stats.gpu_ms += ms as f64;
        }
        let _ = p.t_submit;
        self.stats.wait_s += tw.elapsed().as_secs_f64();
        let th = Instant::now();
        let mut out = Vec::new();
        let mut li = 0usize; // lane index
        let mut dof = 0usize;
        let _ = p.nsteps;
        'rounds: for (ri, r, cpu) in &p.rounds {
            if *cpu {
                // verified by a CPU thread: its claimed delta, in order (as the CPU threads do)
                li += r.seg_len.len();
                self.host.apply(&r.d_addr, &r.d_val);
                continue;
            }
            let mut res = Res { prefix: 0, n: r.n, why: None, io_steps: 0, halt_verified: false, stdout: Vec::new() };
            let s_count = r.seg_len.len();
            let mut base = 0usize;
            for i in 0..s_count {
                let l = r.seg_len[i] as usize;
                let lane = p.lanes[li];
                let lo = self.lout[li];
                li += 1;
                let ext_seed: &str = if i == 0 { &r.ext0 } else { &r.seg_ext[i] };
                let ext_next: &str = if i < s_count - 1 { &r.seg_ext[i + 1] } else { &r.end_ext };
                let (da, db) = (r.d_off[i] as usize, r.d_off[i + 1] as usize);
                self.stats.host_status[(lo.status as usize).min(7)] += 1;
                if lo.status == ST_HOST {
                    // the unchanged CPU verifier, on the host memory (== base (+) D_0..D_{i-1}, all verified)
                    self.stats.host_segs += 1;
                    self.stats.host_steps += l as u64;
                    let sub = Round {
                        start: lane.seed,
                        ext0: ext_seed.to_string(),
                        states: if self.host.rule_c1p { r.states[4 * i..4 * i + 4].to_vec() } else { r.states[4 * base..4 * (base + l)].to_vec() },
                        seg_len: vec![l as i32],
                        seg_ext: vec![ext_seed.to_string()],
                        outs: vec![r.outs[i].clone()],
                        d_addr: r.d_addr[da..db].to_vec(),
                        d_val: r.d_val[da..db].to_vec(),
                        d_off: vec![0, (db - da) as i32],
                        end_ext: ext_next.to_string(),
                        halted: r.halted && i == s_count - 1,
                        need_input: None,
                        n: l,
                    };
                    let r2 = self.host.verify(&sub, false);
                    res.io_steps += r2.io_steps;
                    if let Some(w) = r2.why {
                        res.prefix += r2.prefix;
                        rej(&mut res, &w.check, i, base + w.step);
                        out.push((*ri, res));
                        break 'rounds;
                    }
                    if r2.halt_verified {
                        res.halt_verified = true;
                    }
                    res.prefix += l;
                    res.stdout.push(r2.stdout.into_iter().next().unwrap_or_default());
                    base += l;
                    continue;
                }
                self.stats.gpu_steps += l as u64;
                // replay the lane's PUTCHAR bytes through the DoomIO host rules
                let mut io: Option<DoomIO> = None;
                let mut io_fail: Option<(usize, String)> = None;
                let po = lo.put_off as usize;
                for q in po..po + lo.nput as usize {
                    let t = self.put_t[q] as usize;
                    if io.is_none() {
                        match DoomIO::from_ext(self.host.files.clone(), ext_seed, self.host.log.interactive()) {
                            Ok(x) => io = Some(x),
                            Err(e) => {
                                io_fail = Some((t, format!("C4_io_error:{}", e.msg())));
                                break;
                            }
                        }
                    }
                    if let Err(e) = io.as_mut().unwrap().putchar_byte(self.put_b[q]) {
                        io_fail = Some((t, format!("C4_io_error:{}", e.msg())));
                        break;
                    }
                }
                res.io_steps += lo.nput as u64;
                let step_fail = matches!(lo.status, ST_C1 | ST_C4 | ST_C6);
                if let Some((t, m)) = io_fail {
                    if !step_fail || t <= lo.fail_t as usize {
                        if !self.host.rule_c1p {
                            res.prefix += t;
                        }
                        rej(&mut res, &m, i, base + t);
                        out.push((*ri, res));
                        break 'rounds;
                    }
                }
                let c1p = self.host.rule_c1p;
                if step_fail {
                    let ft = lo.fail_t as usize;
                    if !c1p {
                        res.prefix += ft;
                    }
                    let c = match lo.status {
                        ST_C4 => "C4_lane_op",
                        ST_C6 => "C6_canonical",
                        _ if c1p => "C1p_end_regs",
                        _ => "C1_step_regs",
                    };
                    rej(&mut res, c, i, base + ft);
                    out.push((*ri, res));
                    break 'rounds;
                }
                if r.halted && i == s_count - 1 {
                    if !(lo.halted != 0 && lo.last_op == 38) {
                        if !c1p {
                            res.prefix += l;
                        }
                        rej(&mut res, "C5_halt", i, base + l);
                        out.push((*ri, res));
                        break 'rounds;
                    }
                    res.halt_verified = true;
                }
                if lo.status == ST_C3MEM {
                    if !c1p {
                        res.prefix += l;
                    }
                    rej(&mut res, "C3_seam_mem", i, base + l);
                    out.push((*ri, res));
                    break 'rounds;
                }
                if lo.status != ST_OK {
                    return Err(format!("unknown lane status {}", lo.status));
                }
                let (lane_out, lane_ext): (Vec<u8>, String) = match &io {
                    Some(x) => (x.stdout.clone(), x.ext()),
                    None => (Vec::new(), ext_seed.to_string()),
                };
                if !(lane_ext == ext_next && lane_out == r.outs[i]) {
                    if !c1p {
                        res.prefix += l;
                    }
                    rej(&mut res, "C3_seam_io", i, base + l);
                    out.push((*ri, res));
                    break 'rounds;
                }
                // accepted: host memory <- (+) D_i (what the CPU verifier's memory holds after C3)
                self.host.apply(&r.d_addr[da..db], &r.d_val[da..db]);
                res.prefix += l;
                res.stdout.push(lane_out);
                base += l;
            }
            dof += r.d_addr.len();
            self.host.verified_steps += res.prefix as u64;
            out.push((*ri, res));
        }
        let _ = dof;
        if out.last().is_none_or(|x| x.1.why.is_none()) {
            if let Some(pr) = p.pre_rej {
                out.push(pr);
            }
        }
        self.stats.host_check_s += th.elapsed().as_secs_f64();
        self.done_rounds.extend(p.rounds.into_iter().map(|x| x.1));
        Ok(out)
    }

    /// compare the GPU base with the host memory over [0, flat_len) (only valid when nothing is
    /// in flight).  Returns the number of differing bytes.
    pub fn cross_check_base(&mut self) -> usize {
        let flat: &[u8] = self.host.mem.pm.flat;
        let mut g = vec![0u8; flat.len()];
        unsafe { (self.lib.read_base)(0, flat.len() as u64, g.as_mut_ptr()) };
        g.iter().zip(flat.iter()).filter(|(a, b)| a != b).count()
    }
}
