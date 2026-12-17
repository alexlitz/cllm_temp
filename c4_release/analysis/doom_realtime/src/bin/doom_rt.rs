//! Native driver: one untrusted draft thread + W verifier threads (llmvm-fp64 step, sound
//! rule C0-C7) + the trusted orchestrator on the main thread.  The same structure as
//! web/pipeline.js + web/worker.js, with OS threads instead of workers.
//! *[draft -- AI-written, pending review]*
//!
//!   doom_rt --mode title --workers 6 --json out.json
//!   doom_rt --mode e1m1 --frames 12 --workers 6 --json out.json
//!   doom_rt ... --tamper reg@1234567      (negative control: must be REJECTED)
//!   doom_rt --mode e1m1 --draft-only --steps 500000000   (draft speed alone)

use doom_rt::draft::Draft;
use doom_rt::io::{Files, InputLog};
use doom_rt::json;
use doom_rt::pipeline::{Dedup, Scanner, Tamper};
use doom_rt::program::{load_c4img, translate, translation_bytes};
use doom_rt::sha256::sha256_hex;
use doom_rt::verifier::{Res, Verifier};
use doom_rt::Round;
use std::collections::{BTreeMap, HashMap};
use std::sync::mpsc::{channel, sync_channel, Sender};
use std::sync::Arc;
use std::time::Instant;

enum Up {
    Round(Round, f64),
    DraftEnd(Option<String>),
    Result(usize, Res, f64),
}
enum Down {
    Verify(usize, Arc<Round>),
    ApplyComposed(Arc<(Vec<u32>, Vec<u8>)>),
    ApplyRaw(Arc<Round>),
}

fn arg(args: &HashMap<String, String>, k: &str, d: &str) -> String {
    args.get(k).cloned().unwrap_or_else(|| d.to_string())
}

fn jstr(s: &str) -> String {
    let mut o = String::new();
    json::write_str(&mut o, s.as_bytes());
    o
}

extern "C" {
    fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
    fn setpriority(which: i32, who: u32, prio: i32) -> i32;
    fn syscall(n: i64, ...) -> i64;
}
fn set_affinity(cpus: &[usize]) -> bool {
    let mut m = [0u64; 16];
    for &c in cpus {
        m[c / 64] |= 1u64 << (c % 64);
    }
    unsafe { sched_setaffinity(0, std::mem::size_of_val(&m), m.as_ptr()) == 0 }
}
/// nice the calling thread (Linux: setpriority(PRIO_PROCESS, tid))
fn nice_thread(n: i32) -> bool {
    unsafe {
        let tid = syscall(186 /* SYS_gettid x86_64 */) as u32;
        setpriority(0, tid, n) == 0
    }
}
fn parse_cpus(s: &str) -> Vec<usize> {
    let mut v = Vec::new();
    for part in s.split(',') {
        if let Some((a, b)) = part.split_once('-') {
            v.extend(a.parse::<usize>().unwrap()..=b.parse::<usize>().unwrap());
        } else if !part.is_empty() {
            v.push(part.parse().unwrap());
        }
    }
    v
}

/// digest of one round boundary: start registers, seam state, length, and the round's
/// store set composed last-writer-wins, sorted by address (what a checkpoint must reproduce)
fn boundary_update(h: &mut doom_rt::sha256::Sha256, dd: &mut Dedup, start: [u32; 4], ext0: &str, n: u64, d_addr: &[u32], d_val: &[u8]) {
    // DOOM_BOUNDARY_REGS_ONLY=1: registers, seam state and n only (to compare a dirty-page
    // fast pass, whose checkpoints carry pages instead of a byte store set)
    let regs_only = std::env::var("DOOM_BOUNDARY_REGS_ONLY").map(|v| v == "1").unwrap_or(false);
    let (d_addr, d_val) = if regs_only { (&[][..], &[][..]) } else { (d_addr, d_val) };
    let (a, v) = dd.compose(d_addr, d_val);
    let mut p: Vec<(u32, u8)> = a.into_iter().zip(v).collect();
    p.sort_unstable();
    for x in start {
        h.update(&x.to_le_bytes());
    }
    h.update(&(ext0.len() as u64).to_le_bytes());
    h.update(ext0.as_bytes());
    h.update(&n.to_le_bytes());
    h.update(&(p.len() as u64).to_le_bytes());
    for (a, v) in p {
        h.update(&a.to_le_bytes());
        h.update(&[v]);
    }
}

// --sample-prof FILE: SIGPROF sampling (1 kHz of CPU time) of the instruction pointer; the
// addresses are written to FILE for addr2line (measurement only)
static mut PROF_BUF: [u64; 1 << 20] = [0; 1 << 20];
static PROF_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
extern "C" fn prof_handler(_sig: i32, _info: *mut u8, ctx: *mut u8) {
    unsafe {
        let rip = *(ctx.add(168) as *const u64);
        let i = PROF_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if i < (1 << 20) {
            PROF_BUF[i] = rip;
        }
    }
}
fn prof_start() {
    #[repr(C)]
    struct Sa {
        handler: usize,
        flags: u64,
        restorer: usize,
        mask: [u64; 16],
    }
    #[repr(C)]
    struct It {
        iv_s: i64,
        iv_us: i64,
        v_s: i64,
        v_us: i64,
    }
    extern "C" {
        fn sigaction(sig: i32, act: *const Sa, old: *mut Sa) -> i32;
        fn setitimer(which: i32, nv: *const It, ov: *mut It) -> i32;
    }
    unsafe {
        let sa = Sa { handler: prof_handler as *const () as usize, flags: 4 /* SA_SIGINFO */ | 0x10000000 /* SA_RESTART */, restorer: 0, mask: [0; 16] };
        sigaction(27, &sa, std::ptr::null_mut());
        let it = It { iv_s: 0, iv_us: 1000, v_s: 0, v_us: 1000 };
        setitimer(2 /* ITIMER_PROF */, &it, std::ptr::null_mut());
    }
}
fn prof_dump(path: &str) {
    let n = PROF_N.load(std::sync::atomic::Ordering::Relaxed).min(1 << 20);
    let s: String = unsafe { (0..n).map(|i| format!("{:x}\n", PROF_BUF[i])).collect() };
    std::fs::write(path, s).unwrap();
    std::fs::write(format!("{path}.maps"), std::fs::read_to_string("/proc/self/maps").unwrap_or_default()).unwrap();
}

/// this thread's CPU seconds (CLOCK_THREAD_CPUTIME_ID)
fn thread_cpu_s() -> f64 {
    #[repr(C)]
    struct Ts {
        s: i64,
        ns: i64,
    }
    extern "C" {
        fn clock_gettime(id: i32, ts: *mut Ts) -> i32;
    }
    let mut t = Ts { s: 0, ns: 0 };
    unsafe { clock_gettime(3, &mut t) };
    t.s as f64 + t.ns as f64 * 1e-9
}

fn loadavg() -> String {
    std::fs::read_to_string("/proc/loadavg").unwrap_or_default().trim().to_string()
}

fn main() {
    let argv: Vec<String> = std::env::args().collect();
    let mut args = HashMap::new();
    let mut i = 1;
    while i < argv.len() {
        if let Some(k) = argv[i].strip_prefix("--") {
            if i + 1 < argv.len() && !argv[i + 1].starts_with("--") {
                args.insert(k.to_string(), argv[i + 1].clone());
                i += 2;
            } else {
                args.insert(k.to_string(), "1".to_string());
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    let here = env!("CARGO_MANIFEST_DIR");
    let mode = arg(&args, "mode", "e1m1");
    let workers: usize = arg(&args, "workers", "6").parse().unwrap();
    let k: usize = arg(&args, "K", "8192").parse().unwrap();
    let s: usize = arg(&args, "S", "32").parse().unwrap();
    let cells_all = arg(&args, "cells", "sel") == "all";
    let max_steps: u64 = args.get("steps").map(|x| x.parse().unwrap()).unwrap_or(u64::MAX);
    let max_frames: usize = args.get("frames").map(|x| x.parse().unwrap()).unwrap_or(usize::MAX);
    let inflight: usize = arg(&args, "inflight", &(2 * workers + 2).to_string()).parse().unwrap();
    let apply_mode = arg(&args, "apply", "composed");
    let quiet = args.contains_key("quiet");
    // scheduling knobs (task: diagnose the in-pipeline draft slowdown)
    let pin_draft: Option<usize> = args.get("pin-draft").map(|x| x.parse().unwrap());
    let nice_verifiers: i32 = arg(&args, "nice-verifiers", "0").parse().unwrap();
    let verifier_cpus: Vec<usize> = args.get("verifier-cpus").map(|x| parse_cpus(x)).unwrap_or_default();
    let ext_cache = args.contains_key("ext-cache");
    let img_path = args.get("img").cloned().unwrap_or_else(|| {
        if mode == "title" {
            format!("{here}/../web_canonical/web/doom_title.c4img")
        } else {
            format!("{here}/../browser_webgpu/web/doom_interactive_level32.c4img")
        }
    });
    let wad_path = arg(&args, "wad", &format!("{here}/../browser_webgpu/web/doom1.wad"));
    let ref_path = arg(&args, "ref", &format!("{here}/../browser_webgpu/web/doom_interactive_level32_ref.json"));
    let img_bytes = std::fs::read(&img_path).expect("image");
    let img = load_c4img(&img_bytes).expect("c4img");
    let prog = Arc::new(translate(&img, mode == "e1m1").expect("translate"));
    let tsha = sha256_hex(&translation_bytes(&prog));
    let wad = std::fs::read(&wad_path).expect("wad");
    let mut fm = HashMap::new();
    fm.insert(b"doom1.wad".to_vec(), Arc::new(wad));
    let files: Files = Arc::new(fm);
    let log = if mode == "e1m1" { InputLog::Script } else { InputLog::None };
    let want: BTreeMap<usize, String> = if mode == "e1m1" {
        let r = json::parse(&std::fs::read(&ref_path).expect("ref")).expect("ref json");
        r.get("frames")
            .and_then(|f| f.arr())
            .map(|a| a.iter().filter_map(|f| Some((f.get("frame")?.int()? as usize, String::from_utf8(f.get("sha256")?.str()?.to_vec()).ok()?))).collect())
            .unwrap_or_default()
    } else {
        BTreeMap::new()
    };

    if let Some(path) = args.get("dump-mx-map") {
        // base-translation index -> mx index (u32le per base instruction, then n_base), for profiling
        let base = doom_rt::program::translate_opts(&img, mode == "e1m1", mode == "e1m1" && !doom_rt::fp64::signed_divmod()).expect("translate");
        let (_, map) = doom_rt::macros::rewrite(&base, &doom_rt::macros::MxCfg::from_env()).expect("rewrite");
        let mut b = Vec::with_capacity(4 * map.len());
        for m in &map {
            b.extend_from_slice(&(*m as u32).to_le_bytes());
        }
        std::fs::write(path, b).unwrap();
        println!("wrote {} entries", map.len());
        return;
    }
    if let Some(path) = args.get("dump-prog") {
        let mut b = Vec::with_capacity(4 + 8 * prog.n);
        b.extend_from_slice(&(prog.n as u32).to_le_bytes());
        for i in 0..prog.n {
            b.extend_from_slice(&prog.ops[i].to_le_bytes());
            b.extend_from_slice(&(prog.imms[i] as u32).to_le_bytes());
        }
        std::fs::write(path, b).unwrap();
        println!("wrote {} instructions to {path}", prog.n);
        return;
    }
    let aot = args.get("aot").map(|p| {
        let a = doom_rt::aot::Aot::load(p).expect("aot");
        assert_eq!(a.n as usize, prog.n, "AOT library is for a different program");
        a
    });
    let mk_draft = |prog: Arc<doom_rt::fp64::Prog>, img: &doom_rt::program::Img, files: Files, log: InputLog| {
        let mut d = Draft::new(prog, img, files, log);
        d.aot = aot;
        d
    };
    let mirror_mode = args.contains_key("mirror");
    // --rule c1prime: rule C1' (segment-granular; opt-in).  Default: rule C0-C7.
    let rule_c1p = arg(&args, "rule", "c0c7") == "c1prime";
    // --backend port (default: the Rust port verifier) | 'pipe:CMD' (external process)
    let backend = arg(&args, "backend", "port");
    if args.contains_key("backend-serve") {
        // serve the round protocol on stdin/stdout with the port verifier (loopback reference)
        let mut v = Verifier::new(prog.clone(), &img, files.clone(), log.clone(), cells_all, Some(k));
        v.rule_c1p = rule_c1p;
        doom_rt::roundio::serve(v).expect("serve");
        return;
    }
    // --block-aligned: rule C1' rounds end at a block boundary (lengths <= K vary)
    let block_aligned = args.contains_key("block-aligned");
    let mir = args.get("mirror").filter(|p| p.as_str() != "none").map(|p| {
        let m = doom_rt::mirror::Mir::load(p).expect("mirror");
        assert_eq!(m.n as usize, prog.n, "mirror library is for a different program");
        m
    });
    let expanders: usize = arg(&args, "expanders", "4").parse().unwrap();
    let expander_cpus: Vec<usize> = args.get("expander-cpus").map(|x| parse_cpus(x)).unwrap_or_default();
    let self_check = args.contains_key("self-check");
    if args.contains_key("translation-only") {
        println!("{{\"signedDivmod\":{},\"mode\":{},\"translated\":{},\"translated_sha256\":\"{}\",\"c4img_sha256\":\"{}\"}}", doom_rt::fp64::signed_divmod(), jstr(&mode), prog.n, tsha, sha256_hex(&img_bytes));
        return;
    }

    if args.contains_key("bench-verify") {
        // one verifier thread alone on the first --steps drafted steps (rounds pre-drafted)
        let mut d = mk_draft(prog.clone(), &img, files.clone(), log.clone());
        let mut rounds = Vec::new();
        let mut total = 0u64;
        let lim = if max_steps == u64::MAX { 50_000_000 } else { max_steps };
        // --bench-from F: skip the first F steps (the verifier's memory is brought there by
        // applying the honest draft's composed rounds, not verified) and time the next --steps
        let from: u64 = args.get("bench-from").map(|x| x.parse().unwrap()).unwrap_or(0);
        let mut v = Verifier::new(prog.clone(), &img, files.clone(), log.clone(), cells_all, Some(k));
        let mut skipped = 0u64;
        let mut ddx = Dedup::new();
        while skipped < from {
            let r = d.run_round(s, k, from - skipped).expect("draft");
            if r.n == 0 { break; }
            skipped += r.n as u64;
            let c = ddx.compose(&r.d_addr, &r.d_val);
            v.apply(&c.0, &c.1);
        }
        while total < lim {
            let r = d.run_round(s, k, lim - total).expect("draft");
            if r.n == 0 { break; }
            total += r.n as u64;
            let h = r.halted;
            rounds.push(r);
            if h { break; }
        }
        if args.contains_key("sample-prof") {
            prof_start();
        }
        let c0 = thread_cpu_s();
        let t0 = Instant::now();
        let mut acc = 0u64;
        for (i, r) in rounds.iter().enumerate() {
            let res = v.verify(r, i == 0 && from == 0);
            acc += res.prefix as u64;
            if res.why.is_some() { eprintln!("rejected {:?}", res.why); break; }
        }
        let dt = t0.elapsed().as_secs_f64();
        let cpu = thread_cpu_s() - c0;
        if let Some(pp) = args.get("sample-prof") {
            prof_dump(pp);
        }
        println!("{{\"benchVerify\":true,\"mode\":{},\"steps\":{},\"accepted\":{},\"wallS\":{:.3},\"stepsPerS\":{:.0},\"cpuS\":{:.3},\"stepsPerCpuS\":{:.0},\"loadavg\":{}}}", jstr(&mode), total, acc, dt, acc as f64 / dt, cpu, acc as f64 / cpu, jstr(&loadavg()));
        return;
    }
    if args.contains_key("hist") {
        // dynamic opcode histogram over the first --steps steps (draft trajectory, untrusted)
        let mut d = Draft::new(prog.clone(), &img, files.clone(), log.clone());
        let mut h = vec![0u64; 256];
        let mut total = 0u64;
        while total < max_steps {
            let r = d.run_round(1, k, max_steps - total).expect("draft");
            if r.n == 0 { break; }
            let mut pc = r.start[0] as usize;
            for t in 0..r.n {
                h[(prog.ops[pc] & 0xff) as usize] += 1;
                pc = r.states[4 * t] as usize;
            }
            total += r.n as u64;
            if r.halted { break; }
        }
        let v: Vec<String> = h.iter().enumerate().filter(|x| *x.1 > 0).map(|(o, c)| format!("\"{o}\":{c}")).collect();
        println!("{{\"steps\":{total},\"hist\":{{{}}}}}", v.join(","));
        return;
    }
    if args.contains_key("draft-only") && mirror_mode && args.contains_key("fast-only") {
        // the fast pass alone (sequential half of the checkpoint-parallel draft; nothing verified)
        if let Some(c) = pin_draft {
            set_affinity(&[c]);
        }
        let mut fp = doom_rt::mirror::FastPass::new(prog.clone(), &img, files.clone(), log.clone(), mir);
        fp.block_aligned = block_aligned;
        if args.contains_key("sample-prof") {
            prof_start();
        }
        let t0 = Instant::now();
        let mut total = 0u64;
        let mut sc = Scanner::new();
        let mut bh = doom_rt::sha256::Sha256::new();
        let mut dd = Dedup::new();
        let hash_b = args.contains_key("boundary-hash");
        let mut r = 0usize;
        let mut dsize = 0u64;
        let page_stats = args.contains_key("page-stats");
        let mut pages_boot: std::collections::HashSet<u32> = Default::default();
        let mut pages_after: std::collections::HashSet<u32> = Default::default();
        let mut per_round_pages: Vec<usize> = Vec::new();
        let mut per_round_words: Vec<usize> = Vec::new();
        loop {
            let cp = fp.run_round(r, s, k, max_steps - total).expect("fast pass");
            r += 1;
            total += cp.n;
            dsize += cp.d_addr.len() as u64;
            if page_stats {
                let after = !sc.frames.is_empty();
                if after {
                    let mut pg: Vec<u32> = cp.d_addr.iter().map(|a| a >> 12).collect();
                    pg.sort_unstable();
                    pg.dedup();
                    per_round_pages.push(pg.len());
                    per_round_words.push(cp.d_addr.len() / 4);
                }
                for &a in &cp.d_addr {
                    let pg = a >> 12;
                    if after { pages_after.insert(pg); } else { pages_boot.insert(pg); }
                }
            }
            if hash_b && cp.n > 0 {
                boundary_update(&mut bh, &mut dd, cp.start, &cp.ext0, cp.n, &cp.d_addr, &cp.d_val);
            }
            sc.scan(&cp.stdout, total, t0.elapsed().as_secs_f64());
            if cp.n == 0 || cp.halted || total >= max_steps || sc.frames.len() >= max_frames || cp.need_input.is_some() {
                break;
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        if let Some(pp) = args.get("sample-prof") {
            prof_dump(pp);
        }
        if page_stats {
            let both = pages_after.iter().filter(|p| pages_boot.contains(p)).count();
            let mut pp = per_round_pages.clone();
            pp.sort_unstable();
            let mut ww = per_round_words.clone();
            ww.sort_unstable();
            let q = |v: &Vec<usize>, f: f64| v.get(((v.len() as f64 - 1.0) * f) as usize).copied().unwrap_or(0);
            eprintln!("{{\"pageStats4k\":{{\"writtenBeforeFrame0\":{},\"writtenAfterFrame0\":{},\"afterAlsoBefore\":{},\"afterOnly\":{},\"roundsAfterFrame0\":{},\"dirtyPagesPerRound\":[{},{},{},{}],\"dirtyWordsPerRound\":[{},{},{},{}]}}}}", pages_boot.len(), pages_after.len(), both, pages_after.len() - both, pp.len(), q(&pp, 0.0), q(&pp, 0.5), q(&pp, 0.9), q(&pp, 1.0), q(&ww, 0.0), q(&ww, 0.5), q(&ww, 0.9), q(&ww, 1.0));
        }
        let frames: Vec<String> = sc.frames.iter().map(|f| format!("{{\"k\":{},\"sha256\":{},\"equalsCommitted\":{},\"steps\":{},\"wallS\":{:.3}}}", f.k, f.sha256.as_deref().map(jstr).unwrap_or("null".into()), want.get(&f.k).map(|w| (Some(w.as_str()) == f.sha256.as_deref()).to_string()).unwrap_or("null".into()), f.accepted_steps, f.wall_s)).collect();
        let per_frame = if sc.frames.len() >= 2 { let a = &sc.frames[0]; let b = sc.frames.last().unwrap(); Some(((b.wall_s - a.wall_s) / (sc.frames.len() - 1) as f64 * 1e3, (b.accepted_steps - a.accepted_steps) as f64 / (sc.frames.len() - 1) as f64)) } else { None };
        let out = format!("{{\"what\":\"mirror fast pass only (UNTRUSTED, sequential half of the checkpoint-parallel draft, nothing verified)\",\"mode\":{},\"S\":{},\"K\":{},\"rounds\":{},\"steps\":{},\"mirSteps\":{},\"slowSteps\":{},\"wallS\":{:.3},\"stepsPerS\":{:.0},\"msPerFrameAfterFirst\":{},\"stepsPerFrameAfterFirst\":{},\"stdoutSha256\":\"{}\",\"boundarySha256\":{},\"storeSetBytes\":{},\"dirtyPages\":{},\"ckptS\":{:.4},\"ckptUsPerRound\":{:.2},\"ckptPagesPerRound\":{:.2},\"frames\":[{}],\"pinned\":{},\"loadavg\":{}}}", jstr(&mode), s, k, r, total, fp.mir_steps, fp.slow_steps, dt, total as f64 / dt, per_frame.map(|x| format!("{:.3}", x.0)).unwrap_or("null".into()), per_frame.map(|x| format!("{:.0}", x.1)).unwrap_or("null".into()), sc.stdout_hash.hex(), if hash_b { jstr(&bh.hex()) } else { "null".into() }, dsize, mir.map_or(false, |m| m.dirty), fp.ckpt_s, fp.ckpt_s / r as f64 * 1e6, fp.ckpt_pages as f64 / r as f64, frames.join(","), pin_draft.map(|c| c.to_string()).unwrap_or("null".into()), jstr(&loadavg()));
        println!("{out}");
        if let Some(j) = args.get("json") {
            std::fs::write(j, &out).unwrap();
        }
        return;
    }
    if args.contains_key("draft-only") && mirror_mode {
        // the whole checkpoint-parallel draft (fast pass + expanders), nothing verified
        // bounded window (each expanded round holds 16 bytes per step until consumed)
        let (tok_tx, tok_rx) = sync_channel::<()>(inflight + 1);
        for _ in 0..inflight {
            tok_tx.send(()).unwrap();
        }
        let stats = Arc::new(std::sync::Mutex::new(doom_rt::mirror::ParStats::default()));
        let cfg = doom_rt::mirror::ParCfg { expanders, max_steps, pin_fast: pin_draft, expander_cpus: expander_cpus.clone(), self_check, inputs: None, ckpt_tamper: args.get("ckpt-tamper").map(|t| { let (a, b) = t.split_once('@').unwrap(); (a.to_string(), b.parse().unwrap()) }), expander_check: !args.contains_key("no-expander-check"), pool: None, local_states: args.contains_key("local-states"), ext_cache: args.contains_key("ext-cache") || args.contains_key("mirror-ext-cache") };
        let t0 = Instant::now();
        let rx = doom_rt::mirror::spawn(prog.clone(), Arc::new(img_bytes.clone()), files.clone(), log.clone(), mir, aot, cfg, tok_rx, Box::new(move || (s, k)), stats.clone());
        let mut total = 0u64;
        let mut sc = Scanner::new();
        let mut sh = doom_rt::sha256::Sha256::new();
        let mut bh = doom_rt::sha256::Sha256::new();
        let mut dd = Dedup::new();
        let hash_b = args.contains_key("boundary-hash");
        let mut err: Option<String> = None;
        while let Ok(m) = rx.recv() {
            match m {
                doom_rt::mirror::ParMsg::Round(r, _, _) => {
                    let _ = tok_tx.try_send(());
                    total += r.n as u64;
                    if args.contains_key("hash-states") {
                        sh.update(unsafe { std::slice::from_raw_parts(r.states.as_ptr() as *const u8, 4 * r.states.len()) });
                    }
                    if hash_b && r.n > 0 {
                        let st = [r.start[0] as u32, r.start[1] as u32, r.start[2] as u32, r.start[3] as u32];
                        boundary_update(&mut bh, &mut dd, st, &r.ext0, r.n as u64, &r.d_addr, &r.d_val);
                    }
                    for o in &r.outs {
                        sc.scan(o, total, t0.elapsed().as_secs_f64());
                    }
                    if sc.frames.len() >= max_frames || total >= max_steps { break; }
                }
                doom_rt::mirror::ParMsg::End(e) => { err = e; break; }
                doom_rt::mirror::ParMsg::NeedInput(_) | doom_rt::mirror::ParMsg::RolledBack { .. } => {}
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        let st = stats.lock().unwrap().clone();
        let frames: Vec<String> = sc.frames.iter().map(|f| format!("{{\"k\":{},\"sha256\":{},\"equalsCommitted\":{},\"steps\":{},\"wallS\":{:.3}}}", f.k, f.sha256.as_deref().map(jstr).unwrap_or("null".into()), want.get(&f.k).map(|w| (Some(w.as_str()) == f.sha256.as_deref()).to_string()).unwrap_or("null".into()), f.accepted_steps, f.wall_s)).collect();
        let out = format!("{{\"what\":\"checkpoint-parallel draft only (UNTRUSTED fast pass + expanders, nothing verified)\",\"mode\":{},\"S\":{},\"K\":{},\"expanders\":{},\"selfCheck\":{},\"steps\":{},\"wallS\":{:.3},\"stepsPerS\":{:.0},\"error\":{},\"stdoutSha256\":\"{}\",\"statesSha256\":\"{}\",\"boundarySha256\":{},\"fastBusyS\":{:.3},\"fastMirSteps\":{},\"fastSlowSteps\":{},\"expandBusyS\":{:.3},\"applyBusyS\":{:.3},\"frames\":[{}],\"loadavg\":{}}}", jstr(&mode), s, k, expanders, self_check, total, dt, total as f64 / dt, err.as_deref().map(jstr).unwrap_or("null".into()), sc.stdout_hash.hex(), sh.hex(), if hash_b { jstr(&bh.hex()) } else { "null".into() }, st.fast_busy_s, st.fast_mir_steps, st.fast_slow_steps, st.expand_busy_s, st.apply_busy_s, frames.join(","), jstr(&loadavg()));
        println!("{out}");
        if let Some(j) = args.get("json") {
            std::fs::write(j, &out).unwrap();
        }
        std::process::exit(0);
    }
    if let Some(path) = args.get("audit") {
        // §C: sequential draft -> verify (cells all) over E1M1 frames; with the "audit" feature
        // every named fp64 intermediate is recorded (value range / fp32 representability)
        let upto = if max_frames == usize::MAX { 12 } else { max_frames };
        let mut d = mk_draft(prog.clone(), &img, files.clone(), log.clone());
        let mut v = Verifier::new(prog.clone(), &img, files.clone(), log.clone(), true, Some(k));
        let mut sc = Scanner::new();
        let (mut total, mut acc) = (0u64, 0u64);
        let mut r0 = true;
        let mut prev: Option<([f64; 4], String)> = None;
        let t0 = Instant::now();
        loop {
            let mut r = d.run_round(s, k, max_steps - total).expect("draft");
            if r.n == 0 { break; }
            if let Some((st, ex)) = &prev { r.start = *st; r.ext0 = ex.clone(); }
            let l = r.n;
            prev = Some(([r.states[4 * l - 4] as f64, r.states[4 * l - 3] as f64, r.states[4 * l - 2] as f64, r.states[4 * l - 1] as f64], r.end_ext.clone()));
            total += l as u64;
            let res = v.verify(&r, r0);
            r0 = false;
            acc += res.prefix as u64;
            if res.why.is_some() || res.prefix < res.n { eprintln!("rejected {:?}", res.why); break; }
            for o in &res.stdout { sc.scan(o, acc, 0.0); }
            if sc.frames.len() >= upto || r.halted || total >= max_steps { break; }
        }
        let eq = sc.frames.iter().filter(|f| want.get(&f.k).map(|w| Some(w.as_str()) == f.sha256.as_deref()) == Some(true)).count();
        #[cfg(feature = "audit")]
        let cells = doom_rt::fp64::audit::json();
        #[cfg(not(feature = "audit"))]
        let cells = "null".to_string();
        let out = format!("{{\"what\":\"fp64 step value audit (step_all, every evaluated candidate) over verified E1M1 steps\",\"accepted\":{acc},\"frames\":{},\"framesEqualCommitted\":{eq},\"wallS\":{:.1},\"cells\":{cells}}}", sc.frames.len(), t0.elapsed().as_secs_f64());
        std::fs::write(path, &out).unwrap();
        println!("{out}");
        return;
    }
    if let Some(path) = args.get("profile") {
        // per-PC execution counts of the (untrusted) draft trajectory over the steady
        // gameplay frames: from frame --prof-from's newline to frame --frames-1's newline
        // (default 0 .. 11, i.e. frames 1-11, the window of the fps figures).  Writes
        // `path` (u64le per translated PC) and `path`.json (window, per-frame steps).
        let from: usize = arg(&args, "prof-from", "0").parse().unwrap();
        let upto = if max_frames == usize::MAX { 12 } else { max_frames };
        let mut d = mk_draft(prog.clone(), &img, files.clone(), log.clone());
        if args.contains_key("dead") {
            d.aot = None;
            d.dead = Some(doom_rt::draft::DeadTrack::new(d.mem.flat.len() / 4 + 2));
        }
        let mut counts = vec![0u64; prog.n];
        let mut sc = Scanner::new();
        let mut total = 0u64;
        let mut counting = false;
        let (mut w0, mut w1) = (0u64, 0u64);
        let mut fsteps: Vec<u64> = Vec::new();
        loop {
            let r = d.run_round(1, 4096, max_steps - total).expect("draft");
            if r.n == 0 { break; }
            if counting {
                let mut pc = r.start[0] as usize;
                for t in 0..r.n {
                    counts[pc] += 1;
                    pc = r.states[4 * t] as usize;
                }
            }
            total += r.n as u64;
            let before = sc.frames.len();
            for o in &r.outs {
                sc.scan(o, total, 0.0);
            }
            for _ in before..sc.frames.len() {
                fsteps.push(total);
            }
            if !counting && sc.frames.len() > from {
                counting = true;
                w0 = total;
            }
            if sc.frames.len() >= upto || r.halted {
                w1 = total;
                break;
            }
        }
        let mut b = Vec::with_capacity(8 * prog.n);
        for c in &counts {
            b.extend_from_slice(&c.to_le_bytes());
        }
        std::fs::write(path, b).unwrap();
        let frames: Vec<String> = sc.frames.iter().map(|f| format!("{{\"k\":{},\"sha256\":{},\"equalsCommitted\":{}}}", f.k, f.sha256.as_deref().map(jstr).unwrap_or("null".into()), want.get(&f.k).map(|w| (Some(w.as_str()) == f.sha256.as_deref()).to_string()).unwrap_or("null".into()))).collect();
        let meta = format!("{{\"what\":\"per-PC counts of the draft trajectory (granularity 4096 steps at the window edges)\",\"translated\":{},\"translatedSha256\":\"{}\",\"signedDivmod\":{},\"fromFrame\":{from},\"toFrame\":{},\"windowStart\":{w0},\"windowEnd\":{w1},\"windowSteps\":{},\"frameEndSteps\":{:?},\"stdoutSha256\":\"{}\",\"frames\":[{}]}}", prog.n, tsha, doom_rt::fp64::signed_divmod(), upto - 1, w1 - w0, fsteps, sc.stdout_hash.hex(), frames.join(","));
        std::fs::write(format!("{path}.json"), &meta).unwrap();
        if let Some(dt) = &d.dead {
            let mut v: Vec<_> = dt.hits.iter().collect();
            v.sort_by(|a, b| b.1.cmp(a.1));
            let l: Vec<String> = v.iter().map(|((pc, off), c)| format!("[{pc},{off},{c}]")).collect();
            std::fs::write(format!("{path}.dead.json"), format!("{{\"what\":\"stale-stack reads [pc, addr-bp, count] over the whole run from boot\",\"hits\":[{}]}}", l.join(","))).unwrap();
        }
        println!("{meta}");
        return;
    }
    if args.contains_key("draft-only") {
        let mut d = mk_draft(prog.clone(), &img, files.clone(), log.clone());
        let t0 = Instant::now();
        let mut total = 0u64;
        let mut sc = Scanner::new();
        let mut sh = doom_rt::sha256::Sha256::new();
        let mut bh = doom_rt::sha256::Sha256::new();
        let mut dd = Dedup::new();
        let hash_b = args.contains_key("boundary-hash");
        loop {
            let r = d.run_round(s, k, max_steps - total).expect("draft");
            total += r.n as u64;
            if hash_b && r.n > 0 {
                let st = [r.start[0] as u32, r.start[1] as u32, r.start[2] as u32, r.start[3] as u32];
                boundary_update(&mut bh, &mut dd, st, &r.ext0, r.n as u64, &r.d_addr, &r.d_val);
            }
            if args.contains_key("hash-states") {
                // digest of every proposal (pc, ax, sp, bp) u32le + the round's store set (addr, val)
                sh.update(unsafe { std::slice::from_raw_parts(r.states.as_ptr() as *const u8, 4 * r.states.len()) });
            }
            for o in &r.outs {
                sc.scan(o, total, t0.elapsed().as_secs_f64());
            }
            if r.n == 0 || r.halted || total >= max_steps || sc.frames.len() >= max_frames {
                break;
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        let frames: Vec<String> = sc.frames.iter().map(|f| format!("{{\"k\":{},\"sha256\":{},\"equalsCommitted\":{},\"steps\":{},\"wallS\":{:.3}}}", f.k, f.sha256.as_deref().map(jstr).unwrap_or("null".into()), want.get(&f.k).map(|w| (Some(w.as_str()) == f.sha256.as_deref()).to_string()).unwrap_or("null".into()), f.accepted_steps, f.wall_s)).collect();
        let out = format!("{{\"what\":\"draft only (UNTRUSTED interpreter, nothing verified)\",\"mode\":{},\"steps\":{},\"wallS\":{:.3},\"stepsPerS\":{:.0},\"stdoutSha256\":\"{}\",\"statesSha256\":\"{}\",\"boundarySha256\":{},\"aotSteps\":{},\"frames\":[{}],\"loadavg\":{}}}", jstr(&mode), total, dt, total as f64 / dt, sc.stdout_hash.hex(), sh.hex(), if hash_b { jstr(&bh.hex()) } else { "null".into() }, d.aot_steps, frames.join(","), jstr(&loadavg()));
        println!("{out}");
        if let Some(j) = args.get("json") {
            std::fs::write(j, &out).unwrap();
        }
        return;
    }

    // ---------------- threads ----------------
    let (up_tx, up_rx) = channel::<Up>();
    let (tok_tx, tok_rx) = sync_channel::<()>(inflight + 1);
    let (rec_tx, rec_rx) = channel::<Vec<u32>>();
    for _ in 0..inflight {
        tok_tx.send(()).unwrap();
    }
    let t_build = Instant::now();
    // verifiers (each builds its own memory from the image -- C0's boot state)
    let mut vtx: Vec<Sender<Down>> = Vec::new();
    // --verifier-pin-each LIST: verifier w is pinned to the single cpu LIST[w % len]
    let pin_each: Vec<usize> = args.get("verifier-pin-each").map(|x| parse_cpus(x)).unwrap_or_default();
    for _w in 0..workers {
        let (tx, rx) = channel::<Down>();
        vtx.push(tx);
        let up = up_tx.clone();
        let rec = rec_tx.clone();
        let (prog, files, log) = (prog.clone(), files.clone(), log.clone());
        let img_b = img_bytes.clone();
        let vc = if pin_each.is_empty() { verifier_cpus.clone() } else { vec![pin_each[_w % pin_each.len()]] };
        let backend = backend.clone();
        std::thread::spawn(move || {
            if nice_verifiers != 0 {
                nice_thread(nice_verifiers);
            }
            if !vc.is_empty() {
                set_affinity(&vc);
            }
            let img = load_c4img(&img_b).unwrap();
            // the verifier backend (pluggable, src/roundio.rs): the Rust port (default) or an
            // external process speaking the round protocol
            let mut v: Box<dyn doom_rt::roundio::Backend> = match backend.strip_prefix("pipe:") {
                Some(cmd) => Box::new(doom_rt::roundio::PipeBackend::spawn(cmd, rule_c1p).expect("backend")),
                None => {
                    let mut v = Verifier::new(prog, &img, files, log, cells_all, Some(k));
                    v.rule_c1p = rule_c1p;
                    Box::new(v)
                }
            };
            drop(img_b);
            while let Ok(m) = rx.recv() {
                match m {
                    Down::Verify(r, rd) => {
                        let t0 = Instant::now();
                        let res = v.verify(&rd, r == 0);
                        let dt = t0.elapsed().as_secs_f64();
                        if let Ok(rd) = Arc::try_unwrap(rd) {
                            let _ = rec.send(rd.states);
                        }
                        if up.send(Up::Result(r, res, dt)).is_err() {
                            return;
                        }
                    }
                    Down::ApplyComposed(c) => v.apply(&c.0, &c.1),
                    Down::ApplyRaw(rd) => v.apply(&rd.d_addr, &rd.d_val),
                }
            }
        });
    }
    // draft
    let par_stats = Arc::new(std::sync::Mutex::new(doom_rt::mirror::ParStats::default()));
    if rule_c1p {
        // rule C1' (segment-granular; opt-in): the fast pass alone; each checkpoint is a
        // one-segment round claiming only its end state, seam state, stdout and dirty pages
        let up = up_tx.clone();
        let (prog, files, log) = (prog.clone(), files.clone(), log.clone());
        let img_b = img_bytes.clone();
        let stats = par_stats.clone();
        let ckt: Option<(String, usize)> = args.get("ckpt-tamper").map(|t| { let (a, b) = t.split_once('@').unwrap(); (a.to_string(), b.parse().unwrap()) });
        drop(rec_rx);
        std::thread::spawn(move || {
            if let Some(c) = pin_draft {
                set_affinity(&[c]);
            }
            let img = load_c4img(&img_b).unwrap();
            let mut fp = doom_rt::mirror::FastPass::new(prog, &img, files, log, mir);
            fp.block_aligned = block_aligned;
            let mut drafted = 0u64;
            let mut r = 0usize;
            loop {
                if tok_rx.recv().is_err() {
                    return;
                }
                let t0 = Instant::now();
                match fp.run_round(r, 1, k, max_steps - drafted) {
                    Ok(cp) => {
                        let mut rd = cp.to_c1p_round();
                        // negative controls inside the draft: a lying checkpoint
                        if let Some((kind, tr)) = &ckt {
                            if *tr == r {
                                match kind.as_str() {
                                    "ckreg" => rd.states[2] ^= 0x100,
                                    "ckmem" => rd.d_val.iter_mut().for_each(|v| *v ^= 1),
                                    "ckpage" => { if let Some(v) = rd.d_val.first_mut() { *v ^= 0x40 } }
                                    "ckext" => rd.end_ext = rd.end_ext.replacen("[[", "[[[9,\"x\",0],", 1),
                                    "ckout" => rd.outs[0].push(b'X'),
                                    _ => {}
                                }
                            }
                        }
                        let dt = t0.elapsed().as_secs_f64();
                        {
                            let mut st = stats.lock().unwrap();
                            st.fast_busy_s += dt;
                            st.fast_steps = fp.steps;
                            st.rounds += 1;
                        }
                        drafted += rd.n as u64;
                        r += 1;
                        let end = rd.n == 0 || rd.halted || drafted >= max_steps;
                        if up.send(Up::Round(rd, dt)).is_err() {
                            return;
                        }
                        if end {
                            let _ = up.send(Up::DraftEnd(None));
                            return;
                        }
                    }
                    Err(e) => {
                        let _ = up.send(Up::DraftEnd(Some(e)));
                        return;
                    }
                }
            }
        });
    } else if mirror_mode {
        // checkpoint-parallel draft (UNTRUSTED): fast pass + expanders, rounds in order
        let up = up_tx.clone();
        let pool = Arc::new(std::sync::Mutex::new(Vec::<Vec<u32>>::new()));
        {
            let pool = pool.clone();
            std::thread::spawn(move || {
                while let Ok(b) = rec_rx.recv() {
                    let mut p = pool.lock().unwrap();
                    if p.len() < 64 {
                        p.push(b);
                    }
                }
            });
        }
        let cfg = doom_rt::mirror::ParCfg { expanders, max_steps, pin_fast: pin_draft, expander_cpus: expander_cpus.clone(), self_check, inputs: None, ckpt_tamper: args.get("ckpt-tamper").map(|t| { let (a, b) = t.split_once('@').unwrap(); (a.to_string(), b.parse().unwrap()) }), expander_check: !args.contains_key("no-expander-check"), pool: Some(pool), local_states: args.contains_key("local-states"), ext_cache: args.contains_key("ext-cache") || args.contains_key("mirror-ext-cache") };
        let rx = doom_rt::mirror::spawn(prog.clone(), Arc::new(img_bytes.clone()), files.clone(), log.clone(), mir, aot, cfg, tok_rx, Box::new(move || (s, k)), par_stats.clone());
        std::thread::spawn(move || {
            while let Ok(m) = rx.recv() {
                match m {
                    doom_rt::mirror::ParMsg::Round(r, fdt, _) => {
                        if up.send(Up::Round(r, fdt)).is_err() {
                            return;
                        }
                    }
                    doom_rt::mirror::ParMsg::End(e) => {
                        let _ = up.send(Up::DraftEnd(e));
                        return;
                    }
                    doom_rt::mirror::ParMsg::NeedInput(_) | doom_rt::mirror::ParMsg::RolledBack { .. } => {}
                }
            }
        });
    } else {
        let up = up_tx.clone();
        let (prog, files, log) = (prog.clone(), files.clone(), log.clone());
        let img_b = img_bytes.clone();
        std::thread::spawn(move || {
            if let Some(c) = pin_draft {
                set_affinity(&[c]);
            }
            let img = load_c4img(&img_b).unwrap();
            let mut d = Draft::new(prog, &img, files, log);
            d.aot = aot;
            d.ext_cache = ext_cache;
            let mut drafted = 0u64;
            loop {
                if tok_rx.recv().is_err() {
                    return;
                }
                while let Ok(b) = rec_rx.try_recv() {
                    if d.pool.len() < 64 {
                        d.pool.push(b);
                    }
                }
                let t0 = Instant::now();
                match d.run_round(s, k, max_steps - drafted) {
                    Ok(r) => {
                        let dt = t0.elapsed().as_secs_f64();
                        drafted += r.n as u64;
                        let end = r.n == 0 || r.halted || drafted >= max_steps;
                        if up.send(Up::Round(r, dt)).is_err() {
                            return;
                        }
                        if end {
                            let _ = up.send(Up::DraftEnd(None));
                            return;
                        }
                    }
                    Err(e) => {
                        let _ = up.send(Up::DraftEnd(Some(e)));
                        return;
                    }
                }
            }
        });
    }
    drop(up_tx);

    // ---------------- trusted orchestrator ----------------
    let mut tamper = args.get("tamper").and_then(|t| Tamper::parse(t));
    let mut dedup = Dedup::new();
    let mut scanner = Scanner::new();
    let mut results: BTreeMap<usize, Res> = BTreeMap::new();
    let (mut next_r, mut consume_r) = (0usize, 0usize);
    let mut drafted: u64 = 0;
    let mut accepted: u64 = 0;
    let mut io_steps: u64 = 0;
    let mut halt_verified = false;
    let mut draft_done = false;
    let mut draft_err: Option<String> = None;
    let mut rejected: Option<String> = None;
    let mut prev_end: Option<([f64; 4], String)> = None;
    let (mut draft_s, mut verify_s, mut orch_s) = (0.0f64, 0.0f64, 0.0f64);
    let t_start = Instant::now();
    let mut last_print = 0.0;
    let mut frames_json: Vec<String> = Vec::new();
    let mut equal_committed = 0usize;
    let (mut composed_bytes, mut raw_delta_bytes) = (0u64, 0u64);
    let mut with_committed = 0usize;
    'outer: while let Ok(m) = up_rx.recv() {
        let tm = Instant::now();
        match m {
            Up::Round(mut rd, dt) => {
                draft_s += dt;
                if rd.n > 0 {
                    let r = next_r;
                    next_r += 1;
                    // C2 across rounds: seed with the previous round's last proposed state / seam state
                    if let Some((st, ex)) = &prev_end {
                        rd.start = *st;
                        rd.ext0 = ex.clone();
                    }
                    if let Some(t) = tamper.as_mut() {
                        t.apply(r, &mut rd, drafted);
                    }
                    let l = rd.n;
                    let w = rd.states.len() - 4; // == 4 * l - 4 (rule C1': the claimed end state)
                    prev_end = Some(([rd.states[w] as f64, rd.states[w + 1] as f64, rd.states[w + 2] as f64, rd.states[w + 3] as f64], rd.end_ext.clone()));
                    drafted += l as u64;
                    let wi = r % workers;
                    raw_delta_bytes += rd.d_addr.len() as u64;
                    let rd = Arc::new(rd);
                    if workers > 1 {
                        if apply_mode == "raw" {
                            for (i, tx) in vtx.iter().enumerate() {
                                if i != wi {
                                    tx.send(Down::ApplyRaw(rd.clone())).unwrap();
                                }
                            }
                        } else {
                            let c = Arc::new(dedup.compose(&rd.d_addr, &rd.d_val));
                            composed_bytes += c.0.len() as u64;
                            for (i, tx) in vtx.iter().enumerate() {
                                if i != wi {
                                    tx.send(Down::ApplyComposed(c.clone())).unwrap();
                                }
                            }
                        }
                    }
                    vtx[wi].send(Down::Verify(r, rd)).unwrap();
                } else {
                    let _ = tok_tx.try_send(());
                }
            }
            Up::DraftEnd(e) => {
                draft_done = true;
                draft_err = e;
            }
            Up::Result(r, res, dt) => {
                verify_s += dt;
                results.insert(r, res);
                while let Some(res) = results.remove(&consume_r) {
                    accepted += res.prefix as u64;
                    io_steps += res.io_steps;
                    let wall = t_start.elapsed().as_secs_f64();
                    for chunk in &res.stdout {
                        let before = scanner.frames.len();
                        scanner.scan(chunk, accepted, wall);
                        for f in &scanner.frames[before..] {
                            let eq = want.get(&f.k).map(|w| Some(w.as_str()) == f.sha256.as_deref());
                            if eq == Some(true) {
                                equal_committed += 1;
                            }
                            if eq.is_some() {
                                with_committed += 1;
                            }
                            if !quiet {
                                eprintln!("frame {} sha {} line {} committed {:?} at {} steps, {:.2} s", f.k, f.sha256.as_deref().unwrap_or("null").get(..16).unwrap_or(""), &f.line_sha256[..8], eq, f.accepted_steps, f.wall_s);
                            }
                            frames_json.push(format!("{{\"k\":{},\"sha256\":{},\"lineSha256\":\"{}\",\"equalsCommitted\":{},\"acceptedSteps\":{},\"wallS\":{:.3}}}", f.k, f.sha256.as_deref().map(jstr).unwrap_or("null".into()), f.line_sha256, eq.map(|x| x.to_string()).unwrap_or("null".into()), f.accepted_steps, f.wall_s));
                        }
                    }
                    if res.halt_verified {
                        halt_verified = true;
                    }
                    if res.why.is_some() || res.prefix < res.n {
                        let w = res.why.clone();
                        rejected = Some(match w {
                            Some(w) => format!("{{\"round\":{},\"acceptedSteps\":{},\"check\":{},\"seg\":{},\"step\":{}}}", consume_r, accepted, jstr(&w.check), w.seg, w.step),
                            None => format!("{{\"round\":{consume_r},\"acceptedSteps\":{accepted},\"check\":\"short\"}}"),
                        });
                        break 'outer;
                    }
                    consume_r += 1;
                    let _ = tok_tx.try_send(());
                    if scanner.frames.len() >= max_frames {
                        break 'outer;
                    }
                }
                let el = t_start.elapsed().as_secs_f64();
                if !quiet && el - last_print > 5.0 {
                    last_print = el;
                    eprintln!("  accepted {accepted} drafted {drafted} {:.1}M steps/s frames {}", accepted as f64 / el / 1e6, scanner.frames.len());
                }
            }
        }
        orch_s += tm.elapsed().as_secs_f64();
        if draft_done && consume_r == next_r {
            break;
        }
    }
    let wall = t_start.elapsed().as_secs_f64();
    let all_accepted = rejected.is_none() && accepted == drafted && draft_err.is_none();
    let title_line = scanner.frames.iter().any(|f| f.line_sha256.starts_with("2e883404"));
    let stdout_sha = scanner.stdout_hash.hex();
    // fps over the frames after the first (steady gameplay rate)
    let fps = if scanner.frames.len() >= 2 {
        let a = &scanner.frames[0];
        let b = scanner.frames.last().unwrap();
        Some((scanner.frames.len() - 1) as f64 / (b.wall_s - a.wall_s))
    } else {
        None
    };
    let mirror_json = if mirror_mode {
        let st = par_stats.lock().unwrap().clone();
        format!("{{\"expanders\":{},\"expanderCpus\":{},\"selfCheck\":{},\"fastBusyS\":{:.3},\"fastSteps\":{},\"fastMirSteps\":{},\"fastSlowSteps\":{},\"fastStepsPerBusyS\":{:.0},\"expandBusyS\":{:.3},\"applyBusyS\":{:.3},\"rounds\":{}}}", expanders, expander_cpus.len(), self_check, st.fast_busy_s, st.fast_steps, st.fast_mir_steps, st.fast_slow_steps, st.fast_steps as f64 / st.fast_busy_s.max(1e-9), st.expand_busy_s, st.apply_busy_s, st.rounds)
    } else {
        "null".to_string()
    };
    let host = format!("{{\"cpus\":{},\"loadavg\":{}}}", std::thread::available_parallelism().map(|x| x.get()).unwrap_or(0), jstr(&loadavg()));
    let out = format!(
        "{{\"what\":\"native doom_rt: untrusted Rust draft + llmvm-fp64 step verifier threads\",\"rule\":{},\"signedDivmod\":{},\"mode\":{},\"workers\":{},\"K\":{},\"S\":{},\"cells\":{},\"apply\":{},\"tamper\":{},\"translated\":{},\"translatedSha256\":\"{}\",\"drafted\":{},\"acceptedSteps\":{},\"allAccepted\":{},\"draftError\":{},\"rejected\":{},\"haltVerified\":{},\"ioSteps\":{},\"stdoutBytes\":{},\"stdoutSha256\":\"{}\",\"frames\":[{}],\"framesEqualCommitted\":{},\"framesWithCommitted\":{},\"verifiedFpsAfterFirst\":{},\"titleGate\":{{\"lineSha_2e883404\":{},\"stdoutSha_f2a03561\":{},\"haltVerified\":{},\"steps_97552051\":{}}},\"wallS\":{:.3},\"setupS\":{:.3},\"acceptedStepsPerS\":{:.0},\"draftBusyS\":{:.3},\"verifyBusyS\":{:.3},\"orchBusyS\":{:.3},\"draftStepsPerBusyS\":{:.0},\"pinDraft\":{},\"niceVerifiers\":{},\"verifierCpus\":{},\"extCache\":{},\"rawDeltaBytes\":{},\"composedBytes\":{},\"mirror\":{},\"textTail\":{},\"host\":{}}}",
        jstr(if rule_c1p { "C1prime (segment-granular; opt-in)" } else { "C0-C7" }), doom_rt::fp64::signed_divmod(), jstr(&mode), workers, k, s, jstr(if cells_all { "all" } else { "sel" }), jstr(&apply_mode),
        args.get("tamper").map(|t| jstr(t)).unwrap_or("null".into()), prog.n, tsha, drafted, accepted, all_accepted,
        draft_err.as_deref().map(jstr).unwrap_or("null".into()), rejected.clone().unwrap_or("null".into()), halt_verified, io_steps,
        scanner.stdout_len, stdout_sha, frames_json.join(","), equal_committed, with_committed,
        fps.map(|x| format!("{x:.4}")).unwrap_or("null".into()),
        title_line, stdout_sha.starts_with("f2a03561"), halt_verified, accepted == 97552051,
        wall, t_start.duration_since(t_build).as_secs_f64(), accepted as f64 / wall, draft_s, verify_s, orch_s, drafted as f64 / draft_s.max(1e-9), pin_draft.map(|c| c.to_string()).unwrap_or("null".into()), nice_verifiers, verifier_cpus.len(), ext_cache, raw_delta_bytes, composed_bytes, mirror_json,
        jstr(&scanner.text_tail.chars().rev().take(600).collect::<Vec<_>>().into_iter().rev().collect::<String>()), host
    );
    println!("{out}");
    if let Some(j) = args.get("json") {
        std::fs::write(j, &out).unwrap();
    }
    std::process::exit(0);
}
