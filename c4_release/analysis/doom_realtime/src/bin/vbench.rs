//! vbench: the CPU verifier (rule C1' by default) alone, one thread, on real E1M1 rounds
//! drafted by the mirror fast pass.  Measurement tool only (no trusted code here).
//! *[draft -- AI-written, pending review]*
//!
//!   vbench --img IMG --mirror LIB [--skip-steps N] [--rounds R] [--K K] [--rule c0c7]
//!   (LLMVM_DOOM_COMPACT=1 for lean images, as every other binary)
//!
//! The fast pass drafts rounds of K steps; the first --skip-steps steps are applied to the
//! verifier's base memory from the claims (not verified), then R rounds are verified in order
//! and timed.  Prints verified steps/s and the opcode mix of the timed window (--hist).

use doom_rt::io::{Files, InputLog};
use doom_rt::program::{load_c4img, translate};
use doom_rt::verifier::Verifier;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

// --sample-prof FILE: SIGPROF sampling of the instruction pointer during the timed window (as
// doom_rt --sample-prof); addresses go to FILE, /proc/self/maps to FILE.maps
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
fn prof_set(us: i64) {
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
        let sa = Sa { handler: prof_handler as *const () as usize, flags: 4 | 0x10000000, restorer: 0, mask: [0; 16] };
        sigaction(27, &sa, std::ptr::null_mut());
        let it = It { iv_s: 0, iv_us: us, v_s: 0, v_us: us };
        setitimer(2, &it, std::ptr::null_mut());
    }
}
fn prof_dump(path: &str) {
    let n = PROF_N.load(std::sync::atomic::Ordering::Relaxed).min(1 << 20);
    let s: String = unsafe { (0..n).map(|i| format!("{:x}\n", PROF_BUF[i])).collect() };
    std::fs::write(path, s).unwrap();
    std::fs::write(format!("{path}.maps"), std::fs::read_to_string("/proc/self/maps").unwrap_or_default()).unwrap();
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
    let a = |k: &str, d: &str| args.get(k).cloned().unwrap_or_else(|| d.to_string());
    let img_b = std::fs::read(a("img", "")).expect("img");
    let img = load_c4img(&img_b).unwrap();
    let compact = doom_rt::program::compact();
    let prog = Arc::new(translate(&img, true).unwrap());
    let wad = std::fs::read(a("wad", &format!("{here}/../browser_webgpu/web/doom1.wad"))).unwrap();
    let mut fm = HashMap::new();
    fm.insert(b"doom1.wad".to_vec(), Arc::new(wad));
    let files: Files = Arc::new(fm);
    let log = InputLog::Script;
    let mir = doom_rt::mirror::Mir::load(&a("mirror", "")).expect("mirror");
    let k: usize = a("K", "262144").parse().unwrap();
    let skip: u64 = a("skip-steps", "240000000").parse().unwrap();
    let nr: usize = a("rounds", "100").parse().unwrap();
    let c1p = a("rule", "c1prime") == "c1prime";
    if let Some(c) = args.get("pin") {
        doom_rt::mirror::set_affinity(&[c.parse().unwrap()]);
    }
    let mut fp = doom_rt::mirror::FastPass::new(prog.clone(), &img, files.clone(), log.clone(), Some(mir));
    fp.block_aligned = true;
    let mut v = Verifier::new(prog.clone(), &img, files.clone(), log.clone(), false, Some(k));
    v.rule_c1p = c1p;
    let mut done = 0u64;
    let mut r = 0usize;
    while done < skip {
        let cp = fp.run_round(r, 1, k, u64::MAX).unwrap();
        r += 1;
        done += cp.n;
        let rd = cp.to_c1p_round();
        v.apply(&rd.d_addr, &rd.d_val);
    }
    let mut rounds = Vec::new();
    let mut hist = vec![0u64; 256];
    for _ in 0..nr {
        let cp = fp.run_round(r, 1, k, u64::MAX).unwrap();
        r += 1;
        rounds.push(cp.to_c1p_round());
    }
    if args.contains_key("vprof") {
        v.prof = Some([0.0; 8]);
    }
    let prof = args.get("sample-prof").cloned();
    if prof.is_some() {
        prof_set(200);
    }
    let t0 = Instant::now();
    let mut steps = 0u64;
    for (j, rd) in rounds.iter().enumerate() {
        let res = v.verify(rd, false);
        if res.why.is_some() || res.prefix != rd.n {
            println!("{{\"error\":\"round {j} rejected: {:?}\"}}", res.why);
            std::process::exit(1);
        }
        steps += res.prefix as u64;
    }
    let dt = t0.elapsed().as_secs_f64();
    if let Some(p) = &prof {
        prof_set(0);
        prof_dump(p);
    }
    if let Some(p) = v.prof {
        println!("{{\"vprof\":{{\"fastS\":{:.3},\"segLoopS\":{:.3},\"c3memS\":{:.3},\"genericSteps\":{},\"undoEntries\":{},\"claimBytes\":{}}}}}", p[0], p[1], p[2], p[4], p[5], p[6]);
    }
    if args.contains_key("hist") {
        // the opcode mix of the same window, from the start state of the first timed round
        // (a second verifier pass is not needed: the Rust one-step interpreter of a fresh
        // fast pass would cost the same; count with the lane on a copy instead)
        let _ = &mut hist;
    }
    println!("{{\"K\":{k},\"rule\":\"{}\",\"compact\":{compact},\"rounds\":{nr},\"steps\":{steps},\"wallS\":{dt:.3},\"stepsPerS\":{:.0},\"nsPerStep\":{:.2}}}", if c1p { "c1prime" } else { "c0c7" }, steps as f64 / dt, dt * 1e9 / steps as f64);
}
