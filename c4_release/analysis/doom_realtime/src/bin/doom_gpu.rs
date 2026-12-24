//! Native driver with the GPU verifier: one untrusted draft thread (optionally pinned) + the
//! trusted orchestrator (C2 seeding, frame scan of VERIFIED stdout, tampers) + one GPU thread
//! (batches of whole rounds on CUDA lanes; every verdict decided in order by the host side of
//! src/gpu.rs, NEED_HOST segments on the unchanged CPU verifier).
//! *[draft -- AI-written, pending review]*
//!
//!   doom_gpu --mode e1m1 --frames 12 --aot /tmp/aot_e1m1/libaot_e1m1.so --json out.json
//!   doom_gpu --mode title --json t.json
//!   doom_gpu ... --tamper reg@1234567      (negative control: must be REJECTED)

use doom_rt::draft::Draft;
use doom_rt::gpu::{nvidia_smi_free_mib, wait_for_gpu, GpuCfg, GpuVerifier, Lib};
use doom_rt::io::{Files, InputLog};
use doom_rt::json;
use doom_rt::pipeline::{Dedup, Scanner, Tamper};
use doom_rt::program::{load_c4img, translate, translation_bytes};
use doom_rt::sha256::sha256_hex;
use doom_rt::verifier::{Res, Verifier};
use doom_rt::Round;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, sync_channel};
use std::sync::Arc;
use std::time::Instant;

enum Up {
    Round(Round, f64),
    NeedInput(u32),
    Key(u8, u8),
    PeerKey(u64, u8, u8),
    Tick,
    DraftEnd(Option<String>),
    Results(usize, bool, Vec<(usize, Res)>),
    CpuResult(usize, usize, Res, f64),
    GpuErr(String),
}
enum Down {
    Verify(usize, Arc<Round>),
    ApplyComposed(Arc<(Vec<u32>, Vec<u8>)>),
    Input(u32, Vec<u8>),
}

fn arg(args: &HashMap<String, String>, k: &str, d: &str) -> String {
    args.get(k).cloned().unwrap_or_else(|| d.to_string())
}
fn jstr(s: &str) -> String {
    let mut o = String::new();
    json::write_str(&mut o, s.as_bytes());
    o
}
fn loadavg() -> String {
    std::fs::read_to_string("/proc/loadavg").unwrap_or_default().trim().to_string()
}

extern "C" {
    fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
}
fn set_affinity(cpus: &[usize]) -> bool {
    let mut m = [0u64; 16];
    for &c in cpus {
        m[c / 64] |= 1u64 << (c % 64);
    }
    unsafe { sched_setaffinity(0, std::mem::size_of_val(&m), m.as_ptr()) == 0 }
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
fn pin_to(cpu: usize) -> bool {
    let mut m = [0u64; 16];
    m[cpu / 64] |= 1u64 << (cpu % 64);
    unsafe { sched_setaffinity(0, std::mem::size_of_val(&m), m.as_ptr()) == 0 }
}

fn gpu_stats_json(st: &doom_rt::gpu::GpuStats, mismatch: Option<usize>) -> String {
    format!(
        "{{\"batches\":{},\"lanes\":{},\"gpuSteps\":{},\"hostFallbackSegs\":{},\"hostFallbackSteps\":{},\"gpuKernelS\":{:.3},\"stageS\":{:.3},\"waitS\":{:.3},\"hostCheckS\":{:.3},\"laneStatus\":{{\"ok\":{},\"c1\":{},\"c4\":{},\"c6\":{},\"c3mem\":{},\"needHost\":{}}},\"baseVsHostMismatchBytes\":{}}}",
        st.batches, st.lanes, st.gpu_steps, st.host_segs, st.host_steps, st.gpu_ms / 1000.0, st.stage_s, st.wait_s, st.host_check_s,
        st.host_status[0], st.host_status[1], st.host_status[2], st.host_status[3], st.host_status[4], st.host_status[5],
        mismatch.map(|m| m.to_string()).unwrap_or("null".into())
    )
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
    let k: usize = arg(&args, "K", "1024").parse().unwrap();
    let s: usize = arg(&args, "S", "128").parse().unwrap();
    let cells_s = arg(&args, "cells", "conv");
    // --rule c1prime: rule C1' (segment-granular; opt-in); default rule C0-C7
    let rule_c1p = arg(&args, "rule", "c0c7") == "c1prime";
    // --block-aligned: rule C1' rounds end at a block boundary (lengths <= K vary)
    let block_aligned = args.contains_key("block-aligned");
    let cells_all = cells_s == "all";
    let cells_mode: i32 = match cells_s.as_str() { "all" => 1, "sel" => 2, _ => 0 };
    // LLMVM_MACHINE=fp32 | mixed: the limb kernels (DOOM_REALTIME_2 §C)
    let cells_mode: i32 = match doom_rt::limb::machine() { 1 => 3, 2 => 4, _ => cells_mode };
    assert!(!(doom_rt::macros::mx() && cells_mode == 1), "--cells all is not ported to CUDA for the mx machine");
    let max_steps: u64 = args.get("steps").map(|x| x.parse().unwrap()).unwrap_or(u64::MAX);
    let max_frames: usize = args.get("frames").map(|x| x.parse().unwrap()).unwrap_or(usize::MAX);
    let batch_steps: usize = arg(&args, "batch-steps", "16777216").parse().unwrap();
    let min_batch: usize = arg(&args, "min-batch-steps", "2097152").parse().unwrap();
    let max_lanes: usize = arg(&args, "max-lanes", &(batch_steps / k + 2 * s).to_string()).parse().unwrap();
    let tbits: i32 = arg(&args, "tbits", "11").parse().unwrap();
    let block: i32 = arg(&args, "block", "128").parse().unwrap();
    let max_d: usize = arg(&args, "max-d", "4194304").parse().unwrap();
    let pin_draft: Option<usize> = args.get("pin-draft").map(|x| x.parse().unwrap());
    let verifier_cpus: Vec<usize> = args.get("verifier-cpus").map(|x| parse_cpus(x)).unwrap_or_default();
    let gpu_pref: Option<i32> = args.get("gpu").and_then(|x| x.parse().ok());
    let lib_path = arg(&args, "lib", "/tmp/doom_gpu_target/libgpu_verify.so");
    let quiet = args.contains_key("quiet");
    // round shapes: GPU rounds (K, S); with CPU verifier threads the draft makes (cpu-K, cpu-S)
    // rounds while those threads have room (a scheduling choice of the untrusted draft)
    let cpu_k: usize = arg(&args, "cpu-K", "8192").parse().unwrap();
    let cpu_s: usize = arg(&args, "cpu-S", "32").parse().unwrap();
    let kmax = k.max(cpu_k);
    let rounds_per_batch = batch_steps.div_ceil(s * k).max(1);
    let inflight: usize = arg(&args, "inflight", &(3 * rounds_per_batch + 4).to_string()).parse().unwrap();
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
    // --events SPEC: keys mode with live key events (interactivity harness, rule C1' draft):
    //   poisson:MEAN_MS:SEED | trace:NAME:SEED (idle | walk | combat | turns) | script (the
    //   committed batches through keys mode)
    // --view: live play in this terminal (keyboard in, verified frames out)
    // --input-peer tcp:HOST:PORT | unix:PATH | cmd:COMMAND: closed-loop play (src/peer.rs): the
    //   peer sees every verified frame and sends key events at any time
    let view = args.contains_key("view");
    let peer_spec = args.get("input-peer").cloned();
    let events_s = if view {
        Some("live".to_string())
    } else if let Some(p) = &peer_spec {
        Some(format!("peer:{p}"))
    } else {
        args.get("events").cloned()
    };
    let keys_mode = events_s.is_some();
    // --events file:KEYS.bin: replay a committed input log (u32 batch, u32 length, bytes)*
    //   exactly -- batch k is committed when the draft reads it (under --lead), so the run's
    //   committed log equals the file and its frames compare with any reference on that file
    let file_batches: Option<HashMap<u32, Vec<u8>>> = events_s.as_deref().and_then(|e| e.strip_prefix("file:")).map(|p| {
        let b = std::fs::read(p).expect("--events file:");
        let (mut m, mut o) = (HashMap::new(), 0usize);
        while o + 8 <= b.len() {
            let k = u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
            let l = u32::from_le_bytes(b[o + 4..o + 8].try_into().unwrap()) as usize;
            m.insert(k, b[o + 8..o + 8 + l].to_vec());
            o += 8 + l;
        }
        m
    });
    let script_keys = events_s.as_deref() == Some("script") || file_batches.is_some();
    let batch_of = |kb: u32| -> Vec<u8> {
        match &file_batches {
            Some(m) => m.get(&kb).cloned().unwrap_or_else(|| vec![0xff, 0x00]),
            None => doom_rt::io::batch_for_frame(kb),
        }
    };
    let log = if keys_mode {
        let mut m0 = HashMap::new();
        m0.insert(0u32, if script_keys { batch_of(0) } else { vec![0xff, 0x00] });
        InputLog::Keys(m0)
    } else if mode == "e1m1" {
        InputLog::Script
    } else {
        InputLog::None
    };
    let want: BTreeMap<usize, String> = if mode == "e1m1" {
        let r = json::parse(&std::fs::read(&ref_path).expect("ref")).expect("ref json");
        r.get("frames")
            .and_then(|f| f.arr())
            .map(|a| a.iter().filter_map(|f| Some((f.get("frame")?.int()? as usize, String::from_utf8(f.get("sha256")?.str()?.to_vec()).ok()?))).collect())
            .unwrap_or_default()
    } else {
        BTreeMap::new()
    };
    let aot = args.get("aot").map(|p| {
        let a = doom_rt::aot::Aot::load(p).expect("aot");
        assert_eq!(a.n as usize, prog.n, "AOT library is for a different program");
        a
    });

    let ext_cache = !args.contains_key("no-ext-cache");
    if args.contains_key("draft-only") {
        // the untrusted draft alone (no verifier): steps/s and where its time goes
        if let Some(c) = pin_draft { pin_to(c); }
        let mut d = Draft::new(prog.clone(), &img, files.clone(), log.clone());
        d.aot = aot;
        d.ext_cache = ext_cache;
        d.prof = Some([0.0; 4]);
        let recycle = args.contains_key("recycle");
        let t0 = Instant::now();
        let mut total = 0u64;
        let mut sc = Scanner::new();
        let mut segs = 0usize;
        loop {
            let r = d.run_round(s, k, max_steps - total).expect("draft");
            total += r.n as u64;
            segs += r.seg_len.len();
            for o in &r.outs { sc.scan(o, total, t0.elapsed().as_secs_f64()); }
            let end = r.n == 0 || r.halted || total >= max_steps || sc.frames.len() >= max_frames;
            if recycle { d.pool.push(r.states); }
            if end { break; }
        }
        let dt = t0.elapsed().as_secs_f64();
        let p = d.prof.unwrap();
        let eq = sc.frames.iter().filter(|f| want.get(&f.k).map(|w| Some(w.as_str()) == f.sha256.as_deref()) == Some(true)).count();
        println!("{{\"draftOnly\":true,\"mode\":{},\"K\":{k},\"S\":{s},\"pin\":{},\"extCache\":{ext_cache},\"recycle\":{recycle},\"steps\":{total},\"segments\":{segs},\"wallS\":{dt:.3},\"stepsPerS\":{:.0},\"aotS\":{:.3},\"extS\":{:.3},\"dvalS\":{:.3},\"allocS\":{:.3},\"aotSteps\":{},\"frames\":{},\"framesEqualCommitted\":{eq},\"stdoutSha256\":\"{}\",\"loadavg\":{}}}",
            jstr(&mode), pin_draft.map(|c| c.to_string()).unwrap_or("null".into()), total as f64 / dt, p[0], p[1], p[2], p[3], d.aot_steps, sc.frames.len(), sc.stdout_hash.hex(), jstr(&loadavg()));
        return;
    }
    // ---------------- GPU (wait for free memory) ----------------
    let cfg = GpuCfg { max_lanes, max_steps: batch_steps + 2 * s * k, max_d, tbits, tcap: (3u32 << tbits) / 4, put_cap: k as u32, block, cells: cells_mode };
    // device bytes (approx): own tables 10 B/slot/lane, 2 slots x (states 16 B/step + compact puts 5 B/step + deltas 5 B), overlay ~24 B/delta, base
    let need = (cfg.max_lanes as u64 * (10u64 << tbits) + cfg.max_lanes as u64 * 5 * k as u64 + 2 * (21 * cfg.max_steps as u64 + 5 * max_d as u64) + 30 * max_d as u64 + img.mem_size as u64 + (1 << 28)) >> 20;
    let smi0 = nvidia_smi_free_mib();
    // --gpus 0,1: one verifier thread per listed device (each with its own copy of the CUDA
    // library, so each has its own host-side context); default: one device (--gpu or the freest)
    let gpu_list: Vec<Option<i32>> = match args.get("gpus") {
        // --gpus none (opt-in): no GPU at all; every round goes to the CPU verifier threads
        // (--cpu-workers N >= 1 required).  *[draft -- AI-written, pending review]*
        Some(l) if l.as_str() == "none" => Vec::new(),
        Some(l) => l.split(',').map(|x| Some(x.parse::<i32>().unwrap())).collect(),
        None => vec![gpu_pref],
    };
    let mut devs: Vec<i32> = Vec::new();
    let mut libs: Vec<Lib> = Vec::new();
    let mut dev_infos: Vec<String> = Vec::new();
    for (gi, pref) in gpu_list.iter().enumerate() {
        let dev = match wait_for_gpu(need + 512, arg(&args, "gpu-wait-s", "7200").parse().unwrap(), *pref) {
            Some(d) => d,
            None => {
                println!("{{\"error\":\"no GPU with {need} MiB free\",\"smi\":{:?}}}", format!("{smi0:?}"));
                std::process::exit(2);
            }
        };
        let lp = if gi == 0 {
            lib_path.clone()
        } else {
            let c = format!("{lib_path}.copy{gi}.so");
            std::fs::copy(&lib_path, &c).expect("copy gpu lib");
            c
        };
        let lib = Lib::load(&lp).expect("gpu lib");
        unsafe { (lib.set_device)(dev) };
        let calib = lib.calib();
        let di = format!("{{\"dev\":{dev},\"info\":{},\"calib\":{{\"fp64Gflops\":{:.1},\"chaseNs\":{:.0},\"randLoadsGps\":{:.2}}}}}", lib.device_info(), calib.0, calib.1, calib.2);
        eprintln!("device {di}");
        devs.push(dev);
        libs.push(lib);
        dev_infos.push(di);
    }
    let ngpu = libs.len();
    let dev_info = if ngpu == 1 { dev_infos[0].clone() } else { format!("[{}]", dev_infos.join(",")) };
    let t_build = Instant::now();
    if args.contains_key("bench-gpu") {
        let lib = libs[0];
        // GPU verifier alone on the first --steps drafted steps (rounds pre-drafted, batches one at a time)
        let mut d = Draft::new(prog.clone(), &img, files.clone(), log.clone());
        d.aot = aot;
        let lim = if max_steps == u64::MAX { 100_000_000 } else { max_steps };
        let mut rounds: Vec<Round> = Vec::new();
        let mut total = 0u64;
        let mut prev: Option<([f64; 4], String)> = None;
        while total < lim {
            let mut r = d.run_round(s, k, lim - total).expect("draft");
            if r.n == 0 { break; }
            if let Some((st, ex)) = &prev { r.start = *st; r.ext0 = ex.clone(); }
            let l = r.n;
            prev = Some(([r.states[4 * l - 4] as f64, r.states[4 * l - 3] as f64, r.states[4 * l - 2] as f64, r.states[4 * l - 1] as f64], r.end_ext.clone()));
            total += l as u64;
            let h = r.halted;
            rounds.push(r);
            if h { break; }
        }
        let host = Verifier::new(prog.clone(), &img, files.clone(), log.clone(), cells_all, Some(k));
        let mut gv = GpuVerifier::new(lib, host, cfg).expect("gpu init");
        let t0 = Instant::now();
        let mut acc = 0u64;
        let mut ri = 0usize;
        let mut it = rounds.into_iter().peekable();
        let overlap = args.contains_key("overlap");
        let mut rej = None;
        let mut batch_ms = Vec::new();
        'b: loop {
            let mut b = Vec::new();
            let mut st = 0usize;
            let mut nd = 0usize;
            let mut nl = 0usize;
            while let Some(r) = it.peek() {
                if !b.is_empty() && (st + r.n > batch_steps || nd + r.d_addr.len() > cfg.max_d || nl + r.seg_len.len() > cfg.max_lanes) { break; }
                st += r.n;
                nd += r.d_addr.len();
                nl += r.seg_len.len();
                b.push((ri, Arc::new(it.next().unwrap())));
                ri += 1;
            }
            if b.is_empty() && gv.in_flight() == 0 { break; }
            if !b.is_empty() { gv.submit(b).expect("submit"); }
            if gv.in_flight() >= if overlap && it.peek().is_some() { 2 } else { 1 } {
                let ms0 = gv.stats.gpu_ms;
                for (_, res) in gv.complete_oldest().expect("complete") {
                    acc += res.prefix as u64;
                    if res.why.is_some() { rej = res.why.clone(); break 'b; }
                }
                batch_ms.push(gv.stats.gpu_ms - ms0);
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        if let Some(c) = lib.counts(&lib_path) { eprintln!("counts steps {} view {} bsearch {} ownprobe {} ohash {}  per step: view {:.3} bs {:.3} own {:.3} oh {:.3}; warp step cycles {:.0} check cycles {:.0}", c[0], c[1], c[2], c[3], c[4], c[1] as f64 / c[0] as f64, c[2] as f64 / c[0] as f64, c[3] as f64 / c[0] as f64, c[4] as f64 / c[0] as f64, c[5] as f64 / c[7] as f64, c[6] as f64 / c[7] as f64); }
        let st = gv.stats.clone();
        println!("{{\"benchGpu\":true,\"mode\":{},\"K\":{k},\"S\":{s},\"batchSteps\":{batch_steps},\"tbits\":{tbits},\"block\":{block},\"steps\":{total},\"accepted\":{acc},\"rejected\":{},\"wallS\":{dt:.3},\"stepsPerS\":{:.0},\"gpuKernelS\":{:.3},\"gpuStepsPerKernelS\":{:.0},\"hostFallbackSegs\":{},\"hostFallbackSteps\":{},\"stageS\":{:.3},\"waitS\":{:.3},\"hostCheckS\":{:.3},\"lanes\":{},\"batchMs\":{:?},\"device\":{dev_info},\"smi\":{},\"loadavg\":{}}}",
            jstr(&mode), rej.map(|w| jstr(&w.check)).unwrap_or("null".into()), acc as f64 / dt, st.gpu_ms / 1000.0, st.gpu_steps as f64 / (st.gpu_ms / 1000.0), st.host_segs, st.host_steps, st.stage_s, st.wait_s, st.host_check_s, st.lanes,
            batch_ms.iter().map(|x| (x * 10.0).round() / 10.0).collect::<Vec<_>>(), jstr(&format!("{:?}", nvidia_smi_free_mib())), jstr(&loadavg()));
        return;
    }

    // ---------------- threads ----------------
    // the orchestrator (this thread) and every thread it spawns start on the verifier CPUs;
    // only the draft re-pins itself (--pin-draft), so nothing else time-shares the draft's core
    if !verifier_cpus.is_empty() && !args.contains_key("no-pin-main") {
        set_affinity(&verifier_cpus);
    }
    let (up_tx, up_rx) = channel::<Up>();
    let (tok_tx, tok_rx) = sync_channel::<()>(inflight + 1);
    let (rec_tx, rec_rx) = channel::<Vec<u32>>();
    for _ in 0..inflight {
        tok_tx.send(()).unwrap();
    }
    // optional CPU verifier threads next to the GPU (the unchanged CPU verifier, as doom_rt)
    let cpu_workers: usize = arg(&args, "cpu-workers", "0").parse().unwrap();
    let cpu_q: usize = arg(&args, "cpu-queue", "2").parse().unwrap();
    let mut vtx: Vec<std::sync::mpsc::Sender<Down>> = Vec::new();
    for w in 0..cpu_workers {
        let (tx, rx) = channel::<Down>();
        vtx.push(tx);
        let up = up_tx.clone();
        let (prog, files, log) = (prog.clone(), files.clone(), log.clone());
        let img_b = img_bytes.clone();
        let vc = verifier_cpus.clone();
        std::thread::spawn(move || {
            if !vc.is_empty() {
                set_affinity(&vc);
            }
            let img = load_c4img(&img_b).unwrap();
            let mut v = Verifier::new(prog, &img, files, log, cells_all, Some(kmax));
            v.rule_c1p = rule_c1p;
            drop(img_b);
            while let Ok(m) = rx.recv() {
                match m {
                    Down::Verify(r, rd) => {
                        let t0 = Instant::now();
                        let res = v.verify(&rd, r == 0);
                        if up.send(Up::CpuResult(w, r, res, t0.elapsed().as_secs_f64())).is_err() {
                            return;
                        }
                    }
                    Down::ApplyComposed(c) => v.apply(&c.0, &c.1),
                    Down::Input(kb, b) => v.add_input(kb, b),
                }
            }
        });
    }
    let mut cpu_pending = vec![0usize; cpu_workers];
    let mut dedup = Dedup::new();
    let mut cpu_rounds = 0usize;
    let mut cpu_verify_s = 0.0f64;
    // batches each GPU OWNS (its lanes carry verdicts) that are not yet decided
    let mut gpu_owned: Vec<usize> = vec![0; ngpu];
    // CPU-shaped rounds drafted but not yet decided (the draft makes CPU-shaped rounds while < cap)
    let cpu_outstanding = Arc::new(AtomicUsize::new(0));
    let gpu_stats: Vec<Arc<std::sync::Mutex<String>>> = (0..ngpu).map(|_| Arc::new(std::sync::Mutex::new(String::new()))).collect();
    // keys mode: committed batches, read by the GPU threads' host verifiers before each batch
    let shared_inputs: Arc<std::sync::Mutex<Vec<(u32, Vec<u8>)>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut gtx: Vec<std::sync::mpsc::Sender<(bool, Vec<(usize, Arc<Round>, bool)>)>> = Vec::new();
    let mut gpu_handles = Vec::new();
    for gi in 0..ngpu {
        let (gtx1, grx) = channel::<(bool, Vec<(usize, Arc<Round>, bool)>)>();
        gtx.push(gtx1);
        let lib = libs[gi];
        let dev = devs[gi];
        let up = up_tx.clone();
        let (prog, files, log) = (prog.clone(), files.clone(), log.clone());
        let img_b = img_bytes.clone();
        let rec = rec_tx.clone();
        let gstats = gpu_stats[gi].clone();
        let cross = args.contains_key("cross-check-base");
        let sh_in = shared_inputs.clone();
        let vc = verifier_cpus.clone();
        gpu_handles.push(std::thread::spawn(move || {
            if !vc.is_empty() {
                set_affinity(&vc);
            }
            // the CUDA runtime's current device is per host thread
            unsafe { (lib.set_device)(dev) };
            let img = load_c4img(&img_b).unwrap();
            let mut host = Verifier::new(prog, &img, files, log, cells_all, Some(kmax));
            host.rule_c1p = rule_c1p;
            let mut gv = match GpuVerifier::new(lib, host, cfg) {
                Ok(g) => g,
                Err(e) => {
                    let _ = up.send(Up::GpuErr(e));
                    return;
                }
            };
            let mut open = true;
            let mut rejected = false;
            let mut own_q: std::collections::VecDeque<bool> = Default::default();
            let mut seen_inputs = 0usize;
            loop {
                {
                    let si = sh_in.lock().unwrap();
                    while seen_inputs < si.len() {
                        gv.host.add_input(si[seen_inputs].0, si[seen_inputs].1.clone());
                        seen_inputs += 1;
                    }
                }
                // keep up to two batches on the GPU
                while open && gv.in_flight() < 2 {
                    let got = if gv.in_flight() == 0 {
                        grx.recv().ok()
                    } else {
                        match grx.try_recv() {
                            Ok(b) => Some(b),
                            Err(std::sync::mpsc::TryRecvError::Empty) => break,
                            Err(std::sync::mpsc::TryRecvError::Disconnected) => None,
                        }
                    };
                    match got {
                        Some((own, b)) => {
                            if !rejected {
                                own_q.push_back(own);
                                if let Err(e) = gv.submit_mixed(b) {
                                    let _ = up.send(Up::GpuErr(e));
                                    return;
                                }
                            }
                        }
                        None => open = false,
                    }
                }
                if gv.in_flight() == 0 {
                    if open {
                        continue;
                    }
                    break;
                }
                // keys mode: the batch a READ in this GPU batch needs was committed before the
                // round was drafted; pick it up right before the host decides (not only at the
                // top of the loop: the round may have arrived while this thread was blocked)
                {
                    let si = sh_in.lock().unwrap();
                    while seen_inputs < si.len() {
                        gv.host.add_input(si[seen_inputs].0, si[seen_inputs].1.clone());
                        seen_inputs += 1;
                    }
                }
                match gv.complete_oldest() {
                    Ok(v) => {
                        if v.iter().any(|x| x.1.why.is_some() || x.1.prefix < x.1.n) {
                            rejected = true;
                        }
                        for r in gv.done_rounds.drain(..) {
                            if let Ok(rd) = Arc::try_unwrap(r) {
                                let _ = rec.send(rd.states);
                            }
                        }
                        *gstats.lock().unwrap() = gpu_stats_json(&gv.stats, None);
                        let own = own_q.pop_front().unwrap_or(true);
                        if up.send(Up::Results(gi, own, v)).is_err() {
                            return;
                        }
                    }
                    Err(e) => {
                        let _ = up.send(Up::GpuErr(e));
                        return;
                    }
                }
            }
            let mismatch = if cross && !rejected { Some(gv.cross_check_base()) } else { None };
            *gstats.lock().unwrap() = gpu_stats_json(&gv.stats, mismatch);
        }));
    }
    // send a closed batch: the least-loaded GPU owns it; every other GPU gets the same rounds as
    // pseudo-lanes (claimed deltas only, in order -- as the CPU threads apply other rounds' claims)
    // --owner rr: round-robin ownership (the tamper gates use it so both GPUs own batches)
    let owner_rr = arg(&args, "owner", "least") == "rr";
    let rr = std::cell::Cell::new(0usize);
    let send_batch = |batch: Vec<(usize, Arc<Round>, bool)>, owned: &mut Vec<usize>| {
        let owner = if owner_rr {
            let o = rr.get() % owned.len();
            rr.set(rr.get() + 1);
            o
        } else {
            (0..owned.len()).min_by_key(|&g| owned[g]).unwrap()
        };
        owned[owner] += 1;
        for (g, tx) in gtx.iter().enumerate() {
            if g == owner {
                continue;
            }
            tx.send((false, batch.iter().map(|(r, rd, _)| (*r, rd.clone(), true)).collect())).unwrap();
        }
        gtx[owner].send((true, batch)).unwrap();
    };
    // draft
    let mirror_mode = args.contains_key("mirror");
    let par_stats0 = Arc::new(std::sync::Mutex::new(doom_rt::mirror::ParStats::default()));
    let par_stats = Arc::new(std::sync::Mutex::new(doom_rt::mirror::ParStats::default()));
    let expanders: usize = arg(&args, "expanders", "3").parse().unwrap();
    let expander_cpus: Vec<usize> = args.get("expander-cpus").map(|x| parse_cpus(x)).unwrap_or_default();
    let (in_tx, in_rx0) = channel::<(u32, Vec<u8>)>();
    let mut in_rx_opt = if keys_mode { Some(in_rx0) } else { None };
    if rule_c1p {
        // rule C1' (segment-granular; opt-in): the fast pass alone, each round = S segments
        // run back to back, each segment claiming its end state, seam, stdout and store set
        let mir = args.get("mirror").filter(|p| p.as_str() != "none").map(|p| {
            let m = doom_rt::mirror::Mir::load(p).expect("mirror");
            assert_eq!(m.n as usize, prog.n, "mirror library is for a different program");
            m
        });
        let up = up_tx.clone();
        let cpu_out = cpu_outstanding.clone();
        let cpu_cap = cpu_workers * arg(&args, "cpu-queue", "2").parse::<usize>().unwrap();
        let (prog, files, log) = (prog.clone(), files.clone(), log.clone());
        let img_b = img_bytes.clone();
        let stats = par_stats0.clone();
        let ckt: Option<(String, usize)> = args.get("ckpt-tamper").map(|t| { let (a, b) = t.split_once('@').unwrap(); (a.to_string(), b.parse().unwrap()) });
        drop(rec_rx);
        let in_rx = in_rx_opt.take();
        std::thread::spawn(move || {
            if let Some(c) = pin_draft {
                pin_to(c);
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
                let cpu_shape = cpu_cap > 0 && cpu_out.load(Ordering::SeqCst) < cpu_cap;
                if cpu_shape {
                    cpu_out.fetch_add(1, Ordering::SeqCst);
                }
                let (rs, rk) = if cpu_shape { (cpu_s, cpu_k) } else { (s, k) };
                let t0 = Instant::now();
                let mut cps = Vec::with_capacity(rs);
                let mut err = None;
                let mut seg = 0usize;
                while seg < rs {
                    match fp.run_round(r, 1, rk, max_steps - drafted) {
                        Ok(cp) if cp.n == 0 && cp.need_input.is_some() && in_rx.is_some() => {
                            // keys mode: the fast pass is at a READ whose batch is not committed
                            if !cps.is_empty() {
                                // close this round at the input wait (its last segment ends at it)
                                break;
                            }
                            let want = cp.need_input.unwrap();
                            if up.send(Up::NeedInput(want)).is_err() {
                                return;
                            }
                            loop {
                                let Ok((kb, b)) = in_rx.as_ref().unwrap().recv() else { return };
                                if let InputLog::Keys(m) = &mut fp.log {
                                    m.insert(kb, b);
                                }
                                if kb == want {
                                    break;
                                }
                            }
                        }
                        Ok(cp) => {
                            seg += 1;
                            drafted += cp.n;
                            let stop = cp.n == 0 || cp.halted || drafted >= max_steps || cp.need_input.is_some();
                            if cp.n > 0 {
                                cps.push(cp);
                            }
                            if stop {
                                break;
                            }
                        }
                        Err(e) => {
                            err = Some(e);
                            break;
                        }
                    }
                }
                if let Some(e) = err {
                    let _ = up.send(Up::DraftEnd(Some(e)));
                    return;
                }
                if cps.is_empty() {
                    let _ = up.send(Up::DraftEnd(None));
                    return;
                }
                let t_run = t0.elapsed().as_secs_f64();
                let last_n = cps.last().map_or(0, |c| c.n);
                let mut rd = doom_rt::mirror::c1p_round_from(cps);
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
                    st.expand_busy_s += t_run; // (rule C1': the fast pass's run_round share of fast_busy_s)
                    st.fast_steps = fp.steps;
                    st.rounds += 1;
                }
                r += 1;
                let end = rd.halted || drafted >= max_steps || (last_n == 0 && rd.need_input.is_none());
                if up.send(Up::Round(rd, dt)).is_err() {
                    return;
                }
                if end {
                    let _ = up.send(Up::DraftEnd(None));
                    return;
                }
            }
        });
    } else if mirror_mode {
        // checkpoint-parallel UNTRUSTED draft (src/mirror.rs): fast pass + expanders, rounds
        // in order; the same per-round shape choice as the sequential draft thread below
        let mir = args.get("mirror").filter(|p| p.as_str() != "none").map(|p| {
            let m = doom_rt::mirror::Mir::load(p).expect("mirror");
            assert_eq!(m.n as usize, prog.n, "mirror library is for a different program");
            m
        });
        let up = up_tx.clone();
        let cpu_out = cpu_outstanding.clone();
        let cpu_cap = cpu_workers * arg(&args, "cpu-queue", "2").parse::<usize>().unwrap();
        let shape = Box::new(move || {
            let cpu_shape = cpu_cap > 0 && cpu_out.load(Ordering::SeqCst) < cpu_cap;
            if cpu_shape {
                cpu_out.fetch_add(1, Ordering::SeqCst);
            }
            if cpu_shape { (cpu_s, cpu_k) } else { (s, k) }
        });
        let cfg = doom_rt::mirror::ParCfg { expanders, max_steps, pin_fast: pin_draft, expander_cpus: expander_cpus.clone(), self_check: args.contains_key("self-check"), inputs: None, ckpt_tamper: args.get("ckpt-tamper").map(|t| { let (a, b) = t.split_once('@').unwrap(); (a.to_string(), b.parse().unwrap()) }), expander_check: !args.contains_key("no-expander-check"), pool: None, local_states: args.contains_key("local-states"), ext_cache: args.contains_key("ext-cache") || args.contains_key("mirror-ext-cache") };
        let rx = doom_rt::mirror::spawn(prog.clone(), Arc::new(img_bytes.clone()), files.clone(), log.clone(), mir, aot, cfg, tok_rx, shape, par_stats.clone());
        drop(rec_rx);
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
        let cpu_out = cpu_outstanding.clone();
        let cpu_cap = cpu_workers * arg(&args, "cpu-queue", "2").parse::<usize>().unwrap();
        std::thread::spawn(move || {
            if let Some(c) = pin_draft {
                pin_to(c);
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
                    if d.pool.len() < 256 {
                        d.pool.push(b);
                    }
                }
                let t0 = Instant::now();
                let cpu_shape = cpu_cap > 0 && cpu_out.load(Ordering::SeqCst) < cpu_cap;
                if cpu_shape {
                    cpu_out.fetch_add(1, Ordering::SeqCst);
                }
                let (rs, rk) = if cpu_shape { (cpu_s, cpu_k) } else { (s, k) };
                match d.run_round(rs, rk, max_steps - drafted) {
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
    // ---- keys mode: the key-event thread (started when frame 0 is verified) and a 2 ms tick
    let sched: Vec<(f64, u8, u8)> = events_s.as_deref().map(doom_rt::keys::schedule).unwrap_or_default();
    let mut key_thread: Option<Box<dyn FnOnce() + Send>> = None;
    if view {
        let up_keys = up_tx.clone();
        let (vtx_k, vrx_k) = channel::<Option<(u8, u8)>>();
        doom_rt::view::keyboard(vtx_k);
        std::thread::spawn(move || {
            while let Ok(m) = vrx_k.recv() {
                let msg = match m {
                    Some((t, k)) => Up::Key(t, k),
                    None => Up::DraftEnd(Some("viewer quit".into())),
                };
                if up_keys.send(msg).is_err() {
                    return;
                }
            }
        });
        doom_rt::view::raw_mode();
    } else if keys_mode && !script_keys {
        let up_keys = up_tx.clone();
        key_thread = Some(Box::new(move || {
            let t0 = Instant::now();
            for (t, ty, kc) in sched {
                let now = t0.elapsed().as_secs_f64();
                if t > now {
                    std::thread::sleep(std::time::Duration::from_secs_f64(t - now));
                }
                if up_keys.send(Up::Key(ty, kc)).is_err() {
                    return;
                }
            }
        }));
    }
    if keys_mode {
        let tick_up = up_tx.clone();
        std::thread::spawn(move || loop {
            std::thread::sleep(std::time::Duration::from_millis(2));
            if tick_up.send(Up::Tick).is_err() {
                return;
            }
        });
    }
    let t_peer0 = Instant::now();
    let peer_hub = peer_spec.as_ref().map(|spec| {
        let up_p = std::sync::Mutex::new(up_tx.clone());
        let pal = doom_rt::view::playpal(&std::fs::read(&wad_path).unwrap());
        let scale: usize = arg(&args, "peer-scale", "1").parse().unwrap();
        let cap: usize = arg(&args, "peer-queue", "4").parse().unwrap();
        doom_rt::peer::Hub::start(spec, pal, scale, cap, t_peer0, move |seq, _pt, ty, kc| {
            let _ = up_p.lock().unwrap().send(Up::PeerKey(seq, ty, kc));
        })
    });
    // --lead D | inf | adaptive:N (lead 1 while keys are stable, lock-step for N tics after a change)
    let lead_s = arg(&args, "lead", "inf");
    let lead_fixed: Option<i64> = if lead_s == "inf" || lead_s.starts_with("adaptive") { None } else { Some(lead_s.parse().unwrap()) };
    let adaptive_hold: Option<i64> = lead_s.strip_prefix("adaptive:").map(|x| x.parse().unwrap());
    drop(up_tx);
    drop(rec_tx);

    // ---------------- trusted orchestrator ----------------
    let mut tamper = args.get("tamper").and_then(|t| Tamper::parse(t));
    let mut pending_keys: Vec<(f64, u8, u8)> = Vec::new();
    let mut pending_seqs: Vec<Option<u64>> = Vec::new();
    // --record-keys FILE: every key event as it arrives ("seconds after frame 0 is verified, type,
    // code"), replayable by peers/doom_peer.py replay
    let record_keys = args.get("record-keys").cloned();
    let mut rec_keys: Vec<(f64, u8, u8)> = Vec::new();
    let mut frame0_t: Option<f64> = None;
    // internal latency of peer events, for the frame messages: kb -> arrival times
    let mut peer_ev: HashMap<u32, Vec<f64>> = HashMap::new();
    let mut peer_lat: std::collections::VecDeque<f64> = Default::default();
    let mut peer_fps_t: std::collections::VecDeque<f64> = Default::default();
    let mut need: Option<(u32, f64)> = None;
    let mut ev_log: Vec<(f64, u8, u8, u32)> = Vec::new();
    let mut commit_log: Vec<(u32, f64, usize, i64)> = Vec::new();
    let mut lock_until: i64 = -1;
    let max_wall_s: f64 = arg(&args, "max-wall-s", "0").parse().unwrap();
    let pal = if view { doom_rt::view::playpal(&std::fs::read(&wad_path).unwrap()) } else { Vec::new() };
    let mut view_buf: Vec<u8> = Vec::with_capacity(1 << 21);
    let mut view_lat: Option<f64> = None;
    let mut view_fps_t: std::collections::VecDeque<f64> = Default::default();
    let mut view_first_ev: HashMap<u32, f64> = HashMap::new();
    let mut stall_s = 0.0f64;
    let mut scanner = Scanner::new();
    scanner.keep_pixels = view || peer_hub.is_some();
    let (mut next_r, mut consume_r) = (0usize, 0usize);
    let mut drafted: u64 = 0;
    let mut accepted: u64 = 0;
    let mut io_steps: u64 = 0;
    let mut halt_verified = false;
    let mut draft_done = false;
    let mut draft_err: Option<String> = None;
    let mut gpu_err: Option<String> = None;
    let mut rejected: Option<String> = None;
    let mut prev_end: Option<([f64; 4], String)> = None;
    let (mut draft_s, mut orch_s) = (0.0f64, 0.0f64);
    let t_start = t_peer0;
    let mut last_print = 0.0;
    let mut frames_json: Vec<String> = Vec::new();
    let mut equal_committed = 0usize;
    let mut with_committed = 0usize;
    let mut batch: Vec<(usize, Arc<Round>, bool)> = Vec::new();
    let mut batch_steps_acc = 0usize;
    let mut batch_lanes = 0usize;
    let mut batch_nd = 0usize;
    let mut batches_sent = 0usize;
    let mut results: BTreeMap<usize, Res> = BTreeMap::new();
    let mut frames_seen = 0usize;
    let mut first_draft_round_s: Option<f64> = None;
    'outer: while let Ok(m) = up_rx.recv() {
        let tm = Instant::now();
        match m {
            Up::Tick => {}
            Up::Key(ty, kc) | Up::PeerKey(_, ty, kc) => {
                let t = t_start.elapsed().as_secs_f64();
                pending_keys.push((t, ty, kc));
                pending_seqs.push(if let Up::PeerKey(seq, ..) = m { Some(seq) } else { None });
                if record_keys.is_some() {
                    rec_keys.push((t - frame0_t.unwrap_or(t), ty, kc));
                }
            }
            Up::NeedInput(kb) => need = Some((kb, t_start.elapsed().as_secs_f64())),
            Up::Round(mut rd, dt) => {
                draft_s += dt;
                if first_draft_round_s.is_none() {
                    first_draft_round_s = Some(t_start.elapsed().as_secs_f64());
                }
                if rd.n > 0 {
                    let r = next_r;
                    next_r += 1;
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
                    // capacity: a round that would overflow the batch closes it first
                    if !batch.is_empty() && (batch_steps_acc + l > cfg.max_steps || batch_lanes + rd.seg_len.len() > cfg.max_lanes || batch_nd + rd.d_addr.len() > cfg.max_d) {
                        send_batch(std::mem::take(&mut batch), &mut gpu_owned);
                        batches_sent += 1;
                        batch_steps_acc = 0;
                        batch_lanes = 0;
                        batch_nd = 0;
                    }
                    batch_nd += rd.d_addr.len();
                    batch_lanes += rd.seg_len.len();
                    let rd = Arc::new(rd);
                    // CPU or GPU: a CPU thread with room takes it; every other CPU thread applies its claim
                    let mut on_cpu = false;
                    if cpu_workers > 0 {
                        let wbest = (0..cpu_workers).min_by_key(|&w| cpu_pending[w]).unwrap();
                        let c = Arc::new(dedup.compose(&rd.d_addr, &rd.d_val));
                        // a CPU-shaped round (first segment longer than the GPU K, or the CPU shape) goes to a CPU thread
                        let cpu_shaped = cpu_k != k && rd.seg_len[0] as usize > k;
                        if cpu_shaped || (cpu_k == k && cpu_pending[wbest] < cpu_q) || ngpu == 0 {
                            on_cpu = true;
                            cpu_pending[wbest] += 1;
                            cpu_rounds += 1;
                        }
                        if cpu_shaped && !on_cpu {
                            cpu_outstanding.fetch_sub(1, Ordering::SeqCst);
                        }
                        for (w, tx) in vtx.iter().enumerate() {
                            if on_cpu && w == wbest {
                                tx.send(Down::Verify(r, rd.clone())).unwrap();
                            } else {
                                tx.send(Down::ApplyComposed(c.clone())).unwrap();
                            }
                        }
                    }
                    if !on_cpu {
                        batch_steps_acc += l;
                    }
                    if ngpu > 0 {
                        batch.push((r, rd, on_cpu));
                    }
                } else {
                    let _ = tok_tx.try_send(());
                }
            }
            Up::DraftEnd(e) => {
                draft_done = true;
                draft_err = e;
            }
            Up::GpuErr(e) => {
                gpu_err = Some(e);
                break 'outer;
            }
            Up::CpuResult(..) | Up::Results(..) => {
                match m {
                    Up::CpuResult(w, r, res, dt) => {
                        cpu_pending[w] -= 1;
                        if cpu_k != k {
                            cpu_outstanding.fetch_sub(1, Ordering::SeqCst);
                        }
                        cpu_verify_s += dt;
                        results.insert(r, res);
                    }
                    Up::Results(g, own, v) => {
                        // every GPU decides every batch in order; only the owner's lanes carry verdicts
                        if own {
                            gpu_owned[g] -= 1;
                        }
                        for (r, res) in v {
                            results.insert(r, res);
                        }
                    }
                    _ => unreachable!(),
                }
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
                            frames_json.push(format!("{{\"k\":{},\"sha256\":{},\"lineSha256\":\"{}\",\"equalsCommitted\":{},\"acceptedSteps\":{},\"wallS\":{:.4}}}", f.k, f.sha256.as_deref().map(jstr).unwrap_or("null".into()), f.line_sha256, eq.map(|x| x.to_string()).unwrap_or("null".into()), f.accepted_steps, f.wall_s));
                            if frame0_t.is_none() {
                                frame0_t = Some(f.wall_s);
                            }
                            if f.k == 0 {
                                if let Some(kt) = key_thread.take() {
                                    std::thread::spawn(kt);
                                }
                            }
                            if view {
                                let w = f.wall_s;
                                view_fps_t.push_back(w);
                                while view_fps_t.front().is_some_and(|&t0| w - t0 > 1.0) {
                                    view_fps_t.pop_front();
                                }
                                if let Some(ta) = view_first_ev.remove(&(f.k as u32)) {
                                    view_lat = Some(w - ta);
                                }
                            }
                        }
                    }
                    // every new frame's pixels are taken here (none stay in scanner.frames)
                    let nf = scanner.frames.len();
                    let mut last_px: Option<Vec<u8>> = None;
                    for fi in frames_seen..nf {
                        let f = &mut scanner.frames[fi];
                        let Some(px) = f.pixels.take() else { continue };
                        if let Some(h) = &peer_hub {
                            let w = f.wall_s;
                            peer_fps_t.push_back(w);
                            while peer_fps_t.front().is_some_and(|&t0| w - t0 > 1.0) {
                                peer_fps_t.pop_front();
                            }
                            if let Some(v) = peer_ev.remove(&(f.k as u32)) {
                                for ta in v {
                                    peer_lat.push_back(w - ta);
                                    if peer_lat.len() > 200 {
                                        peer_lat.pop_front();
                                    }
                                }
                            }
                            let mut sl: Vec<f64> = peer_lat.iter().copied().collect();
                            sl.sort_by(|a, b| a.partial_cmp(b).unwrap());
                            let q = |p: f64| if sl.is_empty() { -1.0 } else { (sl[((p * (sl.len() - 1) as f64).round()) as usize] * 1e3) as f32 };
                            h.frame(f.k as u32, w, peer_fps_t.len() as f32, q(0.5), q(0.95), &px);
                        }
                        last_px = Some(px);
                    }
                    frames_seen = nf;
                    if view {
                        if let Some(f) = scanner.frames.last_mut() {
                            f.pixels = last_px.take();
                            if let Some(px) = f.pixels.take() {
                                view_buf.clear();
                                let st = format!("verified frame {}  |  {} verified fps (last 1 s)  |  last input -> verified frame: {}  |  port verifier, rule C1'  |  arrows/WASD move, space fire, e use, q quit", f.k, view_fps_t.len(), view_lat.map(|x| format!("{:.0} ms", x * 1e3)).unwrap_or("-".into()));
                                doom_rt::view::draw(&mut view_buf, &px, &pal, &st);
                                let _ = std::io::Write::write_all(&mut std::io::stdout(), &view_buf);
                                let _ = std::io::Write::flush(&mut std::io::stdout());
                            }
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
        // --max-wall-s: stop cleanly after this much wall time (soak runs)
        if max_wall_s > 0.0 && t_start.elapsed().as_secs_f64() > max_wall_s {
            break 'outer;
        }
        // keys mode: commit batch kb (trusted input log) under the lead policy
        if let Some((kb, since)) = need {
            let shown = scanner.frames.len() as i64;
            let lead = match (lead_fixed, adaptive_hold) {
                (Some(d), _) => Some(d),
                (None, Some(_)) => Some(if (kb as i64) <= lock_until { 0 } else { 1 }),
                (None, None) => None,
            };
            if lead.map_or(true, |d| shown >= kb as i64 - d) {
                let t = t_start.elapsed().as_secs_f64();
                let b: Vec<u8> = if script_keys {
                    batch_of(kb)
                } else {
                    let mut b = Vec::new();
                    for (i, &(ta, ty, kc)) in pending_keys.iter().enumerate() {
                        b.push(ty);
                        b.push(kc);
                        ev_log.push((ta, ty, kc, kb));
                        if let (Some(h), Some(Some(seq))) = (&peer_hub, pending_seqs.get(i)) {
                            h.ack(*seq, kb, ta, t);
                            peer_ev.entry(kb).or_default().push(ta);
                        }
                    }
                    if let Some(&(ta, _, _)) = pending_keys.first() {
                        view_first_ev.insert(kb, ta);
                    }
                    b.extend_from_slice(&[0xff, 0x00]);
                    b
                };
                if let Some(h) = adaptive_hold {
                    if !pending_keys.is_empty() {
                        lock_until = kb as i64 + h;
                    }
                }
                commit_log.push((kb, t, pending_keys.len(), kb as i64 - shown));
                pending_keys.clear();
                pending_seqs.clear();
                shared_inputs.lock().unwrap().push((kb, b.clone()));
                for tx in &vtx {
                    tx.send(Down::Input(kb, b.clone())).unwrap();
                }
                let _ = in_tx.send((kb, b));
                stall_s += t - since;
                need = None;
            }
        }
        // send the open batch when it is full, when the GPU is idle and it is big enough, or at the end
        if !batch.is_empty() {
            let idle = gpu_owned.iter().any(|&c| c == 0);
            // flush when full; when the GPU is idle and the batch is big enough OR holds the next
            // round to be consumed (otherwise in-order consumption could wait on it forever); at the end
            let holds_next = batch.first().is_some_and(|b| b.0 <= consume_r);
            if batch_steps_acc >= batch_steps || (idle && (batch_steps_acc >= min_batch || holds_next)) || draft_done {
                send_batch(std::mem::take(&mut batch), &mut gpu_owned);
                batches_sent += 1;
                batch_steps_acc = 0;
                batch_lanes = 0;
                batch_nd = 0;
            }
        }
        orch_s += tm.elapsed().as_secs_f64();
        if draft_done && consume_r == next_r {
            break;
        }
    }
    let wall = t_start.elapsed().as_secs_f64();
    if view {
        doom_rt::view::restore();
    }
    if let Some(h) = &peer_hub {
        let why = if let Some(r) = &rejected { format!("rejected {r}") } else if max_wall_s > 0.0 && wall > max_wall_s { "max-wall-s".into() } else { "end".into() };
        h.end(&why);
        h.drain(2.0);
    }
    if let Some(p) = &record_keys {
        let txt: String = rec_keys.iter().map(|(t, ty, kc)| format!("{:.4} {} {}\n", t.max(0.0), ty, kc)).collect();
        std::fs::write(p, txt).unwrap();
    }
    drop(gtx);
    let full_stop = rejected.is_none() && gpu_err.is_none() && draft_done && consume_r == next_r;
    if full_stop {
        for h in gpu_handles {
            let _ = h.join();
        }
    }
    let smi1 = nvidia_smi_free_mib();
    let all_accepted = rejected.is_none() && accepted == drafted && draft_err.is_none() && gpu_err.is_none();
    let title_line = scanner.frames.iter().any(|f| f.line_sha256.starts_with("2e883404"));
    let stdout_sha = scanner.stdout_hash.hex();
    let fps = if scanner.frames.len() >= 2 {
        let a = &scanner.frames[0];
        let b = scanner.frames.last().unwrap();
        Some((scanner.frames.len() - 1) as f64 / (b.wall_s - a.wall_s))
    } else {
        None
    };
    let host = format!("{{\"cpus\":{},\"loadavg\":{},\"smiStart\":{},\"smiEnd\":{}}}", std::thread::available_parallelism().map(|x| x.get()).unwrap_or(0), jstr(&loadavg()), jstr(&format!("{smi0:?}")), jstr(&format!("{smi1:?}")));
    if let Some(path) = args.get("dump-inputs") {
        // the committed input log: repeated (u32 batch, u32 length, bytes) -- replayable by
        // refvm (c4draft + the host rule) and refvm/c4vm32_keys.py
        let mut out = Vec::new();
        for (kb, b) in shared_inputs.lock().unwrap().iter() {
            out.extend_from_slice(&kb.to_le_bytes());
            out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            out.extend_from_slice(b);
        }
        std::fs::write(path, out).unwrap();
    }
    let keys_json = if keys_mode {
        let ft: Vec<f64> = scanner.frames.iter().map(|f| f.wall_s).collect();
        let r = doom_rt::keys::report(&ev_log, &ft, &commit_log, stall_s, &lead_s, events_s.as_deref().unwrap_or(""));
        match &peer_hub {
            Some(h) => format!(
                "{},\"peer\":{{\"connects\":{},\"keysReceived\":{},\"framesDroppedForPeer\":{},\"scale\":{}}}}}",
                &r[..r.len() - 1],
                h.connects.load(Ordering::SeqCst),
                h.keys.load(Ordering::SeqCst),
                h.dropped.load(Ordering::SeqCst),
                h.scale
            ),
            None => r,
        }
    } else {
        "null".to_string()
    };
    let gs: Vec<String> = gpu_stats.iter().map(|g| g.lock().unwrap().clone()).collect();
    let gstats = if gs.iter().any(|x| x.is_empty()) { String::new() } else if ngpu == 1 { gs[0].clone() } else { format!("[{}]", gs.join(",")) };
    let mirror_json = if rule_c1p {
        let st = par_stats0.lock().unwrap().clone();
        format!("{{\"rule\":\"C1prime (segment-granular; opt-in)\",\"fastBusyS\":{:.3},\"fastRunRoundS\":{:.3},\"fastSteps\":{},\"rounds\":{}}}", st.fast_busy_s, st.expand_busy_s, st.fast_steps, st.rounds)
    } else if mirror_mode {
        let st = par_stats.lock().unwrap().clone();
        format!("{{\"expanders\":{},\"expanderCpus\":{},\"fastBusyS\":{:.3},\"fastSteps\":{},\"fastStepsPerBusyS\":{:.0},\"expandBusyS\":{:.3},\"applyBusyS\":{:.3},\"rounds\":{}}}", expanders, expander_cpus.len(), st.fast_busy_s, st.fast_steps, st.fast_steps as f64 / st.fast_busy_s.max(1e-9), st.expand_busy_s, st.apply_busy_s, st.rounds)
    } else {
        "null".to_string()
    };
    let out = format!(
        "{{\"ngpu\":{ngpu},\"what\":\"native doom_gpu: untrusted draft + llmvm-fp64 step on CUDA lanes, verdicts decided in order on the host (sound rule C0-C7 by default, or the opt-in C1prime under --rule c1prime, which mirror.rule records; NEED_HOST segments on the CPU verifier)\",\"mode\":{},\"K\":{},\"S\":{},\"batchSteps\":{},\"cells\":{},\"pinDraft\":{},\"verifierCpus\":{},\"device\":{},\"tamper\":{},\"translated\":{},\"translatedSha256\":\"{}\",\"drafted\":{},\"acceptedSteps\":{},\"allAccepted\":{},\"draftError\":{},\"gpuError\":{},\"rejected\":{},\"haltVerified\":{},\"ioSteps\":{},\"stdoutBytes\":{},\"stdoutSha256\":\"{}\",\"frames\":[{}],\"framesEqualCommitted\":{},\"framesWithCommitted\":{},\"verifiedFpsAfterFirst\":{},\"titleGate\":{{\"lineSha_2e883404\":{},\"stdoutSha_f2a03561\":{},\"haltVerified\":{},\"steps_97552051\":{}}},\"wallS\":{:.3},\"setupS\":{:.3},\"acceptedStepsPerS\":{:.0},\"draftBusyS\":{:.3},\"orchBusyS\":{:.3},\"batchesSent\":{},\"cpuWorkers\":{},\"cpuRounds\":{},\"cpuVerifyBusyS\":{:.3},\"rounds\":{},\"mirror\":{},\"keys\":{},\"gpu\":{},\"host\":{}}}",
        jstr(&mode), k, s, batch_steps, jstr(&cells_s), pin_draft.map(|c| c.to_string()).unwrap_or("null".into()), verifier_cpus.len(), dev_info,
        args.get("tamper").map(|t| jstr(t)).unwrap_or("null".into()), prog.n, tsha, drafted, accepted, all_accepted,
        draft_err.as_deref().map(jstr).unwrap_or("null".into()), gpu_err.as_deref().map(jstr).unwrap_or("null".into()), rejected.clone().unwrap_or("null".into()), halt_verified, io_steps,
        scanner.stdout_len, stdout_sha, frames_json.join(","), equal_committed, with_committed,
        fps.map(|x| format!("{x:.4}")).unwrap_or("null".into()),
        title_line, stdout_sha.starts_with("f2a03561"), halt_verified, accepted == 97552051,
        wall, t_start.duration_since(t_build).as_secs_f64(), accepted as f64 / wall, draft_s, orch_s, batches_sent, cpu_workers, cpu_rounds, cpu_verify_s, next_r, mirror_json, keys_json,
        if gstats.is_empty() { "null".to_string() } else { gstats }, host
    );
    println!("{out}");
    if let Some(j) = args.get("json") {
        std::fs::write(j, &out).unwrap();
    }
    // _exit: skip the atexit teardown of the per-device CUDA runtime copies (two static
    // cudart instances crashed in their destructors at exit; everything is written by now)
    use std::io::Write;
    let _ = std::io::stdout().flush();
    unsafe { _exit(0) }
}
extern "C" {
    fn _exit(code: i32) -> !;
}
