//! doom_play: E1M1 with LIVE key events through the sound pipeline (llmvm-fp64 step verifier
//! threads, rule C0-C7) and the checkpoint-parallel untrusted draft (src/mirror.rs), to
//! MEASURE interactivity.  *[draft -- AI-written, pending review]*
//!
//! Doom reads one input batch per tic (keys mode of web/pipeline.js: after frame line k the
//! host owes batch k; the next fd-0 READ needs it).  A key-event thread delivers key changes
//! at wall-clock times (seeded random schedule, or the committed 26-frame script).  The
//! trusted orchestrator COMMITS batch k = every key event received and not yet committed,
//! at a time set by the lead policy:
//!
//!   --lead D      commit batch k once frames 0..k-1-D are VERIFIED (displayed), i.e. the draft
//!                 may run at most D frames ahead of the display.  D = 0 is lock-step
//!                 ("wait for input each tic"); --lead inf commits as soon as the draft asks
//!                 (the deployed web page's keyboard mode).
//!
//! Measured per key event: arrival time, the batch k it went into, and the wall time at
//! which frame k (the first frame computed after the READ of batch k) was VERIFIED.
//! The input log is trusted (the verifiers get the same committed batches); nothing about
//! the verifier changes.
//!
//!   doom_play --mirror libmir_e1m1.so --aot libaot_e1m1.so --workers 12 --expanders 3 \
//!             --frames 60 --lead 0 --events poisson:400:1 --json out.json
//!   doom_play ... --events script        (gate: the scripted batches through keys mode;
//!                                         frames must equal the committed c4vm32 hashes)

use doom_rt::io::{batch_for_frame, Files, InputLog};
use doom_rt::json;
use doom_rt::pipeline::{Dedup, Scanner, Tamper};
use doom_rt::program::{load_c4img, translate};
use doom_rt::verifier::{Res, Verifier};
use doom_rt::Round;
use std::collections::{BTreeMap, HashMap};
use std::sync::mpsc::{channel, sync_channel, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

enum Up {
    Round(Round, f64),
    NeedInput(u32),
    DraftEnd(Option<String>),
    Result(usize, Res, f64),
    Key(u8, u8),
    Tick,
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
fn loadavg() -> String {
    std::fs::read_to_string("/proc/loadavg").unwrap_or_default().trim().to_string()
}
/// splitmix64
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}
fn pct(v: &[f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let i = ((p / 100.0) * (s.len() - 1) as f64).round() as usize;
    s[i.min(s.len() - 1)]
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
    let workers: usize = arg(&args, "workers", "12").parse().unwrap();
    let expanders: usize = arg(&args, "expanders", "3").parse().unwrap();
    let k: usize = arg(&args, "K", "8192").parse().unwrap();
    let s: usize = arg(&args, "S", "32").parse().unwrap();
    let max_frames: usize = arg(&args, "frames", "40").parse().unwrap();
    let inflight: usize = arg(&args, "inflight", "128").parse().unwrap();
    let lead_s = arg(&args, "lead", "inf");
    let lead: Option<u32> = if lead_s == "inf" { None } else { Some(lead_s.parse().unwrap()) };
    let events_s = arg(&args, "events", "poisson:400:1");
    let cells_all = arg(&args, "cells", "sel") == "all";
    let verifier_cpus: Vec<usize> = args.get("verifier-cpus").map(|x| parse_cpus(x)).unwrap_or_default();
    let expander_cpus: Vec<usize> = args.get("expander-cpus").map(|x| parse_cpus(x)).unwrap_or_default();
    let pin_fast: Option<usize> = args.get("pin-draft").map(|x| x.parse().unwrap());
    let quiet = args.contains_key("quiet");
    let img_path = arg(&args, "img", &format!("{here}/../browser_webgpu/web/doom_interactive_level32.c4img"));
    let wad_path = arg(&args, "wad", &format!("{here}/../browser_webgpu/web/doom1.wad"));
    let ref_path = arg(&args, "ref", &format!("{here}/../browser_webgpu/web/doom_interactive_level32_ref.json"));
    let img_bytes = std::fs::read(&img_path).expect("image");
    let img = load_c4img(&img_bytes).expect("c4img");
    let prog = Arc::new(translate(&img, true).expect("translate"));
    let wad = std::fs::read(&wad_path).expect("wad");
    let mut fm = HashMap::new();
    fm.insert(b"doom1.wad".to_vec(), Arc::new(wad));
    let files: Files = Arc::new(fm);
    let script = events_s == "script";
    let want: BTreeMap<usize, String> = {
        let r = json::parse(&std::fs::read(&ref_path).expect("ref")).expect("ref json");
        r.get("frames")
            .and_then(|f| f.arr())
            .map(|a| a.iter().filter_map(|f| Some((f.get("frame")?.int()? as usize, String::from_utf8(f.get("sha256")?.str()?.to_vec()).ok()?))).collect())
            .unwrap_or_default()
    };
    // the trusted input log: batch 0 committed at start (no keys yet), as web/pipeline.js
    let batch0 = if script { batch_for_frame(0) } else { vec![0xff, 0x00] };
    let mut m0 = HashMap::new();
    m0.insert(0u32, batch0.clone());
    let log = InputLog::Keys(m0);
    let mir = args.get("mirror").filter(|p| p.as_str() != "none").map(|p| {
        let m = doom_rt::mirror::Mir::load(p).expect("mirror");
        assert_eq!(m.n as usize, prog.n, "mirror library is for a different program");
        m
    });
    let aot = args.get("aot").map(|p| {
        let a = doom_rt::aot::Aot::load(p).expect("aot");
        assert_eq!(a.n as usize, prog.n, "AOT library is for a different program");
        a
    });

    // ---------------- threads ----------------
    let (up_tx, up_rx) = channel::<Up>();
    let (tok_tx, tok_rx) = sync_channel::<()>(inflight + 1);
    for _ in 0..inflight {
        tok_tx.send(()).unwrap();
    }
    let mut vtx: Vec<Sender<Down>> = Vec::new();
    for _w in 0..workers {
        let (tx, rx) = channel::<Down>();
        vtx.push(tx);
        let up = up_tx.clone();
        let (prog, files, log) = (prog.clone(), files.clone(), log.clone());
        let img_b = img_bytes.clone();
        let vc = verifier_cpus.clone();
        std::thread::spawn(move || {
            if !vc.is_empty() {
                doom_rt::mirror::set_affinity(&vc);
            }
            let img = load_c4img(&img_b).unwrap();
            let mut v = Verifier::new(prog, &img, files, log, cells_all, Some(k));
            drop(img_b);
            while let Ok(m) = rx.recv() {
                match m {
                    Down::Verify(r, rd) => {
                        let t0 = Instant::now();
                        let res = v.verify(&rd, r == 0);
                        if up.send(Up::Result(r, res, t0.elapsed().as_secs_f64())).is_err() {
                            return;
                        }
                    }
                    Down::ApplyComposed(c) => v.apply(&c.0, &c.1),
                    Down::Input(kb, b) => v.add_input(kb, b),
                }
            }
        });
    }
    let (in_tx, in_rx) = channel::<(u32, Vec<u8>)>();
    let par_stats = Arc::new(std::sync::Mutex::new(doom_rt::mirror::ParStats::default()));
    {
        let up = up_tx.clone();
        let cfg = doom_rt::mirror::ParCfg { expanders, max_steps: u64::MAX, pin_fast, expander_cpus, self_check: false, inputs: Some(in_rx), ckpt_tamper: None, expander_check: true };
        let rx = doom_rt::mirror::spawn(prog.clone(), Arc::new(img_bytes.clone()), files.clone(), log.clone(), mir, aot, cfg, tok_rx, Box::new(move || (s, k)), par_stats.clone());
        std::thread::spawn(move || {
            while let Ok(m) = rx.recv() {
                let ok = match m {
                    doom_rt::mirror::ParMsg::Round(r, fdt, _) => up.send(Up::Round(r, fdt)).is_ok(),
                    doom_rt::mirror::ParMsg::NeedInput(kb) => up.send(Up::NeedInput(kb)).is_ok(),
                    doom_rt::mirror::ParMsg::End(e) => {
                        let _ = up.send(Up::DraftEnd(e));
                        false
                    }
                };
                if !ok {
                    return;
                }
            }
        });
    }
    // key events: (seconds after frame 0 is displayed, type, code); the thread is started
    // when frame 0 is verified
    const RIGHT: u8 = 0xae;
    const LEFT: u8 = 0xac;
    const UP: u8 = 0xad;
    const FIRE: u8 = 157;
    let mut sched: Vec<(f64, u8, u8)> = Vec::new();
    if let Some(spec) = events_s.strip_prefix("poisson:") {
        // key CHANGES at exponential intervals (mean ms): press a random key, or release the
        // held one (at most one held)
        let mut it = spec.split(':');
        let mean_ms: f64 = it.next().unwrap().parse().unwrap();
        let seed: u64 = it.next().unwrap_or("1").parse().unwrap();
        let mut rng = Rng(seed);
        let mut t = 0.0;
        let mut held: Option<u8> = None;
        while t < 600.0 {
            t += -mean_ms / 1000.0 * (1.0 - rng.unit()).ln();
            match held {
                Some(kc) => {
                    sched.push((t, 1, kc));
                    held = None;
                }
                None => {
                    let kc = [RIGHT, LEFT, UP, FIRE][(rng.next() % 4) as usize];
                    sched.push((t, 0, kc));
                    held = Some(kc);
                }
            }
        }
    }
    let up_keys = up_tx.clone();
    let tick_up = up_tx.clone();
    drop(up_tx);
    // a 2 ms tick so that commit decisions also happen between other messages
    std::thread::spawn(move || loop {
        std::thread::sleep(Duration::from_millis(2));
        if tick_up.send(Up::Tick).is_err() {
            return;
        }
    });
    let mut key_thread: Option<Box<dyn FnOnce() + Send>> = Some(Box::new(move || {
        let t0 = Instant::now();
        for (t, ty, kc) in sched {
            let now = t0.elapsed().as_secs_f64();
            if t > now {
                std::thread::sleep(Duration::from_secs_f64(t - now));
            }
            if up_keys.send(Up::Key(ty, kc)).is_err() {
                return;
            }
        }
    }));

    // ---------------- trusted orchestrator ----------------
    let mut tamper = args.get("tamper").and_then(|t| Tamper::parse(t));
    let mut dedup = Dedup::new();
    let mut scanner = Scanner::new();
    let mut results: BTreeMap<usize, Res> = BTreeMap::new();
    let (mut next_r, mut consume_r) = (0usize, 0usize);
    let (mut drafted, mut accepted) = (0u64, 0u64);
    let mut rejected: Option<String> = None;
    let mut draft_err: Option<String> = None;
    let mut prev_end: Option<([f64; 4], String)> = None;
    let t_start = Instant::now();
    let now = || t_start.elapsed().as_secs_f64();
    // input state
    let mut pending_keys: Vec<(f64, u8, u8)> = Vec::new(); // (arrival, type, code)
    let mut need: Option<(u32, f64)> = None; // the batch the draft waits for, since when
    let mut committed: BTreeMap<u32, (f64, usize, i64)> = BTreeMap::new(); // k -> (time, #events, lead)
    committed.insert(0, (0.0, 0, 0));
    let mut ev_log: Vec<(f64, u8, u8, u32)> = Vec::new(); // (arrival, type, code, batch)
    let mut stall_s = 0.0f64;
    let mut frame_t: Vec<f64> = Vec::new();
    let mut verify_s = 0.0;
    let mut draft_s = 0.0;
    'outer: while let Ok(m) = up_rx.recv() {
        match m {
            Up::Tick => {}
            Up::Key(ty, kc) => pending_keys.push((now(), ty, kc)),
            Up::NeedInput(kb) => need = Some((kb, now())),
            Up::DraftEnd(e) => {
                draft_err = e.or(Some("draft ended".into()));
                break 'outer;
            }
            Up::Round(mut rd, dt) => {
                draft_s += dt;
                if rd.n == 0 {
                    let _ = tok_tx.try_send(());
                    continue;
                }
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
                prev_end = Some(([rd.states[4 * l - 4] as f64, rd.states[4 * l - 3] as f64, rd.states[4 * l - 2] as f64, rd.states[4 * l - 1] as f64], rd.end_ext.clone()));
                drafted += l as u64;
                let wi = r % workers;
                let rd = Arc::new(rd);
                if workers > 1 {
                    let c = Arc::new(dedup.compose(&rd.d_addr, &rd.d_val));
                    for (i, tx) in vtx.iter().enumerate() {
                        if i != wi {
                            tx.send(Down::ApplyComposed(c.clone())).unwrap();
                        }
                    }
                }
                vtx[wi].send(Down::Verify(r, rd)).unwrap();
            }
            Up::Result(r, res, dt) => {
                verify_s += dt;
                results.insert(r, res);
                while let Some(res) = results.remove(&consume_r) {
                    accepted += res.prefix as u64;
                    for chunk in &res.stdout {
                        let before = scanner.frames.len();
                        scanner.scan(chunk, accepted, now());
                        for f in &scanner.frames[before..] {
                            frame_t.push(f.wall_s);
                            if f.k == 0 {
                                if let Some(kt) = key_thread.take() {
                                    if !script {
                                        std::thread::spawn(kt);
                                    }
                                }
                            }
                            if !quiet {
                                eprintln!("frame {} at {:.3} s ({} steps)", f.k, f.wall_s, f.accepted_steps);
                            }
                        }
                    }
                    if res.why.is_some() || res.prefix < res.n {
                        rejected = Some(match res.why {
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
            }
        }
        // commit decision (trusted): batch kb once frames 0..kb-1-D are verified
        if let Some((kb, since)) = need {
            let shown = scanner.frames.len() as i64;
            let ok = match lead {
                None => true,
                Some(d) => shown >= kb as i64 - d as i64,
            };
            if ok {
                let t = now();
                let b: Vec<u8> = if script {
                    batch_for_frame(kb)
                } else {
                    let mut b = Vec::new();
                    for &(ta, ty, kc) in &pending_keys {
                        b.push(ty);
                        b.push(kc);
                        ev_log.push((ta, ty, kc, kb));
                    }
                    b.extend_from_slice(&[0xff, 0x00]);
                    b
                };
                committed.insert(kb, (t, pending_keys.len(), kb as i64 - shown));
                pending_keys.clear();
                for tx in &vtx {
                    tx.send(Down::Input(kb, b.clone())).unwrap();
                }
                in_tx.send((kb, b)).unwrap();
                stall_s += t - since;
                need = None;
            }
        }
    }
    let wall = now();
    // ---------------- report ----------------
    let frames = &scanner.frames;
    let fps = if frames.len() >= 2 { Some((frames.len() - 1) as f64 / (frames.last().unwrap().wall_s - frames[0].wall_s)) } else { None };
    // per event: latency to the VERIFIED frame k (k = its batch)
    let mut lat: Vec<f64> = Vec::new();
    let mut ev_json = Vec::new();
    for &(ta, ty, kc, kb) in &ev_log {
        let vf = frames.get(kb as usize).map(|f| f.wall_s);
        if let Some(v) = vf {
            lat.push(v - ta);
        }
        ev_json.push(format!("[{:.4},{},{},{},{}]", ta, ty, kc, kb, vf.map(|v| format!("{:.4}", v - ta)).unwrap_or("null".into())));
    }
    let leads: Vec<f64> = committed.iter().filter(|(&kb, _)| kb > 0).map(|(_, v)| v.2 as f64).collect();
    let periods: Vec<f64> = frame_t.windows(2).map(|w| w[1] - w[0]).collect();
    let eq = frames.iter().filter(|f| want.get(&f.k).map(|w| Some(w.as_str()) == f.sha256.as_deref()).unwrap_or(false)).count();
    let with = frames.iter().filter(|f| want.contains_key(&f.k)).count();
    let st = par_stats.lock().unwrap().clone();
    let out = format!(
        "{{\"what\":\"doom_play: E1M1 with live key events, checkpoint-parallel untrusted draft + llmvm-fp64 step verifier threads (sound rule C0-C7)\",\"events\":{},\"lead\":{},\"workers\":{},\"expanders\":{},\"K\":{},\"S\":{},\"inflight\":{},\"tamper\":{},\"drafted\":{},\"acceptedSteps\":{},\"rejected\":{},\"draftError\":{},\"frames\":{},\"framesEqualCommitted\":{},\"framesWithCommitted\":{},\"verifiedFpsAfterFirst\":{},\"framePeriodS\":{{\"p50\":{:.4},\"p90\":{:.4},\"max\":{:.4}}},\"firstFrameS\":{},\"keyEvents\":{},\"latencyS\":{{\"n\":{},\"min\":{:.4},\"p50\":{:.4},\"p90\":{:.4},\"p99\":{:.4},\"max\":{:.4},\"mean\":{:.4}}},\"commitLeadFrames\":{{\"p50\":{},\"max\":{}}},\"draftStallS\":{:.3},\"wallS\":{:.3},\"acceptedStepsPerS\":{:.0},\"verifyBusyS\":{:.3},\"draftBusyS\":{:.3},\"mirror\":{{\"fastBusyS\":{:.3},\"expandBusyS\":{:.3},\"applyBusyS\":{:.3}}},\"frameWallS\":[{}],\"eventLog\":[{}],\"loadavg\":{}}}",
        jstr(&events_s), lead.map(|d| d.to_string()).unwrap_or("\"inf\"".into()), workers, expanders, k, s, inflight, args.get("tamper").map(|t| jstr(t)).unwrap_or("null".into()), drafted, accepted,
        rejected.clone().unwrap_or("null".into()), draft_err.as_deref().map(jstr).unwrap_or("null".into()), frames.len(), eq, with,
        fps.map(|x| format!("{x:.4}")).unwrap_or("null".into()), pct(&periods, 50.0), pct(&periods, 90.0), pct(&periods, 100.0),
        frames.first().map(|f| format!("{:.3}", f.wall_s)).unwrap_or("null".into()), ev_log.len(),
        lat.len(), pct(&lat, 0.0), pct(&lat, 50.0), pct(&lat, 90.0), pct(&lat, 99.0), pct(&lat, 100.0), if lat.is_empty() { f64::NAN } else { lat.iter().sum::<f64>() / lat.len() as f64 },
        pct(&leads, 50.0), pct(&leads, 100.0), stall_s, wall, accepted as f64 / wall, verify_s, draft_s, st.fast_busy_s, st.expand_busy_s, st.apply_busy_s,
        frame_t.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(","), ev_json.join(","), jstr(&loadavg())
    );
    println!("{out}");
    if let Some(j) = args.get("json") {
        std::fs::write(j, &out).unwrap();
    }
    std::process::exit(0);
}
