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
//!   --speculate   while batch k is not yet committed, draft AND verify ahead with the
//!                 speculative batch "keys unchanged" (no events).  When batch k is committed
//!                 (same rule as --lead): equal -> the speculative rounds are kept; different ->
//!                 ROLLBACK: every verifier undoes the speculative rounds (old bytes kept at the
//!                 claimed addresses before each speculative apply / verify), the draft restores
//!                 its boundary snapshot (memory values read back from a verifier), and the
//!                 rounds after the READ are drafted and verified again with the real batch.
//!                 A speculative round is never accepted before its batch is committed equal.
//!                 Soundness of the undo: an accepted round changes memory only at its claimed
//!                 addresses (C3); a speculative round that FAILS verification stops the run.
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
    RolledBack(u32, usize, usize, Vec<u32>),
    DraftEnd(Option<String>),
    /// round, dispatch epoch, result, seconds
    Result(usize, u64, Res, f64),
    Key(u8, u8),
    PeerKey(u64, u8, u8),
    Tick,
}
type Composed = Arc<(Vec<u32>, Vec<u8>)>;
enum Down {
    /// round, dispatch epoch, the round, Some(composed claim) if the round is speculative
    /// (the verifier keeps the old bytes at the claim's addresses, to undo it)
    Verify(usize, u64, Arc<Round>, Option<Composed>),
    /// round r verified elsewhere (dispatch epoch; speculative -> undo kept)
    ApplyComposed(Composed, usize, u64, bool),
    Input(u32, Vec<u8>),
    /// undo every speculative round >= r (newest first); forget input batches > k
    Rollback(usize, u32),
    /// rounds < r are no longer speculative: drop their undo records
    Release(usize),
    /// the verifier's memory at these addresses (sent to the untrusted draft to restore it)
    ReadBack(Vec<u32>, Sender<Vec<(u32, u8)>>),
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
    let speculate = args.contains_key("speculate");
    let spec_batch: Vec<u8> = vec![0xff, 0x00];
    let (up_tx, up_rx) = channel::<Up>();
    let (tok_tx, tok_rx) = sync_channel::<()>(inflight + 1);
    for _ in 0..inflight {
        tok_tx.send(()).unwrap();
    }
    // rollbacks (new epoch, first discarded round), recorded BEFORE the verifiers are told: a
    // queued message for round r dispatched in epoch e is skipped iff a rollback with a newer
    // epoch discarded r (no apply, no verify, no undo record -- no memory change).  Rounds
    // below the boundary are never skipped.
    let rollbacks: Arc<std::sync::Mutex<Vec<(u64, usize)>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut vtx: Vec<Sender<Down>> = Vec::new();
    for _w in 0..workers {
        let rollbacks = rollbacks.clone();
        let stale = move |r: usize, ep: u64| rollbacks.lock().unwrap().iter().any(|&(e2, b2)| e2 > ep && r >= b2);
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
            // undo records of speculative rounds: (round, [(address, old byte)])
            let mut undo: Vec<(usize, Vec<(u32, u8)>)> = Vec::new();
            while let Ok(m) = rx.recv() {
                match m {
                    Down::Verify(r, ep, rd, spec) => {
                        if stale(r, ep) {
                            continue;
                        }
                        if let Some(c) = &spec {
                            undo.push((r, c.0.iter().map(|&a| (a, v.mem.pm.get_byte(a))).collect()));
                        }
                        let t0 = Instant::now();
                        let res = v.verify(&rd, r == 0);
                        if up.send(Up::Result(r, ep, res, t0.elapsed().as_secs_f64())).is_err() {
                            return;
                        }
                    }
                    Down::ApplyComposed(c, r, ep, spec) => {
                        if stale(r, ep) {
                            continue;
                        }
                        if spec {
                            undo.push((r, c.0.iter().map(|&a| (a, v.mem.pm.get_byte(a))).collect()));
                        }
                        v.apply(&c.0, &c.1)
                    }
                    Down::Input(kb, b) => v.add_input(kb, b),
                    Down::Rollback(r0, kb) => {
                        if let InputLog::Keys(m) = &mut v.log {
                            m.retain(|&k2, _| k2 <= kb);
                        }
                        while let Some((r, _)) = undo.last() {
                            if *r < r0 {
                                break;
                            }
                            let (_, u) = undo.pop().unwrap();
                            for &(a, old) in u.iter().rev() {
                                v.mem.pm.set_byte(a, old);
                            }
                        }
                    }
                    Down::Release(r1) => undo.retain(|(r, _)| *r >= r1),
                    Down::ReadBack(addrs, reply) => {
                        let _ = reply.send(addrs.iter().map(|&a| (a, v.mem.pm.get_byte(a))).collect());
                    }
                }
            }
        });
    }
    let (in_tx, in_rx) = channel::<doom_rt::mirror::DraftCtl>();
    let par_stats = Arc::new(std::sync::Mutex::new(doom_rt::mirror::ParStats::default()));
    {
        let up = up_tx.clone();
        let cfg = doom_rt::mirror::ParCfg { expanders, max_steps: u64::MAX, pin_fast, expander_cpus, self_check: false, inputs: Some(in_rx), ckpt_tamper: None, expander_check: true, pool: None, local_states: args.contains_key("local-states"), ext_cache: args.contains_key("ext-cache") || args.contains_key("mirror-ext-cache") };
        let rx = doom_rt::mirror::spawn(prog.clone(), Arc::new(img_bytes.clone()), files.clone(), log.clone(), mir, aot, cfg, tok_rx, Box::new(move || (s, k)), par_stats.clone());
        std::thread::spawn(move || {
            while let Ok(m) = rx.recv() {
                let ok = match m {
                    doom_rt::mirror::ParMsg::Round(r, fdt, _) => up.send(Up::Round(r, fdt)).is_ok(),
                    doom_rt::mirror::ParMsg::NeedInput(kb) => up.send(Up::NeedInput(kb)).is_ok(),
                    doom_rt::mirror::ParMsg::RolledBack { k, r, discarded, addrs } => up.send(Up::RolledBack(k, r, discarded, addrs)).is_ok(),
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
    // --input-peer tcp:HOST:PORT | unix:PATH | cmd:COMMAND (src/peer.rs): closed-loop play
    let t_peer0 = Instant::now();
    let peer_hub = args.get("input-peer").map(|spec| {
        let up_p = std::sync::Mutex::new(up_tx.clone());
        let pal = doom_rt::view::playpal(&std::fs::read(&wad_path).unwrap());
        let scale: usize = arg(&args, "peer-scale", "1").parse().unwrap();
        let cap: usize = arg(&args, "peer-queue", "4").parse().unwrap();
        doom_rt::peer::Hub::start(spec, pal, scale, cap, t_peer0, move |seq, _pt, ty, kc| {
            let _ = up_p.lock().unwrap().send(Up::PeerKey(seq, ty, kc));
        })
    });
    if peer_hub.is_some() {
        sched.clear();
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
    scanner.keep_pixels = peer_hub.is_some();
    let mut frames_seen = 0usize;
    let mut pending_seqs: Vec<Option<u64>> = Vec::new();
    let mut peer_ev: HashMap<u32, Vec<f64>> = HashMap::new();
    let mut peer_lat: std::collections::VecDeque<f64> = Default::default();
    let mut peer_fps_t: std::collections::VecDeque<f64> = Default::default();
    // the committed input log (--dump-inputs): replayable by refvm
    let mut committed_log: Vec<(u32, Vec<u8>)> = Vec::new();
    let mut results: BTreeMap<usize, Res> = BTreeMap::new();
    let (mut next_r, mut consume_r) = (0usize, 0usize);
    let (mut drafted, mut accepted) = (0u64, 0u64);
    let mut rejected: Option<String> = None;
    let mut draft_err: Option<String> = None;
    let mut prev_end: Option<([f64; 4], String)> = None;
    let t_start = t_peer0;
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
    // speculation: batch k -> boundary (first round after its READ; drafted steps and the
    // chained state there), once the boundary round has arrived
    let mut spec: BTreeMap<u32, Option<(usize, u64, Option<([f64; 4], String)>)>> = BTreeMap::new();
    let mut epoch = 0u64;
    let mut n_confirm = 0usize;
    let mut n_rollback = 0usize;
    let mut rb_rounds = 0usize; // rounds discarded (draft side, incl. never verified)
    let mut rb_verified = 0usize; // discarded rounds whose verification had been dispatched
    let mut stale_verify_s = 0.0f64;
    let mut rb_log: Vec<String> = Vec::new();
    // after a rollback decision, until the draft acknowledges it: every round / input request
    // still in the channels is from the discarded branch (all rounds before the boundary had
    // been received and accepted when the rollback was decided)
    let mut await_rb = false;
    // boundary of each input wait seen so far: k -> (first round after it, drafted, chained state)
    let mut need_bnd: BTreeMap<u32, (usize, u64, Option<([f64; 4], String)>)> = BTreeMap::new();
    let mut last_progress = (0u64, 0.0f64);
    let mut stall_log: Vec<String> = Vec::new();
    // the lowest boundary among uncommitted speculative batches
    let spec_floor = |spec: &BTreeMap<u32, Option<(usize, u64, Option<([f64; 4], String)>)>>| -> Option<usize> { spec.values().filter_map(|b| b.as_ref().map(|x| x.0)).min() };
    'outer: while let Ok(m) = up_rx.recv() {
        match m {
            Up::Tick => {}
            Up::Key(ty, kc) => {
                pending_keys.push((now(), ty, kc));
                pending_seqs.push(None);
            }
            Up::PeerKey(seq, ty, kc) => {
                pending_keys.push((now(), ty, kc));
                pending_seqs.push(Some(seq));
            }
            Up::NeedInput(kb) => {
                if !await_rb {
                    need = Some((kb, now()));
                }
            }
            Up::DraftEnd(e) => {
                draft_err = e.or(Some("draft ended".into()));
                break 'outer;
            }
            Up::RolledBack(kb, r0, discarded, addrs) => {
                // the draft is at the boundary of batch kb; give it the boundary memory (read
                // back from verifier 0, which has already undone the speculative rounds)
                let (rtx, rrx) = channel();
                vtx[0].send(Down::ReadBack(addrs, rtx)).unwrap();
                let vals = rrx.recv().unwrap();
                in_tx.send(doom_rt::mirror::DraftCtl::Restore(Arc::new(vals))).unwrap();
                for _ in 0..discarded {
                    let _ = tok_tx.try_send(());
                }
                rb_rounds += discarded;
                await_rb = false;
                let _ = (kb, r0);
            }
            Up::Round(mut rd, dt) => {
                draft_s += dt;
                if await_rb {
                    continue; // discarded branch (its token is returned with the rollback count)
                }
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
                let w = rd.states.len() - 4; // == 4 * l - 4 (rule C1': the claimed end state)
                    prev_end = Some(([rd.states[w] as f64, rd.states[w + 1] as f64, rd.states[w + 2] as f64, rd.states[w + 3] as f64], rd.end_ext.clone()));
                drafted += l as u64;
                // a round that ends at the READ of batch kb: its boundary.  Recorded for every
                // batch: the draft's input request can arrive after this round (it waits for a
                // flow-control token first), so the speculation decision may come later.
                if let Some(kb) = rd.need_input {
                    let bnd = (r + 1, drafted, prev_end.clone());
                    if let Some(b) = spec.get_mut(&kb) {
                        if b.is_none() {
                            *b = Some(bnd.clone());
                        }
                    }
                    need_bnd.insert(kb, bnd);
                }
                let is_spec = spec_floor(&spec).map_or(false, |f| r >= f);
                let wi = r % workers;
                let rd = Arc::new(rd);
                let c = Arc::new(dedup.compose(&rd.d_addr, &rd.d_val));
                if workers > 1 {
                    for (i, tx) in vtx.iter().enumerate() {
                        if i != wi {
                            tx.send(Down::ApplyComposed(c.clone(), r, epoch, is_spec)).unwrap();
                        }
                    }
                }
                vtx[wi].send(Down::Verify(r, epoch, rd, if is_spec { Some(c) } else { None })).unwrap();
            }
            Up::Result(r, ep, res, dt) => {
                verify_s += dt;
                if ep != epoch && r >= consume_r {
                    // a discarded speculative round; a failure here may have left the lane's
                    // writes in that verifier's memory, so it stops the run
                    stale_verify_s += dt;
                    if res.why.is_some() || res.prefix < res.n {
                        rejected = Some(format!("{{\"round\":{r},\"acceptedSteps\":{accepted},\"check\":\"discarded speculative round failed\"}}"));
                        break 'outer;
                    }
                    continue;
                }
                results.insert(r, res);
                loop {
                    if spec_floor(&spec).map_or(false, |f| consume_r >= f) {
                        break; // speculative: held until its batch is committed equal
                    }
                    let Some(res) = results.remove(&consume_r) else { break };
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
                        peer_frames(&peer_hub, &mut scanner, &mut frames_seen, &mut peer_ev, &mut peer_lat, &mut peer_fps_t);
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
        // watchdog: no accepted step for 20 s -> report the state and stop
        {
            let tn = now();
            if accepted != last_progress.0 {
                last_progress = (accepted, tn);
            } else if tn - last_progress.1 > 20.0 {
                let msg = format!("watchdog: no progress for 20 s; consume_r {consume_r} next_r {next_r} await_rb {await_rb} need {:?} spec {:?} results {:?}", need, spec.iter().map(|(k, b)| (*k, b.as_ref().map(|x| x.0))).collect::<Vec<_>>(), results.keys().take(8).collect::<Vec<_>>());
                eprintln!("{msg}");
                stall_log.push(msg.clone());
                draft_err = Some(msg);
                break 'outer;
            }
        }
        let shown = scanner.frames.len() as i64;
        let lead_ok = |kb: u32| match lead {
            None => true,
            Some(d) => shown >= kb as i64 - d as i64,
        };
        let take_batch = |kb: u32, pending_keys: &mut Vec<(f64, u8, u8)>, ev_log: &mut Vec<(f64, u8, u8, u32)>| -> Vec<u8> {
            if script {
                return batch_for_frame(kb);
            }
            let mut b = Vec::new();
            for &(ta, ty, kc) in pending_keys.iter() {
                b.push(ty);
                b.push(kc);
                ev_log.push((ta, ty, kc, kb));
            }
            pending_keys.clear();
            b.extend_from_slice(&[0xff, 0x00]);
            b
        };
        // the draft waits for batch kb: commit it (lead rule), or speculate "keys unchanged"
        if let Some((kb, since)) = need {
            if lead_ok(kb) {
                let t = now();
                let nev = pending_keys.len();
                let b = take_batch(kb, &mut pending_keys, &mut ev_log);
                peer_acks(&peer_hub, &mut pending_seqs, &ev_log[ev_log.len() - nev.min(ev_log.len())..], kb, t, &mut peer_ev);
                committed_log.push((kb, b.clone()));
                committed.insert(kb, (t, nev, kb as i64 - shown));
                for tx in &vtx {
                    tx.send(Down::Input(kb, b.clone())).unwrap();
                }
                in_tx.send(doom_rt::mirror::DraftCtl::Input(kb, b, false)).unwrap();
                stall_s += t - since;
                need = None;
            } else if speculate {
                // the boundary round of this branch may already be here
                spec.insert(kb, need_bnd.get(&kb).filter(|b| b.0 == next_r).cloned());
                for tx in &vtx {
                    tx.send(Down::Input(kb, spec_batch.clone())).unwrap();
                }
                in_tx.send(doom_rt::mirror::DraftCtl::Input(kb, spec_batch.clone(), true)).unwrap();
                need = None;
            }
        }
        // commit the oldest speculative batch once the lead rule allows and every round
        // before its boundary is accepted
        if let Some((&kb, &Some((bnd, drafted_b, ref pe_b)))) = spec.iter().next() {
            if lead_ok(kb) && consume_r >= bnd {
                let t = now();
                let nev = pending_keys.len();
                let b = take_batch(kb, &mut pending_keys, &mut ev_log);
                peer_acks(&peer_hub, &mut pending_seqs, &ev_log[ev_log.len() - nev.min(ev_log.len())..], kb, t, &mut peer_ev);
                committed_log.push((kb, b.clone()));
                committed.insert(kb, (t, nev, kb as i64 - shown));
                if b == spec_batch {
                    n_confirm += 1;
                    spec.remove(&kb);
                    in_tx.send(doom_rt::mirror::DraftCtl::Confirm(kb)).unwrap();
                    let rel = spec_floor(&spec).unwrap_or(next_r);
                    for tx in &vtx {
                        tx.send(Down::Release(rel)).unwrap();
                    }
                } else {
                    // ROLLBACK to the boundary of kb
                    n_rollback += 1;
                    rb_verified += next_r - bnd;
                    rb_log.push(format!("{{\"k\":{kb},\"t\":{t:.4},\"boundaryRound\":{bnd},\"roundsDispatched\":{}}}", next_r - bnd));
                    let pe_b = pe_b.clone();
                    spec.clear(); // every later speculative batch is after this boundary
                    need_bnd.retain(|&k2, _| k2 < kb);
                    epoch += 1;
                    rollbacks.lock().unwrap().push((epoch, bnd));
                    for tx in &vtx {
                        tx.send(Down::Rollback(bnd, kb)).unwrap();
                        tx.send(Down::Input(kb, b.clone())).unwrap();
                        tx.send(Down::Release(bnd)).unwrap();
                    }
                    results.retain(|&r2, _| r2 < bnd);
                    next_r = bnd;
                    drafted = drafted_b;
                    prev_end = pe_b;
                    need = None;
                    in_tx.send(doom_rt::mirror::DraftCtl::Rollback(kb, b)).unwrap();
                    await_rb = true;
                }
                // held results may now be consumable
                loop {
                    if spec_floor(&spec).map_or(false, |f| consume_r >= f) {
                        break;
                    }
                    let Some(res) = results.remove(&consume_r) else { break };
                    accepted += res.prefix as u64;
                    for chunk in &res.stdout {
                        let before = scanner.frames.len();
                        scanner.scan(chunk, accepted, now());
                        for f in &scanner.frames[before..] {
                            frame_t.push(f.wall_s);
                        }
                        peer_frames(&peer_hub, &mut scanner, &mut frames_seen, &mut peer_ev, &mut peer_lat, &mut peer_fps_t);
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
    }
    let wall = now();
    if let Some(h) = &peer_hub {
        h.end(&rejected.clone().map(|r| format!("rejected {r}")).or(draft_err.clone()).unwrap_or("end".into()));
        h.drain(2.0);
    }
    if let Some(path) = args.get("dump-inputs") {
        let mut out = Vec::new();
        for (kb, b) in &committed_log {
            out.extend_from_slice(&kb.to_le_bytes());
            out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            out.extend_from_slice(b);
        }
        std::fs::write(path, out).unwrap();
    }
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
    let nanj = |x: f64| if x.is_finite() { format!("{x:.4}") } else { "null".into() };
    let out = format!(
        "{{\"what\":\"doom_play: E1M1 with live key events, checkpoint-parallel untrusted draft + llmvm-fp64 step verifier threads (sound rule C0-C7)\",\"events\":{},\"lead\":{},\"speculate\":{},\"workers\":{},\"expanders\":{},\"K\":{},\"S\":{},\"inflight\":{},\"tamper\":{},\"drafted\":{},\"acceptedSteps\":{},\"rejected\":{},\"draftError\":{},\"frames\":{},\"framesEqualCommitted\":{},\"framesWithCommitted\":{},\"verifiedFpsAfterFirst\":{},\"framePeriodS\":{{\"p50\":{},\"p90\":{},\"max\":{}}},\"firstFrameS\":{},\"keyEvents\":{},\"latencyS\":{{\"n\":{},\"min\":{},\"p50\":{},\"p90\":{},\"p99\":{},\"max\":{},\"mean\":{}}},\"commitLeadFrames\":{{\"p50\":{},\"max\":{}}},\"draftStallS\":{:.3},\"speculation\":{{\"confirmed\":{},\"rolledBack\":{},\"roundsDiscardedDraft\":{},\"roundsDiscardedDispatched\":{},\"discardedVerifyS\":{:.3},\"rollbacks\":[{}]}},\"wallS\":{:.3},\"acceptedStepsPerS\":{:.0},\"verifyBusyS\":{:.3},\"draftBusyS\":{:.3},\"mirror\":{{\"fastBusyS\":{:.3},\"expandBusyS\":{:.3},\"applyBusyS\":{:.3}}},\"frameWallS\":[{}],\"eventLog\":[{}],\"peer\":{},\"frameSha256\":[{}],\"loadavg\":{}}}",
        jstr(&events_s), lead.map(|d| d.to_string()).unwrap_or("\"inf\"".into()), speculate, workers, expanders, k, s, inflight, args.get("tamper").map(|t| jstr(t)).unwrap_or("null".into()), drafted, accepted,
        rejected.clone().unwrap_or("null".into()), draft_err.as_deref().map(jstr).unwrap_or("null".into()), frames.len(), eq, with,
        fps.map(|x| format!("{x:.4}")).unwrap_or("null".into()), nanj(pct(&periods, 50.0)), nanj(pct(&periods, 90.0)), nanj(pct(&periods, 100.0)),
        frames.first().map(|f| format!("{:.3}", f.wall_s)).unwrap_or("null".into()), ev_log.len(),
        lat.len(), nanj(pct(&lat, 0.0)), nanj(pct(&lat, 50.0)), nanj(pct(&lat, 90.0)), nanj(pct(&lat, 99.0)), nanj(pct(&lat, 100.0)), nanj(if lat.is_empty() { f64::NAN } else { lat.iter().sum::<f64>() / lat.len() as f64 }),
        nanj(pct(&leads, 50.0)), nanj(pct(&leads, 100.0)), stall_s, n_confirm, n_rollback, rb_rounds, rb_verified, stale_verify_s, rb_log.join(","), wall, accepted as f64 / wall, verify_s, draft_s, st.fast_busy_s, st.expand_busy_s, st.apply_busy_s,
        frame_t.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(","), ev_json.join(","),
        peer_hub.as_ref().map(|h| format!("{{\"connects\":{},\"keysReceived\":{},\"framesDroppedForPeer\":{},\"scale\":{}}}", h.connects.load(std::sync::atomic::Ordering::SeqCst), h.keys.load(std::sync::atomic::Ordering::SeqCst), h.dropped.load(std::sync::atomic::Ordering::SeqCst), h.scale)).unwrap_or("null".into()),
        frames.iter().map(|f| f.sha256.as_deref().map(jstr).unwrap_or("null".into())).collect::<Vec<_>>().join(","),
        jstr(&loadavg())
    );
    println!("{out}");
    if let Some(j) = args.get("json") {
        std::fs::write(j, &out).unwrap();
    }
    std::process::exit(0);
}

/// --input-peer: ack each committed peer event (seq -> batch kb) and remember its arrival
fn peer_acks(hub: &Option<doom_rt::peer::Hub>, seqs: &mut Vec<Option<u64>>, evs: &[(f64, u8, u8, u32)], kb: u32, t: f64, peer_ev: &mut HashMap<u32, Vec<f64>>) {
    let sq: Vec<Option<u64>> = seqs.drain(..).collect();
    let Some(h) = hub else { return };
    for (s, e) in sq.iter().zip(evs.iter()) {
        if let Some(seq) = s {
            h.ack(*seq, kb, e.0, t);
            peer_ev.entry(kb).or_default().push(e.0);
        }
    }
}

/// --input-peer: send every newly verified frame (pixels taken, none kept) with rolling stats
fn peer_frames(hub: &Option<doom_rt::peer::Hub>, sc: &mut Scanner, seen: &mut usize, peer_ev: &mut HashMap<u32, Vec<f64>>, lat: &mut std::collections::VecDeque<f64>, fps_t: &mut std::collections::VecDeque<f64>) {
    let Some(h) = hub else { return };
    let n = sc.frames.len();
    for fi in *seen..n {
        let f = &mut sc.frames[fi];
        let Some(px) = f.pixels.take() else { continue };
        let w = f.wall_s;
        fps_t.push_back(w);
        while fps_t.front().is_some_and(|&t0| w - t0 > 1.0) {
            fps_t.pop_front();
        }
        if let Some(v) = peer_ev.remove(&(f.k as u32)) {
            for ta in v {
                lat.push_back(w - ta);
                if lat.len() > 200 {
                    lat.pop_front();
                }
            }
        }
        let mut sl: Vec<f64> = lat.iter().copied().collect();
        sl.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let q = |p: f64| if sl.is_empty() { -1.0 } else { (sl[((p * (sl.len() - 1) as f64).round()) as usize] * 1e3) as f32 };
        h.frame(f.k as u32, w, fps_t.len() as f32, q(0.5), q(0.95), &px);
    }
    *seen = n;
}
