//! Interactivity harness: scripted key-event traces and the latency / frame-time report.
//! *[draft -- AI-written, pending review]*
//!
//! A schedule is a list of (seconds after frame 0 is verified, type, keycode); type 0 =
//! key down, 1 = key up (the keys-mode batch format of web/pipeline.js).  Traces:
//!   idle            no key events
//!   walk:SEED       ~1 change/s: forward held and released, occasional turns
//!   combat:SEED     ~4-8 changes/s: forward / turns / fire pressed and released quickly
//!   turns:SEED      forward held throughout, bursts of 3-6 quick turn taps every ~1.5 s
//!   poisson:MS:SEED key changes at exponential intervals (mean MS), as doom_play
//! The latency of an event = (the wall time at which frame k, the first frame computed after
//! the READ of its batch k, is VERIFIED) - (its arrival).  The paced variant presents frame i
//! at max(verified_i, present_{i-1} + 1/35 s), starting one jitter-buffer depth after frame 0.

pub const RIGHT: u8 = 0xae;
pub const LEFT: u8 = 0xac;
pub const UP: u8 = 0xad;
pub const FIRE: u8 = 157;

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
    fn exp(&mut self, mean_s: f64) -> f64 {
        -mean_s * (1.0 - self.unit()).ln()
    }
}

/// the event schedule of a trace spec (600 s long; the harness stops earlier)
pub fn schedule(spec: &str) -> Vec<(f64, u8, u8)> {
    let mut it = spec.split(':');
    let kind = it.next().unwrap_or("");
    let mut out = Vec::new();
    let horizon = 600.0;
    match kind {
        "idle" | "script" | "live" | "peer" | "file" => {}
        "poisson" => {
            let mean_ms: f64 = it.next().unwrap_or("400").parse().unwrap();
            let mut rng = Rng(it.next().unwrap_or("1").parse().unwrap());
            let mut t = 0.0;
            let mut held: Option<u8> = None;
            while t < horizon {
                t += rng.exp(mean_ms / 1000.0);
                match held {
                    Some(k) => {
                        out.push((t, 1, k));
                        held = None;
                    }
                    None => {
                        let k = [RIGHT, LEFT, UP, FIRE][(rng.next() % 4) as usize];
                        out.push((t, 0, k));
                        held = Some(k);
                    }
                }
            }
        }
        "walk" => {
            // forward pressed / released and an occasional turn: ~1 change per second
            let mut rng = Rng(it.next().unwrap_or("1").parse().unwrap());
            let mut t = 0.3;
            while t < horizon {
                let k = if rng.next() % 4 == 0 { [LEFT, RIGHT][(rng.next() % 2) as usize] } else { UP };
                out.push((t, 0, k));
                t += 0.5 + rng.exp(0.6);
                out.push((t, 1, k));
                t += 0.3 + rng.exp(0.5);
            }
        }
        "combat" => {
            // quick presses: ~6 changes per second (press + release ~ 3 keys per second)
            let mut rng = Rng(it.next().unwrap_or("1").parse().unwrap());
            let mut t = 0.2;
            while t < horizon {
                let k = [RIGHT, LEFT, UP, FIRE, FIRE][(rng.next() % 5) as usize];
                out.push((t, 0, k));
                t += 0.06 + rng.exp(0.1);
                out.push((t, 1, k));
                t += 0.04 + rng.exp(0.1);
            }
        }
        "turns" => {
            // forward held; bursts of quick turn taps (mouse-like turning)
            let mut rng = Rng(it.next().unwrap_or("1").parse().unwrap());
            out.push((0.05, 0, UP));
            let mut t = 0.5;
            while t < horizon {
                let k = [LEFT, RIGHT][(rng.next() % 2) as usize];
                let taps = 3 + (rng.next() % 4) as usize;
                for _ in 0..taps {
                    out.push((t, 0, k));
                    t += 0.03 + 0.02 * rng.unit();
                    out.push((t, 1, k));
                    t += 0.03 + 0.02 * rng.unit();
                }
                t += 0.8 + rng.exp(0.7);
            }
        }
        _ => panic!("unknown trace {spec}"),
    }
    out
}

fn pct(v: &[f64], p: f64) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Some(s[(((p / 100.0) * (s.len() - 1) as f64).round() as usize).min(s.len() - 1)])
}
fn stats(v: &[f64]) -> String {
    let f = |x: Option<f64>| x.map(|x| format!("{:.2}", x * 1e3)).unwrap_or("null".into());
    format!(
        "{{\"n\":{},\"p50Ms\":{},\"p90Ms\":{},\"p95Ms\":{},\"p99Ms\":{},\"maxMs\":{},\"meanMs\":{}}}",
        v.len(),
        f(pct(v, 50.0)),
        f(pct(v, 90.0)),
        f(pct(v, 95.0)),
        f(pct(v, 99.0)),
        f(pct(v, 100.0)),
        if v.is_empty() { "null".into() } else { format!("{:.2}", v.iter().sum::<f64>() / v.len() as f64 * 1e3) }
    )
}

/// paced presentation at 35 Hz with a jitter buffer of `buf` frames: present times
pub fn paced(ft: &[f64], buf: usize) -> Vec<f64> {
    let p = 1.0 / 35.0;
    let mut out: Vec<f64> = Vec::with_capacity(ft.len());
    for (i, &v) in ft.iter().enumerate() {
        let t: f64 = if i == 0 { v + buf as f64 * p } else { let prev: f64 = out[i - 1]; (prev + p).max(v) };
        out.push(t);
    }
    out
}

/// JSON report: per-event latency (verified-immediate and paced), frame times, commits
pub fn report(ev_log: &[(f64, u8, u8, u32)], ft: &[f64], commits: &[(u32, f64, usize, i64)], stall_s: f64, lead: &str, events: &str) -> String {
    let lat_now: Vec<f64> = ev_log.iter().filter_map(|&(ta, _, _, kb)| ft.get(kb as usize).map(|v| v - ta)).collect();
    let periods: Vec<f64> = ft.windows(2).map(|w| w[1] - w[0]).collect();
    let mut pace_json = Vec::new();
    for buf in [0usize, 1, 2] {
        let pt = paced(ft, buf);
        let lat: Vec<f64> = ev_log.iter().filter_map(|&(ta, _, _, kb)| pt.get(kb as usize).map(|v| v - ta)).collect();
        let pp: Vec<f64> = pt.windows(2).map(|w| w[1] - w[0]).collect();
        // late: a frame presented after its 35 Hz slot (the slot was missed)
        let late = pt.windows(2).filter(|w| w[1] - w[0] > 1.0 / 35.0 + 1e-6).count();
        pace_json.push(format!("{{\"jitterBufferFrames\":{buf},\"latency\":{},\"framePeriod\":{},\"lateFrames\":{late}}}", stats(&lat), stats(&pp)));
    }
    let fps = if ft.len() >= 2 { (ft.len() - 1) as f64 / (ft[ft.len() - 1] - ft[0]) } else { 0.0 };
    let missing = ev_log.iter().filter(|&&(_, _, _, kb)| ft.get(kb as usize).is_none()).count();
    let leads: Vec<f64> = commits.iter().map(|c| c.3 as f64).collect();
    format!(
        "{{\"events\":{:?},\"lead\":{:?},\"keyEvents\":{},\"eventsWithoutVerifiedFrame\":{},\"frames\":{},\"verifiedFpsAfterFirst\":{:.3},\"latencyImmediate\":{},\"framePeriodImmediate\":{},\"paced35Hz\":[{}],\"commits\":{},\"commitLeadFrames\":{},\"draftInputStallS\":{:.3}}}",
        events,
        lead,
        ev_log.len(),
        missing,
        ft.len(),
        fps,
        stats(&lat_now),
        stats(&periods),
        pace_json.join(","),
        commits.len(),
        stats(&leads.iter().map(|x| x / 1e3).collect::<Vec<_>>()).replace("Ms", ""),
        stall_s
    )
}
