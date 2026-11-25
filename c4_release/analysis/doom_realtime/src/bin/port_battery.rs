//! Differential battery (Rust side): the Rust port of the llmvm-fp64 step (step_all and
//! step_sel) on the N cases the PACKAGE step produced (web_canonical/gates/port_battery.py
//! writes results/port_battery_{in,words,out}.f64), plus the DIV/MOD cell vs exact
//! division.  Same comparison as gates/gate_port_battery.mjs.
//! *[draft -- AI-written, pending review]*
use doom_rt::fp64::{divmod_candidates, Lane, Prog, StepMem, T32};
use std::collections::HashMap;

fn rd(path: &str) -> Vec<f64> {
    let b = std::fs::read(path).expect(path);
    b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
}

struct WM {
    m: HashMap<u64, f64>,
    wrote: Option<(f64, f64, bool)>,
}
fn rhe(x: f64) -> f64 {
    doom_rt::fp64::rhe(x)
}
impl StepMem for WM {
    fn read(&mut self, q: f64) -> f64 {
        let r = rhe(q);
        let r = r - T32 * (r / T32).floor();
        *self.m.get(&(r as u64)).unwrap_or(&0.0)
    }
    fn write(&mut self, a: f64, v: f64, b: bool) {
        self.wrote = Some((a, v, b));
    }
}

fn main() {
    let base = std::env::args().nth(1).filter(|s| !s.is_empty()).unwrap_or_else(|| format!("{}/../web_canonical/results/port_battery", env!("CARGO_MANIFEST_DIR")));
    let inp = rd(&format!("{base}_in.f64"));
    let words = rd(&format!("{base}_words.f64"));
    let out = rd(&format!("{base}_out.f64"));
    let n = inp.len() / 6;
    let prog = Prog { ops: (0..n).map(|b| inp[6 * b] as i32).collect(), imms: (0..n).map(|b| inp[6 * b + 1]).collect(), n };
    let mut res = Vec::new();
    for mode in ["all", "sel"] {
        let mut bad = 0usize;
        let mut first: Option<String> = None;
        for b in 0..n {
            let mut m = HashMap::new();
            for j in 0..4 {
                let a = words[8 * b + 2 * j];
                if a >= 0.0 {
                    m.insert(a as u64, words[8 * b + 2 * j + 1]);
                }
            }
            let mut mem = WM { m, wrote: None };
            let mut lane = Lane { pc: inp[6 * b + 2], ax: inp[6 * b + 3], sp: inp[6 * b + 4], bp: inp[6 * b + 5], ..Default::default() };
            if mode == "all" {
                lane.step_all(&prog, &mut mem);
            } else {
                lane.step_sel(&prog, &mut mem);
            }
            let o = &out[9 * b..9 * b + 9];
            // bit-identical (as JS ===: -0 == +0, which the package's float compare also treats equal)
            let mut ok = lane.pc == o[0] && lane.ax == o[1] && lane.sp == o[2] && lane.bp == o[3] && (lane.halted as i32 as f64) == o[8];
            let py_wrote = o[6] > 0.5;
            if py_wrote != mem.wrote.is_some() {
                ok = false;
            } else if let Some((a, v, by)) = mem.wrote {
                ok = ok && a == o[4] && v == o[5] && (by as i32 as f64) == o[7];
            }
            if !ok {
                bad += 1;
                if first.is_none() {
                    first = Some(format!("case {b} op {} rust {:?} {:?} py {:?}", prog.ops[b], (lane.pc, lane.ax, lane.sp, lane.bp), mem.wrote, o));
                }
            }
        }
        println!("{mode}: {n} cases, {bad} mismatches {:?}", first);
        res.push((mode, bad, first));
    }
    // DIV/MOD vs exact division (same case set as gate_port_battery.mjs)
    let mut dm_bad = 0u64;
    let mut dm_n = 0u64;
    let mut check = |a: f64, b: f64| {
        dm_n += 1;
        let (q, r) = divmod_candidates(a, b);
        let eq = if b == 0.0 { q == 0.0 && r == 0.0 } else { q == (a / b).floor() && r == a % b };
        if !eq {
            dm_bad += 1;
        }
    };
    let edges = [0.0, 1.0, 2.0, 3.0, 7.0, 10.0, 255.0, 256.0, 65535.0, 65536.0, 2147483647.0, 2147483648.0, 4294967295.0, 4294967294.0, 46341.0, (3037000499u64 % (1u64 << 32)) as f64];
    for &a in &edges {
        for &b in &edges {
            check(a, b);
        }
    }
    for b in 1..=4096u64 {
        check(4294967295.0, b as f64);
        check((4294967296 - b) as f64, b as f64);
        check(((b * 977) % (1 << 32)) as f64, b as f64);
    }
    let mut seed: u32 = 12345;
    let mut rnd = || {
        seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
        let hi = seed as u64;
        seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
        ((hi * 65536 + (seed >> 16) as u64) % (1u64 << 32)) as f64
    };
    let mut pairs = Vec::new();
    for kk in 0..32 {
        for j in 0..64u64 {
            pairs.push((rnd(), 2f64.powi(kk)));
            pairs.push((((1u64 << kk) * (j + 1) % (1u64 << 32)) as f64, 2f64.powi(kk)));
        }
    }
    for i in 0..2_000_000u64 {
        let a = rnd();
        let b = if i % 3 == 0 { rnd() % 65536.0 } else { rnd() };
        pairs.push((a, b));
    }
    for (a, b) in pairs {
        check(a, b);
    }
    let verdict = res.iter().all(|r| r.1 == 0) && dm_bad == 0;
    let j = format!(
        "{{\"what\":\"Rust port (doom_rt::fp64) vs the package CleverVM.step (Fp64WholeFullISAVM) on the port_battery.py cases; DIV/MOD cell vs exact division\",\"target\":\"{}\",\"cases\":{},\"stepAll_mismatches\":{},\"stepSel_mismatches\":{},\"firstBad\":{:?},\"divmod\":{{\"cases\":{},\"mismatches\":{}}},\"verdict\":\"{}\"}}",
        std::env::consts::ARCH, n, res[0].1, res[1].1, res[0].2.clone().or(res[1].2.clone()).unwrap_or_default(), dm_n, dm_bad, if verdict { "PASS" } else { "FAIL" }
    );
    println!("{j}");
    if let Some(p) = std::env::args().nth(2) {
        std::fs::write(p, j).unwrap();
    }
    std::process::exit(if verdict { 0 } else { 1 });
}
