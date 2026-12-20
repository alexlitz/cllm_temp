//! The port battery as a library function (native bin `port_battery` and the wasm export
//! `battery_run` share it).  *[draft -- AI-written, pending review]*
use crate::fp64::{divmod_candidates, Lane, Prog, StepMem, T32};
use std::collections::HashMap;

struct WM {
    m: HashMap<u64, f64>,
    wrote: Option<(f64, f64, bool)>,
}
fn rhe(x: f64) -> f64 {
    crate::fp64::rhe(x)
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


/// returns (verdict, json)
pub fn run_battery(inp: &[f64], words: &[f64], out: &[f64], target: &str) -> (bool, String) {
    let n = inp.len() / 6;
    let prog = Prog { ops: (0..n).map(|b| inp[6 * b] as i32).collect(), imms: (0..n).map(|b| inp[6 * b + 1]).collect(), n };
    let mut res = Vec::new();
    for mode in ["all", "sel"] {
        let mut bad = 0usize;
        let mut first: Option<String> = None;
        for b in 0..n {
            let mut m = HashMap::new();
            // (addr, word) pairs per case: 4 (base battery) or 5 (mx battery: + BP + 4 imm)
            let wpc = words.len() / n / 2;
            for j in 0..wpc {
                let a = words[2 * wpc * b + 2 * j];
                if a >= 0.0 {
                    m.insert(a as u64, words[2 * wpc * b + 2 * j + 1]);
                }
            }
            let mut mem = WM { m, wrote: None };
            let mut lane = Lane { pc: inp[6 * b + 2], ax: inp[6 * b + 3], sp: inp[6 * b + 4], bp: inp[6 * b + 5], ..Default::default() };
            let mach = crate::limb::machine();
            if mach != 0 {
                lane.step_limb(&prog, &mut mem, mach == 2);
            } else if mode == "all" {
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
                res.push((mode, bad, first));
    }
    // the verifier's canonical-integer fast path (verifier::int_step): every case whose state
    // is canonical and that the fast path takes must give the package's output exactly
    let (mut f_bad, mut f_taken) = (0usize, 0usize);
    let mut f_first: Option<String> = None;
    if crate::limb::machine() == 0 && !crate::macros::mx() {
        for b in 0..n {
            let wpc = words.len() / n / 2;
            let mut m: HashMap<u64, f64> = HashMap::new();
            for j in 0..wpc {
                let a = words[2 * wpc * b + 2 * j];
                if a >= 0.0 {
                    m.insert(a as u64, words[2 * wpc * b + 2 * j + 1]);
                }
            }
            let (pc, ax, sp, bp) = (inp[6 * b + 2], inp[6 * b + 3], inp[6 * b + 4], inp[6 * b + 5]);
            let imm = if pc >= 0.0 && (pc as usize) < n { prog.imms[pc as usize] } else { -1.0 };
            let canon = |x: f64| x >= 0.0 && x < T32 && x == x.trunc();
            // pc: the battery's one-instruction program has its op at index b
            if !(canon(pc) && canon(ax) && canon(sp) && canon(bp)) || pc as usize >= n || !canon(prog.imms[pc as usize]) {
                continue;
            }
            let rd = |a: u32| -> u32 { *m.get(&(a as u64)).unwrap_or(&0.0) as u32 };
            let Some((r, w)) = crate::verifier::int_step(rd, prog.ops[pc as usize], imm as u32, pc as u32, ax as u32, sp as u32, bp as u32) else { continue };
            f_taken += 1;
            let o = &out[9 * b..9 * b + 9];
            let mut ok = r[0] as f64 == o[0] && r[1] as f64 == o[1] && r[2] as f64 == o[2] && r[3] as f64 == o[3] && o[8] == 0.0;
            let py_wrote = o[6] > 0.5;
            if py_wrote != w.is_some() {
                ok = false;
            } else if let Some((a, v, by)) = w {
                ok = ok && a as f64 == o[4] && v as f64 == o[5] && (by as i32 as f64) == o[7];
            }
            if !ok {
                f_bad += 1;
                if f_first.is_none() {
                    f_first = Some(format!("case {b} op {} fast {:?} {:?} py {:?}", prog.ops[b], r, w, o));
                }
            }
        }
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
    for (a, b) in divmod_pairs() {
        check(a, b);
    }
    let verdict = res.iter().all(|r| r.1 == 0) && dm_bad == 0 && f_bad == 0;
    let j = format!(
        "{{\"what\":\"Rust port vs the package step on the port battery cases (machine: LLMVM_MACHINE, default fp64 = Fp64WholeFullISAVM; fp32 = Fp32LimbFullISAVM; mixed = MixedFullISAVM); DIV/MOD fp64 cell vs exact division; the verifier's integer fast path on every canonical case it takes\",\"machine\":{},\"target\":\"{}\",\"cases\":{},\"stepAll_mismatches\":{},\"stepSel_mismatches\":{},\"firstBad\":{:?},\"fastPath\":{{\"taken\":{},\"mismatches\":{},\"firstBad\":{:?}}},\"divmod\":{{\"cases\":{},\"mismatches\":{}}},\"verdict\":\"{}\"}}",
        crate::limb::machine(), target, n, res[0].1, res[1].1, res[0].2.clone().or(res[1].2.clone()).unwrap_or_default(), f_taken, f_bad, f_first.unwrap_or_default(), dm_n, dm_bad, if verdict { "PASS" } else { "FAIL" }
    );
    (verdict, j)
}

/// the DIV/MOD case set (same as gate_port_battery.mjs): edges x edges, near-2^32 / small divisors,
/// powers of two, 2,000,000 LCG pairs
pub fn divmod_pairs() -> Vec<(f64, f64)> {
    let mut pairs = Vec::new();
    let edges = [0.0, 1.0, 2.0, 3.0, 7.0, 10.0, 255.0, 256.0, 65535.0, 65536.0, 2147483647.0, 2147483648.0, 4294967295.0, 4294967294.0, 46341.0, (3037000499u64 % (1u64 << 32)) as f64];
    for &a in &edges {
        for &b in &edges {
            pairs.push((a, b));
        }
    }
    for b in 1..=4096u64 {
        pairs.push((4294967295.0, b as f64));
        pairs.push(((4294967296 - b) as f64, b as f64));
        pairs.push((((b * 977) % (1 << 32)) as f64, b as f64));
    }
    let mut seed: u32 = 12345;
    let mut rnd = || {
        seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
        let hi = seed as u64;
        seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
        ((hi * 65536 + (seed >> 16) as u64) % (1u64 << 32)) as f64
    };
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
    pairs
}
