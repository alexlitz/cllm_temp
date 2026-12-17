//! Port battery for the CUDA fp64 step (gpu/gpu_verify.cu): the package's CleverVM.step outputs
//! (web_canonical/gates/port_battery.py cases) vs the GPU step_sel and step_all; and the
//! DIV/MOD cell on the GPU vs exact division and vs the Rust port, bit for bit.
//! *[draft -- AI-written, pending review]*
//!
//!   gpu_battery [battery_base] [out.json] [--lib path]
use doom_rt::battery::divmod_pairs;
use doom_rt::fp64::{divmod_candidates, Lane, Prog, StepMem, T32};
use doom_rt::gpu::{wait_for_gpu, Lib};
use std::collections::HashMap;

fn rd(path: &str) -> Vec<f64> {
    let b = std::fs::read(path).expect(path);
    b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
}

struct WM {
    m: HashMap<u64, f64>,
    wrote: Option<(f64, f64, bool)>,
}
impl StepMem for WM {
    fn read(&mut self, q: f64) -> f64 {
        let r = doom_rt::fp64::rhe(q);
        let r = r - T32 * (r / T32).floor();
        *self.m.get(&(r as u64)).unwrap_or(&0.0)
    }
    fn write(&mut self, a: f64, v: f64, b: bool) {
        self.wrote = Some((a, v, b));
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let pos: Vec<&String> = args.iter().skip(1).filter(|a| !a.starts_with("--")).collect();
    let base = pos.first().map(|s| s.to_string()).unwrap_or_else(|| format!("{}/../web_canonical/results/port_battery", env!("CARGO_MANIFEST_DIR")));
    let lib_path = args.iter().position(|a| a == "--lib").map(|i| args[i + 1].clone()).unwrap_or("/tmp/doom_gpu_target/libgpu_verify.so".into());
    let inp = rd(&format!("{base}_in.f64"));
    let words = rd(&format!("{base}_words.f64"));
    let out = rd(&format!("{base}_out.f64"));
    let n = inp.len() / 6;
    let pref = std::env::var("GV_DEVICE").ok().and_then(|v| v.parse().ok());
    let dev = wait_for_gpu(1500, 3600.0, pref).expect("no GPU with free memory");
    let lib = Lib::load(&lib_path).expect("lib");
    unsafe { (lib.set_device)(dev) };
    let info = lib.device_info();
    let prog = Prog { ops: (0..n).map(|b| inp[6 * b] as i32).collect(), imms: (0..n).map(|b| inp[6 * b + 1]).collect(), n };
    let mut parts = Vec::new();
    let mut all_ok = true;
    // LLMVM_MACHINE=fp32 | mixed: the limb step (modes 3 / 4) vs that machine's package outputs
    let mach = doom_rt::limb::machine();
    let modes: Vec<(&str, i32)> = match mach {
        1 => vec![("limb_fp32", 3)],
        2 => vec![("limb_mixed", 4)],
        _ if doom_rt::macros::mx() => vec![("sel", 0), ("conv", 2)],   // (mx: step_all is not ported to CUDA)
        _ => vec![("all", 1), ("sel", 0), ("conv", 2)],
    };
    let wpc = words.len() / n / 2;
    for (mode, mode_all) in modes {
        let mut g = vec![0f64; 9 * n];
        let t0 = std::time::Instant::now();
        assert_eq!(unsafe { (lib.battery)(inp.as_ptr(), words.as_ptr(), g.as_mut_ptr(), n as i32, mode_all | ((wpc as i32) << 8)) }, 0);
        let dt = t0.elapsed().as_secs_f64();
        let (mut bad_pkg, mut bad_rust_bits) = (0usize, 0usize);
        let mut first: Option<String> = None;
        for b in 0..n {
            let o = &out[9 * b..9 * b + 9];
            let gg = &g[9 * b..9 * b + 9];
            // vs the package (as battery.rs: == on registers/halted; write fields when written)
            let mut ok = gg[0] == o[0] && gg[1] == o[1] && gg[2] == o[2] && gg[3] == o[3] && gg[8] == o[8];
            let py_wrote = o[6] > 0.5;
            let g_wrote = gg[6] > 0.5;
            if py_wrote != g_wrote {
                ok = false;
            } else if g_wrote {
                ok = ok && gg[4] == o[4] && gg[5] == o[5] && gg[7] == o[7];
            }
            // vs the Rust port, bit for bit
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
            if mach != 0 {
                lane.step_limb(&prog, &mut mem, mach == 2);
            } else if mode_all == 1 {
                lane.step_all(&prog, &mut mem);
            } else {
                lane.step_sel(&prog, &mut mem);
            }
            let (wa, wv, wb) = mem.wrote.unwrap_or((0.0, 0.0, false));
            let rr = [lane.pc, lane.ax, lane.sp, lane.bp, wa, wv, if mem.wrote.is_some() { 1.0 } else { 0.0 }, if wb { 1.0 } else { 0.0 }, if lane.halted { 1.0 } else { 0.0 }];
            let bits_ok = (0..9).all(|k| rr[k].to_bits() == gg[k].to_bits());
            if !ok {
                bad_pkg += 1;
            }
            if !bits_ok {
                bad_rust_bits += 1;
            }
            if (!ok || !bits_ok) && first.is_none() {
                first = Some(format!("case {b} op {} gpu {:?} py {:?} rust {:?}", prog.ops[b], gg, o, rr));
            }
        }
        all_ok &= bad_pkg == 0 && bad_rust_bits == 0;
        parts.push(format!("\"step_{mode}\":{{\"cases\":{n},\"mismatchesVsPackage\":{bad_pkg},\"bitMismatchesVsRustPort\":{bad_rust_bits},\"gpuS\":{dt:.3},\"firstBad\":{:?}}}", first.unwrap_or_default()));
    }
    // DIV/MOD
    let pairs = divmod_pairs();
    let a: Vec<f64> = pairs.iter().map(|p| p.0).collect();
    let b: Vec<f64> = pairs.iter().map(|p| p.1).collect();
    let mut q = vec![0f64; a.len()];
    let mut r = vec![0f64; a.len()];
    assert_eq!(unsafe { (lib.divmod)(a.as_ptr(), b.as_ptr(), q.as_mut_ptr(), r.as_mut_ptr(), a.len() as i32) }, 0);
    let (mut dm_exact_bad, mut dm_bits_bad) = (0u64, 0u64);
    for i in 0..a.len() {
        let eq = if b[i] == 0.0 { q[i] == 0.0 && r[i] == 0.0 } else { q[i] == (a[i] / b[i]).floor() && r[i] == a[i] % b[i] };
        if !eq {
            dm_exact_bad += 1;
        }
        let (cq, cr) = divmod_candidates(a[i], b[i]);
        if cq.to_bits() != q[i].to_bits() || cr.to_bits() != r[i].to_bits() {
            dm_bits_bad += 1;
        }
    }
    all_ok &= dm_exact_bad == 0 && dm_bits_bad == 0;
    let j = format!(
        "{{\"machine\":{mach},\"what\":\"CUDA step (LLMVM_MACHINE; default fp64) (gpu/gpu_verify.cu, nvcc --fmad=false) vs the package CleverVM.step (Fp64WholeFullISAVM) on the port_battery.py cases, and bit-for-bit vs the Rust port; DIV/MOD cell on the GPU vs exact division and vs the Rust port\",\"device\":{info},{},\"divmod\":{{\"cases\":{},\"mismatchesVsExact\":{dm_exact_bad},\"bitMismatchesVsRustPort\":{dm_bits_bad}}},\"verdict\":\"{}\"}}",
        parts.join(","),
        a.len(),
        if all_ok { "PASS" } else { "FAIL" }
    );
    println!("{j}");
    if let Some(p) = pos.get(1) {
        std::fs::write(p, &j).unwrap();
    }
    std::process::exit(if all_ok { 0 } else { 1 });
}
