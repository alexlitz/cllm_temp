//! The soundness counterexamples of web_canonical/gates/soundness_node.mjs (A round-shape
//! replay, B unchecked delta bytes, C fromhex, D short segment), run against the GPU verifier
//! path (src/gpu.rs + gpu/gpu_verify.cu) instead of the JS/wasm verifier.  E (fd paths) concerns
//! only the CPU I/O host, which the GPU path reaches through its NEED_HOST fallback unchanged.
//! *[draft -- AI-written, pending review]*
use doom_rt::draft::Draft;
use doom_rt::fp64::Prog;
use doom_rt::gpu::{wait_for_gpu, GpuCfg, GpuVerifier, Lib};
use doom_rt::io::{ext_string, DoomIO, Files, Host, InputLog};
use doom_rt::program::{load_c4img, translate, Img};
use doom_rt::verifier::{Res, Verifier};
use doom_rt::Round;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

const K: usize = 4096;

fn cfg() -> GpuCfg {
    GpuCfg { max_lanes: 64, max_steps: 1 << 16, max_d: 1 << 18, tbits: 11, tcap: 1536, put_cap: K as u32, block: 128, cells: 0 }
}
fn verify_gpu(lib: Lib, host: Verifier, rounds: Vec<Round>) -> Vec<(usize, Res)> {
    let mut gv = GpuVerifier::new(lib, host, cfg()).expect("gpu init");
    gv.submit(rounds.into_iter().enumerate().map(|(i, r)| (i, Arc::new(r))).collect()).expect("submit");
    let out = gv.complete_oldest().expect("complete");
    drop(gv);
    unsafe { (lib.shutdown)() };
    out
}
fn why(r: &Res) -> String {
    r.why.as_ref().map(|w| format!("{}@seg{}step{}", w.check, w.seg, w.step)).unwrap_or("none".into())
}

fn main() {
    let here = env!("CARGO_MANIFEST_DIR");
    let lib_path = std::env::args().nth(1).filter(|a| !a.starts_with("--")).unwrap_or("/tmp/doom_gpu_target/libgpu_verify.so".into());
    // GV_DEVICE=n: run on that device (the 2-GPU driver runs one verifier per device)
    let pref = std::env::var("GV_DEVICE").ok().and_then(|v| v.parse().ok());
    let dev = wait_for_gpu(1500, 3600.0, pref).expect("gpu");
    let lib = Lib::load(&lib_path).unwrap();
    unsafe { (lib.set_device)(dev) };
    let img_b = std::fs::read(format!("{here}/../web_canonical/web/doom_title.c4img")).unwrap();
    let img = load_c4img(&img_b).unwrap();
    let prog = Arc::new(translate(&img, false).unwrap());
    let mut fm = HashMap::new();
    fm.insert(b"doom1.wad".to_vec(), Arc::new(std::fs::read(format!("{here}/../browser_webgpu/web/doom1.wad")).unwrap()));
    let files: Files = Arc::new(fm);
    let new_ver = || Verifier::new(prog.clone(), &img, files.clone(), InputLog::None, false, Some(K));
    let new_draft = || Draft::new(prog.clone(), &img, files.clone(), InputLog::None);
    let mut parts = Vec::new();
    let mut ok = true;

    // A: an honest 2-segment round whose claimed n is only its first segment
    {
        let mut d = new_draft();
        let mut r0 = d.run_round(2, K, u64::MAX).unwrap();
        let honest = r0.n;
        r0.n = r0.seg_len[0] as usize;
        let res = verify_gpu(lib, new_ver(), vec![r0]);
        let (_, r) = &res[0];
        let p = r.why.as_ref().is_some_and(|w| w.check == "C7_shape") && r.prefix == 0;
        ok &= p;
        parts.push(format!("\"A_round_shape_replay\":{{\"honest_n\":{honest},\"prefix\":{},\"why\":\"{}\",\"REJECTED_C7\":{p}}}", r.prefix, why(r)));
    }
    // B: a delta entry outside every segment's d_off range
    {
        let mut d = new_draft();
        let mut r0 = d.run_round(1, K, u64::MAX).unwrap();
        let a = d.sp.wrapping_add(8);
        r0.d_addr.push(a);
        r0.d_val.push(d.mem.get_byte(a) ^ 1);
        let res = verify_gpu(lib, new_ver(), vec![r0]);
        let (_, r) = &res[0];
        let p = r.why.as_ref().is_some_and(|w| w.check == "C7_shape");
        ok &= p;
        parts.push(format!("\"B_unchecked_delta\":{{\"prefix\":{},\"why\":\"{}\",\"REJECTED_C7\":{p}}}", r.prefix, why(r)));
    }
    // C: IMM 10; PSH; PUTCHAR(argc 1); HALT with a frame-shaped, non-hex current line
    {
        let fprog = Arc::new(Prog { ops: vec![1, 13, 65, 38], imms: vec![10.0, 0.0, 1.0, 0.0], n: 4 });
        let fimg = Img { ops: vec![], imms: vec![], data: vec![0; 4], argc_at: HashMap::new(), data_base: 0x10000, stack_top: 0x1000_0000, mem_size: 0 };
        let run = |valid: bool| -> (Res, String) {
            let st = Host { pending: vec![], owed: vec![], frames: 0, reads: 0, line_len: 100000, prefix: vec![0x30; 64], hx: if valid { 0 } else { 2 } };
            let ext = ext_string(&BTreeMap::new(), 3, Some(&st));
            // the round as an (honest) non-interactive draft computes it, with the host seam state set by hand
            let mut d = Draft::new(fprog.clone(), &fimg, files.clone(), InputLog::None);
            let mut r = d.run_round(1, K, u64::MAX).unwrap();
            // what the honest serial host prints / ends in (for the valid line the frame counter moves)
            let mut io = DoomIO::from_ext(files.clone(), &ext, true).unwrap();
            let _ = io.putchar_byte(10);
            r.ext0 = ext.clone();
            r.seg_ext = vec![ext.clone()];
            r.end_ext = io.ext();
            let v = Verifier::new(fprog.clone(), &fimg, files.clone(), InputLog::Script, false, Some(K));
            let mut gv = GpuVerifier::new(lib, v, cfg()).expect("gpu init");
            gv.submit(vec![(1, Arc::new(r))]).unwrap(); // index 1: not round 0 (C0 is not the point)
            let res = gv.complete_oldest().unwrap().remove(0).1;
            drop(gv);
            unsafe { (lib.shutdown)() };
            (res, io.stdout.len().to_string())
        };
        let (inv, _) = run(false);
        let (val, _) = run(true);
        let p = inv.prefix == 2 && inv.why.as_ref().is_some_and(|w| w.check.starts_with("C4_io_error"));
        ok &= p;
        parts.push(format!("\"C_fromhex\":{{\"invalid_line\":{{\"prefix\":{},\"why\":\"{}\"}},\"valid_line\":{{\"prefix\":{},\"n\":{},\"why\":\"{}\"}},\"REJECTS_NONHEX_FRAME_STEP\":{p}}}", inv.prefix, why(&inv), val.prefix, val.n, why(&val)));
    }
    // D: a round [K, 3] whose last delta also claims the stores of the next 40 steps
    {
        let mut d = new_draft();
        let mut r = d.run_round(2, K, (K + 3) as u64).unwrap();
        let mut ahead = new_draft();
        let _ = ahead.run_round(1, K + 3, (K + 3) as u64).unwrap();
        let extra = ahead.run_round(1, 40, 40).unwrap();
        let mut add = Vec::new();
        for k in 0..extra.d_addr.len() {
            if d.mem.get_byte(extra.d_addr[k]) != extra.d_val[k] {
                add.push((extra.d_addr[k], extra.d_val[k]));
            }
        }
        for &(a, v) in &add {
            r.d_addr.push(a);
            r.d_val.push(v);
        }
        let last = r.d_off.len() - 1;
        r.d_off[last] = r.d_addr.len() as i32;
        let res = verify_gpu(lib, new_ver(), vec![r]);
        let (_, rr) = &res[0];
        let p = !add.is_empty() && rr.why.as_ref().is_some_and(|w| w.check == "C3_seam_mem");
        ok &= p;
        parts.push(format!("\"D_short_segment\":{{\"extra_bytes_claimed\":{},\"prefix\":{},\"n\":{},\"why\":\"{}\",\"REJECTED_C3\":{p}}}", add.len(), rr.prefix, rr.n, why(rr)));
    }
    let j = format!("{{\"what\":\"soundness counterexamples A-D (soundness_node.mjs) against the GPU verifier path\",\"K\":{K},{},\"verdict\":\"{}\"}}", parts.join(","), if ok { "PASS" } else { "FAIL" });
    println!("{j}");
    if let Some(p) = std::env::args().nth(2) {
        std::fs::write(p, &j).unwrap();
    }
    std::process::exit(if ok { 0 } else { 1 });
}
