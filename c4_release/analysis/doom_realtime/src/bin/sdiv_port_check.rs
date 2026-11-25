//! Signed DIV/MOD port check: doom_rt::fp64::divmod_candidates (LLMVM_SIGNED_DIVMOD=1) against
//! the llmvm-fp64 version-3 package's Fp64WholeFullISAVM._divmod_candidates on a file of
//! (a, b, q, r) f64 quadruples written by analysis/signed_divmod/sdiv_port_pairs.py.
//! Bit-identical comparison (f64 bits).  *[draft -- AI-written, pending review]*
fn main() {
    let path = std::env::args().nth(1).expect("pairs file");
    assert!(doom_rt::fp64::signed_divmod(), "set LLMVM_SIGNED_DIVMOD=1");
    let b = std::fs::read(&path).expect("read");
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    let n = v.len() / 4;
    let mut bad = 0usize;
    for i in 0..n {
        let (q, r) = doom_rt::fp64::divmod_candidates(v[4 * i], v[4 * i + 1]);
        if q.to_bits() != v[4 * i + 2].to_bits() || r.to_bits() != v[4 * i + 3].to_bits() {
            if bad < 5 {
                eprintln!("DIFF a={} b={} rust=({},{}) pkg=({},{})", v[4 * i], v[4 * i + 1], q, r, v[4 * i + 2], v[4 * i + 3]);
            }
            bad += 1;
        }
    }
    println!("{{\"pairs\":{},\"bitDifferences\":{}}}", n, bad);
    std::process::exit(if bad == 0 { 0 } else { 1 });
}
