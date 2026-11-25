//! Differential battery (Rust side): see doom_rt::battery.  *[draft -- AI-written, pending review]*
fn rd(path: &str) -> Vec<f64> {
    let b = std::fs::read(path).expect(path);
    b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
}
fn main() {
    let base = std::env::args().nth(1).filter(|s| !s.is_empty()).unwrap_or_else(|| format!("{}/../web_canonical/results/port_battery", env!("CARGO_MANIFEST_DIR")));
    let (v, j) = doom_rt::battery::run_battery(&rd(&format!("{base}_in.f64")), &rd(&format!("{base}_words.f64")), &rd(&format!("{base}_out.f64")), std::env::consts::ARCH);
    println!("{j}");
    if let Some(p) = std::env::args().nth(2) {
        std::fs::write(p, j).unwrap();
    }
    std::process::exit(if v { 0 } else { 1 });
}
