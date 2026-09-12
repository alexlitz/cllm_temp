// main.rs -- native CLI verifier for the browser_doom c4 VM.
//
// Loads the C4IMG64 image, backs open("./doom1.wad") with the real WAD read into
// an in-memory MemHost (SAME code path the browser uses), runs to the Doom title
// frame, and prints the final register state + framebuffer SHA-256 so it can be
// gated byte-exact against c4vm.py (analysis/browser_doom/doom64_ref.json).

use browser_doom::{parse_image, Machine, MemHost};
use std::time::Instant;

// minimal SHA-256 (no external crates).
mod sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    pub fn hex(data: &[u8]) -> String {
        let mut h: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
            0x5be0cd19,
        ];
        let bitlen = (data.len() as u64).wrapping_mul(8);
        let mut msg = data.to_vec();
        msg.push(0x80);
        while msg.len() % 64 != 56 {
            msg.push(0);
        }
        msg.extend_from_slice(&bitlen.to_be_bytes());
        for chunk in msg.chunks_exact(64) {
            let mut w = [0u32; 64];
            for i in 0..16 {
                w[i] = u32::from_be_bytes([
                    chunk[i * 4],
                    chunk[i * 4 + 1],
                    chunk[i * 4 + 2],
                    chunk[i * 4 + 3],
                ]);
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[i - 7])
                    .wrapping_add(s1);
            }
            let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
                (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
            for i in 0..64 {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ ((!e) & g);
                let t1 = hh
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(K[i])
                    .wrapping_add(w[i]);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let t2 = s0.wrapping_add(maj);
                hh = g;
                g = f;
                f = e;
                e = d.wrapping_add(t1);
                d = c;
                c = b;
                b = a;
                a = t1.wrapping_add(t2);
            }
            h[0] = h[0].wrapping_add(a);
            h[1] = h[1].wrapping_add(b);
            h[2] = h[2].wrapping_add(c);
            h[3] = h[3].wrapping_add(d);
            h[4] = h[4].wrapping_add(e);
            h[5] = h[5].wrapping_add(f);
            h[6] = h[6].wrapping_add(g);
            h[7] = h[7].wrapping_add(hh);
        }
        let mut out = String::with_capacity(64);
        for v in h.iter() {
            out.push_str(&format!("{:08x}", v));
        }
        out
    }
}

fn extract_frame(stdout: &[u8]) -> Option<Vec<u8>> {
    let mut frame: Option<&[u8]> = None;
    for line in stdout.split(|&b| b == b'\n') {
        if line.len() >= 100000 && line[..64].iter().all(|&c| c.is_ascii_hexdigit()) {
            frame = Some(line);
        }
    }
    frame.map(|line| {
        let mut fb = Vec::with_capacity(line.len() / 2);
        let mut i = 0;
        while i + 1 < line.len() {
            let hi = (line[i] as char).to_digit(16).unwrap() as u8;
            let lo = (line[i + 1] as char).to_digit(16).unwrap() as u8;
            fb.push((hi << 4) | lo);
            i += 2;
        }
        fb
    })
}

/// Scan machine stdout starting at byte `from` for the NEXT complete frame line;
/// return (frame_indices, end_offset_after_newline) or None.
fn next_frame_from(stdout: &[u8], from: usize) -> Option<(Vec<u8>, usize)> {
    let mut i = from;
    while i < stdout.len() {
        // find end of line
        let mut j = i;
        while j < stdout.len() && stdout[j] != b'\n' {
            j += 1;
        }
        if j >= stdout.len() {
            return None; // incomplete line
        }
        let line = &stdout[i..j];
        if line.len() >= 100000 && line[..64].iter().all(|&c| c.is_ascii_hexdigit()) {
            let mut fb = Vec::with_capacity(line.len() / 2);
            let mut k = 0;
            while k + 1 < line.len() {
                let hi = (line[k] as char).to_digit(16).unwrap() as u8;
                let lo = (line[k + 1] as char).to_digit(16).unwrap() as u8;
                fb.push((hi << 4) | lo);
                k += 2;
            }
            return Some((fb, j + 1));
        }
        i = j + 1;
    }
    None
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut image = String::from("analysis/browser_doom/doom64.c4img");
    let mut wad = String::from("/home/alexlitz/Documents/misc/c4_doom/id_port/doom1.wad");
    let mut max_cycles: u64 = 2_000_000_000;
    let mut frames = 0usize; // >0 => interactive multi-frame mode
    let mut input_script = String::new(); // "tic:type:code,tic:type:code" injected at frame `tic`
    let mut fold = false; // use the render-superinstruction fold
    let mut dump_fb = String::new(); // if set, write each frame's raw bytes to <prefix>_<idx>.bin
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--image" => {
                i += 1;
                image = args[i].clone();
            }
            "--wad" => {
                i += 1;
                wad = args[i].clone();
            }
            "--max-cycles" => {
                i += 1;
                max_cycles = args[i].parse().unwrap();
            }
            "--frames" => {
                i += 1;
                frames = args[i].parse().unwrap();
            }
            "--input" => {
                i += 1;
                input_script = args[i].clone();
            }
            "--fold" => fold = true,
            "--dump-fb" => {
                i += 1;
                dump_fb = args[i].clone();
            }
            _ => {}
        }
        i += 1;
    }

    let raw = std::fs::read(&image).expect("read image");
    let img = parse_image(&raw).expect("parse image");
    eprintln!(
        "loaded {}: {} instrs, {} data bytes, data_base={:#x} stack_top={:#x} mem_size={:#x}",
        image,
        img.n_code,
        img.data.len(),
        img.data_base,
        img.stack_top,
        img.mem_size
    );

    let wad_bytes = std::fs::read(&wad).expect("read wad");
    eprintln!("loaded wad {}: {} bytes", wad, wad_bytes.len());
    let mut host = MemHost::new();
    host.add_file(b"doom1.wad", wad_bytes);

    let mut m = Machine::from_image(img, host);

    // ---- interactive multi-frame mode: feed scripted input per tic, run until
    // each next frame line, print per-frame cycle+SHA (byte-exact gate + fps). --
    if frames > 0 {
        // parse input script: "frame:type:code" entries, comma-separated.
        let mut sched: std::collections::HashMap<usize, Vec<(u8, u8)>> =
            std::collections::HashMap::new();
        for tok in input_script.split(',') {
            let tok = tok.trim();
            if tok.is_empty() {
                continue;
            }
            let parts: Vec<&str> = tok.split(':').collect();
            if parts.len() == 3 {
                let f: usize = parts[0].parse().unwrap();
                let ty: u8 = parts[1].parse().unwrap();
                let code: u8 = parts[2].parse().unwrap();
                sched.entry(f).or_default().push((ty, code));
            }
        }
        let t0 = Instant::now();
        let mut scanned = 0usize;
        let mut prev_cycle = 0u64;
        for fidx in 0..frames {
            // queue this tic's input records + the [0xFF,0] end-of-batch sentinel.
            if let Some(evs) = sched.get(&fidx) {
                for &(ty, code) in evs {
                    m.host.stdin.push(ty);
                    m.host.stdin.push(code);
                }
            }
            m.host.stdin.push(0xFF);
            m.host.stdin.push(0x00);
            // run until the next complete frame line appears, or halt/budget.
            let mut got = None;
            while !m.halted && m.cycle < max_cycles {
                let ran = if fold { m.step_fold(2_000_000) } else { m.step(2_000_000) };
                if ran == 0 {
                    break;
                }
                if let Some((fb, end)) = next_frame_from(&m.host.stdout, scanned) {
                    scanned = end;
                    got = Some(fb);
                    break;
                }
            }
            match got {
                Some(fb) => {
                    let dcyc = m.cycle - prev_cycle;
                    prev_cycle = m.cycle;
                    if !dump_fb.is_empty() {
                        std::fs::write(format!("{}_{}.bin", dump_fb, fidx), &fb)
                            .expect("write fb dump");
                    }
                    println!(
                        "FRAME {} cycle={} dcycle={} sha256={}",
                        fidx,
                        m.cycle,
                        dcyc,
                        sha256::hex(&fb)
                    );
                }
                None => {
                    eprintln!("(no frame {} within budget; halted={})", fidx, m.halted);
                    break;
                }
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        eprintln!(
            "interactive: {} frames, {} cycles in {:.3}s ({:.3}M steps/s)",
            frames,
            m.cycle,
            dt,
            m.cycle as f64 / dt / 1e6
        );
        return;
    }

    let t0 = Instant::now();
    // run in slices so we could report progress; here one big slice is fine.
    let mut total = 0u64;
    loop {
        let ran = if fold { m.step_fold(10_000_000) } else { m.step(10_000_000) };
        total += ran;
        if m.halted || total >= max_cycles || ran == 0 {
            break;
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    let sps = m.cycle as f64 / dt;
    eprintln!(
        "  ran {} cycles in {:.3}s ({:.3}M steps/s); halted={} exit={}",
        m.cycle,
        dt,
        sps / 1e6,
        m.halted,
        m.exit_code
    );

    let stdout = &m.host.stdout;
    eprintln!(
        "FINAL cycle={} pc={} sp={} bp={} ax={} exit={} stdout_len={} stdout_sha256={}",
        m.cycle,
        m.pc,
        m.sp,
        m.bp,
        m.ax,
        m.exit_code,
        stdout.len(),
        sha256::hex(stdout)
    );

    if let Some(fb) = extract_frame(stdout) {
        println!("FRAME_LEN {}", fb.len());
        println!("FRAME_SHA256 {}", sha256::hex(&fb));
    } else {
        println!("FRAME_SHA256 none");
    }
}
