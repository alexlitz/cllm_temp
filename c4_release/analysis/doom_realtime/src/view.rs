//! Local terminal viewer for live play (doom_gpu --view): verified frames only, drawn with
//! ANSI true-colour half blocks; keyboard from the terminal in raw mode.
//! *[draft -- AI-written, pending review]*
//!
//! Terminals report key presses, not releases, so a pressed key is released automatically
//! 180 ms after its last repeat.  Keys: arrows or WASD move/turn, space or f = fire,
//! e = use, q = quit.  The status line shows verified fps and the latest input latency.

use std::io::{Read, Write};
use std::sync::mpsc::Sender;
use std::time::{Duration, Instant};

pub const RIGHT: u8 = 0xae;
pub const LEFT: u8 = 0xac;
pub const UP: u8 = 0xad;
pub const DOWN: u8 = 0xaf;
pub const FIRE: u8 = 157;
pub const USE: u8 = b' ';

/// PLAYPAL palette 0 (256 x RGB) from a WAD
pub fn playpal(wad: &[u8]) -> Vec<[u8; 3]> {
    let n = u32::from_le_bytes(wad[4..8].try_into().unwrap()) as usize;
    let dir = u32::from_le_bytes(wad[8..12].try_into().unwrap()) as usize;
    for i in 0..n {
        let e = dir + 16 * i;
        let name = &wad[e + 8..e + 16];
        if name.starts_with(b"PLAYPAL") {
            let off = u32::from_le_bytes(wad[e..e + 4].try_into().unwrap()) as usize;
            return (0..256).map(|j| [wad[off + 3 * j], wad[off + 3 * j + 1], wad[off + 3 * j + 2]]).collect();
        }
    }
    (0..256).map(|j| [j as u8, j as u8, j as u8]).collect()
}

/// draw a 320x200 palette-index frame at 160x100 (each cell = 2x2 px, upper and lower half)
pub fn draw(out: &mut Vec<u8>, px: &[u8], pal: &[[u8; 3]], status: &str) {
    out.extend_from_slice(b"\x1b[H");
    if px.len() >= 64000 {
        for row in 0..50 {
            for col in 0..160 {
                let a = pal[px[(4 * row) * 320 + 2 * col] as usize];
                let b = pal[px[(4 * row + 2) * 320 + 2 * col] as usize];
                let _ = write!(out, "\x1b[38;2;{};{};{}m\x1b[48;2;{};{};{}m\u{2580}", a[0], a[1], a[2], b[0], b[1], b[2]);
            }
            out.extend_from_slice(b"\x1b[0m\r\n");
        }
    }
    let _ = write!(out, "\x1b[0m\x1b[K{status}\r\n");
}

/// raw terminal mode via stty (restored by `restore`)
pub fn raw_mode() {
    let _ = std::process::Command::new("sh").arg("-c").arg("stty raw -echo < /dev/tty").status();
    print!("\x1b[2J\x1b[?25l");
    let _ = std::io::stdout().flush();
}
pub fn restore() {
    let _ = std::process::Command::new("sh").arg("-c").arg("stty sane < /dev/tty").status();
    print!("\x1b[0m\x1b[?25h\r\n");
    let _ = std::io::stdout().flush();
}

/// spawn the keyboard thread: sends (type, keycode) events (0 down, 1 up) and None on quit
pub fn keyboard(tx: Sender<Option<(u8, u8)>>) {
    std::thread::spawn(move || {
        let mut tty = std::fs::File::open("/dev/tty").expect("/dev/tty");
        let (ktx, krx) = std::sync::mpsc::channel::<u8>();
        std::thread::spawn(move || {
            let mut b = [0u8; 16];
            loop {
                match tty.read(&mut b) {
                    Ok(0) | Err(_) => return,
                    Ok(n) => {
                        let mut i = 0;
                        while i < n {
                            let c = b[i];
                            let k = if c == 0x1b && i + 2 < n && b[i + 1] == b'[' {
                                i += 2;
                                match b[i] {
                                    b'A' => Some(UP),
                                    b'B' => Some(DOWN),
                                    b'C' => Some(RIGHT),
                                    b'D' => Some(LEFT),
                                    _ => None,
                                }
                            } else {
                                match c {
                                    b'w' => Some(UP),
                                    b's' => Some(DOWN),
                                    b'a' => Some(LEFT),
                                    b'd' => Some(RIGHT),
                                    b' ' | b'f' => Some(FIRE),
                                    b'e' => Some(USE),
                                    b'q' | 3 => Some(0),
                                    _ => None,
                                }
                            };
                            if let Some(k) = k {
                                if ktx.send(k).is_err() {
                                    return;
                                }
                            }
                            i += 1;
                        }
                    }
                }
            }
        });
        let mut held: std::collections::HashMap<u8, Instant> = Default::default();
        loop {
            match krx.recv_timeout(Duration::from_millis(20)) {
                Ok(0) => {
                    let _ = tx.send(None);
                    return;
                }
                Ok(k) => {
                    if !held.contains_key(&k) && tx.send(Some((0, k))).is_err() {
                        return;
                    }
                    held.insert(k, Instant::now());
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(_) => return,
            }
            let now = Instant::now();
            let up: Vec<u8> = held.iter().filter(|(_, t)| now.duration_since(**t) > Duration::from_millis(180)).map(|(k, _)| *k).collect();
            for k in up {
                held.remove(&k);
                if tx.send(Some((1, k))).is_err() {
                    return;
                }
            }
        }
    });
}
