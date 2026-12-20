//! Trusted orchestration pieces shared by the native driver and the wasm build: the
//! verified-stdout frame scanner, the last-writer-wins delta composition and the negative
//! control tampers.  Port of web/pipeline.js.  *[draft -- AI-written, pending review]*

use crate::sha256::{sha256_hex, Sha256};
use crate::Round;

fn hexl(c: u8) -> i32 {
    match c {
        b'0'..=b'9' => (c - b'0') as i32,
        b'a'..=b'f' => (c - b'a' + 10) as i32,
        _ => -1,
    }
}
fn hexu(c: u8) -> i32 {
    match c {
        b'A'..=b'F' => (c - b'A' + 10) as i32,
        _ => hexl(c),
    }
}
/// bytes.fromhex(line) (whitespace between pairs, upper/lower digits); None if it raises
pub fn fromhex_bytes(line: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(line.len() / 2);
    let mut i = 0;
    while i < line.len() {
        let c = line[i];
        if matches!(c, 9 | 10 | 11 | 12 | 13 | 32) {
            i += 1;
            continue;
        }
        if i + 1 >= line.len() || hexu(c) < 0 || hexu(line[i + 1]) < 0 {
            return None;
        }
        out.push(((hexu(c) << 4) | hexu(line[i + 1])) as u8);
        i += 2;
    }
    Some(out)
}

/// LLMVM_DOOM_PLANAR=1: lean images print the frame as a planar hex line (the low-nibble plane,
/// 64,000 hex chars, then the high-nibble plane); the frame's sha256 is taken over the same
/// 64,000 framebuffer bytes as for the other images (doom_e1m1.decode_frame_line).  Read once.
pub fn planar() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("LLMVM_DOOM_PLANAR").map(|v| v == "1").unwrap_or(false))
}
/// LLMVM_DOOM_WORDHEX=1 (opt-in; word-hex images, docs/DOOM_STEPS_OPT.md §8): the frame line is
/// the framebuffer as 16,000 little-endian 32-bit words, each printed with printf "%08x" (8 chars
/// = pixels 4j+3, 4j+2, 4j+1, 4j); the frame's sha256 is over the same 64,000 framebuffer bytes
/// (doom_e1m1.decode_frame_line(line, "word")).  A frame-line format, not an instruction.  Read once.
pub fn wordhex() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("LLMVM_DOOM_WORDHEX").map(|v| v == "1").unwrap_or(false))
}
/// the framebuffer bytes of a word-hex line (None unless it is 128,000 hex chars)
pub fn deword(line: &[u8]) -> Option<Vec<u8>> {
    if line.len() != 128000 {
        return None;
    }
    let mut px = fromhex_bytes(line)?;
    for w in px.chunks_mut(4) {
        w.reverse();
    }
    Some(px)
}
/// the interleaved hex line of a planar line (None unless it is 128,000 chars)
pub fn deplanar(line: &[u8]) -> Option<Vec<u8>> {
    if line.len() != 128000 {
        return None;
    }
    let mut o = vec![0u8; 128000];
    for i in 0..64000 {
        o[2 * i] = line[64000 + i];
        o[2 * i + 1] = line[i];
    }
    Some(o)
}

#[derive(Clone, Debug)]
pub struct Frame {
    pub k: usize,
    pub sha256: Option<String>,
    pub line_sha256: String,
    pub accepted_steps: u64,
    pub wall_s: f64,
    pub pixels: Option<Vec<u8>>,
}

pub struct Scanner {
    line: Vec<u8>,
    line_len: usize,
    pub frames: Vec<Frame>,
    pub stdout_hash: Sha256,
    pub stdout_len: u64,
    pub text_tail: String,
    pub keep_pixels: bool,
}

impl Default for Scanner {
    fn default() -> Self {
        Self::new()
    }
}

impl Scanner {
    pub fn new() -> Self {
        Scanner { line: vec![0u8; 140000], line_len: 0, frames: Vec::new(), stdout_hash: Sha256::new(), stdout_len: 0, text_tail: String::new(), keep_pixels: false }
    }
    /// scan verified stdout; returns the indices of frames completed by this chunk
    pub fn scan(&mut self, bytes: &[u8], accepted: u64, wall_s: f64) -> usize {
        self.stdout_hash.update(bytes);
        self.stdout_len += bytes.len() as u64;
        let mut new = 0;
        for &c in bytes {
            if c == 0x0a {
                let l = self.line_len;
                if l >= 100000 {
                    let hex = (0..64).all(|j| hexl(self.line[j]) >= 0);
                    if hex && l <= self.line.len() {
                        self.frame(l, accepted, wall_s);
                        new += 1;
                    }
                } else {
                    let m = l.min(200);
                    let s: String = self.line[..m].iter().map(|&b| b as char).collect();
                    self.text_tail.push_str(&s);
                    self.text_tail.push('\n');
                    if self.text_tail.len() > 4000 {
                        let cut = self.text_tail.len() - 2000;
                        let cut = (cut..self.text_tail.len()).find(|&i| self.text_tail.is_char_boundary(i)).unwrap();
                        self.text_tail = self.text_tail[cut..].to_string();
                    }
                }
                self.line_len = 0;
            } else {
                if self.line_len < self.line.len() {
                    self.line[self.line_len] = c;
                }
                self.line_len += 1;
            }
        }
        new
    }
    fn frame(&mut self, l: usize, accepted: u64, wall_s: f64) {
        let line = &self.line[..l];
        let px = if wordhex() {
            deword(line)
        } else if planar() {
            deplanar(line).and_then(|x| fromhex_bytes(&x))
        } else {
            fromhex_bytes(line)
        };
        let sha = px.as_ref().map(|p| sha256_hex(p));
        let mut with_nl = line.to_vec();
        with_nl.push(0x0a);
        let line_sha = sha256_hex(&with_nl);
        let k = self.frames.len();
        self.frames.push(Frame { k, sha256: sha, line_sha256: line_sha, accepted_steps: accepted, wall_s, pixels: if self.keep_pixels { px } else { None } });
    }
}

/// last-writer-wins composition of a round's byte deltas (== exactly sequential application)
pub struct Dedup {
    st: Vec<Option<&'static mut [u32]>>,
    gen: u32,
}
impl Default for Dedup {
    fn default() -> Self {
        Self::new()
    }
}
impl Dedup {
    pub fn new() -> Self {
        let mut st = Vec::with_capacity(65536);
        st.resize_with(65536, || None);
        Dedup { st, gen: 0 }
    }
    pub fn compose(&mut self, d_addr: &[u32], d_val: &[u8]) -> (Vec<u32>, Vec<u8>) {
        self.gen = self.gen.wrapping_add(1);
        if self.gen >= 4096 {
            // as the verifier's stamps: zero the tables between compositions every 4k rounds
            // (their resident pages are released; a cell only ever matches the current gen)
            for t in self.st.iter_mut().flatten() {
                crate::mem::release_table(t);
            }
            self.gen = 1;
        }
        let gen = self.gen;
        let mut ua = Vec::with_capacity(d_addr.len() / 4);
        let mut uv = Vec::with_capacity(d_addr.len() / 4);
        for k in (0..d_addr.len()).rev() {
            let a = d_addr[k];
            let p = (a >> 16) as usize;
            let s = &mut self.st[p];
            if s.is_none() {
                *s = Some(crate::mem::zeroed_table());
            }
            let cell = &mut s.as_mut().unwrap()[(a & 0xffff) as usize];
            if *cell == gen {
                continue;
            }
            *cell = gen;
            ua.push(a);
            uv.push(d_val[k]);
        }
        (ua, uv)
    }
}

/// negative controls (draft lies), as web/pipeline.js _applyTamper
#[derive(Clone, Debug)]
pub struct Tamper {
    pub kind: String,
    pub at: u64,
    pub done: bool,
    pub round: Option<usize>,
}
impl Tamper {
    pub fn parse(t: &str) -> Option<Tamper> {
        if t.is_empty() {
            return None;
        }
        let mut it = t.splitn(2, '@');
        let kind = it.next().unwrap().to_string();
        let at = it.next().map(|x| x.parse().unwrap_or(0)).unwrap_or(0);
        Some(Tamper { kind, at, done: false, round: None })
    }
    /// lo = steps drafted before this round
    pub fn apply(&mut self, r: usize, rd: &mut Round, lo: u64) {
        if self.done {
            return;
        }
        let hi = lo + rd.n as u64;
        let at = self.at;
        let seg_of = |rd: &Round, step: u64| -> Option<usize> {
            let mut b = lo;
            for (i, &l) in rd.seg_len.iter().enumerate() {
                if step < b + l as u64 {
                    return Some(i);
                }
                b += l as u64;
            }
            None
        };
        let inr = lo <= at && at < hi;
        match self.kind.as_str() {
            "boot" if r == 0 => {
                rd.start[1] = 1.0;
                self.done = true;
            }
            "reg" if inr => {
                let w = 4 * (at - lo) as usize + 1;
                if w < rd.states.len() {
                    rd.states[w] ^= 0x100;
                } else {
                    // rule C1': the round carries only its claimed end state
                    rd.states[1] ^= 0x100;
                }
                self.done = true;
            }
            "mem" if inr => {
                if let Some(i0) = seg_of(rd, at) {
                    for i in i0..rd.seg_len.len() {
                        if rd.d_off[i + 1] > rd.d_off[i] {
                            let k = rd.d_off[i] as usize;
                            rd.d_val[k] = rd.d_val[k].wrapping_add(1);
                            self.done = true;
                            break;
                        }
                    }
                }
            }
            "memnew" if inr => {
                if let Some(i) = seg_of(rd, at) {
                    let k = rd.d_off[i + 1] as usize;
                    rd.d_addr.insert(k, 0x00fffff0);
                    rd.d_val.insert(k, 0x5a);
                    for j in (i + 1)..rd.d_off.len() {
                        rd.d_off[j] += 1;
                    }
                    self.done = true;
                }
            }
            "out" if inr => {
                if let Some(i) = seg_of(rd, at) {
                    rd.outs[i].push(0x58);
                    self.done = true;
                }
            }
            "inbyte" if inr => {
                if let Some(i0) = seg_of(rd, at) {
                    // (as the JS loop: nothing if the step is in segment 0)
                    for i in (if i0 >= 1 { i0 } else { rd.seg_len.len() })..rd.seg_len.len() {
                        // flip pending[0] ^= 1 in the proposed seam state of segment i
                        let e = &rd.seg_ext[i];
                        if let Some(p) = e.find("\"pending\":[") {
                            let st = p + "\"pending\":[".len();
                            let rest = &e[st..];
                            if rest.starts_with(']') {
                                continue;
                            }
                            let end = rest.find([',', ']']).unwrap();
                            let v: u32 = rest[..end].parse().unwrap();
                            rd.seg_ext[i] = format!("{}{}{}", &e[..st], v ^ 1, &rest[end..]);
                            self.done = true;
                            break;
                        }
                    }
                }
            }
            _ => {}
        }
        if self.done {
            self.round = Some(r);
        }
    }
}
