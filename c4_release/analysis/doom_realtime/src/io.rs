//! The Doom I/O boundary and the interactive host rules; port of web/doom_io.js.
//! DRIVER-SIDE code (no model computes this in the Python or JS verifiers either).
//! *[draft -- AI-written, pending review]*

use crate::fp64::{rhe, u32i};
use crate::json::{self, J};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

pub const MASK: f64 = 4294967295.0;
pub const READ: i32 = 31;
pub const PRTF: i32 = 33;
pub const OPEN: i32 = 30;
pub const CLOS: i32 = 32;
pub const LSEEK: i32 = 40;
pub const FSTAT: i32 = 41;
pub const GETCHAR: i32 = 64;
pub const PUTCHAR: i32 = 65;

#[inline(always)]
pub fn is_io_op(op: i32) -> bool {
    matches!(op, 30 | 31 | 32 | 33 | 40 | 41 | 64 | 65)
}

fn hexset(c: u8) -> bool {
    c.is_ascii_digit() || (b'a'..=b'f').contains(&c)
}
fn fh_digit(c: u8) -> bool {
    c.is_ascii_hexdigit()
}
fn fh_ws(c: u8) -> bool {
    matches!(c, 9 | 10 | 11 | 12 | 13 | 32)
}
/// incremental validity of Python's bytes.fromhex (0 expect first digit, 1 second, 2 invalid)
pub fn fromhex_step(hx: u8, c: u8) -> u8 {
    if hx == 2 {
        return 2;
    }
    if fh_digit(c) {
        return hx ^ 1;
    }
    if fh_ws(c) && hx == 0 {
        return 0;
    }
    2
}

#[derive(Debug, Clone)]
pub enum IoErr {
    InputPending(u32),
    HostAbort,
    Error(String),
}
impl IoErr {
    pub fn msg(&self) -> String {
        match self {
            IoErr::InputPending(k) => format!("input batch {k} not yet committed"),
            IoErr::HostAbort => "frame-shaped line is not valid hex (serial Host raises)".into(),
            IoErr::Error(s) => s.clone(),
        }
    }
}

// --- common.batch_for_frame (scripted input) ---
pub fn batch_for_frame(k: u32) -> Vec<u8> {
    const RIGHT: u8 = 0xae;
    const LEFT: u8 = 0xac;
    const UP: u8 = 0xad;
    const FIRE: u8 = 157;
    let kk = k % 26;
    let mut out = Vec::new();
    let ev: &[(u8, u8)] = match kk {
        8 => &[(0, RIGHT)],
        12 => &[(1, RIGHT)],
        13 => &[(0, UP)],
        17 => &[(1, UP)],
        18 => &[(0, LEFT)],
        21 => &[(1, LEFT)],
        22 => &[(0, FIRE)],
        23 => &[(1, FIRE)],
        _ => &[],
    };
    for &(t, key) in ev {
        out.push(t);
        out.push(key);
    }
    out.push(0xff);
    out.push(0x00);
    out
}

/// The trusted input log: scripted, or committed keyboard batches.
#[derive(Clone, Debug)]
pub enum InputLog {
    None,
    Script,
    Keys(HashMap<u32, Vec<u8>>),
}
impl InputLog {
    pub fn get(&self, k: u32) -> Option<Vec<u8>> {
        match self {
            InputLog::None => None,
            InputLog::Script => Some(batch_for_frame(k)),
            InputLog::Keys(m) => m.get(&k).cloned(),
        }
    }
    pub fn interactive(&self) -> bool {
        !matches!(self, InputLog::None)
    }
}

// --- run_machine._format: Python %-formatting semantics ---
fn sx(v: f64) -> f64 {
    if v >= 2147483648.0 {
        v - 4294967296.0
    } else {
        v
    }
}
#[derive(Default)]
struct Spec {
    minus: bool,
    plus: bool,
    space: bool,
    zero: bool,
    alt: bool,
    width: usize,
    prec: Option<usize>,
}
const PAD_LIMIT: usize = 1 << 28; // a JS string that long throws RangeError; treated as an error here
fn to_radix(mut v: u64, base: u64, upper: bool) -> Vec<u8> {
    if v == 0 {
        return vec![b'0'];
    }
    let mut d = Vec::new();
    while v > 0 {
        let x = (v % base) as u8;
        d.push(if x < 10 { b'0' + x } else if upper { b'A' + x - 10 } else { b'a' + x - 10 });
        v /= base;
    }
    d.reverse();
    d
}
fn py_int(spec: &Spec, v: f64, conv: u8) -> Result<Vec<u8>, IoErr> {
    let neg = v < 0.0;
    let mag = v.abs() as u64;
    let mut digits = match conv {
        b'd' => to_radix(mag, 10, false),
        b'x' => to_radix(mag, 16, false),
        _ => to_radix(mag, 16, true),
    };
    if let Some(p) = spec.prec {
        if p > PAD_LIMIT {
            return Err(IoErr::Error("Invalid count value".into()));
        }
        if digits.len() < p {
            let mut z = vec![b'0'; p - digits.len()];
            z.extend_from_slice(&digits);
            digits = z;
        }
    }
    let mut prefix: Vec<u8> = if neg {
        b"-".to_vec()
    } else if spec.plus {
        b"+".to_vec()
    } else if spec.space {
        b" ".to_vec()
    } else {
        Vec::new()
    };
    if spec.alt && conv == b'x' {
        prefix.extend_from_slice(b"0x");
    }
    if spec.alt && conv == b'X' {
        prefix.extend_from_slice(b"0X");
    }
    let len = prefix.len() + digits.len();
    if spec.width > len {
        let pad = spec.width - len;
        if pad > PAD_LIMIT {
            return Err(IoErr::Error("Invalid count value".into()));
        }
        let mut o = Vec::with_capacity(spec.width);
        if spec.minus {
            o.extend_from_slice(&prefix);
            o.extend_from_slice(&digits);
            o.resize(o.len() + pad, b' ');
        } else if spec.zero {
            o.extend_from_slice(&prefix);
            o.resize(o.len() + pad, b'0');
            o.extend_from_slice(&digits);
        } else {
            o.resize(pad, b' ');
            o.extend_from_slice(&prefix);
            o.extend_from_slice(&digits);
        }
        return Ok(o);
    }
    let mut o = prefix;
    o.extend_from_slice(&digits);
    Ok(o)
}
fn py_str(spec: &Spec, mut s: Vec<u8>) -> Result<Vec<u8>, IoErr> {
    if let Some(p) = spec.prec {
        if s.len() > p {
            s.truncate(p);
        }
    }
    if spec.width > s.len() {
        let pad = spec.width - s.len();
        if pad > PAD_LIMIT {
            return Err(IoErr::Error("Invalid count value".into()));
        }
        if spec.minus {
            s.resize(s.len() + pad, b' ');
            return Ok(s);
        }
        let mut o = vec![b' '; pad];
        o.extend_from_slice(&s);
        return Ok(o);
    }
    Ok(s)
}
fn parse_dec(d: &[u8]) -> usize {
    // parseInt of a digit run; saturate (a huge width is an error later either way)
    let mut v: usize = 0;
    for &c in d {
        v = v.saturating_mul(10).saturating_add((c - b'0') as usize);
    }
    v
}

pub fn format_printf<F: FnMut(f64) -> Vec<u8>>(fmt: &[u8], args: &[f64], mut rd_str: F) -> Result<Vec<u8>, IoErr> {
    let mut out: Vec<u8> = Vec::new();
    let mut ai = 0usize;
    let mut i = 0usize;
    let n = fmt.len();
    let is_flag = |c: u8| matches!(c, 0x2d | 0x2b | 0x20 | 0x30 | 0x23);
    while i < n {
        let c = fmt[i];
        if c != 0x25 {
            out.push(c);
            i += 1;
            continue;
        }
        i += 1;
        let mut spec = Spec::default();
        while i < n && is_flag(fmt[i]) {
            match fmt[i] {
                0x2d => spec.minus = true,
                0x2b => spec.plus = true,
                0x20 => spec.space = true,
                0x30 => spec.zero = true,
                _ => spec.alt = true,
            }
            i += 1;
        }
        let ws = i;
        while i < n && fmt[i].is_ascii_digit() {
            i += 1;
        }
        if i > ws {
            spec.width = parse_dec(&fmt[ws..i]);
        }
        if i < n && fmt[i] == 0x2e {
            i += 1;
            let ps = i;
            while i < n && fmt[i].is_ascii_digit() {
                i += 1;
            }
            spec.prec = Some(if i > ps { parse_dec(&fmt[ps..i]) } else { 0 });
        }
        while i < n && b"lhLqjzt".contains(&fmt[i]) {
            i += 1;
        }
        if i >= n {
            break;
        }
        let conv = fmt[i];
        i += 1;
        if conv == 0x25 {
            out.push(b'%');
            continue;
        }
        let a = if ai < args.len() { args[ai] } else { 0.0 };
        ai += 1;
        match conv {
            0x64 | 0x69 => out.extend(py_int(&spec, sx(a), b'd')?),
            0x75 => out.extend(py_int(&spec, a, b'd')?),
            // "%08x" of a u32 (the word-hex frame line, docs/DOOM_STEPS_OPT.md §8): the same 8 bytes
            // py_int writes (zero-padded, at most 8 digits below 2^32), without the temporary vectors
            0x78 if spec.zero && spec.width == 8 && spec.prec.is_none() && !spec.minus && !spec.plus
                && !spec.space && !spec.alt && a >= 0.0 && a < 4294967296.0 && a.fract() == 0.0 => {
                let v = a as u32;
                for k in (0..8).rev() {
                    let d = ((v >> (4 * k)) & 15) as u8;
                    out.push(if d < 10 { b'0' + d } else { b'a' + d - 10 });
                }
            }
            0x78 => out.extend(py_int(&spec, a, b'x')?),
            0x58 => out.extend(py_int(&spec, a, b'X')?),
            0x63 => out.push(((a as u32) & 0xff) as u8),
            0x70 => {
                out.extend_from_slice(b"0x");
                out.extend(to_radix(a as u64, 16, false));
            }
            0x73 => out.extend(py_str(&spec, rd_str(a))?),
            _ => {
                out.push(b'%');
                out.push(conv);
            }
        }
    }
    Ok(out)
}

// --- the host (LiteHost) ---
#[derive(Clone, Debug, PartialEq)]
pub struct Host {
    pub pending: Vec<u8>,
    pub owed: Vec<u32>,
    pub frames: u32,
    pub reads: u32,
    pub line_len: u64,
    pub prefix: Vec<u8>,
    pub hx: u8,
}
impl Host {
    pub fn read_stdin(&mut self, n: f64, log: &InputLog) -> Result<Vec<u8>, IoErr> {
        let mut owed_bytes = Vec::new();
        for &k in &self.owed {
            match log.get(k) {
                None => return Err(IoErr::InputPending(k)),
                Some(b) => owed_bytes.push(b),
            }
        }
        let take = if n < self.pending.len() as f64 { n.max(0.0) as usize } else { self.pending.len() };
        let chunk: Vec<u8> = self.pending.drain(..take).collect();
        for b in owed_bytes {
            self.pending.extend_from_slice(&b);
        }
        self.owed.clear();
        self.reads += 1;
        Ok(chunk)
    }
    pub fn after_output(&mut self, bytes: &[u8]) -> Result<(), IoErr> {
        for &c in bytes {
            if c == 0x0a {
                let hex = self.prefix.iter().take(64).all(|&b| hexset(b));
                if self.line_len >= 100000 && hex {
                    if self.hx != 0 {
                        return Err(IoErr::HostAbort);
                    }
                    self.frames += 1;
                    self.owed.push(self.frames);
                }
                self.line_len = 0;
                self.prefix.clear();
                self.hx = 0;
            } else {
                if self.prefix.len() < 64 {
                    self.prefix.push(c);
                }
                self.line_len += 1;
                self.hx = fromhex_step(self.hx, c);
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Fd {
    pub name: Vec<u8>,
    pub off: i64,
}

pub type Files = Arc<HashMap<Vec<u8>, Arc<Vec<u8>>>>;

/// memory adapter of the I/O boundary
pub trait IoMem {
    /// the C string at a: bytes a, a+1, ... (each read with load_word) up to the first NUL, at
    /// most cap of them.  An implementation may read it faster, with the same result.
    fn cstr(&mut self, a: f64, cap: usize, bad: &mut bool) -> Vec<u8> {
        cstr_loop(self, a, cap, bad)
    }
    fn load_word(&mut self, a: f64, bad: &mut bool) -> f64;
    fn write_bytes(&mut self, a: f64, bytes: &[u8], bad: &mut bool);
    fn write_word(&mut self, a: f64, v: f64, bad: &mut bool);
}

/// IoMem::cstr's definition: byte by byte through load_word
pub fn cstr_loop<M: IoMem + ?Sized>(mem: &mut M, a: f64, cap: usize, bad: &mut bool) -> Vec<u8> {
    let mut s = Vec::new();
    for i in 0..cap {
        let b = (mem.load_word(a + i as f64, bad) as u32 & 0xff) as u8;
        if b == 0 {
            break;
        }
        s.push(b);
    }
    s
}

/// the I/O executor of ONE lane / of the draft
#[derive(Clone)]
pub struct DoomIO {
    pub files: Files,
    pub fds: BTreeMap<i64, Fd>,
    pub next_fd: i64,
    pub host: Option<Host>,
    pub stdout: Vec<u8>,
    pub bad: bool,
}

fn u8s(v: &J) -> Option<Vec<u8>> {
    let a = v.arr()?;
    let mut o = Vec::with_capacity(a.len());
    for x in a {
        let i = x.int()?;
        if !(0..=255).contains(&i) {
            return None;
        }
        o.push(i as u8);
    }
    Some(o)
}

impl DoomIO {
    pub fn new(files: Files, fds: BTreeMap<i64, Fd>, next_fd: i64, host: Option<Host>) -> Self {
        DoomIO { files, fds, next_fd, host, stdout: Vec::new(), bad: false }
    }
    /// parse a seam-state string (as produced by `ext()`).  Stricter than JSON.parse+JS:
    /// any number that is not an integer (or a byte where a byte is expected) is an error.
    pub fn from_ext(files: Files, ext: &str, interactive: bool) -> Result<Self, IoErr> {
        let bad = || IoErr::Error("bad seam state".into());
        let v = json::parse(ext.as_bytes()).map_err(|_| bad())?;
        let top = v.arr().ok_or_else(bad)?;
        if top.len() != 3 {
            return Err(bad());
        }
        let mut fds = BTreeMap::new();
        for e in top[0].arr().ok_or_else(bad)? {
            let e = e.arr().ok_or_else(bad)?;
            if e.len() != 3 {
                return Err(bad());
            }
            let fd = e[0].int().ok_or_else(bad)?;
            let name = e[1].str().ok_or_else(bad)?.to_vec();
            let off = e[2].int().ok_or_else(bad)?;
            fds.insert(fd, Fd { name, off });
        }
        let next_fd = top[1].int().ok_or_else(bad)?;
        let host = if interactive {
            let h = &top[2];
            let g = |k: &str| h.get(k).ok_or_else(bad);
            let int32 = |x: &J| -> Result<u32, IoErr> {
                let i = x.int().ok_or_else(bad)?;
                if (0..=u32::MAX as i64).contains(&i) {
                    Ok(i as u32)
                } else {
                    Err(bad())
                }
            };
            let mut owed = Vec::new();
            for x in g("owed")?.arr().ok_or_else(bad)? {
                owed.push(int32(x)?);
            }
            let hx = match h.get("hx") {
                None => 0,
                Some(x) => {
                    let i = x.int().ok_or_else(bad)?;
                    if !(0..=2).contains(&i) {
                        return Err(bad());
                    }
                    i as u8
                }
            };
            let line_len = g("lineLen")?.int().ok_or_else(bad)?;
            if line_len < 0 {
                return Err(bad());
            }
            Some(Host {
                pending: u8s(g("pending")?).ok_or_else(bad)?,
                owed,
                frames: int32(g("frames")?)?,
                reads: int32(g("reads")?)?,
                line_len: line_len as u64,
                prefix: u8s(g("prefix")?).ok_or_else(bad)?,
                hx,
            })
        } else {
            None
        };
        Ok(DoomIO::new(files, fds, next_fd, host))
    }
    /// canonical seam-state JSON, byte-identical to web/doom_io.js extString
    pub fn ext(&self) -> String {
        ext_string(&self.fds, self.next_fd, self.host.as_ref())
    }

    fn file(&self, name: &[u8]) -> Result<Arc<Vec<u8>>, IoErr> {
        self.files.get(name).cloned().ok_or_else(|| IoErr::Error("no such file in the seam state".into()))
    }

    /// the PUTCHAR side effect on the I/O state (shared by dispatch and the GPU verifier's
    /// host-side replay of the PUTCHAR bytes a GPU lane recorded)
    pub fn putchar_byte(&mut self, b: u8) -> Result<(), IoErr> {
        self.stdout.push(b);
        if let Some(h) = self.host.as_mut() {
            h.after_output(&[b])?;
        }
        Ok(())
    }

    /// FullISACleverVM.step I/O branch: returns the new AX
    pub fn dispatch<M: IoMem>(&mut self, op: i32, ax: f64, imm: f64, sp: f64, mem: &mut M, log: &InputLog) -> Result<f64, IoErr> {
        let mut bad = self.bad;
        let r = self.dispatch_inner(op, ax, imm, sp, mem, log, &mut bad);
        self.bad = bad;
        r
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_inner<M: IoMem>(&mut self, op: i32, ax: f64, argc: f64, sp: f64, mem: &mut M, log: &InputLog, bad: &mut bool) -> Result<f64, IoErr> {
        let slot = arg_slot();
        let arg = |mem: &mut M, bad: &mut bool, i: f64| mem.load_word(sp + slot * (argc - 1.0 - i), bad);
        let cap = cstr_max();
        let rd_str = |mem: &mut M, bad: &mut bool, a: f64| mem.cstr(a, cap, bad);
        if op == READ && self.host.is_some() && arg(mem, bad, 0.0) == 0.0 {
            let n = arg(mem, bad, 2.0);
            let chunk = self.host.as_mut().unwrap().read_stdin(n, log)?;
            let buf = arg(mem, bad, 1.0);
            mem.write_bytes(buf, &chunk, bad);
            return Ok(chunk.len() as f64);
        }
        match op {
            READ => {
                let fd = arg(mem, bad, 0.0);
                let buf = arg(mem, bad, 1.0);
                let n = if argc > 2.0 { arg(mem, bad, 2.0) } else { ax };
                let fdk = fd as i64;
                let Some(h) = self.fds.get(&fdk) else { return Ok(MASK) };
                let data = self.file(&h.name.clone())?;
                let off = h.off;
                let end = (data.len() as f64).min(off as f64 + n);
                let chunk: &[u8] = if (off as f64) < end { &data[off as usize..end as usize] } else { &[] };
                let len = chunk.len();
                self.fds.get_mut(&fdk).unwrap().off += len as i64;
                mem.write_bytes(buf, chunk, bad);
                Ok(len as f64)
            }
            FSTAT => {
                let fd = arg(mem, bad, 0.0) as i64;
                let st = arg(mem, bad, 1.0);
                let Some(h) = self.fds.get(&fd) else { return Ok(MASK) };
                let data = self.file(&h.name.clone())?;
                mem.write_word(st, data.len() as f64, bad);
                Ok(0.0)
            }
            OPEN => {
                let a0 = arg(mem, bad, 0.0);
                let mut name = rd_str(mem, bad, a0);
                while name.starts_with(b"./") {
                    name.drain(..2);
                }
                if name.contains(&b'/') || !self.files.contains_key(&name) {
                    return Ok(MASK);
                }
                let fd = self.next_fd;
                self.fds.insert(fd, Fd { name, off: 0 });
                self.next_fd = fd + 1;
                Ok(fd as f64)
            }
            CLOS => {
                let fd = arg(mem, bad, 0.0) as i64;
                self.fds.remove(&fd);
                Ok(0.0)
            }
            LSEEK => {
                let fd = arg(mem, bad, 0.0) as i64;
                let off = sx(arg(mem, bad, 1.0)) as i64;
                let whence = arg(mem, bad, 2.0);
                let Some(h) = self.fds.get(&fd) else { return Ok(MASK) };
                let size = self.file(&h.name.clone())?.len() as i64;
                let pos = if whence == 0.0 {
                    off
                } else if whence == 1.0 {
                    h.off + off
                } else if whence == 2.0 {
                    size + off
                } else {
                    return Err(IoErr::Error(format!("lseek whence {whence}")));
                };
                if pos < 0 {
                    return Err(IoErr::Error("negative seek".into()));
                }
                self.fds.get_mut(&fd).unwrap().off = pos;
                Ok(pos as f64)
            }
            PRTF => {
                let a0 = arg(mem, bad, 0.0);
                let fmt = rd_str(mem, bad, a0);
                let mut args = Vec::new();
                let mut k = 1.0;
                while k < argc {
                    args.push(arg(mem, bad, k));
                    k += 1.0;
                }
                let out = {
                    let mut rs = |a: f64| rd_str(mem, bad, a);
                    format_printf(&fmt, &args, &mut rs)?
                };
                self.stdout.extend_from_slice(&out);
                if let Some(h) = self.host.as_mut() {
                    h.after_output(&out)?;
                }
                Ok(out.len() as f64)
            }
            PUTCHAR => {
                let a0 = arg(mem, bad, 0.0);
                let b = (a0 as u32 & 0xff) as u8;
                self.putchar_byte(b)?;
                Ok(a0)
            }
            GETCHAR => Ok(MASK),
            _ => Err(IoErr::Error(format!("doom syscall {op}"))),
        }
    }
}

/// the longest C string the I/O rules read (printf format / %s / open path): 4096 as the
/// package's nibble_filesys.read_cstring; LLMVM_DOOM_CSTR_MAX=N raises it for the lean image,
/// whose frame is ONE printf("%s%s\n") of two 64,000-char planes (the frames-network tool,
/// doom_e1m1.E1M1Tool, reads %s to the NUL).  A driver-side I/O setting, the same for the draft
/// and every verifier.  Read once.
pub fn cstr_max() -> usize {
    static F: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("LLMVM_DOOM_CSTR_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(4096))
}

/// syscall argument spacing in bytes: 8 (the padded translation), 4 (LLMVM_DOOM_COMPACT=1)
#[inline(always)]
pub fn arg_slot() -> f64 {
    if crate::program::compact() {
        4.0
    } else {
        8.0
    }
}

pub fn ext_string(fds: &BTreeMap<i64, Fd>, next_fd: i64, host: Option<&Host>) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(160);
    s.push_str("[[");
    for (i, (fd, h)) in fds.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "[{fd},");
        json::write_str(&mut s, &h.name);
        let _ = write!(s, ",{}]", h.off);
    }
    let _ = write!(s, "],{next_fd},");
    match host {
        None => s.push_str("null"),
        Some(h) => {
            let list = |s: &mut String, v: &mut dyn Iterator<Item = u64>| {
                s.push('[');
                for (i, x) in v.enumerate() {
                    if i > 0 {
                        s.push(',');
                    }
                    let _ = write!(s, "{x}");
                }
                s.push(']');
            };
            s.push_str("{\"pending\":");
            list(&mut s, &mut h.pending.iter().map(|&x| x as u64));
            s.push_str(",\"owed\":");
            list(&mut s, &mut h.owed.iter().map(|&x| x as u64));
            let _ = write!(s, ",\"frames\":{},\"reads\":{},\"lineLen\":{},\"prefix\":", h.frames, h.reads, h.line_len);
            list(&mut s, &mut h.prefix.iter().map(|&x| x as u64));
            let _ = write!(s, ",\"hx\":{}}}", h.hx);
        }
    }
    s.push(']');
    s
}

pub fn boot_ext(log: &InputLog) -> String {
    let host = if log.interactive() {
        Some(Host { pending: log.get(0).unwrap_or_default(), owed: vec![], frames: 0, reads: 0, line_len: 0, prefix: vec![], hx: 0 })
    } else {
        None
    };
    ext_string(&BTreeMap::new(), 3, host.as_ref())
}

/// rhe-based address of the lane I/O view (doom_verify._LaneShim): u32i(rhe(a))
#[inline(always)]
pub fn lane_addr(a: f64) -> f64 {
    u32i(rhe(a))
}
