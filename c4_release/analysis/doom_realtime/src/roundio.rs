//! Binary wire format for rounds and verdicts, and the pluggable verifier backend.
//! *[draft -- AI-written, pending review]*
//!
//! Any verifier (the Rust/CUDA port, or an external process such as a batched
//! real-network verifier) plugs into the pipeline through `Backend`:
//!   verify(r, round0) -> Res      decide one round, in order (the caller chains C2)
//!   apply(d_addr, d_val)          a round verified elsewhere: base <- base (+) its claims
//! `PipeBackend` speaks the protocol below over a child process's stdin / stdout, so a
//! verifier in any language can be dropped in:  doom_rt ... --backend 'pipe:CMD ARGS'.
//!
//! Framing: every message = tag u8, payload length u64 LE, payload.
//!   tag 1 VERIFY   u64 round index, u8 round0, u8 rule (0 = C0-C7, 1 = C1'), Round
//!   tag 2 APPLY    u32 n, n x u32 addr, n x u8 value
//!   tag 3 RESULT   (reply to VERIFY) Res
//!   tag 4 INPUT    (keys mode) u32 batch, bytes
//! Round: f64 x4 start; str ext0; u64 n; u32 S; S x i32 seg_len; u32 ns, ns x u32 states
//!        (C0-C7: 4 per step; C1': 4 per segment = each segment's claimed end state);
//!        S x str seg_ext; S x bytes outs; (S+1) x i32 d_off; u32 nd, nd x u32 d_addr,
//!        nd x u8 d_val; str end_ext; u8 halted; i64 need_input (-1 = none)
//! Res:   u64 prefix, u64 n, u64 io_steps, u8 halt_verified, u8 has_why, [str check,
//!        u64 seg, u64 step], u32 k, k x bytes stdout (one per accepted segment)
//! str / bytes = u32 length + bytes.  All integers little-endian.

use crate::verifier::{Res, Verifier, Why};
use crate::Round;
use std::io::{Read, Write};

pub trait Backend: Send {
    fn verify(&mut self, r: &Round, round0: bool) -> Res;
    fn apply(&mut self, d_addr: &[u32], d_val: &[u8]);
    fn add_input(&mut self, _k: u32, _bytes: Vec<u8>) {}
}

impl Backend for Verifier {
    fn verify(&mut self, r: &Round, round0: bool) -> Res {
        Verifier::verify(self, r, round0)
    }
    fn apply(&mut self, d_addr: &[u32], d_val: &[u8]) {
        Verifier::apply(self, d_addr, d_val)
    }
    fn add_input(&mut self, k: u32, bytes: Vec<u8>) {
        Verifier::add_input(self, k, bytes)
    }
}

#[derive(Default)]
pub struct W(pub Vec<u8>);
impl W {
    pub fn u8(&mut self, v: u8) {
        self.0.push(v)
    }
    pub fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes())
    }
    pub fn i32(&mut self, v: i32) {
        self.0.extend_from_slice(&v.to_le_bytes())
    }
    pub fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes())
    }
    pub fn i64(&mut self, v: i64) {
        self.0.extend_from_slice(&v.to_le_bytes())
    }
    pub fn f64(&mut self, v: f64) {
        self.0.extend_from_slice(&v.to_le_bytes())
    }
    pub fn bytes(&mut self, b: &[u8]) {
        self.u32(b.len() as u32);
        self.0.extend_from_slice(b)
    }
}
pub struct Rd<'a>(pub &'a [u8], pub usize);
impl Rd<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], String> {
        if self.1 + n > self.0.len() {
            return Err("truncated message".into());
        }
        let s = &self.0[self.1..self.1 + n];
        self.1 += n;
        Ok(s)
    }
    pub fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    pub fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    pub fn i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    pub fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    pub fn i64(&mut self) -> Result<i64, String> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    pub fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    pub fn bytes(&mut self) -> Result<Vec<u8>, String> {
        let n = self.u32()? as usize;
        Ok(self.take(n)?.to_vec())
    }
    pub fn str(&mut self) -> Result<String, String> {
        String::from_utf8(self.bytes()?).map_err(|_| "bad utf8".to_string())
    }
}

pub fn put_round(w: &mut W, r: &Round) {
    for x in r.start {
        w.f64(x);
    }
    w.bytes(r.ext0.as_bytes());
    w.u64(r.n as u64);
    w.u32(r.seg_len.len() as u32);
    for &l in &r.seg_len {
        w.i32(l);
    }
    w.u32(r.states.len() as u32);
    for &s in &r.states {
        w.u32(s);
    }
    for e in &r.seg_ext {
        w.bytes(e.as_bytes());
    }
    for o in &r.outs {
        w.bytes(o);
    }
    for &o in &r.d_off {
        w.i32(o);
    }
    w.u32(r.d_addr.len() as u32);
    for &a in &r.d_addr {
        w.u32(a);
    }
    w.0.extend_from_slice(&r.d_val);
    w.bytes(r.end_ext.as_bytes());
    w.u8(r.halted as u8);
    w.i64(r.need_input.map(|x| x as i64).unwrap_or(-1));
}

pub fn get_round(p: &mut Rd) -> Result<Round, String> {
    let mut r = Round::default();
    for i in 0..4 {
        r.start[i] = p.f64()?;
    }
    r.ext0 = p.str()?;
    r.n = p.u64()? as usize;
    let s = p.u32()? as usize;
    for _ in 0..s {
        r.seg_len.push(p.i32()?);
    }
    let ns = p.u32()? as usize;
    r.states.reserve(ns);
    for _ in 0..ns {
        r.states.push(p.u32()?);
    }
    for _ in 0..s {
        r.seg_ext.push(p.str()?);
    }
    for _ in 0..s {
        r.outs.push(p.bytes()?);
    }
    for _ in 0..=s {
        r.d_off.push(p.i32()?);
    }
    let nd = p.u32()? as usize;
    r.d_addr.reserve(nd);
    for _ in 0..nd {
        r.d_addr.push(p.u32()?);
    }
    r.d_val = p.take(nd)?.to_vec();
    r.end_ext = p.str()?;
    r.halted = p.u8()? != 0;
    let ni = p.i64()?;
    r.need_input = if ni < 0 { None } else { Some(ni as u32) };
    Ok(r)
}

pub fn put_res(w: &mut W, r: &Res) {
    w.u64(r.prefix as u64);
    w.u64(r.n as u64);
    w.u64(r.io_steps);
    w.u8(r.halt_verified as u8);
    match &r.why {
        Some(y) => {
            w.u8(1);
            w.bytes(y.check.as_bytes());
            w.u64(y.seg as u64);
            w.u64(y.step as u64);
        }
        None => w.u8(0),
    }
    w.u32(r.stdout.len() as u32);
    for o in &r.stdout {
        w.bytes(o);
    }
}
pub fn get_res(p: &mut Rd) -> Result<Res, String> {
    let prefix = p.u64()? as usize;
    let n = p.u64()? as usize;
    let io_steps = p.u64()?;
    let halt_verified = p.u8()? != 0;
    let why = if p.u8()? != 0 { Some(Why { check: p.str()?, seg: p.u64()? as usize, step: p.u64()? as usize }) } else { None };
    let k = p.u32()? as usize;
    let mut stdout = Vec::with_capacity(k);
    for _ in 0..k {
        stdout.push(p.bytes()?);
    }
    Ok(Res { prefix, n, why, io_steps, halt_verified, stdout })
}

pub fn send(out: &mut dyn Write, tag: u8, payload: &[u8]) -> std::io::Result<()> {
    out.write_all(&[tag])?;
    out.write_all(&(payload.len() as u64).to_le_bytes())?;
    out.write_all(payload)?;
    Ok(())
}
pub fn recv(inp: &mut dyn Read) -> std::io::Result<Option<(u8, Vec<u8>)>> {
    let mut h = [0u8; 9];
    match inp.read_exact(&mut h) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let n = u64::from_le_bytes(h[1..9].try_into().unwrap()) as usize;
    let mut b = vec![0u8; n];
    inp.read_exact(&mut b)?;
    Ok(Some((h[0], b)))
}

/// A verifier in a child process (any language) speaking the protocol above.
pub struct PipeBackend {
    child: std::process::Child,
    stdin: std::io::BufWriter<std::process::ChildStdin>,
    stdout: std::io::BufReader<std::process::ChildStdout>,
    rule_c1p: bool,
    next_r: u64,
}
impl PipeBackend {
    pub fn spawn(cmd: &str, rule_c1p: bool) -> Result<PipeBackend, String> {
        let mut child = std::process::Command::new("sh")
            .arg("-c")
            .arg(cmd)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| format!("backend spawn: {e}"))?;
        let stdin = std::io::BufWriter::with_capacity(1 << 20, child.stdin.take().unwrap());
        let stdout = std::io::BufReader::with_capacity(1 << 20, child.stdout.take().unwrap());
        Ok(PipeBackend { child, stdin, stdout, rule_c1p, next_r: 0 })
    }
}
impl Drop for PipeBackend {
    fn drop(&mut self) {
        let _ = self.child.kill();
    }
}
fn fail(r: &Round, msg: String) -> Res {
    Res { prefix: 0, n: r.n, why: Some(Why { check: format!("backend_error:{msg}"), seg: 0, step: 0 }), io_steps: 0, halt_verified: false, stdout: Vec::new() }
}
impl Backend for PipeBackend {
    fn verify(&mut self, r: &Round, round0: bool) -> Res {
        let mut w = W::default();
        w.u64(self.next_r);
        self.next_r += 1;
        w.u8(round0 as u8);
        w.u8(self.rule_c1p as u8);
        put_round(&mut w, r);
        if let Err(e) = send(&mut self.stdin, 1, &w.0).and_then(|_| self.stdin.flush()) {
            return fail(r, e.to_string());
        }
        match recv(&mut self.stdout) {
            Ok(Some((3, b))) => get_res(&mut Rd(&b, 0)).unwrap_or_else(|e| fail(r, e)),
            Ok(_) => fail(r, "no RESULT".into()),
            Err(e) => fail(r, e.to_string()),
        }
    }
    fn apply(&mut self, d_addr: &[u32], d_val: &[u8]) {
        let mut w = W::default();
        w.u32(d_addr.len() as u32);
        for &a in d_addr {
            w.u32(a);
        }
        w.0.extend_from_slice(d_val);
        let _ = send(&mut self.stdin, 2, &w.0);
    }
    fn add_input(&mut self, k: u32, bytes: Vec<u8>) {
        let mut w = W::default();
        w.u32(k);
        w.bytes(&bytes);
        let _ = send(&mut self.stdin, 4, &w.0);
    }
}

/// Serve the protocol on stdin/stdout with the Rust port verifier (a loopback reference
/// for external backends, and the template for one).
pub fn serve(mut v: Verifier) -> Result<(), String> {
    let mut inp = std::io::BufReader::with_capacity(1 << 20, std::io::stdin());
    let mut out = std::io::BufWriter::with_capacity(1 << 20, std::io::stdout());
    // a truncated message means the pipeline closed the pipe mid-write (shutdown): stop
    while let Ok(Some((tag, b))) = recv(&mut inp) {
        let mut p = Rd(&b, 0);
        match tag {
            1 => {
                let _r = p.u64()?;
                let round0 = p.u8()? != 0;
                v.rule_c1p = p.u8()? != 0;
                let rd = get_round(&mut p)?;
                let res = v.verify(&rd, round0);
                let mut w = W::default();
                put_res(&mut w, &res);
                send(&mut out, 3, &w.0).map_err(|e| e.to_string())?;
                out.flush().map_err(|e| e.to_string())?;
            }
            2 => {
                let n = p.u32()? as usize;
                let mut a = Vec::with_capacity(n);
                for _ in 0..n {
                    a.push(p.u32()?);
                }
                let vals = p.take(n)?.to_vec();
                v.apply(&a, &vals);
            }
            4 => {
                let k = p.u32()?;
                let bytes = p.bytes()?;
                v.add_input(k, bytes);
            }
            _ => return Err(format!("unknown tag {tag}")),
        }
    }
    Ok(())
}
