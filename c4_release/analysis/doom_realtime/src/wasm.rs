//! wasm32 C-ABI exports: the Rust verifier and draft behind web_rt/verifier.js and
//! web_rt/draft_wasm.js, which keep the JS interfaces of web/verifier.js and web/draft.js.
//! *[draft -- AI-written, pending review]*
//!
//! Round wire format (little-endian, every section 4-byte aligned), both directions:
//!   f64 start[4]; f64 n; u32 halted; u32 needInput+1 (0 = null);
//!   [u32 cnt][u32 x cnt]  states
//!   [u32 cnt][i32 x cnt]  segLen
//!   [u32 cnt][i32 x cnt]  dOff
//!   [u32 cnt][u32 x cnt]  dAddr
//!   [u32 cnt][u8 x cnt, pad4]  dVal
//!   [u32 cnt] cnt x ([u32 len][bytes, pad4])  outs
//!   [u32 cnt] cnt x ([u32 len][bytes, pad4])  segExt
//!   [u32 len][bytes, pad4]  ext0
//!   [u32 len][bytes, pad4]  endExt

use crate::draft::Draft;
use crate::fp64::Prog;
use crate::io::{Files, InputLog};
use crate::program::Img;
use crate::verifier::Verifier;
use crate::Round;
use std::collections::HashMap;
use std::sync::Arc;

static mut FILES: Vec<HashMap<Vec<u8>, Arc<Vec<u8>>>> = Vec::new();
static mut VERS: Vec<Option<Box<Verifier>>> = Vec::new();
static mut DRAFTS: Vec<Option<Box<Draft>>> = Vec::new();
static mut OUT: Vec<u8> = Vec::new();
static mut ERR: String = String::new();
static mut LAST: Option<Round> = None;

#[allow(static_mut_refs)]
fn out() -> &'static mut Vec<u8> {
    unsafe { &mut OUT }
}

unsafe fn sl<'a>(p: *const u8, n: usize) -> &'a [u8] {
    if n == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(p, n)
    }
}

#[no_mangle]
pub extern "C" fn rt_alloc(n: usize) -> *mut u8 {
    // 8-byte aligned (a Vec<u64>), so JS can place typed arrays at 4/8-aligned offsets
    let mut v = Vec::<u64>::with_capacity(n.div_ceil(8).max(1));
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p as *mut u8
}
#[no_mangle]
pub unsafe extern "C" fn rt_free(p: *mut u8, n: usize) {
    drop(Vec::from_raw_parts(p as *mut u64, 0, n.div_ceil(8).max(1)));
}
#[no_mangle]
pub extern "C" fn rt_out_ptr() -> *const u8 {
    out().as_ptr()
}
#[no_mangle]
pub extern "C" fn rt_out_len() -> usize {
    out().len()
}
#[no_mangle]
#[allow(static_mut_refs)]
pub extern "C" fn rt_err_ptr() -> *const u8 {
    unsafe { ERR.as_ptr() }
}
#[no_mangle]
#[allow(static_mut_refs)]
pub extern "C" fn rt_err_len() -> usize {
    unsafe { ERR.len() }
}

#[no_mangle]
#[allow(static_mut_refs)]
pub extern "C" fn files_new() -> u32 {
    unsafe {
        FILES.push(HashMap::new());
        (FILES.len() - 1) as u32
    }
}
#[no_mangle]
#[allow(static_mut_refs)]
pub unsafe extern "C" fn files_add(h: u32, name: *const u8, nn: usize, data: *const u8, dn: usize) {
    FILES[h as usize].insert(sl(name, nn).to_vec(), Arc::new(sl(data, dn).to_vec()));
}

unsafe fn prog_img(ops: *const i32, imms: *const f64, n: usize, data_base: u32, data: *const u8, dn: usize, stack_top: u32, mem_size: u32) -> (Arc<Prog>, Img) {
    let o = if n == 0 { vec![] } else { std::slice::from_raw_parts(ops, n).to_vec() };
    let i = if n == 0 { vec![] } else { std::slice::from_raw_parts(imms, n).to_vec() };
    let prog = Arc::new(Prog { ops: o, imms: i, n });
    let img = Img { ops: vec![], imms: vec![], data: sl(data, dn).to_vec(), argc_at: HashMap::new(), data_base, stack_top, mem_size };
    (prog, img)
}

fn mk_log(interactive: u32, input0: Option<Vec<u8>>) -> InputLog {
    match interactive {
        0 => InputLog::None,
        1 => InputLog::Script,
        _ => {
            let mut m = HashMap::new();
            if let Some(b) = input0 {
                m.insert(0u32, b);
            }
            InputLog::Keys(m)
        }
    }
}

#[no_mangle]
#[allow(static_mut_refs, clippy::too_many_arguments)]
pub unsafe extern "C" fn ver_new(ops: *const i32, imms: *const f64, n: usize, data_base: u32, data: *const u8, dn: usize, stack_top: u32, mem_size: u32, files: u32, interactive: u32, cells_all: u32, k: u32) -> u32 {
    let (prog, img) = prog_img(ops, imms, n, data_base, data, dn, stack_top, mem_size);
    let f: Files = Arc::new(FILES[files as usize].clone());
    let v = Verifier::new(prog, &img, f, mk_log(interactive, None), cells_all != 0, if k == 0 { None } else { Some(k as usize) });
    VERS.push(Some(Box::new(v)));
    (VERS.len() - 1) as u32
}
#[no_mangle]
#[allow(static_mut_refs)]
pub unsafe extern "C" fn ver_free(h: u32) {
    VERS[h as usize] = None;
}
#[no_mangle]
#[allow(static_mut_refs)]
pub unsafe extern "C" fn ver_add_input(h: u32, kk: u32, p: *const u8, n: usize) {
    VERS[h as usize].as_mut().unwrap().add_input(kk, sl(p, n).to_vec());
}
#[no_mangle]
#[allow(static_mut_refs)]
pub unsafe extern "C" fn ver_has_inputs_through(h: u32, p: *const u8, n: usize) -> u32 {
    let s = String::from_utf8_lossy(sl(p, n)).to_string();
    VERS[h as usize].as_ref().unwrap().has_inputs_through(&s) as u32
}
#[no_mangle]
#[allow(static_mut_refs)]
pub unsafe extern "C" fn ver_apply(h: u32, a: *const u32, v: *const u8, n: usize) {
    if n == 0 {
        return;
    }
    let aa = std::slice::from_raw_parts(a, n);
    VERS[h as usize].as_mut().unwrap().apply(aa, sl(v, n));
}
#[no_mangle]
#[allow(static_mut_refs)]
pub unsafe extern "C" fn ver_verified_steps(h: u32) -> f64 {
    VERS[h as usize].as_ref().unwrap().verified_steps as f64
}

struct Rd<'a> {
    b: &'a [u8],
    i: usize,
}
impl Rd<'_> {
    fn u32(&mut self) -> Option<u32> {
        let x = u32::from_le_bytes(self.b.get(self.i..self.i + 4)?.try_into().ok()?);
        self.i += 4;
        Some(x)
    }
    fn f64(&mut self) -> Option<f64> {
        let x = f64::from_le_bytes(self.b.get(self.i..self.i + 8)?.try_into().ok()?);
        self.i += 8;
        Some(x)
    }
    fn bytes(&mut self) -> Option<Vec<u8>> {
        let n = self.u32()? as usize;
        let v = self.b.get(self.i..self.i + n)?.to_vec();
        self.i += (n + 3) & !3;
        Some(v)
    }
    fn u32s(&mut self) -> Option<Vec<u32>> {
        let n = self.u32()? as usize;
        let s = self.b.get(self.i..self.i + 4 * n)?;
        self.i += 4 * n;
        Some(s.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }
}

/// decode a round; also returns the round's claimed n as f64 (for the integrality check)
fn decode(b: &[u8]) -> Option<(Round, f64)> {
    let mut r = Rd { b, i: 0 };
    let start = [r.f64()?, r.f64()?, r.f64()?, r.f64()?];
    let nf = r.f64()?;
    let halted = r.u32()? != 0;
    let ni = r.u32()?;
    let states = r.u32s()?;
    let seg_len = r.u32s()?.into_iter().map(|x| x as i32).collect();
    let d_off = r.u32s()?.into_iter().map(|x| x as i32).collect();
    let d_addr = r.u32s()?;
    let d_val = r.bytes()?;
    let no = r.u32()? as usize;
    let mut outs = Vec::with_capacity(no.min(1 << 16));
    for _ in 0..no {
        outs.push(r.bytes()?);
    }
    let ns = r.u32()? as usize;
    let mut seg_ext = Vec::with_capacity(ns.min(1 << 16));
    for _ in 0..ns {
        seg_ext.push(String::from_utf8(r.bytes()?).ok()?);
    }
    let ext0 = String::from_utf8(r.bytes()?).ok()?;
    let end_ext = String::from_utf8(r.bytes()?).ok()?;
    let n = if nf >= 1.0 && nf == nf.trunc() && nf < 4294967296.0 { nf as usize } else { 0 };
    Some((Round { start, ext0, states, seg_len, seg_ext, outs, d_addr, d_val, d_off, end_ext, halted, need_input: if ni == 0 { None } else { Some(ni - 1) }, n }, nf))
}

fn put_u32(o: &mut Vec<u8>, x: u32) {
    o.extend_from_slice(&x.to_le_bytes());
}
fn put_f64(o: &mut Vec<u8>, x: f64) {
    o.extend_from_slice(&x.to_le_bytes());
}
fn put_bytes(o: &mut Vec<u8>, b: &[u8]) {
    put_u32(o, b.len() as u32);
    o.extend_from_slice(b);
    while o.len() % 4 != 0 {
        o.push(0);
    }
}
fn put_words(o: &mut Vec<u8>, w: &[u32]) {
    put_u32(o, w.len() as u32);
    // wasm32 is little-endian: the words' in-memory bytes are the wire bytes
    o.extend_from_slice(unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, 4 * w.len()) });
}
/// big arrays by reference: [u32 cnt][u32 ptr] (valid until the next draft_run)
fn put_words_ref(o: &mut Vec<u8>, w: &[u32]) {
    put_u32(o, w.len() as u32);
    put_u32(o, w.as_ptr() as usize as u32);
}
fn encode(r: &Round, o: &mut Vec<u8>) {
    encode_mode(r, o, false)
}
fn encode_mode(r: &Round, o: &mut Vec<u8>, by_ref: bool) {
    o.clear();
    o.reserve(64 + 4 * (r.states.len() + r.seg_len.len() + r.d_off.len() + r.d_addr.len()) + r.d_val.len() + r.outs.iter().map(|x| x.len() + 8).sum::<usize>() + r.seg_ext.iter().map(|x| x.len() + 8).sum::<usize>() + r.ext0.len() + r.end_ext.len() + 64);
    for x in r.start {
        put_f64(o, x);
    }
    put_f64(o, r.n as f64);
    put_u32(o, r.halted as u32);
    put_u32(o, r.need_input.map(|x| x + 1).unwrap_or(0));
    if by_ref {
        put_words_ref(o, &r.states);
    } else {
        put_words(o, &r.states);
    }
    put_u32(o, r.seg_len.len() as u32);
    for &x in &r.seg_len {
        put_u32(o, x as u32);
    }
    put_u32(o, r.d_off.len() as u32);
    for &x in &r.d_off {
        put_u32(o, x as u32);
    }
    if by_ref {
        put_words_ref(o, &r.d_addr);
    } else {
        put_words(o, &r.d_addr);
    }
    put_bytes(o, &r.d_val);
    put_u32(o, r.outs.len() as u32);
    for x in &r.outs {
        put_bytes(o, x);
    }
    put_u32(o, r.seg_ext.len() as u32);
    for x in &r.seg_ext {
        put_bytes(o, x.as_bytes());
    }
    put_bytes(o, r.ext0.as_bytes());
    put_bytes(o, r.end_ext.as_bytes());
}

/// verify a round; the result goes to OUT:
///   f64 prefix; f64 n; f64 ioSteps; u32 haltVerified; u32 hasWhy;
///   [u32 seg; f64 step; [u32 len][check bytes pad4]] if hasWhy;
///   u32 nChunks; nChunks x ([u32 len][bytes pad4])
#[no_mangle]
#[allow(static_mut_refs)]
pub unsafe extern "C" fn ver_verify(h: u32, p: *const u8, n: usize, round0: u32) {
    let v = VERS[h as usize].as_mut().unwrap();
    let o = out();
    o.clear();
    let res = match decode(sl(p, n)) {
        Some((r, _nf)) => v.verify(&r, round0 != 0),
        None => crate::verifier::Res { prefix: 0, n: 0, why: Some(crate::verifier::Why { check: "C7_shape".into(), seg: 0, step: 0 }), io_steps: 0, halt_verified: false, stdout: vec![] },
    };
    put_f64(o, res.prefix as f64);
    put_f64(o, res.n as f64);
    put_f64(o, res.io_steps as f64);
    put_u32(o, res.halt_verified as u32);
    match &res.why {
        None => put_u32(o, 0),
        Some(w) => {
            put_u32(o, 1);
            put_u32(o, w.seg as u32);
            put_f64(o, w.step as f64);
            put_bytes(o, w.check.as_bytes());
        }
    }
    put_u32(o, res.stdout.len() as u32);
    for c in &res.stdout {
        put_bytes(o, c);
    }
}

#[no_mangle]
#[allow(static_mut_refs, clippy::too_many_arguments)]
pub unsafe extern "C" fn draft_new(ops: *const i32, imms: *const f64, n: usize, data_base: u32, data: *const u8, dn: usize, stack_top: u32, mem_size: u32, files: u32, interactive: u32, in0: *const u8, in0n: usize, has_in0: u32) -> u32 {
    let (prog, img) = prog_img(ops, imms, n, data_base, data, dn, stack_top, mem_size);
    let f: Files = Arc::new(FILES[files as usize].clone());
    let log = mk_log(interactive, if has_in0 != 0 { Some(sl(in0, in0n).to_vec()) } else { None });
    DRAFTS.push(Some(Box::new(Draft::new(prog, &img, f, log))));
    (DRAFTS.len() - 1) as u32
}
#[no_mangle]
#[allow(static_mut_refs)]
pub unsafe extern "C" fn draft_add_input(h: u32, kk: u32, p: *const u8, n: usize) {
    if let InputLog::Keys(m) = &mut DRAFTS[h as usize].as_mut().unwrap().log {
        m.insert(kk, sl(p, n).to_vec());
    }
}
/// run one round; 0 = ok (encoded round in OUT), 1 = draft error (message via rt_err_*)
#[no_mangle]
#[allow(static_mut_refs)]
pub unsafe extern "C" fn draft_run(h: u32, nseg: u32, k: u32, max_steps: f64) -> u32 {
    let d = DRAFTS[h as usize].as_mut().unwrap();
    let ms = if max_steps.is_finite() && max_steps >= 0.0 { max_steps as u64 } else { u64::MAX };
    match d.run_round(nseg as usize, k as usize, ms) {
        Ok(r) => {
            encode_mode(&r, out(), true);
            LAST = Some(r);
            0
        }
        Err(e) => {
            ERR = e;
            1
        }
    }
}
#[no_mangle]
#[allow(static_mut_refs)]
pub unsafe extern "C" fn draft_steps(h: u32) -> f64 {
    DRAFTS[h as usize].as_ref().unwrap().steps as f64
}

/// the port battery on the wasm target (libm differs from the native one); JSON in OUT
#[no_mangle]
pub unsafe extern "C" fn battery_run(inp: *const f64, ni: usize, words: *const f64, nw: usize, outp: *const f64, no: usize) -> u32 {
    let (v, j) = crate::battery::run_battery(std::slice::from_raw_parts(inp, ni), std::slice::from_raw_parts(words, nw), std::slice::from_raw_parts(outp, no), "wasm32");
    let o = out();
    o.clear();
    o.extend_from_slice(j.as_bytes());
    v as u32
}

// ---------------------------------------------------------------------------------------
// Checkpoint-parallel draft in the browser (DOOM_MIRROR_DRAFT.md §1-2; BROWSER_FAITHFUL.md).
// All of it UNTRUSTED.  The FAST PASS (web/doom_fast.wasm: this crate + the E1M1 mirror,
// feature `mirror_linked`) emits one Checkpoint per round; EXPANDERS (web/doom_rt.wasm)
// resume the recording draft from a checkpoint they own and apply the store set of every
// other round.  The orchestrator (web/pipeline.js) routes the checkpoints and hands the
// expanded Rounds, in round order, to the unchanged verifiers (rule C0-C7).
//
// Checkpoint wire format (little-endian, 4-byte aligned):
//   u32 r, n_seg, k; u32 start[4]; u32 halted0; [bytes ext0]; f64 n; u32 end[4];
//   u32 halted; u32 needInput+1; [u32 cnt][u32 x cnt] d_addr; [bytes] d_val;
//   u32 npages; npages x (u32 page, [bytes]); [bytes] stdout; [bytes] end_ext
// ---------------------------------------------------------------------------------------
use crate::mirror::{Checkpoint, Expander, FastPass, Mir};

static mut FASTS: Vec<Option<Box<FastPass>>> = Vec::new();
static mut EXPS: Vec<Option<Box<Expander>>> = Vec::new();

fn encode_ckpt(c: &Checkpoint, o: &mut Vec<u8>) {
    o.clear();
    put_u32(o, c.r as u32);
    put_u32(o, c.n_seg as u32);
    put_u32(o, c.k as u32);
    for x in c.start {
        put_u32(o, x);
    }
    put_u32(o, c.halted0 as u32);
    put_bytes(o, c.ext0.as_bytes());
    put_f64(o, c.n as f64);
    for x in c.end {
        put_u32(o, x);
    }
    put_u32(o, c.halted as u32);
    put_u32(o, c.need_input.map(|x| x + 1).unwrap_or(0));
    put_words(o, &c.d_addr);
    put_bytes(o, &c.d_val);
    put_u32(o, c.pages.len() as u32);
    for (pg, b) in &c.pages {
        put_u32(o, *pg);
        put_bytes(o, b);
    }
    put_bytes(o, &c.stdout);
    put_bytes(o, c.end_ext.as_bytes());
}
fn decode_ckpt(b: &[u8]) -> Option<Checkpoint> {
    let mut r = Rd { b, i: 0 };
    let rr = r.u32()? as usize;
    let n_seg = r.u32()? as usize;
    let k = r.u32()? as usize;
    let start = [r.u32()?, r.u32()?, r.u32()?, r.u32()?];
    let halted0 = r.u32()? != 0;
    let ext0 = String::from_utf8(r.bytes()?).ok()?;
    let n = r.f64()? as u64;
    let end = [r.u32()?, r.u32()?, r.u32()?, r.u32()?];
    let halted = r.u32()? != 0;
    let ni = r.u32()?;
    let d_addr = r.u32s()?;
    let d_val = r.bytes()?;
    let np = r.u32()? as usize;
    let mut pages = Vec::with_capacity(np.min(1 << 16));
    for _ in 0..np {
        let pg = r.u32()?;
        pages.push((pg, r.bytes()?.into_boxed_slice()));
    }
    let stdout = r.bytes()?;
    let end_ext = String::from_utf8(r.bytes()?).ok()?;
    if d_val.len() != d_addr.len() {
        return None;
    }
    Some(Checkpoint { r: rr, n_seg, k, start, halted0, ext0, n, end, halted, need_input: if ni == 0 { None } else { Some(ni - 1) }, d_addr, d_val, pages, stdout, end_ext })
}

/// 1 if this module carries a linked mirror (web/doom_fast.wasm), else 0
#[no_mangle]
pub extern "C" fn fast_has_mirror() -> u32 {
    cfg!(feature = "mirror_linked") as u32
}
/// the linked mirror's instruction count (0 without one)
#[no_mangle]
pub extern "C" fn fast_mirror_n() -> u32 {
    #[cfg(feature = "mirror_linked")]
    {
        return Mir::linked().map(|m| m.n).unwrap_or(0);
    }
    #[allow(unreachable_code)]
    0
}

/// the fast pass; use_mirror = 0 runs it on the interpreter alone (same checkpoints, slower)
#[no_mangle]
#[allow(static_mut_refs, clippy::too_many_arguments, unused_mut)]
pub unsafe extern "C" fn fast_new(ops: *const i32, imms: *const f64, n: usize, data_base: u32, data: *const u8, dn: usize, stack_top: u32, mem_size: u32, files: u32, interactive: u32, in0: *const u8, in0n: usize, has_in0: u32, use_mirror: u32) -> u32 {
    let (prog, img) = prog_img(ops, imms, n, data_base, data, dn, stack_top, mem_size);
    let f: Files = Arc::new(FILES[files as usize].clone());
    let log = mk_log(interactive, if has_in0 != 0 { Some(sl(in0, in0n).to_vec()) } else { None });
    let mut mir: Option<Mir> = None;
    if use_mirror != 0 {
        #[cfg(feature = "mirror_linked")]
        {
            match Mir::linked() {
                Ok(m) if m.n as usize == n => mir = Some(m),
                Ok(m) => {
                    ERR = format!("the linked mirror is for a program of {} instructions, this one has {}", m.n, n);
                    return u32::MAX;
                }
                Err(e) => {
                    ERR = e;
                    return u32::MAX;
                }
            }
        }
        if mir.is_none() {
            ERR = "this module has no linked mirror (use web/doom_fast.wasm)".into();
            return u32::MAX;
        }
    }
    FASTS.push(Some(Box::new(FastPass::new(prog, &img, f, log, mir))));
    (FASTS.len() - 1) as u32
}
#[no_mangle]
#[allow(static_mut_refs)]
pub unsafe extern "C" fn fast_add_input(h: u32, kk: u32, p: *const u8, n: usize) {
    if let InputLog::Keys(m) = &mut FASTS[h as usize].as_mut().unwrap().log {
        m.insert(kk, sl(p, n).to_vec());
    }
}
/// one round: c1p = 0 -> the checkpoint (wire format above) in OUT; c1p = 1 -> rule C1'
/// (opt-in): the one-segment Round (round wire format) in OUT.  0 = ok, 1 = error.
#[no_mangle]
#[allow(static_mut_refs)]
pub unsafe extern "C" fn fast_run(h: u32, r: u32, nseg: u32, k: u32, max_steps: f64, c1p: u32) -> u32 {
    let fp = FASTS[h as usize].as_mut().unwrap();
    let ms = if max_steps.is_finite() && max_steps >= 0.0 { max_steps as u64 } else { u64::MAX };
    fp.block_aligned = c1p != 0;
    match fp.run_round(r as usize, nseg as usize, k as usize, ms) {
        Ok(cp) => {
            if c1p != 0 {
                encode(&cp.to_c1p_round(), out());
            } else {
                encode_ckpt(&cp, out());
            }
            0
        }
        Err(e) => {
            ERR = e;
            1
        }
    }
}
/// which = 0: steps, 1: mirror steps, 2: interpreted steps
#[no_mangle]
#[allow(static_mut_refs)]
pub unsafe extern "C" fn fast_steps(h: u32, which: u32) -> f64 {
    let fp = FASTS[h as usize].as_ref().unwrap();
    (match which {
        0 => fp.steps,
        1 => fp.mir_steps,
        _ => fp.slow_steps,
    }) as f64
}

#[no_mangle]
#[allow(static_mut_refs, clippy::too_many_arguments)]
pub unsafe extern "C" fn exp_new(ops: *const i32, imms: *const f64, n: usize, data_base: u32, data: *const u8, dn: usize, stack_top: u32, mem_size: u32, files: u32, interactive: u32, in0: *const u8, in0n: usize, has_in0: u32) -> u32 {
    let (prog, img) = prog_img(ops, imms, n, data_base, data, dn, stack_top, mem_size);
    let f: Files = Arc::new(FILES[files as usize].clone());
    let log = mk_log(interactive, if has_in0 != 0 { Some(sl(in0, in0n).to_vec()) } else { None });
    EXPS.push(Some(Box::new(Expander::new(prog, &img, f, log))));
    (EXPS.len() - 1) as u32
}
#[no_mangle]
#[allow(static_mut_refs)]
pub unsafe extern "C" fn exp_add_input(h: u32, kk: u32, p: *const u8, n: usize) {
    if let InputLog::Keys(m) = &mut EXPS[h as usize].as_mut().unwrap().d.log {
        m.insert(kk, sl(p, n).to_vec());
    }
}
/// a round this expander does not own: apply its store set.  0 = ok, 1 = malformed.
#[no_mangle]
#[allow(static_mut_refs)]
pub unsafe extern "C" fn exp_apply(h: u32, p: *const u8, n: usize) -> u32 {
    match decode_ckpt(sl(p, n)) {
        Some(cp) => {
            EXPS[h as usize].as_mut().unwrap().apply(&cp);
            0
        }
        None => {
            ERR = "malformed checkpoint".into();
            1
        }
    }
}
/// a round it owns: expand to the ordinary Round (by-reference encoding, as draft_run).
/// 0 = ok, 1 = error (rt_err_*).
#[no_mangle]
#[allow(static_mut_refs)]
pub unsafe extern "C" fn exp_expand(h: u32, p: *const u8, n: usize) -> u32 {
    let Some(cp) = decode_ckpt(sl(p, n)) else {
        ERR = "malformed checkpoint".into();
        return 1;
    };
    let x = EXPS[h as usize].as_mut().unwrap();
    match x.expand(&cp) {
        Ok(r) => {
            encode_mode(&r, out(), true);
            LAST = Some(r);
            0
        }
        Err(e) => {
            ERR = e;
            1
        }
    }
}
/// keep (1) or drop (0) the expander's own consistency check (expanded end == checkpoint end);
/// off only for negative controls, so that a lying checkpoint reaches the verifier
#[no_mangle]
#[allow(static_mut_refs)]
pub unsafe extern "C" fn exp_set_check(h: u32, on: u32) {
    EXPS[h as usize].as_mut().unwrap().check = on != 0;
}
/// rule C1' (segment-granular; opt-in) on a verifier
#[no_mangle]
#[allow(static_mut_refs)]
pub unsafe extern "C" fn ver_set_c1p(h: u32, on: u32) {
    VERS[h as usize].as_mut().unwrap().rule_c1p = on != 0;
}
