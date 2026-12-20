//! Load a C4IMG32 image and translate it to the machine ISA; port of web/program.js
//! (itself a port of vendor/translate.py and doom_indefinite/translate_signed.py).
//! DRIVER-SIDE code.  *[draft -- AI-written, pending review]*

use crate::fp64::Prog;
use std::collections::HashMap;

pub struct Img {
    pub ops: Vec<i32>,
    pub imms: Vec<i64>,
    pub data: Vec<u8>,
    pub argc_at: HashMap<u32, u32>,
    pub data_base: u32,
    pub stack_top: u32,
    pub mem_size: u32,
}

pub fn load_c4img(b: &[u8]) -> Result<Img, String> {
    if b.len() < 32 || &b[0..7] != b"C4IMG32" || b[7] != 0 {
        return Err("not a C4IMG32 image".into());
    }
    let u32at = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
    let n_code = u32at(8) as usize;
    let n_data = u32at(12) as usize;
    let data_base = u32at(16);
    let stack_top = u32at(20);
    let mem_size = u32at(24);
    let n_argc = u32at(28) as usize;
    let mut off = 32;
    let mut ops = Vec::with_capacity(n_code);
    let mut imms = Vec::with_capacity(n_code);
    for i in 0..n_code {
        let o = off + 9 * i;
        ops.push(b[o] as i32); // getInt8 then +256 if negative == the unsigned byte
        imms.push(i64::from_le_bytes(b[o + 1..o + 9].try_into().unwrap()));
    }
    off += 9 * n_code;
    let data = b[off..off + n_data].to_vec();
    off += n_data;
    let mut argc_at = HashMap::new();
    for i in 0..n_argc {
        argc_at.insert(u32at(off + 8 * i), u32at(off + 8 * i + 4));
    }
    if off + 8 * n_argc != b.len() {
        return Err("trailing bytes in image".into());
    }
    Ok(Img { ops, imms, data, argc_at, data_base, stack_top, mem_size })
}

const LEA: i32 = 0;
const IMM: i32 = 1;
const JMP: i32 = 2;
const JSR: i32 = 3;
const BZ: i32 = 4;
const BNZ: i32 = 5;
const ENT: i32 = 6;
const ADJ: i32 = 7;
const LEV: i32 = 8;
const SI: i32 = 11;
const SC: i32 = 12;
const PSH: i32 = 13;
const LT: i32 = 19;
const SUB: i32 = 26;
const DIV: i32 = 28;
const MOD: i32 = 29;
const MALC: i32 = 34;
const EXIT: i32 = 38;
fn is_syscall(op: i32) -> bool {
    matches!(op, 30 | 31 | 32 | 33 | 40 | 41 | 64 | 65)
}
fn is_pop_op(op: i32) -> bool {
    (14..=29).contains(&op) || op == SI || op == SC
}

#[derive(Clone, Copy)]
enum Imm {
    V(i64),
    L(&'static str),
}

fn signed_helper(op: i32, base: i64) -> Vec<(i32, i64)> {
    let mut l: Vec<(i32, Imm)> = Vec::new();
    let x: i64 = 3;
    let y: i64 = 2;
    let nn: i64 = -1;
    let q: i64 = -2;
    let mut labels: HashMap<&'static str, i64> = HashMap::new();
    macro_rules! e {
        ($o:expr) => {
            l.push(($o, Imm::V(0)))
        };
        ($o:expr, $i:expr) => {
            l.push(($o, Imm::V($i)))
        };
    }
    let neg_slot = |l: &mut Vec<(i32, Imm)>, slot: i64| {
        for (o, i) in [(LEA, slot), (PSH, 0), (IMM, 0), (PSH, 0), (LEA, slot), (9, 0), (SUB, 0), (SI, 0)] {
            l.push((o, Imm::V(i)));
        }
    };
    e!(ENT, 1);
    e!(LEA, nn);
    e!(PSH);
    e!(IMM, 0);
    e!(SI);
    e!(LEA, x);
    e!(9);
    e!(PSH);
    e!(IMM, 0);
    e!(LT);
    l.push((BZ, Imm::L("L1")));
    neg_slot(&mut l, x);
    e!(LEA, nn);
    e!(PSH);
    e!(IMM, 1);
    e!(SI);
    labels.insert("L1", l.len() as i64);
    e!(LEA, y);
    e!(9);
    e!(PSH);
    e!(IMM, 0);
    e!(LT);
    l.push((BZ, Imm::L("L2")));
    neg_slot(&mut l, y);
    if op == DIV {
        e!(LEA, nn);
        e!(PSH);
        e!(IMM, 1);
        e!(PSH);
        e!(LEA, nn);
        e!(9);
        e!(SUB);
        e!(SI);
    }
    labels.insert("L2", l.len() as i64);
    e!(LEA, x);
    e!(9);
    e!(PSH);
    e!(LEA, y);
    e!(9);
    e!(op);
    e!(PSH);
    e!(LEA, nn);
    e!(9);
    l.push((BZ, Imm::L("L3")));
    e!(IMM, 0);
    e!(PSH);
    e!(LEA, q);
    e!(9);
    e!(SUB);
    e!(LEV);
    labels.insert("L3", l.len() as i64);
    e!(LEA, q);
    e!(9);
    e!(LEV);
    l.into_iter()
        .map(|(o, i)| match i {
            Imm::V(v) => (o, v),
            Imm::L(s) => (o, base + labels[s]),
        })
        .collect()
}

/// signed=false: translate.translate_doom; signed=true: translate_signed.translate_doom_signed,
/// except on the signed-DIV/MOD machine (LLMVM_SIGNED_DIVMOD=1, llmvm-fp64 version 3): there
/// DIV/MOD stay plain machine DIV/MOD (no __sdiv/__smod bridge; docs/SIGNED_DIVMOD.md).
pub fn translate(img: &Img, signed: bool) -> Result<Prog, String> {
    // LLMVM_DOOM_NO_BRIDGE=1 drops the bridge on an unsigned machine too (negative control:
    // the unsigned DIV/MOD then diverges from the native signed-c4vm32 frame hashes)
    let no_bridge = std::env::var("LLMVM_DOOM_NO_BRIDGE").map(|v| v == "1").unwrap_or(false);
    let p = translate_opts_ex(img, signed, signed && !crate::fp64::signed_divmod() && !no_bridge, compact())?;
    if crate::macros::mx() {
        // LLMVM_MX=1: the macro-instruction machine; peephole-rewrite the translation
        return Ok(crate::macros::rewrite(&p, &crate::macros::MxCfg::from_env())?.0);
    }
    Ok(p)
}

/// e1m1: the looping image's ABI (LEA/ENT/ADJ immediates must be word-aligned);
/// bridge: rewrite DIV/MOD into calls of the signed helpers (unsigned-DIV/MOD machines only).
pub fn translate_opts(img: &Img, e1m1: bool, bridge: bool) -> Result<Prog, String> {
    translate_opts_ex(img, e1m1, bridge, false)
}

/// LLMVM_DOOM_COMPACT=1: the compact translation of lean images (docs/FRAMES_E1M1_MOE.md,
/// c4_min/minparam_frames/doom_frames.translate(compact=True)): one 4-byte machine slot per
/// c4vm32 8-byte slot -- PSH -> PSH, pop ops keep no ADJ, JSR -> JSR, LEA/ENT/ADJ immediates
/// are slot counts (imm / 8), and syscall arguments are 4 bytes apart (io::arg_slot).  A
/// property of the program translation (driver side), like the bridge.  Read once.
pub fn compact() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("LLMVM_DOOM_COMPACT").map(|v| v == "1").unwrap_or(false))
}

/// translate_opts, plus the compact translation (see `compact`)
pub fn translate_opts_ex(img: &Img, e1m1: bool, bridge: bool, compact: bool) -> Result<Prog, String> {
    let signed = bridge;
    let ops = &img.ops;
    let imms = &img.imms;
    let n = ops.len();
    let tlen = |i: usize| -> i64 {
        let op = ops[i];
        if compact {
            return if signed && (op == DIV || op == MOD) { 3 } else { 1 };
        }
        if op == PSH {
            return 2;
        }
        if op == JSR {
            return 4;
        }
        if signed && (op == DIV || op == MOD) {
            return 3;
        }
        if !signed && (op == LEA || op == ENT || op == ADJ) {
            return 1;
        }
        if is_pop_op(op) {
            return 2;
        }
        1
    };
    let mut start = vec![0i64; n + 1];
    for i in 0..n {
        start[i + 1] = start[i] + tlen(i);
    }
    let mut out: Vec<(i32, i64)> = Vec::with_capacity(start[n] as usize + 128);
    let (mut sdiv_at, mut smod_at) = (0i64, 0i64);
    let (mut sdiv, mut smod) = (Vec::new(), Vec::new());
    if signed {
        sdiv_at = start[n];
        sdiv = signed_helper(DIV, sdiv_at);
        smod_at = sdiv_at + sdiv.len() as i64;
        smod = signed_helper(MOD, smod_at);
    }
    let st = |imm: i64| -> Result<i64, String> {
        if imm < 0 || imm as usize > n {
            return Err(format!("jump target {imm} out of range"));
        }
        Ok(start[imm as usize])
    };
    for i in 0..n {
        let op = ops[i];
        let imm = imms[i];
        if compact {
            if op == PSH {
                out.push((PSH, 0));
            } else if op == JSR {
                out.push((JSR, st(imm)?));
            } else if op == LEA || op == ENT || op == ADJ {
                if imm % 8 != 0 {
                    return Err("compact translation: unaligned imm".into());
                }
                out.push((op, imm.div_euclid(8)));
            } else if signed && (op == DIV || op == MOD) {
                // the helper reads x at BP+12 and y at BP+8, as in the padded translation;
                // x was pushed once here, so the caller pops 2 words, not 3
                out.push((PSH, 0));
                out.push((JSR, if op == DIV { sdiv_at } else { smod_at }));
                out.push((ADJ, 2));
            } else if op == JMP || op == BZ || op == BNZ {
                out.push((op, st(imm)?));
            } else if is_syscall(op) {
                out.push((op, *img.argc_at.get(&(i as u32)).unwrap_or(&0) as i64));
            } else if op == MALC {
                out.push((EXIT, imm));
            } else {
                out.push((op, imm));
            }
            continue;
        }
        if op == PSH {
            out.push((PSH, 0));
            out.push((PSH, 0));
        } else if op == JSR {
            out.push((PSH, 0));
            out.push((PSH, 0));
            out.push((JSR, st(imm)?));
            out.push((ADJ, 2));
        } else if op == LEA || op == ENT || op == ADJ {
            if e1m1 && imm % 4 != 0 {
                return Err("unaligned imm".into());
            }
            out.push((op, imm.div_euclid(4)));
        } else if signed && (op == DIV || op == MOD) {
            out.push((PSH, 0));
            out.push((JSR, if op == DIV { sdiv_at } else { smod_at }));
            out.push((ADJ, 3));
        } else if is_pop_op(op) {
            out.push((op, imm));
            out.push((ADJ, 1));
        } else if op == LEV {
            out.push((LEV, 0));
        } else if op == JMP || op == BZ || op == BNZ {
            out.push((op, st(imm)?));
        } else if is_syscall(op) {
            out.push((op, *img.argc_at.get(&(i as u32)).unwrap_or(&0) as i64));
        } else if op == MALC {
            out.push((EXIT, imm));
        } else {
            out.push((op, imm));
        }
    }
    if signed {
        if out.len() as i64 != sdiv_at {
            return Err("translation length mismatch".into());
        }
        out.extend(sdiv);
        out.extend(smod);
    }
    let nn = out.len();
    let mut tops = Vec::with_capacity(nn);
    let mut timm = Vec::with_capacity(nn);
    for (o, v) in out {
        tops.push(o);
        timm.push(v.rem_euclid(1i64 << 32) as f64); // the machine's CodeCAM imm: imm & 0xffffffff
    }
    Ok(Prog { ops: tops, imms: timm, n: nn })
}

/// (op u32le, imm u32le) pairs -- the translation digest of export_images.py
pub fn translation_bytes(p: &Prog) -> Vec<u8> {
    let mut b = Vec::with_capacity(8 * p.n);
    for k in 0..p.n {
        b.extend_from_slice(&((p.ops[k] & 0xff) as u32).to_le_bytes());
        b.extend_from_slice(&(p.imms[k] as u32).to_le_bytes());
    }
    b
}
