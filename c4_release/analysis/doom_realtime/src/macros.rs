//! The "mx" macro-instruction ISA (opt-in, LLMVM_MX=1) and the peephole translator that
//! rewrites a translated program into it.  DRIVER-SIDE code.
//! *[draft -- AI-written, pending review]*
//!
//! Every mx instruction is still ONE machine step = one 35-token frame: it updates PC, AX,
//! SP, BP and commits at most ONE memory word write.  It may read more (one extra word at
//! BP + 4*imm) and do more arithmetic.
//!
//! Changed semantics of existing opcodes (identical when imm == 0, which is what every
//! translated program had: checked by `rewrite`, which refuses a non-zero imm there):
//!   PSH  imm:  SP' = SP - 4 - 4*imm;  mem[SP'] = AX          (imm 1 = the doom PSH;PSH)
//!   pop ops OR..MOD, SI, SC  imm:  SP' = SP + 4 + 4*imm        (imm 1 = op;ADJ 1)
//!   LEV  imm:  SP' = BP + 8 + 4*imm                           (imm 2 = LEV + the landing ADJ 2)
//! New opcodes:
//!   42 JSRP t   : SP' = SP - 12; mem[SP'] = PC + 1; PC' = t   (= PSH;PSH;JSR t, return lands
//!                 after it: the landing ADJ 2 is folded into LEV imm 2)
//!   43 LDL k    : AX' = mem[BP + 4k]                          (= LEA k; LI)
//!   44 STL k    : mem[BP + 4k] = AX                           (= LEA k; PSH;PSH; <expr>; SI; ADJ 1,
//!                 with the address push removed from before <expr>)
//!   45 LDLP k   : AX' = mem[BP + 4k]; SP' = SP - 8; mem[SP'] = AX'   (= LEA k; LI; PSH; PSH)
//!   46+(op-14) OPI op k   (op in OR..MOD): mem[SP-8] = AX; AX' = AX op k            (= PSH;PSH; IMM k; op; ADJ 1)
//!   66+(op-14) OPL op k   (op in OR..MOD): mem[SP-8] = AX; AX' = AX op mem[BP + 4k] (= PSH;PSH; LEA k; LI; op; ADJ 1)
//!   62 LEAP k   : AX' = BP + 4k; SP' = SP - 8; mem[SP'] = AX'   (= LEA k; PSH; PSH)
//!
//! The "shadow" write of OPI/OPL (mem[SP-8] = the AX the fused PSH;PSH would have pushed,
//! SP unchanged) is NOT optional: this Doom port reads uninitialised stack locals, i.e. the
//! stale words below SP, so a fusion that drops a push changes its output (measured: OPI
//! without it gives 0/12 committed frames, with it 12/12).  STL (below) drops the address
//! push and shifts every inner push by 8 bytes, so it cannot be made stale-stack-exact; it
//! is kept only as that negative control (not in the default rule set).  What is still not
//! written is the PAD word of each PSH;PSH (the upper copy of AX at SP-4) and the AX copy
//! JSRP does not push; the frame gates (12 and 26 E1M1 frames) are the evidence that the
//! program never reads those, nothing stronger.
//! (64/65 are I/O opcodes and stay so; 42..63 and 66..81 are unused by every translated program.)

use crate::fp64::Prog;
use std::collections::HashSet;

pub const JSRP: i32 = 42;
pub const LDL: i32 = 43;
pub const STL: i32 = 44;
pub const LDLP: i32 = 45;
pub const OPI0: i32 = 46; // OPI(op) = OPI0 + op - 14, op in 14..=29 -> 46..=61
pub const OPL0: i32 = 66; // OPL(op) = OPL0 + op - 14 -> 66..=81
pub const LEAP: i32 = 62;
pub const MX_MAX_OP: i32 = 82;

#[inline(always)]
pub fn is_opi(op: i32) -> bool {
    (OPI0..OPI0 + 16).contains(&op)
}
#[inline(always)]
pub fn is_opl(op: i32) -> bool {
    (OPL0..OPL0 + 16).contains(&op)
}
/// base ALU op (14..=29) of an OPI/OPL opcode
#[inline(always)]
pub fn alu_of(op: i32) -> i32 {
    if is_opi(op) {
        op - OPI0 + 14
    } else {
        op - OPL0 + 14
    }
}

/// LLMVM_MX=1: the mx machine (read once).
pub fn mx() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("LLMVM_MX").map(|v| v == "1").unwrap_or(false))
}

#[derive(Clone, Debug)]
pub struct MxCfg {
    pub abi: bool,
    pub opi: bool,
    pub ldl: bool,
    pub ldlp: bool,
    pub stl: bool,
    pub opl: bool,
    pub leap: bool,
}
impl MxCfg {
    pub fn all() -> MxCfg {
        MxCfg { abi: true, opi: true, ldl: true, ldlp: true, stl: false, opl: true, leap: true }
    }
    /// LLMVM_MX_RULES=abi,opi,... (default: all)
    pub fn from_env() -> MxCfg {
        match std::env::var("LLMVM_MX_RULES") {
            Ok(s) if !s.is_empty() && s != "all" => {
                let h: HashSet<&str> = s.split(',').collect();
                MxCfg { abi: h.contains("abi"), opi: h.contains("opi"), ldl: h.contains("ldl"), ldlp: h.contains("ldlp"), stl: h.contains("stl"), opl: h.contains("opl"), leap: h.contains("leap") }
            }
            _ => MxCfg::all(),
        }
    }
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
const LI: i32 = 9;
const LC: i32 = 10;
const SI: i32 = 11;
const SC: i32 = 12;
const PSH: i32 = 13;
fn is_pop(op: i32) -> bool {
    (14..=29).contains(&op) || op == SI || op == SC
}
fn is_alu(op: i32) -> bool {
    (14..=29).contains(&op)
}

/// Rewrite a translated program into mx.  Returns the new program and old->new index map
/// (map[i] = index of the first new instruction at or after old instruction i).
pub fn rewrite(p: &Prog, cfg: &MxCfg) -> Result<(Prog, Vec<usize>), String> {
    let n = p.n;
    let op = |i: usize| -> i32 { if i < n { p.ops[i] } else { -1 } };
    let im = |i: usize| -> u32 { if i < n { p.imms[i] as u32 } else { 0 } };
    for i in 0..n {
        if (is_pop(p.ops[i]) || p.ops[i] == PSH || p.ops[i] == LEV) && p.imms[i] != 0.0 {
            return Err(format!("instruction {i} (op {}) has a non-zero imm; mx would change its meaning", p.ops[i]));
        }
        if (42..64).contains(&p.ops[i]) || (66..MX_MAX_OP).contains(&p.ops[i]) {
            return Err(format!("instruction {i} already uses mx opcode {}", p.ops[i]));
        }
    }
    // control-flow targets: branch/call targets and call return sites
    let mut tgt = vec![false; n + 1];
    for i in 0..n {
        let o = p.ops[i];
        if o == JMP || o == JSR || o == BZ || o == BNZ {
            let t = im(i) as usize;
            if t <= n {
                tgt[t] = true;
            }
        }
        if o == JSR {
            tgt[i + 1] = true;
        }
    }
    // the bridge helpers (called as PSH; JSR t; ADJ 3) keep the plain LEV
    let mut helper_start = usize::MAX;
    for i in 1..n.saturating_sub(1) {
        if p.ops[i] == JSR && p.ops[i - 1] == PSH && p.ops[i + 1] == ADJ && im(i + 1) == 3 && !(i >= 2 && p.ops[i - 2] == PSH) {
            helper_start = helper_start.min(im(i) as usize);
        }
    }
    // a window [i, i+l) is fusable if no instruction after its first is a target
    let free = |i: usize, l: usize| -> bool { (1..l).all(|j| i + j < n && !tgt[i + j]) };

    // ---- STL: LEA k; PSH; PSH; <straight-line expr, net 0>; SI; ADJ 1  ->  <expr>; STL k
    let mut deleted = vec![false; n];
    let mut stl_at: Vec<Option<u32>> = vec![None; n];
    if cfg.stl {
        let mut i = 0;
        while i + 3 < n {
            if op(i) == LEA && op(i + 1) == PSH && op(i + 2) == PSH && free(i, 3) && !deleted[i] && stl_at[i].is_none()
                && matches!(op(i + 3), IMM | LEA)
            {
                let mut d: i64 = 0;
                let mut j = i + 3;
                let mut found = None;
                while j < n && j < i + 3 + 96 {
                    if tgt[j] {
                        break;
                    }
                    let o = op(j);
                    if o == PSH {
                        d += 1;
                    } else if is_pop(o) {
                        if d == 0 {
                            if o == SI && op(j + 1) == ADJ && im(j + 1) == 1 && !tgt[j + 1] {
                                found = Some(j);
                            }
                            break;
                        }
                        d -= 1;
                    } else if o == ADJ {
                        d -= im(j) as i64;
                        if d < 0 {
                            break;
                        }
                    } else if !(o == LEA || o == IMM || o == LI || o == LC) {
                        break; // branches, calls, I/O, ENT/LEV: not straight-line
                    }
                    j += 1;
                }
                if let Some(j) = found {
                    if stl_at[j].is_none() && !deleted[j] {
                        deleted[i] = true;
                        deleted[i + 1] = true;
                        deleted[i + 2] = true;
                        stl_at[j] = Some(im(i));
                        i += 3;
                        continue;
                    }
                }
            }
            i += 1;
        }
    }
    let blocked = |i: usize, l: usize| -> bool { (i..i + l).any(|j| j >= n || deleted[j] || stl_at[j].is_some()) };

    // ---- candidate windows at i: (len, emitted (op, imm))
    let cands = |i: usize| -> Vec<(usize, i32, u32)> {
        let mut c: Vec<(usize, i32, u32)> = Vec::new();
        if deleted[i] {
            return c;
        }
        if let Some(k) = stl_at[i] {
            c.push((2, STL, k));
            return c;
        }
        let o = op(i);
        let ok = |l: usize| free(i, l) && !blocked(i, l);
        if cfg.abi && o == PSH && op(i + 1) == PSH && op(i + 2) == JSR && op(i + 3) == ADJ && im(i + 3) == 2
            && (1..3).all(|j| !tgt[i + j]) && !blocked(i, 4) && (im(i + 2) as usize) < helper_start
        {
            c.push((4, JSRP, im(i + 2)));
        }
        if cfg.opl && o == PSH && op(i + 1) == PSH && op(i + 2) == LEA && op(i + 3) == LI && is_alu(op(i + 4)) && op(i + 5) == ADJ && im(i + 5) == 1 && ok(6) {
            c.push((6, OPL0 + op(i + 4) - 14, im(i + 2)));
        }
        if cfg.opi && o == PSH && op(i + 1) == PSH && op(i + 2) == IMM && is_alu(op(i + 3)) && op(i + 4) == ADJ && im(i + 4) == 1 && ok(5) {
            c.push((5, OPI0 + op(i + 3) - 14, im(i + 2)));
        }
        if cfg.ldlp && o == LEA && op(i + 1) == LI && op(i + 2) == PSH && op(i + 3) == PSH && ok(4) {
            c.push((4, LDLP, im(i)));
        }
        if cfg.leap && o == LEA && op(i + 1) == PSH && op(i + 2) == PSH && ok(3) {
            c.push((3, LEAP, im(i)));
        }
        if cfg.ldl && o == LEA && op(i + 1) == LI && ok(2) {
            c.push((2, LDL, im(i)));
        }
        if cfg.abi && o == PSH && op(i + 1) == PSH && ok(2) {
            c.push((2, PSH, 1));
        }
        if cfg.abi && is_pop(o) && op(i + 1) == ADJ && im(i + 1) == 1 && ok(2) {
            c.push((2, o, 1));
        }
        if cfg.abi && o == LEV && i < helper_start {
            c.push((1, LEV, 2));
        }
        c.push((1, o, im(i)));
        c
    };
    // ---- DP: fewest emitted instructions (static), windows never span a deleted/STL slot
    let mut best = vec![0usize; n + 1];
    let mut choice: Vec<(usize, i32, u32)> = vec![(1, 0, 0); n];
    for i in (0..n).rev() {
        if deleted[i] {
            best[i] = best[i + 1];
            continue;
        }
        let mut b = usize::MAX;
        for c in cands(i) {
            let v = 1 + best[i + c.0];
            if v < b {
                b = v;
                choice[i] = c;
            }
        }
        best[i] = b;
    }
    let mut out_ops: Vec<i32> = Vec::with_capacity(best[0]);
    let mut out_imm: Vec<u32> = Vec::with_capacity(best[0]);
    let mut map = vec![0usize; n + 1];
    let mut i = 0;
    while i < n {
        if deleted[i] {
            map[i] = out_ops.len();
            i += 1;
            continue;
        }
        let (l, o, k) = choice[i];
        for j in 0..l {
            map[i + j] = out_ops.len();
        }
        out_ops.push(o);
        out_imm.push(k);
        i += l;
    }
    map[n] = out_ops.len();
    // targets
    for (o, k) in out_ops.iter().zip(out_imm.iter_mut()) {
        if matches!(*o, JMP | JSR | BZ | BNZ | JSRP) {
            let t = *k as usize;
            if t > n {
                return Err(format!("target {t} out of range"));
            }
            *k = map[t] as u32;
        }
    }
    for (k, o) in out_ops.iter().enumerate() {
        if *o == JSR && (out_imm[k] as usize) < map[helper_start.min(n)] {
            return Err(format!("unfused JSR at new index {k}: its callee's LEV imm 2 would double-pop"));
        }
    }
    let nn = out_ops.len();
    let _ = (ENT, LC, SC);
    Ok((Prog { ops: out_ops, imms: out_imm.iter().map(|&v| v as f64).collect(), n: nn }, map))
}
