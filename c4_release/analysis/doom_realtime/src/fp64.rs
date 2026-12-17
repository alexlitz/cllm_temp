//! The llmvm-fp64 machine's step in IEEE-754 binary64, ported line for line from
//! `analysis/web_canonical/web/fp64_step.js` (itself a port of the package
//! hf_release/c4-vm-minflop: vm_runtime.CleverVM.step, vm_fullisa.FullISACleverVM,
//! fp64_whole.Fp64WholeFullISAVM).  *[draft -- AI-written, pending review]*
//!
//! Every register is one f64, as in the package (torch.float64 on CPU).  The package's own
//! exact integer shortcuts (`.round().to(int64)`, round-half-even) are kept as they are.
//! Rust never contracts a*b+c into an FMA, so every expression rounds exactly as the JS
//! (and the package's CPU torch kernels) do, operation by operation, in the same order.
//!
//! Two evaluation orders (both gated bit-identical to the package, `port_battery`):
//!   step_all -- every op's candidate + the one-hot commit sum_k onehot[k] * cand_k
//!   step_sel -- only the candidate the one-hot selects (equal: the one-hot is exactly
//!               {0,1} and every candidate is finite, so 0*cand = 0).


/// §C audit: `au!(id, x)` records x under cell id (feature "audit"); otherwise it is x.
macro_rules! au {
    ($id:expr, $x:expr) => {{
        let v: f64 = $x;
        #[cfg(feature = "audit")]
        crate::fp64::audit::rec($id, v);
        v
    }};
}

#[cfg(feature = "audit")]
pub mod audit {
    //! per-cell value statistics over every evaluated step (thread-local)
    use std::cell::RefCell;
    pub const NAMES: [&str; 48] = [
        "fetch.idx rhe(PC)", "LEA bp+4imm", "LEA out", "IMM out", "PSH sp-4", "LI/LC read mem[AX]", "LC fpm8 byte", "LC sign-ext",
        "LC out", "SI/SC addr mem[SP]", "ADD stk+ax", "SUB stk-ax", "ADD/SUB out", "CMP stk sign-fold", "CMP ax sign-fold", "PC+1",
        "ENT sp", "ADJ sp+4imm", "LEV bp+8", "BW operand u32", "BW floor(a/2^i)", "BW bit product", "BW place-value sum", "BW out",
        "SH pow2c", "SHL v*2^n", "SHR signed v", "SHR floor(v/2^n)", "SH out", "MUL half-limbs", "MUL al*bl", "MUL al*bh, ah*bl",
        "MUL low sum", "MUL out", "DIV m=b-1", "DIV digit", "DIV ln(16^j d)", "DIV exp terms", "DIV sum", "DIV recip",
        "DIV a*recip", "DIV qi*bi", "DIV r", "DIV/MOD out", "COMMIT h*cand", "COMMIT sum", "WRAP x/2^32 floor", "SI/PSH/JSR/ENT write value",
    ];
    #[derive(Clone, Copy, Default)]
    pub struct St { pub n: u64, pub maxabs: f64, pub not_f32: u64, pub nonint: u64, pub max_int_bits: u32 }
    thread_local! { pub static T: RefCell<[St; 48]> = RefCell::new([St::default(); 48]); }
    #[inline(never)]
    pub fn rec(id: usize, x: f64) {
        T.with(|t| {
            let mut t = t.borrow_mut();
            let s = &mut t[id];
            s.n += 1;
            if x.abs() > s.maxabs { s.maxabs = x.abs(); }
            if (x as f32) as f64 != x && x.is_finite() { s.not_f32 += 1; }
            if x != x.trunc() { s.nonint += 1; }
            else if x.is_finite() && x.abs() < 1.8e19 {
                let b = 64 - (x.abs() as u64).leading_zeros();
                if b > s.max_int_bits { s.max_int_bits = b; }
            }
        });
    }
    pub fn json() -> String {
        T.with(|t| {
            let t = t.borrow();
            let v: Vec<String> = (0..48).filter(|&i| t[i].n > 0).map(|i| { let s = t[i]; format!("{{\"cell\":\"{}\",\"n\":{},\"maxAbs\":{:e},\"maxIntBits\":{},\"notF32\":{},\"nonInt\":{}}}", NAMES[i], s.n, s.maxabs, s.max_int_bits, s.not_f32, s.nonint) }).collect();
            format!("[{}]", v.join(","))
        })
    }
}

pub const NUM_OPS: usize = 40;
/// the mx machine's dispatch width (c4_min/mx/machine.py NUM_OPS_MX)
pub const NUM_OPS_MX: usize = 82;

/// every ALU op's candidate (index op - 14) for the operand pair (v, x), as
/// c4_min/mx/machine.py MxFp64VM._alu (the package's producers and formulas)
pub fn alu_all(v: f64, x: f64) -> [f64; 16] {
    let mut o = [0.0f64; 16];
    o[25 - 14] = fpm32(v + x);
    o[26 - 14] = fpm32(v - x);
    let sign = 2147483648.0;
    let vs = if v >= sign { v - 2.0 * sign } else { v };
    let xs = if x >= sign { x - 2.0 * sign } else { x };
    let b2f = |b: bool| if b { 1.0 } else { 0.0 };
    o[17 - 14] = b2f(v == x);
    o[18 - 14] = b2f(v != x);
    o[19 - 14] = b2f(vs < xs);
    o[20 - 14] = b2f(vs > xs);
    o[21 - 14] = b2f(vs <= xs);
    o[22 - 14] = b2f(vs >= xs);
    let vm = fpm32(v);
    let xm = fpm32(x);
    let bw = bitwise_candidates(vm, xm);
    o[14 - 14] = bw.0;
    o[16 - 14] = bw.1;
    o[15 - 14] = bw.2;
    o[23 - 14] = shl_candidate(vm, x);
    o[24 - 14] = shr_candidate(vm, x);
    let dm = divmod_candidates(vm, xm);
    o[28 - 14] = dm.0;
    o[29 - 14] = dm.1;
    o[27 - 14] = mul_candidate(vm, xm);
    o
}
/// alu_all(v, x)[op - 14], computing only that candidate: each candidate of alu_all is an
/// independent expression of (v, x) (vm = fpm32(v), xm = fpm32(x) shared), so evaluating one
/// alone gives the identical value (gated by the mx port battery)
#[inline(always)]
pub fn alu_one(op: i32, v: f64, x: f64) -> f64 {
    let sign = 2147483648.0;
    let b2f = |b: bool| if b { 1.0 } else { 0.0 };
    match op {
        25 => fpm32(v + x),
        26 => fpm32(v - x),
        17 => b2f(v == x),
        18 => b2f(v != x),
        19..=22 => {
            let vs = if v >= sign { v - 2.0 * sign } else { v };
            let xs = if x >= sign { x - 2.0 * sign } else { x };
            match op {
                19 => b2f(vs < xs),
                20 => b2f(vs > xs),
                21 => b2f(vs <= xs),
                _ => b2f(vs >= xs),
            }
        }
        14 => bitwise_candidates(fpm32(v), fpm32(x)).0,
        16 => bitwise_candidates(fpm32(v), fpm32(x)).1,
        15 => bitwise_candidates(fpm32(v), fpm32(x)).2,
        23 => shl_candidate(fpm32(v), x),
        24 => shr_candidate(fpm32(v), x),
        28 => divmod_candidates(fpm32(v), fpm32(x)).0,
        29 => divmod_candidates(fpm32(v), fpm32(x)).1,
        _ => mul_candidate(fpm32(v), fpm32(x)), // 27
    }
}
pub const T32: f64 = 4294967296.0;
pub const HI_OK: f64 = 4294967295.0 - 8.0;

const fn pow2_table() -> [f64; 64] {
    let mut t = [0.0f64; 64];
    let mut i = 0;
    let mut v = 1.0f64;
    while i < 64 {
        t[i] = v;
        v *= 2.0;
        i += 1;
    }
    t
}
pub static POW2: [f64; 64] = pow2_table();
const fn pow16_table() -> [f64; 8] {
    let mut t = [0.0f64; 8];
    let mut i = 0;
    let mut v = 1.0f64;
    while i < 8 {
        t[i] = v;
        v *= 16.0;
        i += 1;
    }
    t
}
pub static POW16: [f64; 8] = pow16_table();

/// torch.round: round half to even (JS `rhe`)
#[inline(always)]
pub fn rhe(x: f64) -> f64 {
    let f = x.floor();
    let d = x - f;
    if d < 0.5 {
        return f;
    }
    if d > 0.5 {
        return f + 1.0;
    }
    if f % 2.0 == 0.0 {
        f
    } else {
        f + 1.0
    }
}
/// int64 `& 0xFFFFFFFF` of an integral double (JS `u32i`)
#[inline(always)]
pub fn u32i(v: f64) -> f64 {
    v - T32 * (v / T32).floor()
}
/// JS `(x >>> 0) === x`: x integral and in [0, 2^32) (-0 included, NaN excluded)
#[inline(always)]
pub fn is_u32(x: f64) -> bool {
    x >= 0.0 && x < T32 && x == x.trunc()
}
/// vm_runtime.fp_mask(x, 2^32-1)
#[inline(always)]
pub fn fpm32(x: f64) -> f64 {
    if is_u32(x) && x != 0.0 {
        return x;
    }
    x - T32 * au!(46, (x / T32).floor())
}
#[inline(always)]
pub fn fpm8(x: f64) -> f64 {
    x - 256.0 * (x / 256.0).floor()
}
#[inline(always)]
fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// fp64_whole.reciprocal_logsink_batched for one lane
pub fn reciprocal_logsink(b: f64) -> f64 {
    let m = au!(34, u32i(rhe(b) - 1.0));
    let mut mx = f64::NEG_INFINITY;
    let mut logv = [0.0f64; 8];
    for j in 0..8 {
        let d = au!(35, (m / POW16[j]).floor() % 16.0);
        let lv = if d > 0.0 { au!(36, (POW16[j] * d).ln()) } else { -1e30 };
        logv[j] = lv;
        if lv > mx {
            mx = lv;
        }
    }
    if mx < 0.0 {
        mx = 0.0;
    }
    let e0 = (-mx).exp();
    let mut s = 0.0f64;
    for j in 0..8 {
        s += au!(37, (logv[j] - mx).exp());
        au!(38, s);
    }
    au!(39, e0 / (e0 + s))
}

/// LLMVM_SIGNED_DIVMOD=1: the llmvm-fp64 version-3 machine (signed DIV/MOD cells,
/// docs/SIGNED_DIVMOD.md); unset/0: the version-1/2 unsigned DIV/MOD.  Read once.
pub fn signed_divmod() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("LLMVM_SIGNED_DIVMOD").map(|v| v == "1").unwrap_or(false))
}

/// version 3: fp64_whole.signed_divmod_cells(fp_mask(v), fp_mask(d), mask32, divmod_logsink_batched)
/// = sign_magnitude_cell x2, the unsigned cell, sign_restore_cell (q: s_v XOR s_d, r: s_v), d == 0 -> 0.
pub fn divmod_candidates(v: f64, d: f64) -> (f64, f64) {
    if !signed_divmod() {
        return udivmod_candidates(v, d);
    }
    let (s31, w) = (2147483648.0f64, T32);
    let v = fpm32(v);
    let d = fpm32(d);
    let sv = if v >= s31 { 1.0 } else { 0.0 };
    let sd = if d >= s31 { 1.0 } else { 0.0 };
    let av = v + sv * (w - 2.0 * v);
    let ad = d + sd * (w - 2.0 * d);
    let (q, r) = udivmod_candidates(av, ad);
    let nq = sv + sd - 2.0 * sv * sd;
    let q = fpm32(q + nq * (w - 2.0 * q));
    let r = fpm32(r + sv * (w - 2.0 * r));
    if d == 0.0 {
        (0.0, 0.0)
    } else {
        (q, r)
    }
}

/// fp64_whole.divmod_logsink_batched (+ the _divmod_candidates zero rule) -> (q, r)
pub fn udivmod_candidates(v: f64, d: f64) -> (f64, f64) {
    let a = fpm32(v);
    let b = fpm32(d);
    let recip = reciprocal_logsink(b);
    let qf = au!(40, a * recip);
    let mut q = rhe(qf);
    q = rhe(q);
    let ai = rhe(a);
    let bi = rhe(b);
    let mut qi = rhe(q);
    let hi = au!(41, qi * bi);
    if hi > ai {
        q -= 1.0;
    }
    if hi + bi <= ai {
        q += 1.0;
    }
    qi = rhe(q);
    let mut r = au!(42, ai - qi * bi);
    if b == 0.0 {
        q = 0.0;
        r = ai;
    }
    r = u32i(r);
    if b == 0.0 {
        q = 0.0;
        r = 0.0;
    }
    (au!(43, fpm32(q)), au!(43, fpm32(r)))
}

/// fp64_whole.mul_direct_halves
pub fn mul_candidate(v: f64, d: f64) -> f64 {
    let ai = u32i(rhe(fpm32(v)));
    let bi = u32i(rhe(fpm32(d)));
    let al = au!(29, ai % 65536.0);
    let ah = au!(29, (ai / 65536.0).floor() % 65536.0);
    let bl = au!(29, bi % 65536.0);
    let bh = au!(29, (bi / 65536.0).floor() % 65536.0);
    let pll = au!(30, al * bl);
    let plh = au!(31, al * bh);
    let phl = au!(31, ah * bl);
    let low = au!(32, pll + au!(32, au!(32, plh + phl) * 65536.0));
    au!(33, fpm32(u32i(rhe(low))))
}

/// Fp64WholeFullISAVM._bitwise_candidates (C4_OPT_MUL_LEAN): -> (OR, AND, XOR)
pub fn bitwise_candidates(v: f64, d: f64) -> (f64, f64, f64) {
    let ai = au!(19, u32i(rhe(fpm32(v))));
    let bi = au!(19, u32i(rhe(fpm32(d))));
    const S: f64 = 1.0e6;
    // silu(S*bit) for bit in {0,1}: the same expression evaluated once per value
    let s0 = silu(S * 0.0);
    let s1 = silu(S * 1.0);
    let mut sor = 0.0f64;
    let mut sand = 0.0f64;
    let mut sxor = 0.0f64;
    for i in 0..32 {
        let ab = (au!(20, (ai / POW2[i]).floor())) % 2.0;
        let bb = (au!(20, (bi / POW2[i]).floor())) % 2.0;
        let prod = au!(21, ((if ab == 1.0 { s1 } else { s0 }) * bb) / S);
        sor += au!(22, ((1.0 * ab + 1.0 * bb) + -1.0 * prod) * POW2[i]);
        sand += au!(22, ((0.0 * ab + 0.0 * bb) + 1.0 * prod) * POW2[i]);
        sxor += au!(22, ((1.0 * ab + 1.0 * bb) + -2.0 * prod) * POW2[i]);
        au!(22, sor);
        au!(22, sxor);
    }
    (au!(23, fpm32(sor)), au!(23, fpm32(sand)), au!(23, fpm32(sxor)))
}

#[inline(always)]
fn pow2c(n: f64) -> f64 {
    let e = if n > 32.0 { 32.0 } else { n };
    if e >= 0.0 && e == e.floor() {
        POW2[e as usize]
    } else {
        2.0f64.powf(e)
    }
}
#[inline(always)]
pub fn shl_candidate(v: f64, n: f64) -> f64 {
    au!(28, fpm32(au!(25, v * au!(24, pow2c(n)))))
}
#[inline(always)]
pub fn shr_candidate(v: f64, n: f64) -> f64 {
    let vs = au!(26, if v >= 2147483648.0 { v - 4294967296.0 } else { v });
    au!(28, fpm32(au!(27, (vs / au!(24, pow2c(n))).floor())))
}

pub mod op {
    pub const LEA: i32 = 0;
    pub const IMM: usize = 1;
    pub const JMP: usize = 2;
    pub const JSR: usize = 3;
    pub const BZ: usize = 4;
    pub const BNZ: usize = 5;
    pub const ENT: usize = 6;
    pub const ADJ: usize = 7;
    pub const LEV: usize = 8;
    pub const LI: usize = 9;
    pub const LC: usize = 10;
    pub const SI: usize = 11;
    pub const SC: usize = 12;
    pub const PSH: usize = 13;
    pub const OR: usize = 14;
    pub const XOR: usize = 15;
    pub const AND: usize = 16;
    pub const EQ: usize = 17;
    pub const GE: usize = 22;
    pub const SHL: usize = 23;
    pub const SHR: usize = 24;
    pub const ADD: usize = 25;
    pub const SUB: usize = 26;
    pub const MUL: usize = 27;
    pub const DIV: usize = 28;
    pub const MOD: usize = 29;
    pub const HALT: i32 = 38;
}

/// The memory a lane steps against: read(q) -> word, write(addr, val, isByte).
pub trait StepMem {
    fn read(&mut self, q: f64) -> f64;
    fn write(&mut self, addr: f64, val: f64, is_byte: bool);
}

pub struct Prog {
    pub ops: Vec<i32>,
    pub imms: Vec<f64>,
    pub n: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Lane {
    pub pc: f64,
    pub ax: f64,
    pub sp: f64,
    pub bp: f64,
    pub halted: bool,
    pub op: i32,
    pub alive: bool,
}

impl Lane {
    /// the package's literal evaluation: all 40 candidates + one-hot commit
    pub fn step_all<M: StepMem>(&mut self, prog: &Prog, mem: &mut M) {
        let n = prog.n as f64;
        let idx = au!(0, rhe(self.pc));
        let in_range = idx >= 0.0 && idx < n;
        let safe = if idx < 0.0 { 0.0 } else if idx > n - 1.0 { n - 1.0 } else { idx };
        let su = safe as usize;
        let opv = prog.ops[su];
        let imm = prog.imms[su];
        let op = opv;
        self.op = if in_range { op } else { -1 };
        let (pc0, sp0, bp0, ax0) = (self.pc, self.sp, self.bp, self.ax);
        let pc_next = au!(15, pc0 + 1.0);
        let stk = au!(9, mem.read(sp0));
        let liv = au!(5, mem.read(ax0));
        let lev_bp = mem.read(bp0);
        let lev_pc = mem.read(bp0 + 4.0);
        let mx = crate::macros::mx();
        let nops = if mx { NUM_OPS_MX } else { NUM_OPS };
        let mut npc = [pc_next; NUM_OPS_MX];
        let mut nsp = [sp0; NUM_OPS_MX];
        let mut nbp = [bp0; NUM_OPS_MX];
        let mut nax = [ax0; NUM_OPS_MX];
        let mut wa = [0.0f64; NUM_OPS_MX];
        let mut wv = [0.0f64; NUM_OPS_MX];
        let mut wact = [0.0f64; NUM_OPS_MX];
        use op::*;
        nax[IMM] = au!(3, fpm32(imm));
        nax[0] = au!(2, fpm32(au!(1, bp0 + 4.0 * imm)));
        nsp[PSH] = au!(4, sp0 - 4.0);
        wa[PSH] = sp0 - 4.0;
        wv[PSH] = fpm32(ax0);
        wact[PSH] = 1.0;
        nax[LI] = fpm8(liv);
        let lcb = au!(6, fpm8(liv));
        nax[LC] = au!(8, fpm32(au!(7, if lcb >= 128.0 { lcb - 256.0 } else { lcb })));
        for o in [SI, SC] {
            nsp[o] = sp0 + 4.0;
            wa[o] = stk;
            wv[o] = fpm8(ax0);
            wact[o] = 1.0;
        }
        nsp[ADD] = sp0 + 4.0;
        nsp[SUB] = sp0 + 4.0;
        nax[ADD] = au!(12, fpm32(au!(10, stk + ax0)));
        nax[SUB] = au!(12, fpm32(au!(11, stk - ax0)));
        for o in EQ..=GE {
            nsp[o] = sp0 + 4.0;
        }
        let sign = 2147483648.0;
        let vs = au!(13, if stk >= sign { stk - 2.0 * sign } else { stk });
        let axs = au!(14, if ax0 >= sign { ax0 - 2.0 * sign } else { ax0 });
        let b2f = |b: bool| if b { 1.0 } else { 0.0 };
        nax[17] = b2f(stk == ax0);
        nax[18] = b2f(stk != ax0);
        nax[19] = b2f(vs < axs);
        nax[20] = b2f(vs > axs);
        nax[21] = b2f(vs <= axs);
        nax[22] = b2f(vs >= axs);
        npc[JMP] = imm;
        npc[BZ] = if ax0 == 0.0 { imm } else { pc_next };
        npc[BNZ] = if ax0 != 0.0 { imm } else { pc_next };
        nsp[JSR] = sp0 - 4.0;
        npc[JSR] = imm;
        wa[JSR] = sp0 - 4.0;
        wv[JSR] = fpm32(pc0 + 1.0);
        wact[JSR] = 1.0;
        let ent_sp = sp0 - 4.0;
        nbp[ENT] = ent_sp;
        nsp[ENT] = au!(16, ent_sp - 4.0 * imm);
        wa[ENT] = sp0 - 4.0;
        wv[ENT] = fpm32(bp0);
        wact[ENT] = 1.0;
        nsp[ADJ] = au!(17, sp0 + 4.0 * imm);
        nbp[LEV] = lev_bp;
        npc[LEV] = lev_pc;
        nsp[LEV] = au!(18, bp0 + 8.0);
        for o in OR..=MOD {
            if (EQ..=GE).contains(&o) || o == ADD || o == SUB {
                continue;
            }
            nsp[o] = sp0 + 4.0;
        }
        let v = fpm32(stk);
        let axm = fpm32(ax0);
        let bw = bitwise_candidates(v, axm);
        nax[OR] = bw.0;
        nax[AND] = bw.1;
        nax[XOR] = bw.2;
        nax[SHL] = shl_candidate(v, ax0);
        nax[SHR] = shr_candidate(v, ax0);
        let dm = divmod_candidates(v, axm);
        nax[DIV] = dm.0;
        nax[MOD] = dm.1;
        nax[MUL] = mul_candidate(v, axm);
        nax[LI] = fpm32(liv);
        wv[SI] = fpm32(ax0);
        if mx {
            // c4_min/mx/machine.py MxFp64VM._step_candidates
            nsp[PSH] = sp0 - 4.0 - 4.0 * imm;
            wa[PSH] = sp0 - 4.0 - 4.0 * imm;
            for o in (14..=29).chain([SI, SC]) {
                nsp[o] = sp0 + 4.0 + 4.0 * imm;
            }
            nsp[LEV] = bp0 + 8.0 + 4.0 * imm;
            let loc = mem.read(bp0 + 4.0 * imm);
            let locm = fpm32(loc);
            nsp[42] = sp0 - 12.0;
            npc[42] = imm;
            wa[42] = sp0 - 12.0;
            wv[42] = fpm32(pc0 + 1.0);
            wact[42] = 1.0;
            nax[43] = locm;
            nax[45] = locm;
            nsp[45] = sp0 - 8.0;
            wa[45] = sp0 - 8.0;
            wv[45] = locm;
            wact[45] = 1.0;
            let lea = fpm32(bp0 + 4.0 * imm);
            nax[62] = lea;
            nsp[62] = sp0 - 8.0;
            wa[62] = sp0 - 8.0;
            wv[62] = lea;
            wact[62] = 1.0;
            let ai = alu_all(ax0, fpm32(imm));
            let al = alu_all(ax0, locm);
            for o in 14..=29usize {
                for (kk, c) in [(46 + o - 14, ai[o - 14]), (66 + o - 14, al[o - 14])] {
                    nax[kk] = c;
                    wa[kk] = sp0 - 8.0;
                    wv[kk] = fpm32(ax0);
                    wact[kk] = 1.0;
                }
            }
        }
        let (mut pc, mut sp, mut bp, mut ax, mut wad, mut wvd, mut wactd) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for k in 0..nops {
            let h = if op == k as i32 { 1.0 } else { 0.0 };
            pc += au!(44, h * npc[k]);
            sp += au!(44, h * nsp[k]);
            bp += au!(44, h * nbp[k]);
            ax += au!(44, h * nax[k]);
            wad += au!(44, h * wa[k]);
            wvd += au!(44, h * wv[k]);
            wactd += h * wact[k];
            au!(45, pc);
            au!(45, sp);
            au!(45, bp);
            au!(45, ax);
            au!(45, wad);
            au!(45, wvd);
        }
        au!(47, wvd);
        let is_halt = op == HALT;
        let alive = !self.halted && in_range;
        self.alive = alive;
        let is_byte = op == SC as i32;
        if alive {
            self.pc = pc;
            self.sp = sp;
            self.bp = bp;
            self.ax = ax;
        }
        let act = wactd * if alive { 1.0 } else { 0.0 };
        if act > 0.5 {
            mem.write(wad, wvd, is_byte);
        }
        self.halted = self.halted || (is_halt && !self.halted) || !in_range;
    }

    /// selected-candidate evaluation (equal to step_all; gated)
    #[inline(always)]
    pub fn step_sel<M: StepMem>(&mut self, prog: &Prog, mem: &mut M) {
        let idx = rhe(self.pc);
        let in_range = idx >= 0.0 && idx < prog.n as f64;
        if self.halted || !in_range {
            self.op = if in_range { prog.ops[idx as usize] } else { -1 };
            self.alive = false;
            self.halted = true;
            return;
        }
        let iu = idx as usize;
        let op = prog.ops[iu];
        let imm = prog.imms[iu];
        self.op = op;
        self.alive = true;
        let (pc, sp, bp, ax) = (self.pc, self.sp, self.bp, self.ax);
        let mut npc = pc + 1.0;
        let mut nsp = sp;
        let mut nbp = bp;
        let mut nax = ax;
        let mx = crate::macros::mx();
        // mx: the imm-generalised PSH / pops / LEV (imm 0 == the base op)
        let xi = if mx { 4.0 * imm } else { 0.0 };
        match op {
            0 => nax = fpm32(bp + 4.0 * imm),
            1 => nax = fpm32(imm),
            2 => npc = imm,
            3 => {
                nsp = sp - 4.0;
                npc = imm;
                mem.write(sp - 4.0, fpm32(pc + 1.0), false);
            }
            4 => npc = if ax == 0.0 { imm } else { pc + 1.0 },
            5 => npc = if ax != 0.0 { imm } else { pc + 1.0 },
            6 => {
                let e = sp - 4.0;
                nbp = e;
                nsp = e - 4.0 * imm;
                mem.write(sp - 4.0, fpm32(bp), false);
            }
            7 => nsp = sp + 4.0 * imm,
            8 => {
                nbp = mem.read(bp);
                npc = mem.read(bp + 4.0);
                nsp = bp + 8.0 + xi;
            }
            9 => nax = fpm32(mem.read(ax)),
            10 => {
                let b = fpm8(mem.read(ax));
                nax = fpm32(if b >= 128.0 { b - 256.0 } else { b });
            }
            11 => {
                nsp = sp + 4.0 + xi;
                let a = mem.read(sp);
                mem.write(a, fpm32(ax), false);
            }
            12 => {
                nsp = sp + 4.0 + xi;
                let a = mem.read(sp);
                mem.write(a, fpm8(ax), true);
            }
            13 => {
                nsp = sp - 4.0 - xi;
                mem.write(sp - 4.0 - xi, fpm32(ax), false);
            }
            14 | 15 | 16 => {
                nsp = sp + 4.0 + xi;
                let bw = bitwise_candidates(fpm32(mem.read(sp)), fpm32(ax));
                nax = if op == 14 { bw.0 } else if op == 16 { bw.1 } else { bw.2 };
            }
            17..=22 => {
                nsp = sp + 4.0 + xi;
                let v = mem.read(sp);
                let b2f = |b: bool| if b { 1.0 } else { 0.0 };
                if op == 17 {
                    nax = b2f(v == ax);
                } else if op == 18 {
                    nax = b2f(v != ax);
                } else {
                    let vs = if v >= 2147483648.0 { v - 4294967296.0 } else { v };
                    let as_ = if ax >= 2147483648.0 { ax - 4294967296.0 } else { ax };
                    nax = match op {
                        19 => b2f(vs < as_),
                        20 => b2f(vs > as_),
                        21 => b2f(vs <= as_),
                        _ => b2f(vs >= as_),
                    };
                }
            }
            23 => {
                nsp = sp + 4.0 + xi;
                nax = shl_candidate(fpm32(mem.read(sp)), ax);
            }
            24 => {
                nsp = sp + 4.0 + xi;
                nax = shr_candidate(fpm32(mem.read(sp)), ax);
            }
            25 => {
                nsp = sp + 4.0 + xi;
                nax = fpm32(mem.read(sp) + ax);
            }
            26 => {
                nsp = sp + 4.0 + xi;
                nax = fpm32(mem.read(sp) - ax);
            }
            27 => {
                nsp = sp + 4.0 + xi;
                nax = mul_candidate(fpm32(mem.read(sp)), fpm32(ax));
            }
            28 | 29 => {
                nsp = sp + 4.0 + xi;
                let dm = divmod_candidates(fpm32(mem.read(sp)), fpm32(ax));
                nax = if op == 28 { dm.0 } else { dm.1 };
            }
            42 if mx => {
                nsp = sp - 12.0;
                npc = imm;
                mem.write(sp - 12.0, fpm32(pc + 1.0), false);
            }
            43 if mx => nax = fpm32(mem.read(bp + 4.0 * imm)),
            45 if mx => {
                nax = fpm32(mem.read(bp + 4.0 * imm));
                nsp = sp - 8.0;
                mem.write(sp - 8.0, nax, false);
            }
            62 if mx => {
                nax = fpm32(bp + 4.0 * imm);
                nsp = sp - 8.0;
                mem.write(sp - 8.0, nax, false);
            }
            46..=61 if mx => {
                mem.write(sp - 8.0, fpm32(ax), false);
                nax = alu_one(op - 32, ax, fpm32(imm));
            }
            66..=81 if mx => {
                let x = fpm32(mem.read(bp + 4.0 * imm));
                mem.write(sp - 8.0, fpm32(ax), false);
                nax = alu_one(op - 52, ax, x);
            }
            _ => {
                let lim = if mx { NUM_OPS_MX as i32 } else { NUM_OPS as i32 };
                if op >= lim || op < 0 {
                    npc = 0.0;
                    nsp = 0.0;
                    nbp = 0.0;
                    nax = 0.0;
                }
            }
        }
        self.pc = npc;
        self.sp = nsp;
        self.bp = nbp;
        self.ax = nax;
        if op == op::HALT {
            self.halted = true;
        }
    }
}
