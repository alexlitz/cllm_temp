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

pub const NUM_OPS: usize = 40;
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

/// LLMVM_FAST_CELLS=1 (default ON; =0 selects the literal fmod transcription): `fmod(y, 2^k)`
/// on an integral 0 <= y < 2^53 is computed as y - 2^k * floor(y * 2^-k).  Every operation
/// in that formula is exact for such y (scaling by a power of two, floor of a double, an
/// integer product and difference below 2^53), so it equals fmod exactly; the same rewrite
/// as the CUDA step (DOOM_GPU_VERIFIER.md §3.2).  Gated by the port battery.
pub fn fast_cells() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("LLMVM_FAST_CELLS").map(|v| v != "0").unwrap_or(true))
}
#[inline(always)]
fn fmod_p2(y: f64, m: f64, inv_m: f64, fast: bool) -> f64 {
    if fast {
        y - m * (y * inv_m).floor()
    } else {
        y % m
    }
}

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
    x - T32 * (x / T32).floor()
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
    let m = u32i(rhe(b) - 1.0);
    let fast = fast_cells();
    let mut mx = f64::NEG_INFINITY;
    let mut logv = [0.0f64; 8];
    for j in 0..8 {
        let d = fmod_p2((m / POW16[j]).floor(), 16.0, 1.0 / 16.0, fast);
        let lv = if d > 0.0 { (POW16[j] * d).ln() } else { -1e30 };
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
        s += (logv[j] - mx).exp();
    }
    e0 / (e0 + s)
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
    let qf = a * recip;
    let mut q = rhe(qf);
    q = rhe(q);
    let ai = rhe(a);
    let bi = rhe(b);
    let mut qi = rhe(q);
    let hi = qi * bi;
    if hi > ai {
        q -= 1.0;
    }
    if hi + bi <= ai {
        q += 1.0;
    }
    qi = rhe(q);
    let mut r = ai - qi * bi;
    if b == 0.0 {
        q = 0.0;
        r = ai;
    }
    r = u32i(r);
    if b == 0.0 {
        q = 0.0;
        r = 0.0;
    }
    (fpm32(q), fpm32(r))
}

/// fp64_whole.mul_direct_halves
pub fn mul_candidate(v: f64, d: f64) -> f64 {
    let ai = u32i(rhe(fpm32(v)));
    let bi = u32i(rhe(fpm32(d)));
    let f = fast_cells();
    const I16: f64 = 1.0 / 65536.0;
    let al = fmod_p2(ai, 65536.0, I16, f);
    let ah = fmod_p2((ai / 65536.0).floor(), 65536.0, I16, f);
    let bl = fmod_p2(bi, 65536.0, I16, f);
    let bh = fmod_p2((bi / 65536.0).floor(), 65536.0, I16, f);
    let pll = al * bl;
    let plh = al * bh;
    let phl = ah * bl;
    let low = pll + (plh + phl) * 65536.0;
    fpm32(u32i(rhe(low)))
}

/// Fp64WholeFullISAVM._bitwise_candidates (C4_OPT_MUL_LEAN): -> (OR, AND, XOR)
pub fn bitwise_candidates(v: f64, d: f64) -> (f64, f64, f64) {
    let ai = u32i(rhe(fpm32(v)));
    let bi = u32i(rhe(fpm32(d)));
    const S: f64 = 1.0e6;
    // silu(S*bit) for bit in {0,1}: the same expression evaluated once per value
    let s0 = silu(S * 0.0);
    let s1 = silu(S * 1.0);
    let mut sor = 0.0f64;
    let mut sand = 0.0f64;
    let mut sxor = 0.0f64;
    let f = fast_cells();
    for i in 0..32 {
        let ab = fmod_p2((ai / POW2[i]).floor(), 2.0, 0.5, f);
        let bb = fmod_p2((bi / POW2[i]).floor(), 2.0, 0.5, f);
        let prod = ((if ab == 1.0 { s1 } else { s0 }) * bb) / S;
        sor += ((1.0 * ab + 1.0 * bb) + -1.0 * prod) * POW2[i];
        sand += ((0.0 * ab + 0.0 * bb) + 1.0 * prod) * POW2[i];
        sxor += ((1.0 * ab + 1.0 * bb) + -2.0 * prod) * POW2[i];
    }
    (fpm32(sor), fpm32(sand), fpm32(sxor))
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
    fpm32(v * pow2c(n))
}
#[inline(always)]
pub fn shr_candidate(v: f64, n: f64) -> f64 {
    let vs = if v >= 2147483648.0 { v - 4294967296.0 } else { v };
    fpm32((vs / pow2c(n)).floor())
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
        let idx = rhe(self.pc);
        let in_range = idx >= 0.0 && idx < n;
        let safe = if idx < 0.0 { 0.0 } else if idx > n - 1.0 { n - 1.0 } else { idx };
        let su = safe as usize;
        let opv = prog.ops[su];
        let imm = prog.imms[su];
        let op = opv;
        self.op = if in_range { op } else { -1 };
        let (pc0, sp0, bp0, ax0) = (self.pc, self.sp, self.bp, self.ax);
        let pc_next = pc0 + 1.0;
        let stk = mem.read(sp0);
        let liv = mem.read(ax0);
        let lev_bp = mem.read(bp0);
        let lev_pc = mem.read(bp0 + 4.0);
        let mut npc = [pc_next; NUM_OPS];
        let mut nsp = [sp0; NUM_OPS];
        let mut nbp = [bp0; NUM_OPS];
        let mut nax = [ax0; NUM_OPS];
        let mut wa = [0.0f64; NUM_OPS];
        let mut wv = [0.0f64; NUM_OPS];
        let mut wact = [0.0f64; NUM_OPS];
        use op::*;
        nax[IMM] = fpm32(imm);
        nax[0] = fpm32(bp0 + 4.0 * imm);
        nsp[PSH] = sp0 - 4.0;
        wa[PSH] = sp0 - 4.0;
        wv[PSH] = fpm32(ax0);
        wact[PSH] = 1.0;
        nax[LI] = fpm8(liv);
        let lcb = fpm8(liv);
        nax[LC] = fpm32(if lcb >= 128.0 { lcb - 256.0 } else { lcb });
        for o in [SI, SC] {
            nsp[o] = sp0 + 4.0;
            wa[o] = stk;
            wv[o] = fpm8(ax0);
            wact[o] = 1.0;
        }
        nsp[ADD] = sp0 + 4.0;
        nsp[SUB] = sp0 + 4.0;
        nax[ADD] = fpm32(stk + ax0);
        nax[SUB] = fpm32(stk - ax0);
        for o in EQ..=GE {
            nsp[o] = sp0 + 4.0;
        }
        let sign = 2147483648.0;
        let vs = if stk >= sign { stk - 2.0 * sign } else { stk };
        let axs = if ax0 >= sign { ax0 - 2.0 * sign } else { ax0 };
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
        nsp[ENT] = ent_sp - 4.0 * imm;
        wa[ENT] = sp0 - 4.0;
        wv[ENT] = fpm32(bp0);
        wact[ENT] = 1.0;
        nsp[ADJ] = sp0 + 4.0 * imm;
        nbp[LEV] = lev_bp;
        npc[LEV] = lev_pc;
        nsp[LEV] = bp0 + 8.0;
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
        let (mut pc, mut sp, mut bp, mut ax, mut wad, mut wvd, mut wactd) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for k in 0..NUM_OPS {
            let h = if op == k as i32 { 1.0 } else { 0.0 };
            pc += h * npc[k];
            sp += h * nsp[k];
            bp += h * nbp[k];
            ax += h * nax[k];
            wad += h * wa[k];
            wvd += h * wv[k];
            wactd += h * wact[k];
        }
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
                nsp = bp + 8.0;
            }
            9 => nax = fpm32(mem.read(ax)),
            10 => {
                let b = fpm8(mem.read(ax));
                nax = fpm32(if b >= 128.0 { b - 256.0 } else { b });
            }
            11 => {
                nsp = sp + 4.0;
                let a = mem.read(sp);
                mem.write(a, fpm32(ax), false);
            }
            12 => {
                nsp = sp + 4.0;
                let a = mem.read(sp);
                mem.write(a, fpm8(ax), true);
            }
            13 => {
                nsp = sp - 4.0;
                mem.write(sp - 4.0, fpm32(ax), false);
            }
            14 | 15 | 16 => {
                nsp = sp + 4.0;
                let bw = bitwise_candidates(fpm32(mem.read(sp)), fpm32(ax));
                nax = if op == 14 { bw.0 } else if op == 16 { bw.1 } else { bw.2 };
            }
            17..=22 => {
                nsp = sp + 4.0;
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
                nsp = sp + 4.0;
                nax = shl_candidate(fpm32(mem.read(sp)), ax);
            }
            24 => {
                nsp = sp + 4.0;
                nax = shr_candidate(fpm32(mem.read(sp)), ax);
            }
            25 => {
                nsp = sp + 4.0;
                nax = fpm32(mem.read(sp) + ax);
            }
            26 => {
                nsp = sp + 4.0;
                nax = fpm32(mem.read(sp) - ax);
            }
            27 => {
                nsp = sp + 4.0;
                nax = mul_candidate(fpm32(mem.read(sp)), fpm32(ax));
            }
            28 | 29 => {
                nsp = sp + 4.0;
                let dm = divmod_candidates(fpm32(mem.read(sp)), fpm32(ax));
                nax = if op == 28 { dm.0 } else { dm.1 };
            }
            _ => {
                if op >= NUM_OPS as i32 || op < 0 {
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
