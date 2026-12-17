//! llmvm-fp32 (16-bit half-limb, float32 only) and llmvm-mixed (the same + fp64 islands for MUL,
//! SHL, SHR, DIV, MOD) steps, ported from hf_release/c4-vm-minflop-fp32 fp32_limb.Fp32LimbFullISAVM
//! and c4_min/mixed_precision/machine.MixedFullISAVM.  *[draft -- AI-written, pending review]*
//!
//! Every value on the fp32 path is an integer below 2^24, so every f32 operation below is exact
//! and its result does not depend on evaluation order.  Exact rewrites (gated by the limb port
//! battery, gates/port_battery_limb.py + port_battery --machine):
//!   * the §593 SwiGLU product (SiLU(S a) + SiLU(-S a)) b / S, S = 4096, a, b integers in [0, 256):
//!     SiLU(S a) = S a exactly (exp(-S a) underflows to 0 for a >= 1), SiLU(-S a) = -0, so the
//!     product is a*b exactly; it is computed as a*b;
//!   * the per-half bitwise cell peels W = 32 bits of a value < 2^16: bits 16..31 are 0 and
//!     contribute exactly 0; only bits 0..15 are evaluated;
//!   * the one-hot commit sum_k onehot_k * cand_k is the selected candidate (every candidate is
//!     finite; the one-hot is exactly {0, 1}).
//! Registers stay u32 values outside this function (the lane's f64 fields hold them exactly).

use crate::fp64::{mul_candidate, shr_candidate, udivmod_candidates, Lane, Prog, StepMem, NUM_OPS};

const H: f32 = 65536.0;

/// LLMVM_MACHINE=fp64 (default) | fp32 | mixed (read once)
pub fn machine() -> u8 {
    static F: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("LLMVM_MACHINE").as_deref() {
        Ok("fp32") => 1,
        Ok("mixed") => 2,
        _ => 0,
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hv {
    pub hi: f32,
    pub lo: f32,
}
#[inline(always)]
fn fold16(x: f32) -> f32 {
    x - H * (x / H).floor()
}
#[inline(always)]
pub fn split(v: u32) -> Hv {
    Hv { hi: (v >> 16) as f32, lo: (v & 0xffff) as f32 }
}
#[inline(always)]
pub fn join(h: Hv) -> f64 {
    h.hi as f64 * 65536.0 + h.lo as f64
}
#[inline(always)]
fn add32(a: Hv, b: Hv) -> Hv {
    let lo = a.lo + b.lo;
    let carry = (lo / H).floor();
    let lo = lo - carry * H;
    let hi = fold16(a.hi + b.hi + carry);
    Hv { hi, lo }
}
#[inline(always)]
fn sub32(a: Hv, b: Hv) -> Hv {
    let lo = a.lo - b.lo;
    let borrow = if lo < 0.0 { 1.0f32 } else { 0.0 };
    let lo = lo + borrow * H;
    let hi = fold16(a.hi - b.hi - borrow);
    Hv { hi, lo }
}
#[inline(always)]
fn k(v: u32) -> Hv {
    split(v)
}
#[inline(always)]
fn mask32(a: Hv) -> Hv {
    Hv { hi: fold16(a.hi), lo: fold16(a.lo) }
}
#[inline(always)]
fn mask8(a: Hv) -> Hv {
    Hv { hi: 0.0, lo: a.lo - 256.0 * (a.lo / 256.0).floor() }
}
#[inline(always)]
fn ge_u(a: Hv, b: Hv) -> bool {
    a.hi > b.hi || (a.hi == b.hi && a.lo >= b.lo)
}
#[inline(always)]
fn ge_s(a: Hv, b: Hv) -> bool {
    let an = a.hi >= 32768.0;
    let bn = b.hi >= 32768.0;
    if an != bn {
        !an
    } else {
        ge_u(a, b)
    }
}
#[inline(always)]
fn peel(x: f32, kk: u32) -> f32 {
    let f = (x / (1u32 << kk) as f32).floor();
    f - 2.0 * (f / 2.0).floor()
}
/// BitSerialBitwise on one half (c1, c2, c3) = OR (1,1,-1), AND (0,0,1), XOR (1,1,-2)
#[inline(always)]
fn bitwise16(a: f32, b: f32, c: (f32, f32, f32)) -> f32 {
    let (a, b) = (fold16(a), fold16(b));
    let mut r = 0.0f32;
    for kk in 0..16u32 {
        let ak = peel(a, kk);
        let bk = peel(b, kk);
        let rk = c.0 * ak + c.1 * bk + c.2 * (ak * bk);
        r += rk * (1u32 << kk) as f32;
    }
    r
}
#[inline(always)]
fn pow2_halves(n: f32) -> Hv {
    let e = if n > 31.0 { 31.0 } else { n };
    let mut p = 2.0f32.powi(e as i32);
    if n >= 32.0 {
        p = 0.0;
    }
    Hv { hi: fold16((p / H).floor()), lo: fold16(p) }
}
#[inline(always)]
fn bytes_of(a: Hv) -> [f32; 4] {
    let lo = fold16(a.lo);
    let hi = fold16(a.hi);
    [lo - 256.0 * (lo / 256.0).floor(), (lo / 256.0).floor(), hi - 256.0 * (hi / 256.0).floor(), (hi / 256.0).floor()]
}
/// the radix-256 limb schoolbook (limbs.limb_mul_from_limbs), low 32 bits as halves
fn mul_halves(a: Hv, b: Hv) -> Hv {
    let al = bytes_of(a);
    let bl = bytes_of(b);
    let mut cols = [0.0f32; 8];
    for i in 0..4 {
        for j in 0..4 {
            cols[i + j] += al[i] * bl[j];
        }
    }
    let mut out = [0.0f32; 8];
    let mut carry = 0.0f32;
    for p in 0..8 {
        let v = cols[p] + carry;
        carry = (v / 256.0).floor();
        out[p] = v - 256.0 * carry;
    }
    mask32(Hv { hi: out[2] + 256.0 * out[3], lo: out[0] + 256.0 * out[1] })
}
#[inline(always)]
fn shl1_or_bit(a: Hv, bit: f32) -> Hv {
    let lo2 = a.lo * 2.0 + bit;
    let carry = (lo2 / H).floor();
    let lo = lo2 - carry * H;
    let hi2 = a.hi * 2.0 + carry;
    let hi = hi2 - (hi2 / H).floor() * H;
    Hv { hi, lo }
}
/// unsigned 32-round restoring long division on halves -> (q, r); d == 0 -> (0, 0)
fn divmod_halves(v: Hv, d: Hv) -> (Hv, Hv) {
    let v = Hv { hi: fold16(v.hi), lo: fold16(v.lo) };
    let mut q = Hv { hi: 0.0, lo: 0.0 };
    let mut r = Hv { hi: 0.0, lo: 0.0 };
    for i in (0..32u32).rev() {
        let (src, kk) = if i >= 16 { (v.hi, i - 16) } else { (v.lo, i) };
        let f = (src / (1u32 << kk) as f32).floor();
        let bit = f - 2.0 * (f / 2.0).floor();
        r = shl1_or_bit(r, bit);
        q = shl1_or_bit(q, 0.0);
        if ge_u(r, d) {
            // limbs._sub_halves (only used when r >= d): no fold on hi
            let lo = r.lo - d.lo;
            let borrow = if lo < 0.0 { 1.0f32 } else { 0.0 };
            r = Hv { hi: r.hi - d.hi - borrow, lo: lo + borrow * H };
            q.lo += 1.0;
        }
    }
    if d.hi == 0.0 && d.lo == 0.0 {
        q = Hv { hi: 0.0, lo: 0.0 };
        r = Hv { hi: 0.0, lo: 0.0 };
    }
    (mask32(q), mask32(r))
}
fn shr_halves(v: Hv, n: f32) -> Hv {
    let v = Hv { hi: fold16(v.hi), lo: fold16(v.lo) };
    let neg = v.hi >= 32768.0;
    let z = Hv { hi: 0.0, lo: 0.0 };
    let nv = sub32(z, v);
    let mag = if neg { nv } else { v };
    let d = pow2_halves(n);
    let (q, _) = divmod_halves(mag, d);
    let dm1 = sub32(d, k(1));
    let adj = add32(mag, dm1);
    let (qn, _) = divmod_halves(adj, d);
    let negq = sub32(z, qn);
    let mut out = if neg { negq } else { q };
    if n >= 32.0 && neg {
        out = k(0xffff_ffff);
    }
    mask32(out)
}
#[inline(always)]
fn hv_of(x: f64) -> Hv {
    // a register / memory word of the limb machine: always a u32 value here
    split(crate::fp64::u32i(crate::fp64::rhe(x)) as u32)
}

impl Lane {
    /// one step of the llmvm-fp32 (mixed = false) or llmvm-mixed (mixed = true) machine
    pub fn step_limb<M: StepMem>(&mut self, prog: &Prog, mem: &mut M, mixed: bool) {
        let idx = crate::fp64::rhe(self.pc);
        let in_range = idx >= 0.0 && idx < prog.n as f64;
        if self.halted || !in_range {
            self.op = if in_range { prog.ops[idx as usize] } else { -1 };
            self.alive = false;
            self.halted = true;
            return;
        }
        let iu = idx as usize;
        let op = prog.ops[iu];
        let imm = split(prog.imms[iu] as u32);
        self.op = op;
        self.alive = true;
        let pc = hv_of(self.pc);
        let sp = hv_of(self.sp);
        let bp = hv_of(self.bp);
        let ax = hv_of(self.ax);
        let pc_next = add32(pc, k(1));
        let (mut npc, mut nsp, mut nbp, mut nax) = (pc_next, sp, bp, ax);
        let sp_m4 = sub32(sp, k(4));
        let sp_p4 = add32(sp, k(4));
        let axm = mask32(ax);
        let four = |x: Hv| {
            let t = add32(x, x);
            add32(t, t)
        };
        let rd = |mem: &mut M, a: Hv| hv_of(mem.read(join(a)));
        let mut write: Option<(Hv, Hv, bool)> = None;
        match op {
            0 => nax = mask32(add32(bp, four(imm))),
            1 => nax = mask32(imm),
            2 => npc = imm,
            3 => {
                nsp = sp_m4;
                npc = imm;
                write = Some((sp_m4, mask32(pc_next), false));
            }
            4 => npc = if ax.hi == 0.0 && ax.lo == 0.0 { imm } else { pc_next },
            5 => npc = if !(ax.hi == 0.0 && ax.lo == 0.0) { imm } else { pc_next },
            6 => {
                nbp = sp_m4;
                nsp = sub32(sp_m4, four(imm));
                write = Some((sp_m4, mask32(bp), false));
            }
            7 => nsp = add32(sp, four(imm)),
            8 => {
                nbp = rd(mem, bp);
                npc = rd(mem, add32(bp, k(4)));
                nsp = add32(bp, k(8));
            }
            9 => nax = mask32(rd(mem, ax)),
            10 => {
                let b = mask8(rd(mem, ax));
                let neg = b.lo >= 128.0;
                let bn = sub32(b, k(256));
                nax = mask32(if neg { bn } else { b });
            }
            11 | 12 => {
                nsp = sp_p4;
                let a = rd(mem, sp);
                write = Some((a, if op == 11 { mask32(ax) } else { mask8(ax) }, op == 12));
            }
            13 => {
                nsp = sp_m4;
                write = Some((sp_m4, axm, false));
            }
            14..=29 => {
                nsp = sp_p4;
                let v = mask32(rd(mem, sp));
                nax = match op {
                    14 => Hv { hi: bitwise16(v.hi, axm.hi, (1.0, 1.0, -1.0)), lo: bitwise16(v.lo, axm.lo, (1.0, 1.0, -1.0)) },
                    15 => Hv { hi: bitwise16(v.hi, axm.hi, (1.0, 1.0, -2.0)), lo: bitwise16(v.lo, axm.lo, (1.0, 1.0, -2.0)) },
                    16 => Hv { hi: bitwise16(v.hi, axm.hi, (0.0, 0.0, 1.0)), lo: bitwise16(v.lo, axm.lo, (0.0, 0.0, 1.0)) },
                    17..=22 => {
                        let eq = v.hi == axm.hi && v.lo == axm.lo;
                        let ge = ge_s(v, axm);
                        let r = match op {
                            17 => eq,
                            18 => !eq,
                            19 => !ge,
                            20 => ge && !eq,
                            21 => !ge || eq,
                            _ => ge,
                        };
                        Hv { hi: 0.0, lo: if r { 1.0 } else { 0.0 } }
                    }
                    23 | 24 => {
                        let n = if axm.hi > 0.0 { 63.0 } else { fold16(axm.lo).min(63.0) };
                        if mixed {
                            // SHL = the MUL island on (v, 2^n); SHR = the fp64 shift cell (count n)
                            if op == 23 {
                                hv_of(mul_candidate(join(v), join(pow2_halves(n))))
                            } else {
                                hv_of(shr_candidate(join(v), n as f64))
                            }
                        } else if op == 23 {
                            mul_halves(v, pow2_halves(n))
                        } else {
                            shr_halves(v, n)
                        }
                    }
                    25 => mask32(add32(v, axm)),
                    26 => mask32(sub32(v, axm)),
                    27 => {
                        if mixed {
                            hv_of(mul_candidate(join(v), join(axm)))
                        } else {
                            mul_halves(v, axm)
                        }
                    }
                    _ => {
                        if mixed {
                            let (q, r) = udivmod_candidates(join(v), join(axm));
                            hv_of(if op == 28 { q } else { r })
                        } else {
                            let (q, r) = divmod_halves(v, axm);
                            if op == 28 {
                                q
                            } else {
                                r
                            }
                        }
                    }
                };
            }
            _ => {
                if op >= NUM_OPS as i32 || op < 0 {
                    let z = Hv { hi: 0.0, lo: 0.0 };
                    npc = z;
                    nsp = z;
                    nbp = z;
                    nax = z;
                }
            }
        }
        if let Some((a, v, b)) = write {
            mem.write(join(a), join(v), b);
        }
        self.pc = join(npc);
        self.sp = join(nsp);
        self.bp = join(nbp);
        self.ax = join(nax);
        if op == crate::fp64::op::HALT {
            self.halted = true;
        }
    }
}
