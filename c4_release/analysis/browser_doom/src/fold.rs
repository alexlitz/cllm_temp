// fold.rs -- RENDER SUPERINSTRUCTIONS for the browser/WASM c4 VM.
//
// A byte-exact port of the native c4draft `loopfuse.rs` render superinstructions
// into the wasm32 VM core (vm.rs).  These recognize the tight per-pixel inner
// loops the E1M1 3D renderer spends most of its cycles in and execute the whole
// loop as ONE native Rust loop instead of dispatching each c4 op:
//
//   * BLIT     (I_FinishUpdate)  : the 64000-pixel framebuffer hex-emit.  With
//                                  host-present we DON'T emit hex at all -- we copy
//                                  the finished framebuffer straight to a buffer
//                                  the JS reads (memory->canvas), skipping the
//                                  ~3.71M emit cycles AND the 128000 putchar bytes.
//   * COPY     (V_DrawPatch)     : the menu/status-bar patch column copy.
//   * DRAWCOL  (R_DrawColumn)    : a texture-mapped WALL column fill (3D).
//   * DRAWSPANF(R_DrawSpan)      : a texture-mapped FLOOR/CEILING span fill (3D).
//   * VPCLEAR  (_vp_clear)       : the visplane top[]/bottom[] double-fill.
//
// BYTE-EXACTNESS: each macro replays the loop's exact per-iteration memory effect
// (same LC/SC byte reads/writes, same signed wrap) and leaves AX/SP/BP + the
// loop-carried frame locals EXACTLY where the interpreted loop would, then sets PC
// to the loop's fall-through exit.  Detection is by the compiled OPCODE SIGNATURE
// (structural, not a hardcoded PC); if the compiler ever changes codegen the
// signature won't match and we fall back to the per-op path -- never wrong.
//
// This is the c4-VM's 32-bit VALUE mode (W32): STRIDE=8 stack slots, 4-byte
// values.  The fold reads/writes VALUE words via ldw/stw with w.val == 4.

use crate::vm::{
    Vm, ADD, AND, BNZ, BZ, IMM, JMP, LC, LE, LEA, LI, LT, MUL, PSH, SC, SI, STRIDE, SUB,
};
use alloc::vec;
use alloc::vec::Vec;

// ---- macro descriptors (one per recognized loop head) ----------------------
#[derive(Clone, Copy)]
pub struct BlitLoop {
    pub exit: usize,
    pub i_off: u32,
    pub n_off: u32,
    pub scr_off: u32,
    pub hex_off: u32,
}
#[derive(Clone, Copy)]
pub struct CopyLoop {
    pub exit: usize,
    pub count_off: u32,
    pub dest_off: u32,
    pub source_off: u32,
}
#[derive(Clone, Copy)]
pub struct DrawColLoop {
    pub exit: usize,
    pub count_off: u32,
    pub dest_off: u32,
    // dc_source / dc_colormap are GLOBAL `char*` vars in the compiled Doom
    // (loaded `IMM addr; LI`), NOT frame locals -- so these are the ABSOLUTE
    // addresses of the global pointer slots (the macro loads the current ptr
    // value with ld(mem, *_addr), exactly like the interpreted LI).
    pub src_addr: u32,
    pub cmap_addr: u32,
    pub frac_off: u32,
    pub fracstep_off: u32,
}
#[derive(Clone, Copy)]
pub struct DrawSpanLoop {
    pub exit: usize,
    pub count_off: u32,
    pub dest_off: u32,
    // ds_source / ds_colormap: GLOBAL char* (see DrawColLoop) -> absolute addrs.
    pub src_addr: u32,
    pub cmap_addr: u32,
    pub xfrac_off: u32,
    pub yfrac_off: u32,
    pub xstep_addr: u32,
    pub ystep_addr: u32,
}
#[derive(Clone, Copy)]
pub struct VpClearLoop {
    pub exit: usize,
    pub i_off: u32,
    pub tb_off: u32,
    pub hi1: u32,
    pub hi2: u32,
}

#[derive(Clone, Copy)]
pub enum Macro {
    Blit(BlitLoop),
    Copy(CopyLoop),
    DrawCol(DrawColLoop),
    DrawSpanF(DrawSpanLoop),
    VpClear(VpClearLoop),
}

/// The head-indexed macro table.  On wasm there is no std HashMap, so we use a
/// dense index array `slot[idx]` (one-time O(n_code) build): 0 = not a macro
/// head (dispatch normally), else `macros[slot-1]` is the macro to run.  The
/// per-instruction probe is thus a single 4-byte read of a compact array (the
/// full `Macro` enum is ~40 bytes; keeping the dense array narrow keeps the hot
/// dispatch loop cache-friendly -- recognized heads are extremely sparse).
pub struct LoopFuse {
    pub slot: Vec<u32>,
    pub macros: Vec<Macro>,
    pub n_blit: usize,
    pub n_copy: usize,
    pub n_drawcol: usize,
    pub n_drawspanf: usize,
    pub n_vpclear: usize,
}

// mask bits selecting which macro families are active (all on by default).
pub const M_VPCLEAR: u32 = 1;
pub const M_BLIT: u32 = 2;
pub const M_DRAWCOL: u32 = 4;
pub const M_DRAWSPANF: u32 = 8;
pub const M_COPY: u32 = 16;
pub const M_ALL: u32 = M_VPCLEAR | M_BLIT | M_DRAWCOL | M_DRAWSPANF | M_COPY;
// The DEFAULT (production) fold set is the BYTE-EXACT subset.  ALL five families
// are now byte-exact on the E1M1 image and default-ON.  The DRAWCOL/DRAWSPANF
// 3D-render folds were previously OFF because their matcher mis-recovered the
// dc_source/dc_colormap (ds_source/ds_colormap) pointers: those are GLOBAL
// `char*` vars in the compiled Doom (loaded `IMM addr; LI`), NOT frame locals,
// so the old LEA;LI back-scan grabbed the wrong nearby local (frac/dest/spot)
// and read texels from garbage -> a constant fill (254 walls / 0 floors) that
// diverged on frame 0.  The matcher now captures the two `IMM addr; LI` global
// loads (colormap OUTER, source INNER) and the macro loads the ptr FROM the
// global slot, and rejects the multi-store siblings (R_DrawColumnLow /
// R_DrawSpanLow, which write 2 px/iter) via `sc == 1`.  Verified byte-exact:
// 26/26 E1M1 frames == the per-op render == c4vm32.py, incl. the turn/fire seq.
pub const M_BYTE_EXACT: u32 = M_VPCLEAR | M_BLIT | M_COPY | M_DRAWCOL | M_DRAWSPANF;

impl LoopFuse {
    pub fn build(vm: &Vm) -> LoopFuse {
        Self::build_masked(vm, M_ALL)
    }

    /// Build the fold table but only enable the macro families in `mask`.  The
    /// matchers still run in the SAME priority order (so the classification of a
    /// head is stable); a head whose family is masked off is left as None (the
    /// per-op path handles it).  Used for byte-exact bisection + A/B measurement.
    pub fn build_masked(vm: &Vm, mask: u32) -> LoopFuse {
        let n = vm.n_code;
        let mut slot: Vec<u32> = vec![0u32; n];
        let mut macros: Vec<Macro> = Vec::new();
        let (mut nb, mut nc, mut ndc, mut nds, mut nvp) = (0, 0, 0, 0, 0);
        let push = |slot: &mut Vec<u32>, macros: &mut Vec<Macro>, h: usize, m: Macro| {
            macros.push(m);
            slot[h] = macros.len() as u32; // 1-based; 0 == none
        };
        for h in 0..n {
            if let Some(vc) = match_vpclear_loop(vm, h) {
                if mask & M_VPCLEAR != 0 {
                    push(&mut slot, &mut macros, h, Macro::VpClear(vc));
                    nvp += 1;
                }
            } else if let Some(b) = match_blit_loop(vm, h) {
                if mask & M_BLIT != 0 {
                    push(&mut slot, &mut macros, h, Macro::Blit(b));
                    nb += 1;
                }
            } else if let Some(dc) = match_drawcol_loop(vm, h) {
                if mask & M_DRAWCOL != 0 {
                    push(&mut slot, &mut macros, h, Macro::DrawCol(dc));
                    ndc += 1;
                }
            } else if let Some(ds) = match_drawspanf_loop(vm, h) {
                if mask & M_DRAWSPANF != 0 {
                    push(&mut slot, &mut macros, h, Macro::DrawSpanF(ds));
                    nds += 1;
                }
            } else if let Some(c) = match_copy_loop(vm, h) {
                if mask & M_COPY != 0 {
                    push(&mut slot, &mut macros, h, Macro::Copy(c));
                    nc += 1;
                }
            }
        }
        LoopFuse {
            slot,
            macros,
            n_blit: nb,
            n_copy: nc,
            n_drawcol: ndc,
            n_drawspanf: nds,
            n_vpclear: nvp,
        }
    }
}

// ===========================================================================
// signature matchers (byte-for-byte the native c4draft loopfuse.rs matchers).
// ===========================================================================

fn match_blit_loop(vm: &Vm, h: usize) -> Option<BlitLoop> {
    let o = vm.ops;
    let m = vm.imms;
    let n = vm.n_code;
    if h + 7 >= n {
        return None;
    }
    if !(o[h] == LEA
        && o[h + 1] == LI
        && o[h + 2] == PSH
        && o[h + 3] == LEA
        && o[h + 4] == LI
        && o[h + 5] == LT
        && o[h + 6] == BZ)
    {
        return None;
    }
    let i_off = m[h] as i32 as u32;
    let n_off = m[h + 3] as i32 as u32;
    let exit = m[h + 6] as usize;
    let mut j = h + 7;
    let mut puts = 0;
    let mut scr_off = None;
    let mut hex_off = None;
    while j < n && j < h + 80 {
        match o[j] {
            crate::vm::PUTCHAR => puts += 1,
            LEA => {
                if o.get(j + 1) == Some(&LI) && o.get(j + 2) == Some(&PSH) {
                    if scr_off.is_none() {
                        scr_off = Some(m[j] as i32 as u32);
                    } else if hex_off.is_none() {
                        hex_off = Some(m[j] as i32 as u32);
                    }
                }
            }
            JMP if m[j] as usize == h => {
                if puts == 2 && scr_off.is_some() && hex_off.is_some() {
                    return Some(BlitLoop {
                        exit,
                        i_off,
                        n_off,
                        scr_off: scr_off.unwrap(),
                        hex_off: hex_off.unwrap(),
                    });
                }
                return None;
            }
            _ => {}
        }
        j += 1;
    }
    None
}

fn match_copy_loop(vm: &Vm, h: usize) -> Option<CopyLoop> {
    let o = vm.ops;
    let m = vm.imms;
    let n = vm.n_code;
    if h + 6 >= n {
        return None;
    }
    if !(o[h] == LEA
        && o[h + 1] == LI
        && o[h + 2] == PSH
        && o[h + 3] == IMM
        && m[h + 3] == 0
        && o[h + 4] == crate::vm::GT
        && o[h + 5] == BZ)
    {
        return None;
    }
    let count_off = m[h] as i32 as u32;
    let exit = m[h + 5] as usize;
    let mut j = h + 6;
    let mut has_lc_sc = false;
    let mut dest_off = None;
    let mut source_off = None;
    while j < n && j < h + 80 {
        if o[j] == LC && j + 1 < n && o[j + 1] == SC {
            has_lc_sc = true;
        }
        if o[j] == IMM && m[j] == 320 && j >= 3 && o[j - 3] == LEA {
            dest_off = Some(m[j - 3] as i32 as u32);
        }
        if o[j] == IMM && m[j] == 1 && j >= 3 && o[j - 3] == LEA && j + 1 < n && o[j + 1] == ADD {
            if source_off.is_none() {
                source_off = Some(m[j - 3] as i32 as u32);
            }
        }
        if o[j] == JMP && m[j] as usize == h {
            if has_lc_sc && dest_off.is_some() && source_off.is_some() {
                return Some(CopyLoop {
                    exit,
                    count_off,
                    dest_off: dest_off.unwrap(),
                    source_off: source_off.unwrap(),
                });
            }
            return None;
        }
        j += 1;
    }
    None
}

fn match_drawcol_loop(vm: &Vm, h: usize) -> Option<DrawColLoop> {
    let o = vm.ops;
    let m = vm.imms;
    let n = vm.n_code;
    if h + 3 >= n {
        return None;
    }
    if !(o[h] == LEA && o[h + 1] == LI && o[h + 2] == BNZ) {
        return None;
    }
    let mut jmp_idx = None;
    for j in (h + 3)..n.min(h + 160) {
        if o[j] == JMP && m[j] as usize == h {
            jmp_idx = Some(j);
            break;
        }
    }
    let jmp = jmp_idx?;
    let (lo, hi) = (h, jmp);
    let count_off = {
        let mut co = None;
        for j in (h + 3)..hi {
            if o[j] == LEA
                && j + 5 < n
                && o[j + 1] == PSH
                && o[j + 2] == LI
                && o[j + 3] == PSH
                && o[j + 4] == IMM
                && m[j + 4] == 1
                && o[j + 5] == SUB
            {
                co = Some(m[j] as i32 as u32);
                break;
            }
        }
        co?
    };
    let mut has_stride320 = false;
    let mut texmask_j = None;
    let mut lc = 0;
    let mut sc = 0;
    for j in lo..hi {
        if o[j] == IMM && m[j] == 320 && j + 1 < n && o[j + 1] == ADD {
            has_stride320 = true;
        }
        if o[j] == IMM && m[j] == 127 && j + 1 < n && o[j + 1] == AND && texmask_j.is_none() {
            texmask_j = Some(j);
        }
        if o[j] == LC {
            lc += 1;
        }
        if o[j] == SC {
            sc += 1;
        }
    }
    // R_DrawColumn writes ONE pixel per iter (exactly 1 SC).  R_DrawColumnLow
    // (the low-detail sibling, `*dest2 = *dest = ...`) has TWO consecutive SC
    // and a DIFFERENT loop-carried set -- the macro would double-write; REJECT
    // it (and any other multi-store variant) so the fold only stands in for the
    // genuine R_DrawColumn shape.
    if !(has_stride320 && texmask_j.is_some() && lc >= 2 && sc == 1) {
        return None;
    }
    let mut dest_off = None;
    let mut frac_off = None;
    let mut fracstep_off = None;
    for j in lo..hi {
        if o[j] == IMM && m[j] == 320 && j >= 3 && o[j - 3] == LEA {
            dest_off = Some(m[j - 3] as i32 as u32);
        }
        if o[j] == IMM && m[j] == 16 && j >= 3 && o[j - 3] == LEA && o[j - 2] == LI {
            frac_off = Some(m[j - 3] as i32 as u32);
        }
    }
    for j in lo..hi {
        if o[j] == LEA && j + 3 < n && o[j + 1] == LI && o[j + 2] == ADD && o[j + 3] == SI {
            fracstep_off = Some(m[j] as i32 as u32);
        }
    }
    // dc_source / dc_colormap are GLOBAL char* vars: the C expr
    //   *dest = dc_colormap[dc_source[(frac>>16)&127] & 255];
    // compiles to  IMM <cmap_addr>;LI;PSH  IMM <src_addr>;LI;PSH  <index...>
    // i.e. the two globals are loaded `IMM addr; LI` (colormap OUTER first, then
    // source INNER) right before the index subexpression.  Back-scan from the
    // texmask `IMM 127;AND` for the two `IMM addr; LI` global loads: the FIRST
    // (nearest) is dc_source, the SECOND (further back) is dc_colormap.
    let (mut cmap_addr, mut src_addr) = (None, None);
    if let Some(tj) = texmask_j {
        let mut globals: Vec<u32> = Vec::new();
        let mut j = tj;
        while j >= lo + 1 {
            j -= 1;
            if o[j] == IMM && j + 1 < n && o[j + 1] == LI {
                globals.push(m[j] as u32);
            }
            if globals.len() >= 2 {
                break;
            }
        }
        if globals.len() >= 2 {
            src_addr = Some(globals[0]); // inner (nearest): dc_source
            cmap_addr = Some(globals[1]); // outer (further): dc_colormap
        }
    }
    let exit = m[{
        let mut bz = hi;
        for j in (h + 3)..hi {
            if o[j] == BZ {
                bz = j;
                break;
            }
        }
        bz
    }] as usize;
    Some(DrawColLoop {
        exit,
        count_off,
        dest_off: dest_off?,
        src_addr: src_addr?,
        cmap_addr: cmap_addr?,
        frac_off: frac_off?,
        fracstep_off: fracstep_off?,
    })
}

fn match_drawspanf_loop(vm: &Vm, h: usize) -> Option<DrawSpanLoop> {
    let o = vm.ops;
    let m = vm.imms;
    let n = vm.n_code;
    if h + 3 >= n {
        return None;
    }
    if !(o[h] == LEA && o[h + 1] == LI && o[h + 2] == BNZ) {
        return None;
    }
    let mut jmp_idx = None;
    for j in (h + 3)..n.min(h + 200) {
        if o[j] == JMP && m[j] as usize == h {
            jmp_idx = Some(j);
            break;
        }
    }
    let jmp = jmp_idx?;
    let (lo, hi) = (h, jmp);
    let count_off = {
        let mut co = None;
        for j in (h + 3)..hi {
            if o[j] == LEA
                && j + 5 < n
                && o[j + 1] == PSH
                && o[j + 2] == LI
                && o[j + 3] == PSH
                && o[j + 4] == IMM
                && m[j + 4] == 1
                && o[j + 5] == SUB
            {
                co = Some(m[j] as i32 as u32);
                break;
            }
        }
        co?
    };
    let mut has_mul64 = false;
    let mut has_umask63 = false;
    let mut has_stride320 = false;
    let mut lc = 0;
    let mut sc = 0;
    for j in lo..hi {
        if o[j] == IMM && m[j] == 64 && j + 1 < n && o[j + 1] == MUL {
            has_mul64 = true;
        }
        if o[j] == IMM && m[j] == 63 && j + 1 < n && o[j + 1] == AND {
            has_umask63 = true;
        }
        if o[j] == IMM && m[j] == 320 {
            has_stride320 = true;
        }
        if o[j] == LC {
            lc += 1;
        }
        if o[j] == SC {
            sc += 1;
        }
    }
    // R_DrawSpan writes ONE pixel per iter (exactly 1 SC).  R_DrawSpanLow
    // (`*dest++ = ...; *dest++ = ...;`, spanfunc=125) has TWO SC per iter and
    // would be mis-executed as a single-write by this macro; REJECT it so the
    // fold only stands in for the genuine high-detail R_DrawSpan shape.
    if !(has_mul64 && has_umask63 && !has_stride320 && lc >= 2 && sc == 1) {
        return None;
    }
    let nearest_lea_before = |mut k: usize| -> Option<u32> {
        while k > lo {
            k -= 1;
            if o[k] == LEA {
                return Some(m[k] as i32 as u32);
            }
            if o[k] == SI || o[k] == SC || o[k] == JMP || o[k] == BZ || o[k] == BNZ {
                return None;
            }
        }
        None
    };
    let body_start = {
        let mut bz = h + 3;
        for j in (h + 3)..hi {
            if o[j] == BZ {
                bz = j + 1;
                break;
            }
        }
        bz
    };
    let mut xfrac_off = None;
    let mut yfrac_off = None;
    let mut dest_off = None;
    for j in body_start..hi {
        if o[j] == IMM && m[j] == 16 && j + 1 < n && o[j + 1] == crate::vm::SHR {
            if xfrac_off.is_none() {
                xfrac_off = nearest_lea_before(j);
            }
        }
        if o[j] == IMM && m[j] == 6 && j + 2 < n && o[j + 1] == SUB && o[j + 2] == crate::vm::SHR {
            yfrac_off = nearest_lea_before(j);
        }
        if o[j] == IMM && m[j] == 1 && j + 1 < n && o[j + 1] == ADD {
            if dest_off.is_none() {
                dest_off = nearest_lea_before(j);
            }
        }
    }
    // ds_source / ds_colormap are GLOBAL char* vars (same as R_DrawColumn):
    //   *dest++ = ds_colormap[ds_source[spot] & 255];
    // compiles to  IMM <cmap_addr>;LI;PSH  IMM <src_addr>;LI;PSH  <spot...>;LC ...
    // Back-scan from the FIRST body LC (the ds_source[spot] read) for the two
    // `IMM addr; LI` global loads: nearest = ds_source, further = ds_colormap.
    let (mut src_addr, mut cmap_addr) = (None, None);
    for j in body_start..hi {
        if o[j] == LC {
            let mut globals: Vec<u32> = Vec::new();
            let mut k = j;
            while k > lo {
                k -= 1;
                if o[k] == IMM && k + 1 < n && o[k + 1] == LI {
                    globals.push(m[k] as u32);
                }
                if globals.len() >= 2 {
                    break;
                }
            }
            if globals.len() >= 2 {
                src_addr = Some(globals[0]); // inner (nearest): ds_source
                cmap_addr = Some(globals[1]); // outer (further): ds_colormap
            }
            break;
        }
    }
    let (mut xstep_addr, mut ystep_addr) = (None, None);
    for j in lo..hi {
        if o[j] == IMM && j + 3 < n && o[j + 1] == LI && o[j + 2] == ADD && o[j + 3] == SI {
            if xstep_addr.is_none() {
                xstep_addr = Some(m[j] as u32);
            } else if ystep_addr.is_none() {
                ystep_addr = Some(m[j] as u32);
            }
        }
    }
    let exit = {
        let mut bz = hi;
        for j in (h + 3)..hi {
            if o[j] == BZ {
                bz = m[j] as usize;
                break;
            }
        }
        bz
    };
    Some(DrawSpanLoop {
        exit,
        count_off,
        dest_off: dest_off?,
        src_addr: src_addr?,
        cmap_addr: cmap_addr?,
        xfrac_off: xfrac_off?,
        yfrac_off: yfrac_off?,
        xstep_addr: xstep_addr?,
        ystep_addr: ystep_addr?,
    })
}

fn match_vpclear_loop(vm: &Vm, h: usize) -> Option<VpClearLoop> {
    let o = vm.ops;
    let m = vm.imms;
    let n = vm.n_code;
    if h + 6 >= n {
        return None;
    }
    if !(o[h] == LEA
        && o[h + 1] == LI
        && o[h + 2] == PSH
        && o[h + 3] == IMM
        && m[h + 3] == 320
        && o[h + 4] == LE
        && o[h + 5] == BZ)
    {
        return None;
    }
    let i_off = m[h] as i32 as u32;
    let h2 = m[h + 5] as usize;
    let mut jmp1 = None;
    let mut has255 = false;
    let mut tb_off = None;
    let mut has_mul8 = false;
    let mut j = h + 6;
    while j < n && j < h + 64 {
        if o[j] == IMM && m[j] == 255 && j + 1 < n && o[j + 1] == SI {
            has255 = true;
        }
        if o[j] == IMM && m[j] == 8 && j + 1 < n && o[j + 1] == MUL {
            has_mul8 = true;
        }
        if o[j] == LEA
            && j + 1 < n
            && o[j + 1] == LI
            && (m[j] as i32 as u32) != i_off
            && tb_off.is_none()
        {
            tb_off = Some(m[j] as i32 as u32);
        }
        if o[j] == JMP && m[j] as usize == h {
            jmp1 = Some(j);
            break;
        }
        j += 1;
    }
    jmp1?;
    if !(has255 && has_mul8) || tb_off.is_none() {
        return None;
    }
    if h2 + 8 >= n {
        return None;
    }
    if !(o[h2] == LEA
        && (m[h2] as i32 as u32) == i_off
        && o[h2 + 1] == LI
        && o[h2 + 2] == PSH
        && o[h2 + 3] == IMM
        && m[h2 + 3] == 322
        && o[h2 + 4] == PSH
        && o[h2 + 5] == IMM
        && m[h2 + 5] == 2
        && o[h2 + 6] == MUL
        && o[h2 + 7] == LT
        && o[h2 + 8] == BZ)
    {
        return None;
    }
    let exit = m[h2 + 8] as usize;
    let mut has0 = false;
    let mut jmp2 = None;
    let mut k = h2 + 9;
    while k < n && k < h2 + 64 {
        if o[k] == IMM && m[k] == 0 && k + 1 < n && o[k + 1] == SI {
            has0 = true;
        }
        if o[k] == JMP && m[k] as usize == h2 {
            jmp2 = Some(k);
            break;
        }
        k += 1;
    }
    jmp2?;
    if !has0 {
        return None;
    }
    Some(VpClearLoop {
        exit,
        i_off,
        tb_off: tb_off.unwrap(),
        hi1: 320,
        hi2: 644,
    })
}

// ===========================================================================
// Execute one recognized macro at code idx `pc>>3`.  Returns the new
// (ax, pc); mutates VM memory + (for the blit) either the host stdout or
// `presented`.  `host_present` offloads the framebuffer emit (memory->canvas)
// with ZERO putchar bytes.  Every effect is byte-identical to the interpreted
// loop.  Generic over the Host so the non-host-present blit can emit hex.
// ===========================================================================
impl<'a> Vm<'a> {
    /// The macro dispatch, called by run_fold at each recognized head.  Returns
    /// the new (ax, pc) after standing in for the whole loop.  Uses the W32
    /// VALUE-word ld/st (fold is only wired for the 32-bit E1M1 image).
    #[inline]
    pub fn exec_macro<H: crate::vm::Host>(
        &mut self,
        mac: &Macro,
        ax: u32,
        bp: u32,
        host_present: bool,
        presented: &mut Vec<u8>,
        host: &mut H,
    ) -> (u32, u32) {
        // W32 4-byte VALUE word helpers (STRIDE-8 stack, 4-byte value).
        let ld = |mem: &[u8], a: u32| -> u32 {
            let a = a as usize;
            u32::from_le_bytes([mem[a], mem[a + 1], mem[a + 2], mem[a + 3]])
        };
        match mac {
            Macro::VpClear(vc) => {
                let tb = ld(self.mem, bp.wrapping_add(vc.tb_off));
                let mut i: u32 = 0;
                while i <= vc.hi1 {
                    let a = tb.wrapping_add(i.wrapping_mul(STRIDE as u32)) as usize;
                    self.mem[a..a + 4].copy_from_slice(&255u32.to_le_bytes());
                    i = i.wrapping_add(1);
                }
                while i < vc.hi2 {
                    let a = tb.wrapping_add(i.wrapping_mul(STRIDE as u32)) as usize;
                    self.mem[a..a + 4].copy_from_slice(&0u32.to_le_bytes());
                    i = i.wrapping_add(1);
                }
                let a = bp.wrapping_add(vc.i_off) as usize;
                self.mem[a..a + 4].copy_from_slice(&i.to_le_bytes());
                (0, (vc.exit as u32).wrapping_mul(8))
            }
            Macro::Blit(b) => {
                let i0 = ld(self.mem, bp.wrapping_add(b.i_off));
                let nn = ld(self.mem, bp.wrapping_add(b.n_off));
                let scr = ld(self.mem, bp.wrapping_add(b.scr_off));
                let hexb = ld(self.mem, bp.wrapping_add(b.hex_off));
                let i0s = i0 as i32;
                let nns = nn as i32;
                let mut new_ax = ax;
                if i0s < nns {
                    let base = scr as usize;
                    if host_present {
                        // memory->canvas present: copy the finished framebuffer,
                        // emit NO hex.  `presented` IS exactly what the hex loop
                        // would have dumped (decoded).
                        let span = (nns - i0s) as usize;
                        presented.clear();
                        presented.extend_from_slice(
                            &self.mem[base + i0s as usize..base + i0s as usize + span],
                        );
                    } else {
                        let hexd: [u8; 16] = {
                            let mut a = [0u8; 16];
                            for (k, slot) in a.iter_mut().enumerate() {
                                *slot = self.mem[(hexb as usize) + k];
                            }
                            a
                        };
                        for i in i0s..nns {
                            let byte = self.mem[base + i as usize];
                            host.putchar(hexd[((byte >> 4) & 15) as usize]);
                            host.putchar(hexd[(byte & 15) as usize]);
                        }
                    }
                    let a = bp.wrapping_add(b.i_off) as usize;
                    self.mem[a..a + 4].copy_from_slice(&nn.to_le_bytes());
                    new_ax = nn;
                }
                (new_ax, (b.exit as u32).wrapping_mul(8))
            }
            Macro::Copy(c) => {
                let cnt = ld(self.mem, bp.wrapping_add(c.count_off)) as i32;
                let mut new_ax = ax;
                if cnt > 0 {
                    let mut src = ld(self.mem, bp.wrapping_add(c.source_off));
                    let mut dst = ld(self.mem, bp.wrapping_add(c.dest_off));
                    for _ in 0..cnt {
                        let v = self.mem[src as usize];
                        self.mem[dst as usize] = v;
                        src = src.wrapping_add(1);
                        dst = dst.wrapping_add(320);
                    }
                    let a = bp.wrapping_add(c.source_off) as usize;
                    self.mem[a..a + 4].copy_from_slice(&src.to_le_bytes());
                    let a = bp.wrapping_add(c.dest_off) as usize;
                    self.mem[a..a + 4].copy_from_slice(&dst.to_le_bytes());
                    let a = bp.wrapping_add(c.count_off) as usize;
                    self.mem[a..a + 4].copy_from_slice(&0u32.to_le_bytes());
                    new_ax = 0;
                }
                (new_ax, (c.exit as u32).wrapping_mul(8))
            }
            Macro::DrawCol(dc) => {
                let cnt = ld(self.mem, bp.wrapping_add(dc.count_off)) as i32;
                let mut new_ax = ax;
                if cnt >= 0 {
                    let mut dst = ld(self.mem, bp.wrapping_add(dc.dest_off));
                    // dc_source / dc_colormap are GLOBALS: load the current ptr
                    // value FROM the global slot (== the interpreted `IMM addr;LI`).
                    let src = ld(self.mem, dc.src_addr);
                    let cmap = ld(self.mem, dc.cmap_addr);
                    let mut frac = ld(self.mem, bp.wrapping_add(dc.frac_off));
                    let fstep = ld(self.mem, bp.wrapping_add(dc.fracstep_off));
                    let iters = (cnt as i64 + 1) as u64;
                    for _ in 0..iters {
                        let texidx = ((frac >> 16) & 127) as usize;
                        let texel = self.mem[(src as usize).wrapping_add(texidx)];
                        let pix = self.mem[(cmap as usize).wrapping_add(texel as usize)];
                        self.mem[dst as usize] = pix;
                        dst = dst.wrapping_add(320);
                        frac = frac.wrapping_add(fstep);
                    }
                    let a = bp.wrapping_add(dc.dest_off) as usize;
                    self.mem[a..a + 4].copy_from_slice(&dst.to_le_bytes());
                    let a = bp.wrapping_add(dc.frac_off) as usize;
                    self.mem[a..a + 4].copy_from_slice(&frac.to_le_bytes());
                    let a = bp.wrapping_add(dc.count_off) as usize;
                    self.mem[a..a + 4].copy_from_slice(&((-1i32) as u32).to_le_bytes());
                    new_ax = 0;
                }
                (new_ax, (dc.exit as u32).wrapping_mul(8))
            }
            Macro::DrawSpanF(ds) => {
                let cnt = ld(self.mem, bp.wrapping_add(ds.count_off)) as i32;
                let mut new_ax = ax;
                if cnt >= 0 {
                    let mut dst = ld(self.mem, bp.wrapping_add(ds.dest_off));
                    // ds_source / ds_colormap are GLOBALS (see DrawCol).
                    let src = ld(self.mem, ds.src_addr);
                    let cmap = ld(self.mem, ds.cmap_addr);
                    let mut xfrac = ld(self.mem, bp.wrapping_add(ds.xfrac_off));
                    let mut yfrac = ld(self.mem, bp.wrapping_add(ds.yfrac_off));
                    let xstep = ld(self.mem, ds.xstep_addr);
                    let ystep = ld(self.mem, ds.ystep_addr);
                    let iters = (cnt as i64 + 1) as u64;
                    for _ in 0..iters {
                        let spot = (((yfrac >> 10) & 4032) + ((xfrac >> 16) & 63)) as usize;
                        let texel = self.mem[(src as usize).wrapping_add(spot)];
                        let pix = self.mem[(cmap as usize).wrapping_add(texel as usize)];
                        self.mem[dst as usize] = pix;
                        dst = dst.wrapping_add(1);
                        xfrac = xfrac.wrapping_add(xstep);
                        yfrac = yfrac.wrapping_add(ystep);
                    }
                    let a = bp.wrapping_add(ds.dest_off) as usize;
                    self.mem[a..a + 4].copy_from_slice(&dst.to_le_bytes());
                    let a = bp.wrapping_add(ds.xfrac_off) as usize;
                    self.mem[a..a + 4].copy_from_slice(&xfrac.to_le_bytes());
                    let a = bp.wrapping_add(ds.yfrac_off) as usize;
                    self.mem[a..a + 4].copy_from_slice(&yfrac.to_le_bytes());
                    let a = bp.wrapping_add(ds.count_off) as usize;
                    self.mem[a..a + 4].copy_from_slice(&((-1i32) as u32).to_le_bytes());
                    new_ax = 0;
                }
                (new_ax, (ds.exit as u32).wrapping_mul(8))
            }
        }
    }
}
