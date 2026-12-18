// interp.rs -- the dispatch loops (included into main.rs).
//
// Three surfaces over ONE set of semantics:
//   run          : fastest raw execution (superinstruction-fused).
//   run_capture  : run + per-step DELTA frame into a contiguous buffer.
//   run_trace    : run + text op/PC/SP/BP/AX trace (exactness gate; slow).
//
// The semantics are a line-for-line port of c4vm32.C4VM32.run.  Every arithmetic
// op wraps at 32 bits via Rust u32 wrapping; signed ops cast `as i32`.  PC counts
// in 8-byte instruction units (idx = pc>>3).
//
// The loop indexes self.mem / the code arrays directly (no long-lived borrow),
// so calling self.syscall(...) mid-loop is legal.  The hot 4-byte loads/stores
// use get_unchecked: every address the bytecode produces is in-bounds by
// construction (same arena as c4vm32.py, MEM_SIZE), and the exactness gate
// proves no OOB access occurs on the real workloads.

#[inline(always)]
fn is_syscall(op: u8) -> bool {
    matches!(
        op,
        OPEN | READ | CLOS | PRTF | LSEEK | FSTAT | PUTCHAR | GETCHAR
    )
}

// ---------------------------------------------------------------------------
// CAPTURE BUFFER  --  one fixed-width DELTA record per executed step, appended
// into a single pre-allocated contiguous Vec<u8> (no per-step heap alloc, no
// formatting).  GPU/host-decode-friendly: fixed 16-byte stride, little-endian.
//
//   record layout (16 bytes):
//     [0]      op          u8   opcode executed this step
//     [1]      flags       u8   bit0 mem-store; bit1 store-was-byte(SC);
//                               bit2 ax-changed; bit3 pc-branched
//     [2..4]   _pad        u16
//     [4..8]   ax          u32  AX after the step
//     [8..12]  pc          u32  PC after the step (>>3 = next code idx)
//     [12..16] store_addr  u32  addr of the memory store this step (0 if none)
//
// The verifier checks the DELTA the transformer emits: the new AX/PC register
// tokens and the (addr) of the KV memory-store this step.  Fixed stride means a
// host/GPU decoder does buf[i*16 .. i*16+16] with zero parsing.
// ---------------------------------------------------------------------------
const CAP_REC: usize = 16;
const FL_STORE: u8 = 1;
const FL_BYTE: u8 = 2;
const FL_AXCHG: u8 = 4;
const FL_BRANCH: u8 = 8;

struct CaptureBuf {
    buf: Vec<u8>,
    count: u64,
}
impl CaptureBuf {
    fn new(cap_records: usize) -> CaptureBuf {
        CaptureBuf {
            buf: Vec::with_capacity(cap_records * CAP_REC),
            count: 0,
        }
    }
    #[inline(always)]
    fn push(&mut self, op: u8, flags: u8, ax: u32, pc: u32, store_addr: u32) {
        let mut rec = [0u8; CAP_REC];
        rec[0] = op;
        rec[1] = flags;
        rec[4..8].copy_from_slice(&ax.to_le_bytes());
        rec[8..12].copy_from_slice(&pc.to_le_bytes());
        rec[12..16].copy_from_slice(&store_addr.to_le_bytes());
        self.buf.extend_from_slice(&rec);
        self.count += 1;
    }
}


// ---- doom_fidelity: optional uninitialised-stack-read detector (FID_UNINIT=1, use --no-fuse) ----
pub static mut UNINIT_ON: bool = false;
pub static mut SHADOW: Vec<u8> = Vec::new();
pub static mut STACK_LO: u32 = 0;
pub static mut STACK_HI: u32 = 0;
pub static mut CUR_PC: u32 = 0;
pub static mut CUR_BP: u32 = 0;
pub static mut REPORTED: Vec<u32> = Vec::new();
pub static mut JT_TARGET: i64 = -1;
pub static mut JT: Option<std::collections::HashMap<u32, (u64, u64)>> = None;
pub static mut COV_ON: bool = false;
pub static mut COV: Vec<u8> = Vec::new();
pub static mut RING_ON: bool = false;
pub static mut RING: Vec<(u32, u32, u32, u32)> = Vec::new();
pub static mut RING_POS: usize = 0;
#[inline(always)]
pub unsafe fn sh_mark(addr: u32, n: u32, v: u8) {
    if !UNINIT_ON { return; }
    let s = &mut *std::ptr::addr_of_mut!(SHADOW);
    for i in 0..n { let a = addr.wrapping_add(i) as usize; if a < s.len() { s[a] = v; } }
}
#[inline(always)]
pub unsafe fn sh_check(addr: u32, n: u32) {
    if !UNINIT_ON { return; }
    if addr < STACK_LO || addr >= STACK_HI { return; }
    let s = &*std::ptr::addr_of!(SHADOW);
    for i in 0..n {
        let a = addr.wrapping_add(i) as usize;
        if a < s.len() && s[a] == 0 {
            let pc = CUR_PC;
            let r = &mut *std::ptr::addr_of_mut!(REPORTED);
            if !r.contains(&pc) {
                r.push(pc);
                eprintln!("UNINIT pc_idx={} addr={:#x} bp_off={}", (pc >> 3).wrapping_sub(1), addr, addr.wrapping_sub(CUR_BP) as i32);
            }
            return;
        }
    }
}

impl Vm {
    // ---- hot inline 4-byte mem access (unchecked; addresses are in-arena) ----
    #[inline(always)]
    unsafe fn ld4(&self, addr: u32) -> u32 {
        // refvm: bounds-checked (the reference must not read outside the arena silently)
        if addr as usize + 4 > self.mem.len() {
            oob("load", addr, self.mem.len());
        }
        sh_check(addr, 4);
        let p = self.mem.as_ptr().add(addr as usize) as *const [u8; 4];
        u32::from_le_bytes(*p)
    }
    #[inline(always)]
    unsafe fn st4(&mut self, addr: u32, val: u32) {
        if addr as usize + 4 > self.mem.len() {
            oob("store", addr, self.mem.len());
        }
        sh_mark(addr, 4, 1);
        let p = self.mem.as_mut_ptr().add(addr as usize) as *mut [u8; 4];
        *p = val.to_le_bytes();
    }

    // =====================================================================
    // fuse: build the superinstruction-decoded stream.  A fused slot i stands
    // in for code[i] and code[i+1]; slot i+1 keeps its original op but pc skips
    // it (the superinstruction advances pc by 16).  We NEVER fuse across a
    // branch TARGET (a jump into the middle of a pair must run the original
    // single op), so target-headed slots stay un-fused.
    // =====================================================================
    fn fuse(&self) -> (Vec<u8>, Vec<i64>) {
        let n = self.n_code;
        let mut fops = self.ops.clone();
        let mut fimms = self.imms.clone();

        let mut is_target = vec![false; n + 1];
        if n > 0 {
            is_target[0] = true;
        }
        for i in 0..n {
            match self.ops[i] {
                JMP | JSR | BZ | BNZ => {
                    let t = self.imms[i] as usize;
                    if t < n {
                        is_target[t] = true;
                    }
                }
                _ => {}
            }
        }

        let mut i = 0usize;
        while i + 1 < n {
            if is_target[i + 1] {
                i += 1;
                continue;
            }
            let a = self.ops[i];
            let b = self.ops[i + 1];
            let fused = match (a, b) {
                (PSH, IMM) => Some((SI_PSH_IMM, self.imms[i + 1])),
                (LEA, LI) => Some((SI_LEA_LI, self.imms[i])),
                (LI, PSH) => Some((SI_LI_PSH, 0i64)),
                (PSH, LEA) => Some((SI_PSH_LEA, self.imms[i + 1])),
                (ADD, LI) => Some((SI_ADD_LI, 0i64)),
                (IMM, PSH) => Some((SI_IMM_PSH, self.imms[i])),
                _ => None,
            };
            match fused {
                Some((sop, simm)) => {
                    fops[i] = sop;
                    fimms[i] = simm;
                    i += 2;
                }
                None => i += 1,
            }
        }
        (fops, fimms)
    }

    // =====================================================================
    // RAW RUN -- fastest path.  Dense match on u8 -> LLVM jump table; hot ops
    // first; superinstructions fold the doom-mix hot pairs.
    // =====================================================================
    fn run(&mut self, max_cycles: u64) {
        let (fops, fimms) = self.fuse();
        self.exec(&fops, &fimms, max_cycles);
    }

    // Baseline (no superinstructions) -- for measuring the fusion speedup.  Runs
    // the same `exec` over the UNFUSED stream; byte-identical result.
    fn run_nofuse(&mut self, max_cycles: u64) {
        let ops = self.ops.clone();
        let imms = self.imms.clone();
        self.exec(&ops, &imms, max_cycles);
    }

    #[inline(never)]
    fn exec(&mut self, fops: &[u8], fimms: &[i64], max_cycles: u64) {
        let n = self.n_code;
        let mut ax = self.ax;
        let mut sp = self.sp;
        let mut bp = self.bp;
        let mut pc = self.pc;
        let mut cycle = self.cycle;
        let mut iters = self.iters;

        while cycle < max_cycles {
            let idx = (pc >> 3) as usize;
            if idx >= n {
                unsafe { if RING_ON {
                    let r = &*std::ptr::addr_of!(RING); let m = r.len();
                    for k in 0..m { let (p, s, b, a) = r[(RING_POS + k) % m]; eprintln!("RING pc_idx={} sp={:#x} bp={:#x} ax={:#x}", (p >> 3).wrapping_sub(1), s, b, a); }
                } }
                break;
            }
            let op = unsafe { *fops.get_unchecked(idx) };
            let imm = unsafe { *fimms.get_unchecked(idx) };
            pc = pc.wrapping_add(8);
            unsafe { if UNINIT_ON { CUR_PC = pc; CUR_BP = bp; }
                if COV_ON { let c = &mut *std::ptr::addr_of_mut!(COV); let i = ((pc >> 3) as usize).wrapping_sub(1); if i < c.len() { c[i] = 1; } }
                if RING_ON { let r = &mut *std::ptr::addr_of_mut!(RING); let n = r.len(); r[RING_POS % n] = (pc, sp, bp, ax); RING_POS += 1; } }
            cycle += 1;
            iters += 1;

            unsafe {
                match op {
                    LI => {
                        ax = self.ld4(ax);
                    }
                    LEA => ax = bp.wrapping_add(imm as u32),
                    IMM => ax = imm as u32,
                    PSH => {
                        sp = sp.wrapping_sub(STRIDE);
                        self.st4(sp, ax);
                    }
                    ADD => {
                        ax = self.ld4(sp).wrapping_add(ax);
                        sp = sp.wrapping_add(STRIDE);
                    }
                    // ---- superinstructions ----
                    SI_PSH_IMM => {
                        sp = sp.wrapping_sub(STRIDE);
                        self.st4(sp, ax);
                        ax = imm as u32;
                        pc = pc.wrapping_add(8);
                        cycle += 1;
                    }
                    SI_LEA_LI => {
                        ax = self.ld4(bp.wrapping_add(imm as u32));
                        pc = pc.wrapping_add(8);
                        cycle += 1;
                    }
                    SI_LI_PSH => {
                        ax = self.ld4(ax);
                        sp = sp.wrapping_sub(STRIDE);
                        self.st4(sp, ax);
                        pc = pc.wrapping_add(8);
                        cycle += 1;
                    }
                    SI_PSH_LEA => {
                        sp = sp.wrapping_sub(STRIDE);
                        self.st4(sp, ax);
                        ax = bp.wrapping_add(imm as u32);
                        pc = pc.wrapping_add(8);
                        cycle += 1;
                    }
                    SI_ADD_LI => {
                        let addr = self.ld4(sp).wrapping_add(ax);
                        ax = self.ld4(addr);
                        sp = sp.wrapping_add(STRIDE);
                        pc = pc.wrapping_add(8);
                        cycle += 1;
                    }
                    SI_IMM_PSH => {
                        ax = imm as u32;
                        sp = sp.wrapping_sub(STRIDE);
                        self.st4(sp, ax);
                        pc = pc.wrapping_add(8);
                        cycle += 1;
                    }
                    // ---- remaining ----
                    SUB => {
                        ax = self.ld4(sp).wrapping_sub(ax);
                        sp = sp.wrapping_add(STRIDE);
                    }
                    SI => {
                        let dst = self.ld4(sp);
                        self.st4(dst, ax);
                        sp = sp.wrapping_add(STRIDE);
                    }
                    LC => {
                        sh_check(ax, 1);
                        let b = *self.mem.get_unchecked(ax as usize);
                        ax = b as i8 as i32 as u32;
                    }
                    SC => {
                        let dst = self.ld4(sp);
                        sh_mark(dst, 1, 1);
                        *self.mem.get_unchecked_mut(dst as usize) = (ax & 0xFF) as u8;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    JMP => pc = (imm as u32).wrapping_mul(8),
                    BZ => {
                        if ax == 0 {
                            pc = (imm as u32).wrapping_mul(8);
                        }
                    }
                    BNZ => {
                        if ax != 0 {
                            pc = (imm as u32).wrapping_mul(8);
                        }
                    }
                    JSR => {
                        if JT_TARGET >= 0 && imm == JT_TARGET {
                            let a = self.ld4(sp) as u64;
                            let m = (*std::ptr::addr_of_mut!(JT)).get_or_insert_with(Default::default);
                            let e = m.entry((pc >> 3).wrapping_sub(1)).or_insert((0, 0)); e.0 += 1; e.1 += a;
                        }
                        sp = sp.wrapping_sub(STRIDE);
                        self.st4(sp, pc);
                        pc = (imm as u32).wrapping_mul(8);
                    }
                    ENT => {
                        sp = sp.wrapping_sub(STRIDE);
                        self.st4(sp, bp);
                        bp = sp;
                        sp = sp.wrapping_sub(imm as u32);
                        sh_mark(sp, imm as u32, 0);
                    }
                    ADJ => sp = sp.wrapping_add(imm as u32),
                    LEV => {
                        sp = bp;
                        bp = self.ld4(sp);
                        sp = sp.wrapping_add(STRIDE);
                        pc = self.ld4(sp);
                        sp = sp.wrapping_add(STRIDE);
                    }
                    MUL => {
                        let x = self.ld4(sp) as i32;
                        ax = x.wrapping_mul(ax as i32) as u32;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    EQ => {
                        ax = (self.ld4(sp) == ax) as u32;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    NE => {
                        ax = (self.ld4(sp) != ax) as u32;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    LT => {
                        ax = ((self.ld4(sp) as i32) < ax as i32) as u32;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    GT => {
                        ax = ((self.ld4(sp) as i32) > ax as i32) as u32;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    LE => {
                        ax = ((self.ld4(sp) as i32) <= ax as i32) as u32;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    GE => {
                        ax = ((self.ld4(sp) as i32) >= ax as i32) as u32;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    AND => {
                        ax = self.ld4(sp) & ax;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    OR => {
                        ax = self.ld4(sp) | ax;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    XOR => {
                        ax = self.ld4(sp) ^ ax;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    SHL => {
                        ax = self.ld4(sp).wrapping_shl(ax & 31);
                        sp = sp.wrapping_add(STRIDE);
                    }
                    SHR => {
                        let x = self.ld4(sp) as i32;
                        ax = (x >> (ax & 31)) as u32;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    DIV => {
                        let x = self.ld4(sp) as i32;
                        let y = ax as i32;
                        ax = if y != 0 { x.wrapping_div(y) as u32 } else { 0 };
                        sp = sp.wrapping_add(STRIDE);
                    }
                    MOD => {
                        let x = self.ld4(sp) as i32;
                        let y = ax as i32;
                        ax = if y != 0 { x.wrapping_rem(y) as u32 } else { 0 };
                        sp = sp.wrapping_add(STRIDE);
                    }
                    EXIT | MALC => {
                        self.halted = true;
                        self.exit_code = ax as i32;
                        break;
                    }
                    NOP => {}
                    _ if is_syscall(op) => {
                        // commit, do the syscall, reload.
                        self.ax = ax;
                        self.sp = sp;
                        self.bp = bp;
                        self.pc = pc;
                        self.cycle = cycle;
                        let ac = self.argc_at[idx];
                        self.syscall(op, ac);
                        ax = self.ax;
                        sp = self.sp;
                        bp = self.bp;
                        pc = self.pc;
                    }
                    _ => panic!("unknown op {} at idx {}", op, idx),
                }
            }
        }
        self.ax = ax;
        self.sp = sp;
        self.bp = bp;
        self.pc = pc;
        self.cycle = cycle;
        self.iters = iters;
    }

    // =====================================================================
    // CAPTURE RUN -- executes the UNFUSED stream (one code slot per step, so the
    // per-step frame count == the c4vm32.py cycle count exactly) and emits one
    // DELTA record per step.  Uses checked ld/st via the same helpers so it is
    // byte-identical; the capture cost we measure is the record write, not fusion.
    // =====================================================================
    fn run_capture(&mut self, max_cycles: u64, cap: &mut CaptureBuf) {
        let n = self.n_code;
        let ops = self.ops.clone();
        let imms = self.imms.clone();
        let mut ax = self.ax;
        let mut sp = self.sp;
        let mut bp = self.bp;
        let mut pc = self.pc;
        let mut cycle = self.cycle;

        while cycle < max_cycles {
            let idx = (pc >> 3) as usize;
            if idx >= n {
                break;
            }
            let op = unsafe { *ops.get_unchecked(idx) };
            let imm = unsafe { *imms.get_unchecked(idx) };
            let ax_before = ax;
            let pc_before = pc.wrapping_add(8);
            pc = pc.wrapping_add(8);
            cycle += 1;
            let mut flags = 0u8;
            let mut store_addr = 0u32;

            unsafe {
                match op {
                    LI => ax = self.ld4(ax),
                    LEA => ax = bp.wrapping_add(imm as u32),
                    IMM => ax = imm as u32,
                    PSH => {
                        sp = sp.wrapping_sub(STRIDE);
                        self.st4(sp, ax);
                        flags |= FL_STORE;
                        store_addr = sp;
                    }
                    ADD => {
                        ax = self.ld4(sp).wrapping_add(ax);
                        sp = sp.wrapping_add(STRIDE);
                    }
                    SUB => {
                        ax = self.ld4(sp).wrapping_sub(ax);
                        sp = sp.wrapping_add(STRIDE);
                    }
                    SI => {
                        let dst = self.ld4(sp);
                        self.st4(dst, ax);
                        sp = sp.wrapping_add(STRIDE);
                        flags |= FL_STORE;
                        store_addr = dst;
                    }
                    LC => {
                        let b = *self.mem.get_unchecked(ax as usize);
                        ax = b as i8 as i32 as u32;
                    }
                    SC => {
                        let dst = self.ld4(sp);
                        *self.mem.get_unchecked_mut(dst as usize) = (ax & 0xFF) as u8;
                        sp = sp.wrapping_add(STRIDE);
                        flags |= FL_STORE | FL_BYTE;
                        store_addr = dst;
                    }
                    JMP => {
                        pc = (imm as u32).wrapping_mul(8);
                        flags |= FL_BRANCH;
                    }
                    BZ => {
                        if ax == 0 {
                            pc = (imm as u32).wrapping_mul(8);
                            flags |= FL_BRANCH;
                        }
                    }
                    BNZ => {
                        if ax != 0 {
                            pc = (imm as u32).wrapping_mul(8);
                            flags |= FL_BRANCH;
                        }
                    }
                    JSR => {
                        sp = sp.wrapping_sub(STRIDE);
                        self.st4(sp, pc);
                        pc = (imm as u32).wrapping_mul(8);
                        flags |= FL_STORE | FL_BRANCH;
                        store_addr = sp;
                    }
                    ENT => {
                        sp = sp.wrapping_sub(STRIDE);
                        self.st4(sp, bp);
                        bp = sp;
                        sp = sp.wrapping_sub(imm as u32);
                        flags |= FL_STORE;
                        store_addr = bp;
                    }
                    ADJ => sp = sp.wrapping_add(imm as u32),
                    LEV => {
                        sp = bp;
                        bp = self.ld4(sp);
                        sp = sp.wrapping_add(STRIDE);
                        pc = self.ld4(sp);
                        sp = sp.wrapping_add(STRIDE);
                        flags |= FL_BRANCH;
                    }
                    MUL => {
                        let x = self.ld4(sp) as i32;
                        ax = x.wrapping_mul(ax as i32) as u32;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    EQ => {
                        ax = (self.ld4(sp) == ax) as u32;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    NE => {
                        ax = (self.ld4(sp) != ax) as u32;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    LT => {
                        ax = ((self.ld4(sp) as i32) < ax as i32) as u32;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    GT => {
                        ax = ((self.ld4(sp) as i32) > ax as i32) as u32;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    LE => {
                        ax = ((self.ld4(sp) as i32) <= ax as i32) as u32;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    GE => {
                        ax = ((self.ld4(sp) as i32) >= ax as i32) as u32;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    AND => {
                        ax = self.ld4(sp) & ax;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    OR => {
                        ax = self.ld4(sp) | ax;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    XOR => {
                        ax = self.ld4(sp) ^ ax;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    SHL => {
                        ax = self.ld4(sp).wrapping_shl(ax & 31);
                        sp = sp.wrapping_add(STRIDE);
                    }
                    SHR => {
                        let x = self.ld4(sp) as i32;
                        ax = (x >> (ax & 31)) as u32;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    DIV => {
                        let x = self.ld4(sp) as i32;
                        let y = ax as i32;
                        ax = if y != 0 { x.wrapping_div(y) as u32 } else { 0 };
                        sp = sp.wrapping_add(STRIDE);
                    }
                    MOD => {
                        let x = self.ld4(sp) as i32;
                        let y = ax as i32;
                        ax = if y != 0 { x.wrapping_rem(y) as u32 } else { 0 };
                        sp = sp.wrapping_add(STRIDE);
                    }
                    EXIT | MALC => {
                        self.halted = true;
                        self.exit_code = ax as i32;
                        if ax != ax_before {
                            flags |= FL_AXCHG;
                        }
                        cap.push(op, flags, ax, pc, store_addr);
                        break;
                    }
                    NOP => {}
                    _ if is_syscall(op) => {
                        self.ax = ax;
                        self.sp = sp;
                        self.bp = bp;
                        self.pc = pc;
                        self.cycle = cycle;
                        let ac = self.argc_at[idx];
                        self.syscall(op, ac);
                        ax = self.ax;
                        sp = self.sp;
                        bp = self.bp;
                        pc = self.pc;
                    }
                    _ => panic!("unknown op {} at idx {}", op, idx),
                }
            }
            if ax != ax_before {
                flags |= FL_AXCHG;
            }
            // pc_before is the plain fallthrough pc; if pc differs, it branched
            // (already flagged above for the branch ops).  Record the DELTA.
            let _ = pc_before;
            cap.push(op, flags, ax, pc, store_addr);
        }
        self.ax = ax;
        self.sp = sp;
        self.bp = bp;
        self.pc = pc;
        self.cycle = cycle;
    }

    // =====================================================================
    // TRACE RUN -- unfused, emits a text line every `stride` steps: this is the
    // exactness oracle we diff against c4vm32.py.  Deliberately simple/slow.
    // Reuses the capture executor for stepping but writes text.
    // =====================================================================
    fn run_trace<W: Write>(&mut self, max_cycles: u64, stride: u64, w: &mut W) {
        let n = self.n_code;
        let ops = self.ops.clone();
        let imms = self.imms.clone();
        let mut ax = self.ax;
        let mut sp = self.sp;
        let mut bp = self.bp;
        let mut pc = self.pc;
        let mut cycle = self.cycle;

        while cycle < max_cycles {
            let idx = (pc >> 3) as usize;
            if idx >= n {
                break;
            }
            let op = ops[idx];
            let imm = imms[idx];
            if cycle % stride == 0 {
                let _ = writeln!(
                    w,
                    "{} op={} imm={} pc={} sp={} bp={} ax={}",
                    cycle, op, imm, pc, sp, bp, ax
                );
            }
            pc = pc.wrapping_add(8);
            cycle += 1;

            unsafe {
                match op {
                    LI => ax = self.ld4(ax),
                    LEA => ax = bp.wrapping_add(imm as u32),
                    IMM => ax = imm as u32,
                    PSH => {
                        sp = sp.wrapping_sub(STRIDE);
                        self.st4(sp, ax);
                    }
                    ADD => {
                        ax = self.ld4(sp).wrapping_add(ax);
                        sp = sp.wrapping_add(STRIDE);
                    }
                    SUB => {
                        ax = self.ld4(sp).wrapping_sub(ax);
                        sp = sp.wrapping_add(STRIDE);
                    }
                    SI => {
                        let dst = self.ld4(sp);
                        self.st4(dst, ax);
                        sp = sp.wrapping_add(STRIDE);
                    }
                    LC => {
                        let b = *self.mem.get_unchecked(ax as usize);
                        ax = b as i8 as i32 as u32;
                    }
                    SC => {
                        let dst = self.ld4(sp);
                        *self.mem.get_unchecked_mut(dst as usize) = (ax & 0xFF) as u8;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    JMP => pc = (imm as u32).wrapping_mul(8),
                    BZ => {
                        if ax == 0 {
                            pc = (imm as u32).wrapping_mul(8);
                        }
                    }
                    BNZ => {
                        if ax != 0 {
                            pc = (imm as u32).wrapping_mul(8);
                        }
                    }
                    JSR => {
                        sp = sp.wrapping_sub(STRIDE);
                        self.st4(sp, pc);
                        pc = (imm as u32).wrapping_mul(8);
                    }
                    ENT => {
                        sp = sp.wrapping_sub(STRIDE);
                        self.st4(sp, bp);
                        bp = sp;
                        sp = sp.wrapping_sub(imm as u32);
                    }
                    ADJ => sp = sp.wrapping_add(imm as u32),
                    LEV => {
                        sp = bp;
                        bp = self.ld4(sp);
                        sp = sp.wrapping_add(STRIDE);
                        pc = self.ld4(sp);
                        sp = sp.wrapping_add(STRIDE);
                    }
                    MUL => {
                        let x = self.ld4(sp) as i32;
                        ax = x.wrapping_mul(ax as i32) as u32;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    EQ => {
                        ax = (self.ld4(sp) == ax) as u32;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    NE => {
                        ax = (self.ld4(sp) != ax) as u32;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    LT => {
                        ax = ((self.ld4(sp) as i32) < ax as i32) as u32;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    GT => {
                        ax = ((self.ld4(sp) as i32) > ax as i32) as u32;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    LE => {
                        ax = ((self.ld4(sp) as i32) <= ax as i32) as u32;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    GE => {
                        ax = ((self.ld4(sp) as i32) >= ax as i32) as u32;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    AND => {
                        ax = self.ld4(sp) & ax;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    OR => {
                        ax = self.ld4(sp) | ax;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    XOR => {
                        ax = self.ld4(sp) ^ ax;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    SHL => {
                        ax = self.ld4(sp).wrapping_shl(ax & 31);
                        sp = sp.wrapping_add(STRIDE);
                    }
                    SHR => {
                        let x = self.ld4(sp) as i32;
                        ax = (x >> (ax & 31)) as u32;
                        sp = sp.wrapping_add(STRIDE);
                    }
                    DIV => {
                        let x = self.ld4(sp) as i32;
                        let y = ax as i32;
                        ax = if y != 0 { x.wrapping_div(y) as u32 } else { 0 };
                        sp = sp.wrapping_add(STRIDE);
                    }
                    MOD => {
                        let x = self.ld4(sp) as i32;
                        let y = ax as i32;
                        ax = if y != 0 { x.wrapping_rem(y) as u32 } else { 0 };
                        sp = sp.wrapping_add(STRIDE);
                    }
                    EXIT | MALC => {
                        self.halted = true;
                        self.exit_code = ax as i32;
                        break;
                    }
                    NOP => {}
                    _ if is_syscall(op) => {
                        self.ax = ax;
                        self.sp = sp;
                        self.bp = bp;
                        self.pc = pc;
                        self.cycle = cycle;
                        let ac = self.argc_at[idx];
                        self.syscall(op, ac);
                        ax = self.ax;
                        sp = self.sp;
                        bp = self.bp;
                        pc = self.pc;
                    }
                    _ => panic!("unknown op {} at idx {}", op, idx),
                }
            }
        }
        self.ax = ax;
        self.sp = sp;
        self.bp = bp;
        self.pc = pc;
        self.cycle = cycle;
    }
}

#[cold]
#[inline(never)]
fn oob(kind: &str, addr: u32, len: usize) -> ! {
    eprintln!("refvm: {kind} outside the arena: addr {addr:#x} (arena {len:#x}); c4vm32.py would raise IndexError here");
    std::process::exit(3);
}
