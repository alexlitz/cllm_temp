// vm.rs -- the c4-ISA VM core, a byte-exact port of id_port/c4vm.py (64-BIT).
//
// 64-bit two's-complement VALUE width, 8-byte ADDRESSING stride, byte-addressable
// little-endian memory, the classic c4 stack ABI. Semantics are a line-for-line
// port of c4vm.py C4VM.run: LI/SI/PSH/pop touch 8 bytes; LC/SC one byte; the ALU
// wraps and sign-extends at 64 bits; EXIT and MALC halt; MEM_SIZE arena.
//
// no_std + no alloc for the VM core so it runs on wasm32-unknown-unknown with only
// raw exports. Memory is a caller-owned &mut [u8]. Files are provided by a Host
// trait (native: real fs; wasm: an in-memory WAD buffer). PUTCHAR/PRTF push into a
// caller-owned stdout Vec-like via the Host trait too.
#![allow(clippy::too_many_arguments)]

// ---- ISA opcodes (must match c4vm.py) --------------------------------------
pub const LEA: u8 = 0;
pub const IMM: u8 = 1;
pub const JMP: u8 = 2;
pub const JSR: u8 = 3;
pub const BZ: u8 = 4;
pub const BNZ: u8 = 5;
pub const ENT: u8 = 6;
pub const ADJ: u8 = 7;
pub const LEV: u8 = 8;
pub const LI: u8 = 9;
pub const LC: u8 = 10;
pub const SI: u8 = 11;
pub const SC: u8 = 12;
pub const PSH: u8 = 13;
pub const OR: u8 = 14;
pub const XOR: u8 = 15;
pub const AND: u8 = 16;
pub const EQ: u8 = 17;
pub const NE: u8 = 18;
pub const LT: u8 = 19;
pub const GT: u8 = 20;
pub const LE: u8 = 21;
pub const GE: u8 = 22;
pub const SHL: u8 = 23;
pub const SHR: u8 = 24;
pub const ADD: u8 = 25;
pub const SUB: u8 = 26;
pub const MUL: u8 = 27;
pub const DIV: u8 = 28;
pub const MOD: u8 = 29;
pub const OPEN: u8 = 30;
pub const READ: u8 = 31;
pub const CLOS: u8 = 32;
pub const PRTF: u8 = 33;
pub const MALC: u8 = 34;
pub const _FREE: u8 = 35;
pub const _MSET: u8 = 36;
pub const _MCMP: u8 = 37;
pub const EXIT: u8 = 38;
pub const NOP: u8 = 39;
pub const LSEEK: u8 = 40;
pub const FSTAT: u8 = 41;
pub const GETCHAR: u8 = 64;
pub const PUTCHAR: u8 = 65;

pub const STRIDE: u64 = 8; // addressing stride (STACK SLOT size; 8 in BOTH the
                           // 64-bit c4vm.py AND the 32-bit c4vm32.py -- only the
                           // VALUE width differs, see WordCfg below).
pub const MASK: u64 = 0xFFFF_FFFF_FFFF_FFFF; // 64-bit VALUE mask
pub const SIGN: u64 = 1 << 63;

// ---- word (VALUE) width config -------------------------------------------
// The c4-ISA has two byte-exact reference VMs: c4vm.py (64-bit values, this file
// was a line-for-line port) and c4vm32.py (32-bit values, 8-byte stack STRIDE).
// The DOOM interactive_full E1M1 gameplay port is byte-exact on the 32-BIT stack
// (c4vm32 <-> native c4draft, DEMO1 whole-run byte-exact); under 64-bit VALUES it
// computes a wild char* (a 32<->64 pointer-width bug in the port) that c4vm.py and
// native x86_64 both fault on.  So the browser runs the level image in 32-bit VALUE
// mode to stay byte-exact to the proven 32-bit reference.  `WordCfg` selects the
// VALUE width; STACK STRIDE stays 8 in both.
#[derive(Copy, Clone)]
pub struct WordCfg {
    pub val: usize, // VALUE bytes touched by LI/SI/PSH/pop/JSR/ENT/LEV (4 or 8)
    pub mask: u64,  // value mask (0xFFFF_FFFF for 32-bit, all-ones for 64-bit)
    pub sign: u64,  // sign bit (1<<31 or 1<<63)
}
pub const W64: WordCfg = WordCfg { val: 8, mask: 0xFFFF_FFFF_FFFF_FFFF, sign: 1 << 63 };
pub const W32: WordCfg = WordCfg { val: 4, mask: 0xFFFF_FFFF, sign: 1 << 31 };

/// The host supplies OS-ish services: file I/O (backed by real fs natively, or an
/// in-memory WAD in the browser) and stdout. Byte-exact to c4vm.py's syscall
/// implementations.
pub trait Host {
    /// open(path) -> fd (>=3) or -1 (as u64 MASK).
    fn open(&mut self, path: &[u8]) -> u64;
    /// read(fd, dst) -> bytes read; dst has already-been-sized to n. fd==0 is stdin.
    fn read(&mut self, fd: u64, dst: &mut [u8]) -> u64;
    fn close(&mut self, fd: u64) -> u64;
    /// lseek(fd, off (signed), whence) -> new pos or -1.
    fn lseek(&mut self, fd: u64, off: i64, whence: u64) -> u64;
    /// fstat: return the file size (the port's filelength reads stbuf[0]).
    fn fstat_size(&mut self, fd: u64) -> Option<u64>;
    fn putchar(&mut self, c: u8);
    fn getchar(&mut self) -> u64; // byte or MASK(-1)
}

pub struct Vm<'a> {
    pub mem: &'a mut [u8],
    pub ops: &'a [u8],
    pub imms: &'a [i64],
    pub argc_at: &'a [u32], // per code idx, 0 if not a syscall site
    pub n_code: usize,
    pub ax: u64,
    pub sp: u64,
    pub bp: u64,
    pub pc: u64, // byte PC, counts in 8-byte instruction units
    pub cycle: u64,
    pub halted: bool,
    pub exit_code: i64,
    pub w: WordCfg, // VALUE-width config (W64 default; W32 for the 32-bit port)
}

#[allow(dead_code)]
#[inline(always)]
fn sx(v: u64) -> i64 {
    v as i64
}

impl<'a> Vm<'a> {
    pub fn new(
        mem: &'a mut [u8],
        ops: &'a [u8],
        imms: &'a [i64],
        argc_at: &'a [u32],
        n_code: usize,
        stack_top: u64,
    ) -> Vm<'a> {
        Vm {
            mem,
            ops,
            imms,
            argc_at,
            n_code,
            ax: 0,
            sp: stack_top,
            bp: stack_top,
            pc: 0,
            cycle: 0,
            halted: false,
            exit_code: 0,
            w: W64,
        }
    }

    /// Load a VALUE word (VAL bytes) from `addr`, zero-extended to u64.
    #[inline(always)]
    fn ldw(&self, addr: u64) -> u64 {
        let a = addr as usize;
        let mut b = [0u8; 8];
        b[..self.w.val].copy_from_slice(&self.mem[a..a + self.w.val]);
        u64::from_le_bytes(b) & self.w.mask
    }
    /// Store the low VAL bytes of `val` at `addr`.
    #[inline(always)]
    fn stw(&mut self, addr: u64, val: u64) {
        let a = addr as usize;
        let bytes = val.to_le_bytes();
        self.mem[a..a + self.w.val].copy_from_slice(&bytes[..self.w.val]);
    }
    /// Sign-extend a VALUE word to i64 per the configured word width.
    #[inline(always)]
    fn sxw(&self, v: u64) -> i64 {
        let v = v & self.w.mask;
        if v & self.w.sign != 0 {
            (v | !self.w.mask) as i64
        } else {
            v as i64
        }
    }

    // Back-compat aliases for the fixed-64-bit helpers used by syscall/fstat.
    #[inline(always)]
    fn ld(&self, addr: u64) -> u64 {
        self.ldw(addr)
    }
    #[inline(always)]
    fn st(&mut self, addr: u64, val: u64) {
        self.stw(addr, val)
    }

    fn cstr_end(&self, addr: u64) -> usize {
        let a = addr as usize;
        let mut end = a;
        while end < self.mem.len() && self.mem[end] != 0 {
            end += 1;
        }
        end
    }

    fn syscall<H: Host>(&mut self, op: u8, argc: u32, host: &mut H) {
        // args at [sp], [sp+STRIDE], ...; arg0 deepest (highest addr).
        // argv[k] = ld(sp + STRIDE*(argc-1-k))
        let mut argv = [0u64; 8];
        let n = argc as usize;
        for k in 0..n {
            argv[k] = self.ld(self.sp.wrapping_add(STRIDE * (argc - 1 - k as u32) as u64) & MASK);
        }
        let r: u64 = match op {
            OPEN => {
                let a = argv[0];
                let end = self.cstr_end(a);
                let path = &self.mem[a as usize..end];
                host.open(path)
            }
            READ => {
                let fd = argv[0];
                let buf = argv[1] as usize;
                let n = argv[2] as usize;
                // temporarily read into mem[buf..buf+n]. Host may read fewer.
                let got = host.read(fd, &mut self.mem[buf..buf + n]);
                got & MASK
            }
            CLOS => host.close(argv[0]) & MASK,
            PRTF => self.printf(&argv, n, host),
            LSEEK => host.lseek(argv[0], self.sxw(argv[1]), argv[2]) & self.w.mask,
            FSTAT => match host.fstat_size(argv[0]) {
                Some(size) => {
                    self.st(argv[1] & self.w.mask, size & self.w.mask);
                    0
                }
                None => self.w.mask,
            },
            PUTCHAR => {
                host.putchar((argv[0] & 0xFF) as u8);
                argv[0]
            }
            GETCHAR => host.getchar(),
            _ => 0,
        };
        self.ax = r & self.w.mask;
    }

    // printf: byte-exact port of c4vm.py._printf (which delegates to Python %).
    fn printf<H: Host>(&mut self, argv: &[u64; 8], _argc: usize, host: &mut H) -> u64 {
        let fa = argv[0];
        let fend = self.cstr_end(fa);
        // copy fmt out so we can borrow mem for %s later
        let fmt: alloc_vec = {
            let mut v = alloc_vec::new();
            v.extend(&self.mem[fa as usize..fend]);
            v
        };
        let mut out = alloc_vec::new();
        let mut ai = 1usize;
        let mut i = 0usize;
        let n = fmt.len();
        while i < n {
            let c = fmt.as_slice()[i];
            if c != b'%' {
                out.push(c);
                i += 1;
                continue;
            }
            i += 1;
            let mut spec = alloc_vec::new();
            spec.push(b'%');
            while i < n && matches!(fmt.as_slice()[i], b'-' | b'+' | b' ' | b'0' | b'#') {
                spec.push(fmt.as_slice()[i]);
                i += 1;
            }
            while i < n && fmt.as_slice()[i].is_ascii_digit() {
                spec.push(fmt.as_slice()[i]);
                i += 1;
            }
            if i < n && fmt.as_slice()[i] == b'.' {
                spec.push(fmt.as_slice()[i]);
                i += 1;
                while i < n && fmt.as_slice()[i].is_ascii_digit() {
                    spec.push(fmt.as_slice()[i]);
                    i += 1;
                }
            }
            while i < n && matches!(fmt.as_slice()[i], b'l' | b'h' | b'L' | b'q' | b'j' | b'z' | b't') {
                i += 1;
            }
            if i >= n {
                break;
            }
            let conv = fmt.as_slice()[i];
            i += 1;
            if conv == b'%' {
                out.push(b'%');
                continue;
            }
            let arg = if ai < argv.len() { argv[ai] } else { 0 };
            ai += 1;
            // width-aware masking/sign: %d sign-extends at the VALUE width,
            // %u/%x/%p mask at the VALUE width (byte-exact to c4vm{,32}.py).
            let wmask = self.w.mask;
            match conv {
                b'd' | b'i' => fmt_int(&mut out, spec.as_slice(), self.sxw(arg) as i128, false),
                b'u' => fmt_int(&mut out, spec.as_slice(), (arg & wmask) as i128, true),
                b'x' | b'X' => fmt_hex(&mut out, spec.as_slice(), arg & wmask, conv),
                b'c' => out.push((arg & 0xFF) as u8),
                b'p' => {
                    // "0x%x"
                    push_hex_plain(&mut out, arg & wmask);
                }
                b's' => {
                    let sa = arg;
                    let send = self.cstr_end(sa);
                    let mut sv = alloc_vec::new();
                    sv.extend(&self.mem[sa as usize..send]);
                    fmt_str(&mut out, spec.as_slice(), sv.as_slice());
                }
                _ => {
                    out.push(b'%');
                    out.push(conv);
                }
            }
        }
        let len = out.len() as u64;
        for &b in out.as_slice() {
            host.putchar(b);
        }
        len
    }

    /// Run up to `max_cycles` total; returns when halted, pc runs off the end,
    /// or the budget is exhausted. Byte-exact to c4vm.py C4VM.run.
    /// DRAFT SPAN RECORDER: run up to `max_ops` ops, writing a 9xu32 record per
    /// op into `out` (LE): [stkV, liV, levBpV, levPcV, postPc, postAx, postSp,
    /// postBp, flags] where the first four are the direct-gather reads
    /// (mem[SP], mem[AX], mem[BP], mem[BP+STRIDE]) resolved at the step's OWN
    /// pre-state, the next four are the post-op registers, and flags bit0 marks
    /// a HOST-serviced op. Returns the number of ops executed. Semantically an
    /// op-for-op copy of `run` (same match, same cycle accounting); reads past
    /// the arena record 0 (the step may not consume them).
    pub fn run_draft<H: Host>(&mut self, max_ops: u64, host: &mut H, out: &mut [u8]) -> u32 {
        let ncode = self.n_code;
        // VALUE-width config, hoisted into locals for the hot loop. VAL is the
        // number of VALUE bytes each word touches (4 for c4vm32, 8 for c4vm.py);
        // the stack SLOT stride is 8 in BOTH.  WMASK/WSIGN size the value & sign.
        let val = self.w.val;
        let wmask = self.w.mask;
        let wsign = self.w.sign;
        // load a VALUE word (VAL bytes) from mem, zero-extended, masked.
        // OOB -> 0 (defined): other paths read past the arena via get_unchecked
        // (silent UB); these helpers must not panic on the same wild address —
        // the draft record captures already use ldw_ck (OOB -> 0), so this
        // matches that convention. In-arena behavior is bit-identical.
        #[inline(always)]
        fn ldw(mem: &[u8], a: usize, val: usize, wmask: u64) -> u64 {
            if a > mem.len().saturating_sub(val) { return 0; }
            let mut b = [0u8; 8];
            b[..val].copy_from_slice(&mem[a..a + val]);
            u64::from_le_bytes(b) & wmask
        }
        // store the low VAL bytes of val at a. OOB -> dropped (defined).
        #[inline(always)]
        fn stw(mem: &mut [u8], a: usize, v: u64, val: usize) {
            if a > mem.len().saturating_sub(val) { return; }
            let bytes = v.to_le_bytes();
            mem[a..a + val].copy_from_slice(&bytes[..val]);
        }
        // sign-extend a VALUE word to i64 per the configured width.
        let sxw = |v: u64| -> i64 {
            let v = v & wmask;
            if v & wsign != 0 {
                (v | !wmask) as i64
            } else {
                v as i64
            }
        };
        let mut ax = self.ax;
        let mut sp = self.sp;
        let mut bp = self.bp;
        let mut pc = self.pc;
        let mut cycle = self.cycle;
        let max_out = out.len() / 36;
        let mlen4 = self.mem.len().wrapping_sub(val); // >= 0 (arena >= VAL bytes)
        // one compare + raw VAL-byte load (the guard also excludes the wrapped
        // end > start case: a is masked < 2^32 and mlen4 < 2^32)
        let ldw_ck = |mem: &[u8], a: u64| -> u64 {
            let a = (a as u32) as usize;
            if a > mlen4 { return 0; }
            let b = unsafe {
                let p = mem.as_ptr().add(a);
                core::ptr::read_unaligned(p)
            };
            b as u64 & wmask
        };
        // raw u32 stores: the record buffer comes from bd_alloc (malloc-aligned,
        // len n*36 is 4-byte aligned) -- 9 plain stores per step, no bounds
        // checks on the hot path (k < max_out is the loop bound).
        let outp = out.as_mut_ptr() as *mut u32;
        let mut put = |k: usize, j: usize, w: u32| unsafe {
            *outp.add(k * 9 + j) = w;
        };
        let mut ran: u32 = 0;
        let mut k: usize = 0;
        while (ran as u64) < max_ops && k < max_out {
            let idx = (pc >> 3) as usize;
            if idx >= ncode {
                break;
            }
            let op = self.ops[idx];
            let imm = self.imms[idx] as u64;
            let rec0 = ldw_ck(self.mem, sp & MASK);
            let rec1 = ldw_ck(self.mem, ax & wmask);
            let rec2 = ldw_ck(self.mem, bp & MASK);
            let rec3 = ldw_ck(self.mem, bp.wrapping_add(STRIDE) & MASK);
            let is_host = matches!(op, OPEN | READ | CLOS | PRTF | LSEEK | FSTAT | PUTCHAR | GETCHAR);
            pc = pc.wrapping_add(8);
            cycle += 1;

            match op {
                LI => {
                    let a = (ax & wmask) as usize;
                    ax = ldw(self.mem, a, val, wmask);
                }
                LEA => ax = bp.wrapping_add(imm) & wmask,
                IMM => ax = imm & wmask,
                PSH => {
                    sp = sp.wrapping_sub(STRIDE) & MASK;
                    stw(self.mem, sp as usize, ax & wmask, val);
                }
                ADD => {
                    let a = (sp & MASK) as usize;
                    ax = (ldw(self.mem, a, val, wmask).wrapping_add(ax)) & wmask;
                    sp = sp.wrapping_add(STRIDE);
                }
                SUB => {
                    let a = (sp & MASK) as usize;
                    ax = (ldw(self.mem, a, val, wmask).wrapping_sub(ax)) & wmask;
                    sp = sp.wrapping_add(STRIDE);
                }
                SI => {
                    let a = (sp & MASK) as usize;
                    let dst = (ldw(self.mem, a, val, wmask)) as usize;
                    stw(self.mem, dst, ax & wmask, val);
                    sp = sp.wrapping_add(STRIDE);
                }
                LC => {
                    let a = (ax & wmask) as usize;
                    let b = self.mem[a];
                    ax = if b & 0x80 != 0 {
                        (b as u64).wrapping_sub(0x100) & wmask
                    } else {
                        b as u64
                    };
                }
                SC => {
                    let a = (sp & MASK) as usize;
                    let dst = (ldw(self.mem, a, val, wmask)) as usize;
                    self.mem[dst] = (ax & 0xFF) as u8;
                    sp = sp.wrapping_add(STRIDE);
                }
                JMP => pc = imm.wrapping_mul(8),
                BZ => {
                    if ax == 0 {
                        pc = imm.wrapping_mul(8);
                    }
                }
                BNZ => {
                    if ax != 0 {
                        pc = imm.wrapping_mul(8);
                    }
                }
                JSR => {
                    sp = sp.wrapping_sub(STRIDE) & MASK;
                    stw(self.mem, sp as usize, pc & wmask, val);
                    pc = imm.wrapping_mul(8);
                }
                ENT => {
                    sp = sp.wrapping_sub(STRIDE) & MASK;
                    stw(self.mem, sp as usize, bp & wmask, val);
                    bp = sp;
                    sp = sp.wrapping_sub(imm);
                }
                ADJ => sp = sp.wrapping_add(imm),
                LEV => {
                    sp = bp;
                    let a = (sp & MASK) as usize;
                    bp = ldw(self.mem, a, val, wmask);
                    sp = sp.wrapping_add(STRIDE);
                    let a2 = (sp & MASK) as usize;
                    pc = ldw(self.mem, a2, val, wmask);
                    sp = sp.wrapping_add(STRIDE);
                }
                MUL => {
                    let a = (sp & MASK) as usize;
                    let x = sxw(ldw(self.mem, a, val, wmask));
                    let y = sxw(ax);
                    ax = (x.wrapping_mul(y)) as u64 & wmask;
                    sp = sp.wrapping_add(STRIDE);
                }
                EQ => {
                    let a = (sp & MASK) as usize;
                    ax = (ldw(self.mem, a, val, wmask) == (ax & wmask)) as u64;
                    sp = sp.wrapping_add(STRIDE);
                }
                NE => {
                    let a = (sp & MASK) as usize;
                    ax = (ldw(self.mem, a, val, wmask) != (ax & wmask)) as u64;
                    sp = sp.wrapping_add(STRIDE);
                }
                LT => {
                    let a = (sp & MASK) as usize;
                    ax = (sxw(ldw(self.mem, a, val, wmask)) < sxw(ax)) as u64;
                    sp = sp.wrapping_add(STRIDE);
                }
                GT => {
                    let a = (sp & MASK) as usize;
                    ax = (sxw(ldw(self.mem, a, val, wmask)) > sxw(ax)) as u64;
                    sp = sp.wrapping_add(STRIDE);
                }
                LE => {
                    let a = (sp & MASK) as usize;
                    ax = (sxw(ldw(self.mem, a, val, wmask)) <= sxw(ax)) as u64;
                    sp = sp.wrapping_add(STRIDE);
                }
                GE => {
                    let a = (sp & MASK) as usize;
                    ax = (sxw(ldw(self.mem, a, val, wmask)) >= sxw(ax)) as u64;
                    sp = sp.wrapping_add(STRIDE);
                }
                AND => {
                    let a = (sp & MASK) as usize;
                    ax = (ldw(self.mem, a, val, wmask) & ax) & wmask;
                    sp = sp.wrapping_add(STRIDE);
                }
                OR => {
                    let a = (sp & MASK) as usize;
                    ax = (ldw(self.mem, a, val, wmask) | ax) & wmask;
                    sp = sp.wrapping_add(STRIDE);
                }
                XOR => {
                    let a = (sp & MASK) as usize;
                    ax = (ldw(self.mem, a, val, wmask) ^ ax) & wmask;
                    sp = sp.wrapping_add(STRIDE);
                }
                SHL => {
                    let a = (sp & MASK) as usize;
                    ax = (ldw(self.mem, a, val, wmask).wrapping_shl((ax & 63) as u32)) & wmask;
                    sp = sp.wrapping_add(STRIDE);
                }
                SHR => {
                    let a = (sp & MASK) as usize;
                    // arithmetic shift on the SIGN-EXTENDED value, then re-mask.
                    let x = sxw(ldw(self.mem, a, val, wmask));
                    ax = (x >> (ax & 63)) as u64 & wmask;
                    sp = sp.wrapping_add(STRIDE);
                }
                DIV => {
                    let a = (sp & MASK) as usize;
                    let x = sxw(ldw(self.mem, a, val, wmask));
                    let y = sxw(ax);
                    ax = if y != 0 {
                        // C trunc-toward-zero. i64 wrapping to match python int(x/y).
                        (x.wrapping_div(y)) as u64 & wmask
                    } else {
                        0
                    };
                    sp = sp.wrapping_add(STRIDE);
                }
                MOD => {
                    let a = (sp & MASK) as usize;
                    let x = sxw(ldw(self.mem, a, val, wmask));
                    let y = sxw(ax);
                    ax = if y != 0 {
                        (x.wrapping_rem(y)) as u64 & wmask
                    } else {
                        0
                    };
                    sp = sp.wrapping_add(STRIDE);
                }
                OPEN | READ | CLOS | PRTF | LSEEK | FSTAT | PUTCHAR | GETCHAR => {
                    self.ax = ax;
                    self.sp = sp;
                    self.bp = bp;
                    self.pc = pc;
                    self.cycle = cycle;
                    let argc = self.argc_at.get(idx).copied().unwrap_or(0);
                    self.syscall(op, argc, host);
                    ax = self.ax;
                    sp = self.sp;
                    bp = self.bp;
                    pc = self.pc;
                }
                EXIT | MALC => {
                    self.halted = true;
                    self.exit_code = sxw(ax);
                    put(k, 0, rec0 as u32);
                    put(k, 1, rec1 as u32);
                    put(k, 2, rec2 as u32);
                    put(k, 3, rec3 as u32);
                    put(k, 4, pc as u32);
                    put(k, 5, ax as u32);
                    put(k, 6, sp as u32);
                    put(k, 7, bp as u32);
                    put(k, 8, if is_host { 1u32 } else { 0u32 });
                    k += 1;
                    ran += 1;
                    break;
                }
                NOP => {}
                _ => {
                    // unknown op: halt defensively (should never happen on valid image)
                    self.halted = true;
                    self.exit_code = -2;
                    break;
                }
            }
            put(k, 0, rec0 as u32);
            put(k, 1, rec1 as u32);
            put(k, 2, rec2 as u32);
            put(k, 3, rec3 as u32);
            put(k, 4, pc as u32);
            put(k, 5, ax as u32);
            put(k, 6, sp as u32);
            put(k, 7, bp as u32);
            put(k, 8, if is_host { 1u32 } else { 0u32 });
            k += 1;
            ran += 1;
        }
        self.ax = ax;
        self.sp = sp;
        self.bp = bp;
        self.pc = pc;
        self.cycle = cycle;
        ran
    }

    pub fn run<H: Host>(&mut self, max_cycles: u64, host: &mut H) {
        let ncode = self.n_code;
        // VALUE-width config, hoisted into locals for the hot loop. VAL is the
        // number of VALUE bytes each word touches (4 for c4vm32, 8 for c4vm.py);
        // the stack SLOT stride is 8 in BOTH.  WMASK/WSIGN size the value & sign.
        let val = self.w.val;
        let wmask = self.w.mask;
        let wsign = self.w.sign;
        // load a VALUE word (VAL bytes) from mem, zero-extended, masked.
        // OOB -> 0 (defined): other paths read past the arena via get_unchecked
        // (silent UB); these helpers must not panic on the same wild address —
        // the draft record captures already use ldw_ck (OOB -> 0), so this
        // matches that convention. In-arena behavior is bit-identical.
        #[inline(always)]
        fn ldw(mem: &[u8], a: usize, val: usize, wmask: u64) -> u64 {
            if a > mem.len().saturating_sub(val) { return 0; }
            let mut b = [0u8; 8];
            b[..val].copy_from_slice(&mem[a..a + val]);
            u64::from_le_bytes(b) & wmask
        }
        // store the low VAL bytes of val at a. OOB -> dropped (defined).
        #[inline(always)]
        fn stw(mem: &mut [u8], a: usize, v: u64, val: usize) {
            if a > mem.len().saturating_sub(val) { return; }
            let bytes = v.to_le_bytes();
            mem[a..a + val].copy_from_slice(&bytes[..val]);
        }
        // sign-extend a VALUE word to i64 per the configured width.
        let sxw = |v: u64| -> i64 {
            let v = v & wmask;
            if v & wsign != 0 {
                (v | !wmask) as i64
            } else {
                v as i64
            }
        };
        let mut ax = self.ax;
        let mut sp = self.sp;
        let mut bp = self.bp;
        let mut pc = self.pc;
        let mut cycle = self.cycle;
        while cycle < max_cycles {
            let idx = (pc >> 3) as usize;
            if idx >= ncode {
                break;
            }
            let op = self.ops[idx];
            let imm = self.imms[idx] as u64;
            pc = pc.wrapping_add(8);
            cycle += 1;

            match op {
                LI => {
                    let a = (ax & wmask) as usize;
                    ax = ldw(self.mem, a, val, wmask);
                }
                LEA => ax = bp.wrapping_add(imm) & wmask,
                IMM => ax = imm & wmask,
                PSH => {
                    sp = sp.wrapping_sub(STRIDE) & MASK;
                    stw(self.mem, sp as usize, ax & wmask, val);
                }
                ADD => {
                    let a = (sp & MASK) as usize;
                    ax = (ldw(self.mem, a, val, wmask).wrapping_add(ax)) & wmask;
                    sp = sp.wrapping_add(STRIDE);
                }
                SUB => {
                    let a = (sp & MASK) as usize;
                    ax = (ldw(self.mem, a, val, wmask).wrapping_sub(ax)) & wmask;
                    sp = sp.wrapping_add(STRIDE);
                }
                SI => {
                    let a = (sp & MASK) as usize;
                    let dst = (ldw(self.mem, a, val, wmask)) as usize;
                    stw(self.mem, dst, ax & wmask, val);
                    sp = sp.wrapping_add(STRIDE);
                }
                LC => {
                    let a = (ax & wmask) as usize;
                    let b = self.mem[a];
                    ax = if b & 0x80 != 0 {
                        (b as u64).wrapping_sub(0x100) & wmask
                    } else {
                        b as u64
                    };
                }
                SC => {
                    let a = (sp & MASK) as usize;
                    let dst = (ldw(self.mem, a, val, wmask)) as usize;
                    self.mem[dst] = (ax & 0xFF) as u8;
                    sp = sp.wrapping_add(STRIDE);
                }
                JMP => pc = imm.wrapping_mul(8),
                BZ => {
                    if ax == 0 {
                        pc = imm.wrapping_mul(8);
                    }
                }
                BNZ => {
                    if ax != 0 {
                        pc = imm.wrapping_mul(8);
                    }
                }
                JSR => {
                    sp = sp.wrapping_sub(STRIDE) & MASK;
                    stw(self.mem, sp as usize, pc & wmask, val);
                    pc = imm.wrapping_mul(8);
                }
                ENT => {
                    sp = sp.wrapping_sub(STRIDE) & MASK;
                    stw(self.mem, sp as usize, bp & wmask, val);
                    bp = sp;
                    sp = sp.wrapping_sub(imm);
                }
                ADJ => sp = sp.wrapping_add(imm),
                LEV => {
                    sp = bp;
                    let a = (sp & MASK) as usize;
                    bp = ldw(self.mem, a, val, wmask);
                    sp = sp.wrapping_add(STRIDE);
                    let a2 = (sp & MASK) as usize;
                    pc = ldw(self.mem, a2, val, wmask);
                    sp = sp.wrapping_add(STRIDE);
                }
                MUL => {
                    let a = (sp & MASK) as usize;
                    let x = sxw(ldw(self.mem, a, val, wmask));
                    let y = sxw(ax);
                    ax = (x.wrapping_mul(y)) as u64 & wmask;
                    sp = sp.wrapping_add(STRIDE);
                }
                EQ => {
                    let a = (sp & MASK) as usize;
                    ax = (ldw(self.mem, a, val, wmask) == (ax & wmask)) as u64;
                    sp = sp.wrapping_add(STRIDE);
                }
                NE => {
                    let a = (sp & MASK) as usize;
                    ax = (ldw(self.mem, a, val, wmask) != (ax & wmask)) as u64;
                    sp = sp.wrapping_add(STRIDE);
                }
                LT => {
                    let a = (sp & MASK) as usize;
                    ax = (sxw(ldw(self.mem, a, val, wmask)) < sxw(ax)) as u64;
                    sp = sp.wrapping_add(STRIDE);
                }
                GT => {
                    let a = (sp & MASK) as usize;
                    ax = (sxw(ldw(self.mem, a, val, wmask)) > sxw(ax)) as u64;
                    sp = sp.wrapping_add(STRIDE);
                }
                LE => {
                    let a = (sp & MASK) as usize;
                    ax = (sxw(ldw(self.mem, a, val, wmask)) <= sxw(ax)) as u64;
                    sp = sp.wrapping_add(STRIDE);
                }
                GE => {
                    let a = (sp & MASK) as usize;
                    ax = (sxw(ldw(self.mem, a, val, wmask)) >= sxw(ax)) as u64;
                    sp = sp.wrapping_add(STRIDE);
                }
                AND => {
                    let a = (sp & MASK) as usize;
                    ax = (ldw(self.mem, a, val, wmask) & ax) & wmask;
                    sp = sp.wrapping_add(STRIDE);
                }
                OR => {
                    let a = (sp & MASK) as usize;
                    ax = (ldw(self.mem, a, val, wmask) | ax) & wmask;
                    sp = sp.wrapping_add(STRIDE);
                }
                XOR => {
                    let a = (sp & MASK) as usize;
                    ax = (ldw(self.mem, a, val, wmask) ^ ax) & wmask;
                    sp = sp.wrapping_add(STRIDE);
                }
                SHL => {
                    let a = (sp & MASK) as usize;
                    ax = (ldw(self.mem, a, val, wmask).wrapping_shl((ax & 63) as u32)) & wmask;
                    sp = sp.wrapping_add(STRIDE);
                }
                SHR => {
                    let a = (sp & MASK) as usize;
                    // arithmetic shift on the SIGN-EXTENDED value, then re-mask.
                    let x = sxw(ldw(self.mem, a, val, wmask));
                    ax = (x >> (ax & 63)) as u64 & wmask;
                    sp = sp.wrapping_add(STRIDE);
                }
                DIV => {
                    let a = (sp & MASK) as usize;
                    let x = sxw(ldw(self.mem, a, val, wmask));
                    let y = sxw(ax);
                    ax = if y != 0 {
                        // C trunc-toward-zero. i64 wrapping to match python int(x/y).
                        (x.wrapping_div(y)) as u64 & wmask
                    } else {
                        0
                    };
                    sp = sp.wrapping_add(STRIDE);
                }
                MOD => {
                    let a = (sp & MASK) as usize;
                    let x = sxw(ldw(self.mem, a, val, wmask));
                    let y = sxw(ax);
                    ax = if y != 0 {
                        (x.wrapping_rem(y)) as u64 & wmask
                    } else {
                        0
                    };
                    sp = sp.wrapping_add(STRIDE);
                }
                OPEN | READ | CLOS | PRTF | LSEEK | FSTAT | PUTCHAR | GETCHAR => {
                    self.ax = ax;
                    self.sp = sp;
                    self.bp = bp;
                    self.pc = pc;
                    self.cycle = cycle;
                    let argc = self.argc_at.get(idx).copied().unwrap_or(0);
                    self.syscall(op, argc, host);
                    ax = self.ax;
                    sp = self.sp;
                    bp = self.bp;
                    pc = self.pc;
                }
                EXIT | MALC => {
                    self.halted = true;
                    self.exit_code = sxw(ax);
                    break;
                }
                NOP => {}
                _ => {
                    // unknown op: halt defensively (should never happen on valid image)
                    self.halted = true;
                    self.exit_code = -2;
                    break;
                }
            }
        }
        self.ax = ax;
        self.sp = sp;
        self.bp = bp;
        self.pc = pc;
        self.cycle = cycle;
    }

    /// Run up to `max_cycles` WITH the render superinstructions (crate::fold).
    /// When the PC lands on a recognized inner-loop head we execute the whole
    /// loop as ONE native step (byte-identical memory/stdout effects, but a
    /// single logical cycle).  `host_present=true` offloads the framebuffer emit
    /// (memory->canvas), so the 128000-hex per frame never hits stdout.  Only
    /// wired for the 32-bit E1M1 image (W32); byte-exact to `run` otherwise.
    ///
    /// `presented` receives the finished 64000-byte framebuffer each blit macro,
    /// and `present_ct` counts the presents (so the JS side can pull frames).
    pub fn run_fold<H: Host>(
        &mut self,
        max_cycles: u64,
        fuse: &crate::fold::LoopFuse,
        host_present: bool,
        presented: &mut alloc::vec::Vec<u8>,
        present_ct: &mut u64,
        host: &mut H,
    ) {
        // The fold path is W32-only (the 32-bit E1M1 image); dispatch through the
        // 64-bit `run` for anything else so we never mis-execute a W64 image.
        if self.w.val != 4 {
            self.run(max_cycles, host);
            return;
        }
        let ncode = self.n_code;
        let slot = fuse.slot.as_slice();
        let macros = fuse.macros.as_slice();
        // W32-SPECIALIZED fast helpers: direct 4-byte little-endian VALUE loads /
        // stores with unchecked indexing (every address the E1M1 bytecode produces
        // is in-bounds by construction, same arena as c4vm32.py; the byte-exact
        // gate proves no OOB).  This is the tighter dispatch that closes most of
        // the WASM-vs-native gap: no 8-byte zero-buffer, no mask/val branches.
        //
        // Register state kept in u32 (W32) locals; STRIDE-8 stack slots.
        let mut ax = self.ax as u32;
        let mut sp = self.sp as u32;
        let mut bp = self.bp as u32;
        let mut pc = self.pc as u32;
        let mut cycle = self.cycle;
        const STR: u32 = STRIDE as u32;
        macro_rules! ld4 {
            ($a:expr) => {{
                let a = $a as usize;
                unsafe {
                    u32::from_le_bytes([
                        *self.mem.get_unchecked(a),
                        *self.mem.get_unchecked(a + 1),
                        *self.mem.get_unchecked(a + 2),
                        *self.mem.get_unchecked(a + 3),
                    ])
                }
            }};
        }
        macro_rules! st4 {
            ($a:expr, $v:expr) => {{
                let a = $a as usize;
                let b = ($v as u32).to_le_bytes();
                unsafe {
                    *self.mem.get_unchecked_mut(a) = b[0];
                    *self.mem.get_unchecked_mut(a + 1) = b[1];
                    *self.mem.get_unchecked_mut(a + 2) = b[2];
                    *self.mem.get_unchecked_mut(a + 3) = b[3];
                }
            }};
        }
        while cycle < max_cycles {
            let idx = (pc >> 3) as usize;
            if idx >= ncode {
                break;
            }
            // ---- render superinstruction dispatch (byte-exact macro) ----
            // A single cheap 4-byte probe: 0 == not a macro head (the common
            // case, so the hot per-op path is barely touched); else run the macro.
            let s = unsafe { *slot.get_unchecked(idx) };
            if s != 0 {
                let mac = unsafe { macros.get_unchecked((s - 1) as usize) };
                let is_blit = matches!(mac, crate::fold::Macro::Blit(_));
                let (nax, npc) = self.exec_macro(mac, ax, bp, host_present, presented, host);
                ax = nax;
                pc = npc;
                cycle += 1;
                if is_blit {
                    *present_ct += 1;
                }
                continue;
            }
            // ---- ordinary per-op step (byte-exact; W32) ----
            let op = unsafe { *self.ops.get_unchecked(idx) };
            let imm = unsafe { *self.imms.get_unchecked(idx) } as u32;
            pc = pc.wrapping_add(8);
            cycle += 1;
            match op {
                LI => ax = ld4!(ax),
                LEA => ax = bp.wrapping_add(imm),
                IMM => ax = imm,
                PSH => {
                    sp = sp.wrapping_sub(STR);
                    st4!(sp, ax);
                }
                ADD => {
                    ax = ld4!(sp).wrapping_add(ax);
                    sp = sp.wrapping_add(STR);
                }
                SUB => {
                    ax = ld4!(sp).wrapping_sub(ax);
                    sp = sp.wrapping_add(STR);
                }
                SI => {
                    let dst = ld4!(sp);
                    st4!(dst, ax);
                    sp = sp.wrapping_add(STR);
                }
                LC => {
                    let b = unsafe { *self.mem.get_unchecked(ax as usize) };
                    ax = b as i8 as i32 as u32;
                }
                SC => {
                    let dst = ld4!(sp);
                    unsafe {
                        *self.mem.get_unchecked_mut(dst as usize) = (ax & 0xFF) as u8;
                    }
                    sp = sp.wrapping_add(STR);
                }
                JMP => pc = imm.wrapping_mul(8),
                BZ => {
                    if ax == 0 {
                        pc = imm.wrapping_mul(8);
                    }
                }
                BNZ => {
                    if ax != 0 {
                        pc = imm.wrapping_mul(8);
                    }
                }
                JSR => {
                    sp = sp.wrapping_sub(STR);
                    st4!(sp, pc);
                    pc = imm.wrapping_mul(8);
                }
                ENT => {
                    sp = sp.wrapping_sub(STR);
                    st4!(sp, bp);
                    bp = sp;
                    sp = sp.wrapping_sub(imm);
                }
                ADJ => sp = sp.wrapping_add(imm),
                LEV => {
                    sp = bp;
                    bp = ld4!(sp);
                    sp = sp.wrapping_add(STR);
                    pc = ld4!(sp);
                    sp = sp.wrapping_add(STR);
                }
                MUL => {
                    let x = ld4!(sp) as i32;
                    ax = x.wrapping_mul(ax as i32) as u32;
                    sp = sp.wrapping_add(STR);
                }
                EQ => {
                    ax = (ld4!(sp) == ax) as u32;
                    sp = sp.wrapping_add(STR);
                }
                NE => {
                    ax = (ld4!(sp) != ax) as u32;
                    sp = sp.wrapping_add(STR);
                }
                LT => {
                    ax = ((ld4!(sp) as i32) < ax as i32) as u32;
                    sp = sp.wrapping_add(STR);
                }
                GT => {
                    ax = ((ld4!(sp) as i32) > ax as i32) as u32;
                    sp = sp.wrapping_add(STR);
                }
                LE => {
                    ax = ((ld4!(sp) as i32) <= ax as i32) as u32;
                    sp = sp.wrapping_add(STR);
                }
                GE => {
                    ax = ((ld4!(sp) as i32) >= ax as i32) as u32;
                    sp = sp.wrapping_add(STR);
                }
                AND => {
                    ax = ld4!(sp) & ax;
                    sp = sp.wrapping_add(STR);
                }
                OR => {
                    ax = ld4!(sp) | ax;
                    sp = sp.wrapping_add(STR);
                }
                XOR => {
                    ax = ld4!(sp) ^ ax;
                    sp = sp.wrapping_add(STR);
                }
                SHL => {
                    ax = ld4!(sp).wrapping_shl(ax & 31);
                    sp = sp.wrapping_add(STR);
                }
                SHR => {
                    let x = ld4!(sp) as i32;
                    ax = (x >> (ax & 31)) as u32;
                    sp = sp.wrapping_add(STR);
                }
                DIV => {
                    let x = ld4!(sp) as i32;
                    let y = ax as i32;
                    ax = if y != 0 { x.wrapping_div(y) as u32 } else { 0 };
                    sp = sp.wrapping_add(STR);
                }
                MOD => {
                    let x = ld4!(sp) as i32;
                    let y = ax as i32;
                    ax = if y != 0 { x.wrapping_rem(y) as u32 } else { 0 };
                    sp = sp.wrapping_add(STR);
                }
                OPEN | READ | CLOS | PRTF | LSEEK | FSTAT | PUTCHAR | GETCHAR => {
                    // syscall goes through the shared (W-generic) path.
                    self.ax = ax as u64;
                    self.sp = sp as u64;
                    self.bp = bp as u64;
                    self.pc = pc as u64;
                    self.cycle = cycle;
                    let argc = self.argc_at.get(idx).copied().unwrap_or(0);
                    self.syscall(op, argc, host);
                    ax = self.ax as u32;
                    sp = self.sp as u32;
                    bp = self.bp as u32;
                    pc = self.pc as u32;
                }
                EXIT | MALC => {
                    self.halted = true;
                    self.exit_code = ax as i32 as i64;
                    break;
                }
                NOP => {}
                _ => {
                    self.halted = true;
                    self.exit_code = -2;
                    break;
                }
            }
        }
        self.ax = ax as u64;
        self.sp = sp as u64;
        self.bp = bp as u64;
        self.pc = pc as u64;
        self.cycle = cycle;
    }
}

// -------------------------------------------------------------------------
// A tiny growable byte buffer so the VM core needs no `Vec` from std/alloc on
// wasm. Backed by a fixed small stack array + spill; sizes here are bounded
// (printf output, format specs) so a modest inline capacity plus a heap spill
// via the `alloc` crate when available keeps it simple. We use a plain heap Vec
// under `std`/`alloc`; on bare wasm we still have `alloc` (see lib.rs global
// allocator), so this is just a thin newtype for clarity.
// -------------------------------------------------------------------------
extern crate alloc;
use alloc::vec::Vec as StdVec;

#[allow(non_camel_case_types)]
struct alloc_vec(StdVec<u8>);
impl alloc_vec {
    fn new() -> Self {
        alloc_vec(StdVec::new())
    }
    fn push(&mut self, b: u8) {
        self.0.push(b);
    }
    fn extend(&mut self, s: &[u8]) {
        self.0.extend_from_slice(s);
    }
    fn as_slice(&self) -> &[u8] {
        &self.0
    }
    fn len(&self) -> usize {
        self.0.len()
    }
}

// ---- printf field formatting (matches Python %-operator on latin-1) --------
struct Spec {
    left: bool,
    plus: bool,
    space: bool,
    zero: bool,
    alt: bool,
    width: usize,
    prec: Option<usize>,
}
fn parse_spec(spec: &[u8]) -> Spec {
    let mut s = Spec {
        left: false,
        plus: false,
        space: false,
        zero: false,
        alt: false,
        width: 0,
        prec: None,
    };
    let mut i = 1;
    while i < spec.len() {
        match spec[i] {
            b'-' => s.left = true,
            b'+' => s.plus = true,
            b' ' => s.space = true,
            b'0' => s.zero = true,
            b'#' => s.alt = true,
            _ => break,
        }
        i += 1;
    }
    let mut w = 0usize;
    while i < spec.len() && spec[i].is_ascii_digit() {
        w = w * 10 + (spec[i] - b'0') as usize;
        i += 1;
    }
    s.width = w;
    if i < spec.len() && spec[i] == b'.' {
        i += 1;
        let mut p = 0usize;
        while i < spec.len() && spec[i].is_ascii_digit() {
            p = p * 10 + (spec[i] - b'0') as usize;
            i += 1;
        }
        s.prec = Some(p);
    }
    s
}

fn push_dec(out: &mut StdVec<u8>, mut mag: u128) {
    if mag == 0 {
        out.push(b'0');
        return;
    }
    let mut tmp = [0u8; 40];
    let mut n = 0;
    while mag > 0 {
        tmp[n] = b'0' + (mag % 10) as u8;
        mag /= 10;
        n += 1;
    }
    for k in (0..n).rev() {
        out.push(tmp[k]);
    }
}

fn push_hex_plain(out: &mut alloc_vec, val: u64) {
    out.extend(b"0x");
    if val == 0 {
        out.push(b'0');
        return;
    }
    let mut tmp = [0u8; 16];
    let mut v = val;
    let mut n = 0;
    while v > 0 {
        let d = (v & 0xF) as u8;
        tmp[n] = if d < 10 { b'0' + d } else { b'a' + d - 10 };
        v >>= 4;
        n += 1;
    }
    for k in (0..n).rev() {
        out.push(tmp[k]);
    }
}

fn pad_and_push(out: &mut alloc_vec, s: &Spec, sign: &[u8], digits: &[u8], zero_ok: bool) {
    let body_len = sign.len() + digits.len();
    if body_len >= s.width {
        out.extend(sign);
        out.extend(digits);
        return;
    }
    let pad = s.width - body_len;
    if s.left {
        out.extend(sign);
        out.extend(digits);
        for _ in 0..pad {
            out.push(b' ');
        }
    } else if s.zero && zero_ok {
        out.extend(sign);
        for _ in 0..pad {
            out.push(b'0');
        }
        out.extend(digits);
    } else {
        for _ in 0..pad {
            out.push(b' ');
        }
        out.extend(sign);
        out.extend(digits);
    }
}

fn fmt_int(out: &mut alloc_vec, spec: &[u8], val: i128, unsigned: bool) {
    let s = parse_spec(spec);
    let neg = !unsigned && val < 0;
    let mag: u128 = if neg { val.unsigned_abs() } else { val as u128 };
    let mut dv: StdVec<u8> = StdVec::new();
    push_dec(&mut dv, mag);
    if let Some(p) = s.prec {
        if dv.len() < p {
            let mut z: StdVec<u8> = StdVec::new();
            for _ in 0..(p - dv.len()) {
                z.push(b'0');
            }
            z.extend_from_slice(&dv);
            dv = z;
        }
        if p == 0 && mag == 0 {
            dv.clear();
        }
    }
    let sign: &[u8] = if neg {
        b"-"
    } else if s.plus {
        b"+"
    } else if s.space {
        b" "
    } else {
        b""
    };
    let zero_ok = s.prec.is_none();
    pad_and_push(out, &s, sign, &dv, zero_ok);
}

fn fmt_hex(out: &mut alloc_vec, spec: &[u8], val: u64, conv: u8) {
    let s = parse_spec(spec);
    let mut dv: StdVec<u8> = StdVec::new();
    if val == 0 {
        dv.push(b'0');
    } else {
        let mut tmp = [0u8; 16];
        let mut v = val;
        let mut n = 0;
        while v > 0 {
            let d = (v & 0xF) as u8;
            tmp[n] = if d < 10 {
                b'0' + d
            } else if conv == b'X' {
                b'A' + d - 10
            } else {
                b'a' + d - 10
            };
            v >>= 4;
            n += 1;
        }
        for k in (0..n).rev() {
            dv.push(tmp[k]);
        }
    }
    if let Some(p) = s.prec {
        if dv.len() < p {
            let mut z: StdVec<u8> = StdVec::new();
            for _ in 0..(p - dv.len()) {
                z.push(b'0');
            }
            z.extend_from_slice(&dv);
            dv = z;
        }
        if p == 0 && val == 0 {
            dv.clear();
        }
    }
    let mut prefix: StdVec<u8> = StdVec::new();
    if s.alt && val != 0 {
        prefix.push(b'0');
        prefix.push(conv);
    }
    let zero_ok = s.prec.is_none();
    pad_and_push(out, &s, &prefix, &dv, zero_ok);
}

fn fmt_str(out: &mut alloc_vec, spec: &[u8], sval: &[u8]) {
    let s = parse_spec(spec);
    let text: &[u8] = if let Some(p) = s.prec {
        &sval[..p.min(sval.len())]
    } else {
        sval
    };
    if text.len() >= s.width {
        out.extend(text);
        return;
    }
    let pad = s.width - text.len();
    if s.left {
        out.extend(text);
        for _ in 0..pad {
            out.push(b' ');
        }
    } else {
        for _ in 0..pad {
            out.push(b' ');
        }
        out.extend(text);
    }
}
