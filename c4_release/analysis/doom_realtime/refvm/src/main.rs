// ===========================================================================
// c4draft -- native Rust c4-ISA speculative DRAFT VM.
//
// Executes the EXACT SAME C4IMG32 bytecode as id_port/c4vm32.py (the 32-bit
// c4-ISA interpreter) and the native ./c4, and is BYTE-IDENTICAL to them:
// 32-bit two's-complement VALUE width, 8-byte ADDRESSING stride, byte-addressable
// memory, the same op/PC/SP/BP/AX trace, and the same final stdout.
//
// It is the "speculative draft" that feeds the c4_min transformer VERIFIER: the
// draft races ahead on the CPU and emits, per executed step, a compact candidate
// frame (the DELTA the transformer must check).  Two run surfaces:
//
//   run     : fastest raw execution (no per-step observation).      [--mode run]
//   capture : run + emit one draft-frame DELTA per step into a       [--mode capture]
//             pre-allocated CONTIGUOUS buffer (no per-step alloc,
//             no formatting) that a host/GPU decoder consumes directly.
//
// The whole point of the split is that the transformer, once it is pushed to its
// FLOP bound (~142M steps/s), makes the draft's FRAME-CAPTURE the wall -- so the
// capture path must stay allocation-free and formatting-free.
//
// CPU/Rust only.  No GPU, no model.
// ===========================================================================

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::time::Instant;

// ---- ISA opcodes (must match c4vm32.py) -----------------------------------
const LEA: u8 = 0;
const IMM: u8 = 1;
const JMP: u8 = 2;
const JSR: u8 = 3;
const BZ: u8 = 4;
const BNZ: u8 = 5;
const ENT: u8 = 6;
const ADJ: u8 = 7;
const LEV: u8 = 8;
const LI: u8 = 9;
const LC: u8 = 10;
const SI: u8 = 11;
const SC: u8 = 12;
const PSH: u8 = 13;
const OR: u8 = 14;
const XOR: u8 = 15;
const AND: u8 = 16;
const EQ: u8 = 17;
const NE: u8 = 18;
const LT: u8 = 19;
const GT: u8 = 20;
const LE: u8 = 21;
const GE: u8 = 22;
const SHL: u8 = 23;
const SHR: u8 = 24;
const ADD: u8 = 25;
const SUB: u8 = 26;
const MUL: u8 = 27;
const DIV: u8 = 28;
const MOD: u8 = 29;
const OPEN: u8 = 30;
const READ: u8 = 31;
const CLOS: u8 = 32;
const PRTF: u8 = 33;
const MALC: u8 = 34;
const _FREE: u8 = 35;
const _MSET: u8 = 36;
const _MCMP: u8 = 37;
const EXIT: u8 = 38;
const NOP: u8 = 39;
const LSEEK: u8 = 40;
const FSTAT: u8 = 41;
const GETCHAR: u8 = 64;
const PUTCHAR: u8 = 65;

// ---- superinstructions (fused hot opcode pairs; see below) ----------------
// These are synthetic opcodes >= 200 written into a *private* dispatch stream.
// They never appear in a C4IMG32 image and are byte-identical in effect to the
// pair they replace (proven by the exactness gate).
const SI_PSH_IMM: u8 = 200; // PSH ; IMM c     (push AX, then AX=c)
const SI_LEA_LI: u8 = 201; //  LEA off ; LI    (AX = *(bp+off))
const SI_IMM_PSH: u8 = 202; // IMM c ; PSH      (AX=c, push c)   [not used: order]
const SI_LI_PSH: u8 = 203; //  LI ; PSH         (AX=*AX, push)
const SI_PSH_LEA: u8 = 204; // PSH ; LEA off    (push AX, AX=bp+off)
const SI_ADD_LI: u8 = 205; //  ADD ; LI         (AX = *(pop+AX))

// addressing stride and value width
const STRIDE: u32 = 8;
const MASK: u32 = 0xFFFF_FFFF; // -1 sentinel for syscall returns

const MAGIC: &[u8; 8] = b"C4IMG32\0";
const HDR_SIZE: usize = 32;
const REC_SIZE: usize = 9;

// =====================  IMAGE LOADER  ======================================
struct Image {
    n_code: usize,
    // Structure-of-arrays decode for cache-friendly dispatch.
    ops: Vec<u8>,
    imms: Vec<i64>,
    data: Vec<u8>,
    data_base: u32,
    stack_top: u32,
    mem_size: u32,
    // syscall arg-count per code index (sparse; most sites are 0)
    argc_at: Vec<u32>, // indexed by code idx, 0 if none / not a syscall site
}

fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
fn rd_i64(b: &[u8], off: usize) -> i64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[off..off + 8]);
    i64::from_le_bytes(a)
}

fn load_image(path: &str) -> io::Result<Image> {
    let mut raw = Vec::new();
    File::open(path)?.read_to_end(&mut raw)?;
    if &raw[..8] != MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("bad magic {:?}", &raw[..8]),
        ));
    }
    let n_code = rd_u32(&raw, 8) as usize;
    let n_data = rd_u32(&raw, 12) as usize;
    let data_base = rd_u32(&raw, 16);
    let stack_top = rd_u32(&raw, 20);
    let mem_size = rd_u32(&raw, 24);
    let n_argc = rd_u32(&raw, 28) as usize;

    let mut ops = vec![0u8; n_code];
    let mut imms = vec![0i64; n_code];
    let mut off = HDR_SIZE;
    for i in 0..n_code {
        ops[i] = raw[off]; // op:u8 (i8 in writer, but 0..=65 & 200 never negative here)
        imms[i] = rd_i64(&raw, off + 1);
        off += REC_SIZE;
    }
    let data = raw[off..off + n_data].to_vec();
    off += n_data;
    let mut argc_at = vec![0u32; n_code];
    for _ in 0..n_argc {
        let idx = rd_u32(&raw, off) as usize;
        let ac = rd_u32(&raw, off + 4);
        argc_at[idx] = ac;
        off += 8;
    }
    Ok(Image {
        n_code,
        ops,
        imms,
        data,
        data_base,
        stack_top,
        mem_size,
        argc_at,
    })
}

// =====================  THE VM  ============================================
struct Vm {
    mem: Vec<u8>,
    ops: Vec<u8>,
    imms: Vec<i64>,
    argc_at: Vec<u32>,
    n_code: usize,
    ax: u32,
    sp: u32,
    bp: u32,
    pc: u32, // byte PC, counts in 8-byte instruction units
    cycle: u64,
    iters: u64, // dispatch iterations (< cycle when superinstructions fire)
    macro_steps: u64,   // render-superinstruction macro steps taken (loopfuse)
    folded_cycles: u64, // real cycles the macros stood in for (report only)
    halted: bool,
    exit_code: i32,
    stdout: Vec<u8>,
    // HOST-OFFLOADED PRESENT (loopfuse --host-present):
    // the last framebuffer the blit macro READ straight from VM memory instead
    // of hex-emitting it. `presented` holds the exact 64000 bytes the emit loop
    // would have dumped; `present_count` counts frames presented.
    presented: Vec<u8>,
    present_count: u64,
    host_present: bool,
    // keys mode: the key host scans every byte as it is printed; the stdout buffer is not
    // kept (it grew ~128 KB per frame: 1.8 GB after a 15k-frame soak replay)
    drop_stdout: bool,
    // cumulative logical step count at the end of each present (I_FinishUpdate);
    // steady per-frame steps = present_boundaries[n] - present_boundaries[n-1].
    present_boundaries: Vec<u64>,
    // cumulative folded per-op cycles at each present boundary.  The BASELINE
    // steady-frame step count (no fusion) for frame n is
    //   (present_boundaries[n]-present_boundaries[n-1])   // loopfuse logical steps
    // + (folded_boundaries[n]-folded_boundaries[n-1])     // the cycles macros hid
    folded_boundaries: Vec<u64>,
    // cumulative count of BLIT (I_FinishUpdate emit) macro-steps at each present
    // boundary.  With HOST-PRESENT these emit steps are offloaded to the host
    // (read FB from memory), so the TRANSFORMER's per-frame step count is
    //   loopfuse_steps_per_frame - (blit_boundaries[n]-blit_boundaries[n-1]).
    blit_boundaries: Vec<u64>,
    // cumulative count of COPY (V_DrawPatch) macro-steps at each present boundary
    // -- the render-macro (DRAWSPAN) steps that remain in the verifier stream.
    copy_boundaries: Vec<u64>,
    // file table
    files: Vec<Option<File>>, // index = fd
    next_fd: i32,
    stdin: Vec<u8>,
    stdin_pos: usize,
    /// keys-mode host input rule (doom_rt io.rs Host / LiteHost) when Some
    host: Option<KeyHost>,
}

/// The interactive host rule of doom_indefinite/common.py (ported in doom_rt src/io.rs):
/// batch 0 is pending at boot; each completed frame line (>= 100,000 bytes, 64-byte lowercase
/// hex prefix) owes the next batch; a fd-0 READ takes up to n pending bytes and only THEN
/// appends the owed batches.  Here the batches come from a file (the committed input log of a
/// pipeline run), so the run is reproducible.  Also hashes every frame and stops after N.
/// *[draft -- AI-written, pending review]*
struct KeyHost {
    batches: std::collections::HashMap<u32, Vec<u8>>,
    pending: Vec<u8>,
    owed: Vec<u32>,
    frames: u32,
    line: Vec<u8>,
    line_len: u64,
    want_frames: u32,
    hashes: Vec<String>,
    out_path: String,
}
impl KeyHost {
    fn batch(&self, k: u32) -> Vec<u8> {
        self.batches.get(&k).cloned().unwrap_or_else(|| vec![0xff, 0x00])
    }
    fn after_output(&mut self, bytes: &[u8]) {
        for &c in bytes {
            if c == b'\n' {
                let hexp = self.line.len() >= 64 && self.line[..64].iter().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(b));
                if self.line_len >= 100000 && hexp {
                    self.frames += 1;
                    self.owed.push(self.frames);
                    let px = fromhex(&self.line);
                    self.hashes.push(px.map(|p| sha256_hex(&p)).unwrap_or_else(|| "null".into()));
                    // one line per frame as it completes (kept if the reference stops early)
                    {
                        use std::io::Write as _;
                        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(format!("{}.partial", self.out_path)).unwrap();
                        let _ = writeln!(f, "{} {}", self.hashes.len() - 1, self.hashes.last().unwrap());
                    }
                    // REFVM_HEAPWATCH=N: every N frames, print the highest non-zero 4 KiB page
                    // below 0x0e000000 (the bump heap's high-water mark; the stack lives at 256 MB)
                    if let Some(n) = std::env::var("REFVM_HEAPWATCH").ok().and_then(|v| v.parse::<u32>().ok()) {
                        let m = unsafe { DIAG_MEM };
                        if n > 0 && self.frames % n == 0 && !m.is_null() {
                            let mut hi = 0usize;
                            let mut nz_pages = 0usize;
                            for pg in 0..(0x0e000000usize >> 12) {
                                let s = unsafe { std::slice::from_raw_parts(m.add(pg << 12), 4096) };
                                if s.iter().any(|&b| b != 0) {
                                    hi = pg;
                                    nz_pages += 1;
                                }
                            }
                            eprintln!("heapwatch frame {} high_page_addr {:#x} nonzero_pages {}", self.frames, hi << 12, nz_pages);
                            #[allow(static_mut_refs)]
                            if let Some(ms) = unsafe { MALLOC_SITES.take() } {
                                let mut v: Vec<_> = ms.into_iter().collect();
                                v.sort_by_key(|x| std::cmp::Reverse(x.1 .1));
                                for (site, (c, by)) in v.iter().take(12) {
                                    eprintln!("  malloc site {site}: {c} calls, {by} bytes in the last {n} frames");
                                }
                            }
                        }
                    }
                    if self.hashes.len() as u32 >= self.want_frames {
                        let list: Vec<String> = self.hashes.iter().enumerate().map(|(k, h)| format!("{{\"k\":{k},\"sha256\":\"{h}\"}}")).collect();
                        std::fs::write(&self.out_path, format!("{{\"what\":\"refvm (c4draft + the host input rule) frame hashes\",\"frames\":[{}]}}", list.join(","))).unwrap();
                        eprintln!("refvm: {} frames written to {}", self.hashes.len(), self.out_path);
                        std::process::exit(0);
                    }
                }
                self.line.clear();
                self.line_len = 0;
            } else {
                self.line.push(c);
                self.line_len += 1;
            }
        }
    }
}
fn fromhex(line: &[u8]) -> Option<Vec<u8>> {
    // REFVM_WORDHEX=1 (opt-in word-hex images, docs/DOOM_STEPS_OPT.md §8): 16,000 words printed
    // with printf "%08x"; pixels 4j+3, 4j+2, 4j+1, 4j per 8 chars
    if std::env::var("REFVM_WORDHEX").map(|v| v == "1").unwrap_or(false) && line.len() == 128000 {
        let mut px = fromhex_raw(line)?;
        for w in px.chunks_mut(4) {
            w.reverse();
        }
        return Some(px);
    }
    // REFVM_PLANAR=1 (lean images): the frame line is the low-nibble plane then the high-nibble
    // plane; the frame's bytes are pixel i = hex(line[64000 + i]) * 16 + hex(line[i])
    if std::env::var("REFVM_PLANAR").map(|v| v == "1").unwrap_or(false) && line.len() == 128000 {
        let mut inter = vec![0u8; 128000];
        for i in 0..64000 {
            inter[2 * i] = line[64000 + i];
            inter[2 * i + 1] = line[i];
        }
        return fromhex_raw(&inter);
    }
    fromhex_raw(line)
}
fn fromhex_raw(line: &[u8]) -> Option<Vec<u8>> {
    let h = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    };
    let mut out = Vec::with_capacity(line.len() / 2);
    let mut i = 0;
    while i < line.len() {
        let c = line[i];
        if matches!(c, 9 | 10 | 11 | 12 | 13 | 32) {
            i += 1;
            continue;
        }
        if i + 1 >= line.len() {
            return None;
        }
        out.push((h(c)? << 4) | h(line[i + 1])?);
        i += 2;
    }
    Some(out)
}

impl Vm {
    fn new(img: &Image, stdin: Vec<u8>) -> Vm {
        let mut mem = vec![0u8; img.mem_size as usize];
        let db = img.data_base as usize;
        mem[db..db + img.data.len()].copy_from_slice(&img.data);
        Vm {
            mem,
            ops: img.ops.clone(),
            imms: img.imms.clone(),
            argc_at: img.argc_at.clone(),
            n_code: img.n_code,
            ax: 0,
            sp: img.stack_top,
            bp: img.stack_top,
            pc: 0,
            cycle: 0,
            iters: 0,
            macro_steps: 0,
            folded_cycles: 0,
            halted: false,
            exit_code: 0,
            stdout: Vec::with_capacity(1 << 20),
            presented: Vec::new(),
            present_count: 0,
            host_present: false,
            drop_stdout: false,
            present_boundaries: Vec::new(),
            folded_boundaries: Vec::new(),
            blit_boundaries: Vec::new(),
            copy_boundaries: Vec::new(),
            files: Vec::new(),
            next_fd: 3,
            stdin,
            stdin_pos: 0,
            host: None,
        }
    }

    // ---- memory helpers (little-endian, 4-byte VALUE) ----
    #[inline(always)]
    fn ld(&self, addr: u32) -> u32 {
        let a = addr as usize;
        u32::from_le_bytes([
            self.mem[a],
            self.mem[a + 1],
            self.mem[a + 2],
            self.mem[a + 3],
        ])
    }
    #[inline(always)]
    fn st(&mut self, addr: u32, val: u32) {
        let a = addr as usize;
        self.mem[a..a + 4].copy_from_slice(&val.to_le_bytes());
    }

    fn cstr(&self, addr: u32) -> &[u8] {
        let a = addr as usize;
        let mut end = a;
        while end < self.mem.len() && self.mem[end] != 0 {
            end += 1;
        }
        &self.mem[a..end]
    }

    // ---- syscalls (identical to c4vm32.py) ----
    fn syscall(&mut self, op: u8, argc: u32) {
        // args at [sp], [sp+STRIDE], ...; arg0 deepest (highest addr).
        // argv[k] = ld(sp + STRIDE*(argc-1-k))
        let mut argv = [0u32; 8];
        let n = argc as usize;
        for k in 0..n {
            argv[k] = self.ld(self.sp.wrapping_add(STRIDE * (argc - 1 - k as u32)));
        }
        let r: u32 = match op {
            OPEN => self.sys_open(&argv),
            READ => self.sys_read(&argv),
            CLOS => self.sys_close(&argv),
            PRTF => {
                let before = self.stdout.len();
                let r = self.sys_printf(&argv, n);
                if self.host.is_some() {
                    let out = self.stdout[before..].to_vec();
                    self.host.as_mut().unwrap().after_output(&out);
                    if self.drop_stdout {
                        self.stdout.truncate(before);
                    }
                }
                r
            }
            LSEEK => self.sys_lseek(&argv),
            FSTAT => self.sys_fstat(&argv),
            PUTCHAR => {
                let b = (argv[0] & 0xFF) as u8;
                if !self.drop_stdout {
                    self.stdout.push(b);
                }
                if let Some(h) = self.host.as_mut() {
                    h.after_output(&[b]);
                }
                argv[0]
            }
            GETCHAR => {
                if self.stdin_pos < self.stdin.len() {
                    let c = self.stdin[self.stdin_pos] as u32;
                    self.stdin_pos += 1;
                    c
                } else {
                    MASK // -1
                }
            }
            _ => panic!("unknown syscall op {}", op),
        };
        self.ax = r;
    }

    fn sys_open(&mut self, argv: &[u32; 8]) -> u32 {
        let path = self.cstr(argv[0]).to_vec();
        let pstr = String::from_utf8_lossy(&path).into_owned();
        match File::open(&pstr) {
            Ok(f) => {
                let fd = self.next_fd;
                self.next_fd += 1;
                let idx = fd as usize;
                if self.files.len() <= idx {
                    self.files.resize_with(idx + 1, || None);
                }
                self.files[idx] = Some(f);
                fd as u32
            }
            Err(_) => MASK, // -1
        }
    }

    fn sys_read(&mut self, argv: &[u32; 8]) -> u32 {
        let fd = argv[0] as i32;
        let buf = argv[1] as usize;
        let n = argv[2] as usize;
        if fd == 0 && self.host.is_some() {
            let h = self.host.as_mut().unwrap();
            let take = n.min(h.pending.len());
            let chunk: Vec<u8> = h.pending.drain(..take).collect();
            let owed = std::mem::take(&mut h.owed);
            for k in owed {
                let b = h.batch(k);
                h.pending.extend_from_slice(&b);
            }
            self.mem[buf..buf + take].copy_from_slice(&chunk);
            return take as u32;
        }
        if fd == 0 {
            let avail = self.stdin.len() - self.stdin_pos.min(self.stdin.len());
            let take = n.min(avail);
            let start = self.stdin_pos;
            self.mem[buf..buf + take].copy_from_slice(&self.stdin[start..start + take]);
            self.stdin_pos += take;
            return take as u32;
        }
        let idx = fd as usize;
        if idx >= self.files.len() || self.files[idx].is_none() {
            return MASK;
        }
        let mut tmp = vec![0u8; n];
        let got = {
            let f = self.files[idx].as_mut().unwrap();
            f.read(&mut tmp).unwrap_or(0)
        };
        self.mem[buf..buf + got].copy_from_slice(&tmp[..got]);
        got as u32
    }

    fn sys_close(&mut self, argv: &[u32; 8]) -> u32 {
        let idx = argv[0] as usize;
        if idx < self.files.len() {
            self.files[idx] = None;
        }
        0
    }

    fn sys_lseek(&mut self, argv: &[u32; 8]) -> u32 {
        let idx = argv[0] as usize;
        let off = argv[1] as i32 as i64;
        let whence = argv[2];
        if idx >= self.files.len() || self.files[idx].is_none() {
            return MASK;
        }
        let f = self.files[idx].as_mut().unwrap();
        let seek = match whence {
            0 => SeekFrom::Start(off as u64),
            1 => SeekFrom::Current(off),
            2 => SeekFrom::End(off),
            _ => SeekFrom::Start(off as u64),
        };
        match f.seek(seek) {
            Ok(p) => p as u32,
            Err(_) => MASK,
        }
    }

    fn sys_fstat(&mut self, argv: &[u32; 8]) -> u32 {
        let idx = argv[0] as usize;
        let stbuf = argv[1];
        if idx >= self.files.len() || self.files[idx].is_none() {
            return MASK;
        }
        let size = {
            let f = self.files[idx].as_mut().unwrap();
            let pos = f.stream_position().unwrap_or(0);
            let end = f.seek(SeekFrom::End(0)).unwrap_or(0);
            let _ = f.seek(SeekFrom::Start(pos));
            end
        };
        self.st(stbuf, size as u32);
        0
    }

    // printf: byte-exact port of c4vm32._printf.
    fn sys_printf(&mut self, argv: &[u32; 8], _argc: usize) -> u32 {
        let fmt = self.cstr(argv[0]).to_vec();
        let mut out: Vec<u8> = Vec::new();
        let mut ai = 1usize;
        let mut i = 0usize;
        let n = fmt.len();
        while i < n {
            let c = fmt[i];
            if c != b'%' {
                out.push(c);
                i += 1;
                continue;
            }
            i += 1;
            let mut spec: Vec<u8> = vec![b'%'];
            while i < n && matches!(fmt[i], b'-' | b'+' | b' ' | b'0' | b'#') {
                spec.push(fmt[i]);
                i += 1;
            }
            while i < n && fmt[i].is_ascii_digit() {
                spec.push(fmt[i]);
                i += 1;
            }
            if i < n && fmt[i] == b'.' {
                spec.push(fmt[i]);
                i += 1;
                while i < n && fmt[i].is_ascii_digit() {
                    spec.push(fmt[i]);
                    i += 1;
                }
            }
            while i < n && matches!(fmt[i], b'l' | b'h' | b'L' | b'q' | b'j' | b'z' | b't') {
                i += 1;
            }
            if i >= n {
                break;
            }
            let conv = fmt[i];
            i += 1;
            if conv == b'%' {
                out.push(b'%');
                continue;
            }
            let arg = if ai < argv.len() { argv[ai] } else { 0 };
            ai += 1;
            match conv {
                b'd' | b'i' => fmt_int(&mut out, &spec, arg as i32 as i64, conv),
                b'u' => fmt_int(&mut out, &spec, arg as i64, b'u'),
                b'x' | b'X' => fmt_hex(&mut out, &spec, arg, conv),
                b'c' => out.push((arg & 0xFF) as u8),
                b'p' => {
                    out.extend_from_slice(format!("0x{:x}", arg).as_bytes());
                }
                b's' => {
                    let sval = self.cstr(arg).to_vec();
                    fmt_str(&mut out, &spec, &sval);
                }
                _ => {
                    out.push(b'%');
                    out.push(conv);
                }
            }
        }
        let len = out.len() as u32;
        self.stdout.extend_from_slice(&out);
        len
    }
}

// ---- printf field formatting (matches Python %-operator on latin-1) --------
// Parse a spec of the form %[-+ 0#][width][.prec] and apply to the value/text.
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
    // spec starts with '%'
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

fn pad_and_push(out: &mut Vec<u8>, s: &Spec, sign: &[u8], digits: &[u8], zero_ok: bool) {
    let body_len = sign.len() + digits.len();
    if body_len >= s.width {
        out.extend_from_slice(sign);
        out.extend_from_slice(digits);
        return;
    }
    let pad = s.width - body_len;
    if s.left {
        out.extend_from_slice(sign);
        out.extend_from_slice(digits);
        for _ in 0..pad {
            out.push(b' ');
        }
    } else if s.zero && zero_ok {
        out.extend_from_slice(sign);
        for _ in 0..pad {
            out.push(b'0');
        }
        out.extend_from_slice(digits);
    } else {
        for _ in 0..pad {
            out.push(b' ');
        }
        out.extend_from_slice(sign);
        out.extend_from_slice(digits);
    }
}

fn fmt_int(out: &mut Vec<u8>, spec: &[u8], val: i64, conv: u8) {
    let s = parse_spec(spec);
    let neg = conv != b'u' && val < 0;
    let mag: u64 = if conv == b'u' {
        (val as u32) as u64
    } else if neg {
        (val as i128).unsigned_abs() as u64
    } else {
        val as u64
    };
    let mut digits = mag.to_string().into_bytes();
    // precision on integers = minimum digit count (zero-pad the number)
    if let Some(p) = s.prec {
        if digits.len() < p {
            let mut z = vec![b'0'; p - digits.len()];
            z.extend_from_slice(&digits);
            digits = z;
        }
        if p == 0 && mag == 0 {
            digits.clear();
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
    // zero-padding is disabled when precision is given for integers
    let zero_ok = s.prec.is_none();
    pad_and_push(out, &s, sign, &digits, zero_ok);
}

fn fmt_hex(out: &mut Vec<u8>, spec: &[u8], val: u32, conv: u8) {
    let s = parse_spec(spec);
    let mut digits = if conv == b'X' {
        format!("{:X}", val).into_bytes()
    } else {
        format!("{:x}", val).into_bytes()
    };
    if let Some(p) = s.prec {
        if digits.len() < p {
            let mut z = vec![b'0'; p - digits.len()];
            z.extend_from_slice(&digits);
            digits = z;
        }
        if p == 0 && val == 0 {
            digits.clear();
        }
    }
    let mut prefix: Vec<u8> = Vec::new();
    if s.alt && val != 0 {
        prefix.push(b'0');
        prefix.push(conv); // 0x / 0X
    }
    let zero_ok = s.prec.is_none();
    pad_and_push(out, &s, &prefix, &digits, zero_ok);
}

fn fmt_str(out: &mut Vec<u8>, spec: &[u8], sval: &[u8]) {
    let s = parse_spec(spec);
    let text: &[u8] = if let Some(p) = s.prec {
        &sval[..p.min(sval.len())]
    } else {
        sval
    };
    if text.len() >= s.width {
        out.extend_from_slice(text);
        return;
    }
    let pad = s.width - text.len();
    if s.left {
        out.extend_from_slice(text);
        for _ in 0..pad {
            out.push(b' ');
        }
    } else {
        for _ in 0..pad {
            out.push(b' ');
        }
        out.extend_from_slice(text);
    }
}

include!("interp.rs");
include!("loopfuse.rs");

// =====================  CLI  ===============================================
fn sha256_hex(data: &[u8]) -> String {
    // minimal SHA-256 (no external crates).
    sha256::hex(data)
}

fn extract_frame(stdout: &[u8]) -> Option<&[u8]> {
    // last line >= 100000 chars whose first 64 chars are all hex.
    let mut frame: Option<&[u8]> = None;
    for line in stdout.split(|&b| b == b'\n') {
        if line.len() >= 100000 && line[..64].iter().all(|&c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()) {
            frame = Some(line);
        }
    }
    frame
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut image = String::new();
    let mut mode = "run".to_string();
    let mut cwd: Option<String> = None;
    let mut max_cycles: u64 = 2_000_000_000;
    let mut cap_out: Option<String> = None;
    let mut trace_out: Option<String> = None;
    let mut trace_stride: u64 = 1;
    let mut emit_frame = false;
    let mut no_fuse = false;
    let mut loopfuse = false; // render superinstructions: collapse inner pixel loops
    let mut host_present = false; // host-offloaded present: read FB from mem, skip emit
    let mut present_out: Option<String> = None; // dump the host-read framebuffer bytes
    let mut dump_stdout: Option<String> = None; // dump the VM stdout buffer (reference)
    let mut batch: u64 = 0; // >0 => resumable K-step draft-gen (double-buffer demo)
    let mut keys_path: Option<String> = None;
    let mut want_frames: u32 = u32::MAX;
    let mut frames_out: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                i += 1;
                mode = args[i].clone();
            }
            "--cwd" => {
                i += 1;
                cwd = Some(args[i].clone());
            }
            "--max-cycles" => {
                i += 1;
                max_cycles = args[i].parse().unwrap();
            }
            "--cap-out" => {
                i += 1;
                cap_out = Some(args[i].clone());
            }
            "--trace-out" => {
                i += 1;
                trace_out = Some(args[i].clone());
            }
            "--trace-stride" => {
                i += 1;
                trace_stride = args[i].parse().unwrap();
            }
            "--frame" => emit_frame = true,
            "--keys" => {
                i += 1;
                keys_path = Some(args[i].clone());
            }
            "--want-frames" => {
                i += 1;
                want_frames = args[i].parse().unwrap();
            }
            "--frames-out" => {
                i += 1;
                frames_out = Some(args[i].clone());
            }
            "--no-fuse" => no_fuse = true,
            "--loopfuse" => loopfuse = true,
            "--host-present" => {
                // implies --loopfuse (host-present is a mode of the blit macro)
                loopfuse = true;
                host_present = true;
            }
            "--present-out" => {
                i += 1;
                present_out = Some(args[i].clone());
            }
            "--dump-stdout" => {
                i += 1;
                dump_stdout = Some(args[i].clone());
            }
            "--batch" => {
                i += 1;
                batch = args[i].parse().unwrap();
            }
            s => image = s.to_string(),
        }
        i += 1;
    }
    if image.is_empty() {
        eprintln!("usage: c4draft IMAGE.c4img [--mode run|capture] [--cwd DIR] [--max-cycles N] [--cap-out FILE] [--trace-out FILE] [--trace-stride K] [--frame]");
        std::process::exit(2);
    }
    if let Some(d) = &cwd {
        std::env::set_current_dir(d).unwrap();
    }

    let img = load_image(&image).expect("load image");
    eprintln!(
        "loaded {}: {} instrs, {} data bytes",
        image,
        img.n_code,
        img.data.len()
    );

    let mut vm = Vm::new(&img, Vec::new());
    unsafe {
        DIAG_MEM = vm.mem.as_ptr();
        if let Some(i) = std::env::var("REFVM_MALLOC_IDX").ok().and_then(|v| v.parse::<u32>().ok()) {
            MALLOC_IDX = i;
        }
    }
    if let Some(kp) = &keys_path {
        // keys file: repeated (u32 batch index, u32 length, bytes), little-endian
        let b = std::fs::read(kp).expect("keys file");
        let mut batches = std::collections::HashMap::new();
        let mut o = 0usize;
        while o + 8 <= b.len() {
            let k = u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
            let l = u32::from_le_bytes(b[o + 4..o + 8].try_into().unwrap()) as usize;
            batches.insert(k, b[o + 8..o + 8 + l].to_vec());
            o += 8 + l;
        }
        let pending = batches.get(&0).cloned().unwrap_or_else(|| vec![0xff, 0x00]);
        vm.drop_stdout = dump_stdout.is_none();
        vm.host = Some(KeyHost { batches, pending, owed: Vec::new(), frames: 0, line: Vec::with_capacity(140000), line_len: 0, want_frames, hashes: Vec::new(), out_path: frames_out.clone().unwrap_or_else(|| "refvm_frames.json".into()) });
    }
    vm.host_present = host_present;

    let t0 = Instant::now();
    let capture = mode == "capture";
    let mut cap = if capture {
        Some(CaptureBuf::new(1 << 20))
    } else {
        None
    };

    // optional exact per-step trace (for the exactness gate) -- text, slow.
    let mut trace_file = trace_out
        .as_ref()
        .map(|p| io::BufWriter::new(File::create(p).unwrap()));

    if batch > 0 {
        // ---- PIPELINE / double-buffer demo -------------------------------
        // Resumable K-step draft-gen: fill buffer A with steps [t, t+K), hand it
        // to the (external) verifier, and -- while it verifies -- fill buffer B
        // with [t+K, t+2K).  Here we just alternate two pre-allocated buffers and
        // reuse each (clear len, keep capacity) so there is NO per-batch alloc.
        // A real caller would kick off verify(A) on another thread/stream before
        // the next fill.  run_capture RESUMES from persisted VM state, so exact
        // K-step batching composes with double buffering out of the box.
        let mut buf_a = CaptureBuf::new(batch as usize);
        let mut buf_b = CaptureBuf::new(batch as usize);
        let mut use_a = true;
        let mut nbatches: u64 = 0;
        let mut total_records: u64 = 0;
        while !vm.halted && vm.cycle < max_cycles {
            let target = (vm.cycle + batch).min(max_cycles);
            let cur = if use_a { &mut buf_a } else { &mut buf_b };
            cur.buf.clear();
            cur.count = 0;
            vm.run_capture(target, cur);
            total_records += cur.count;
            nbatches += 1;
            // (double-buffer handoff point: verify(cur) would run here on the
            //  OTHER thread while we flip and fill the alternate buffer)
            use_a = !use_a;
        }
        eprintln!(
            "  batch mode: {} batches of up to {} steps, {} total records (double-buffered, no per-batch alloc)",
            nbatches, batch, total_records
        );
    } else if trace_file.is_some() {
        vm.run_trace(max_cycles, trace_stride, trace_file.as_mut().unwrap());
    } else if capture {
        vm.run_capture(max_cycles, cap.as_mut().unwrap());
    } else if loopfuse {
        vm.run_loopfuse(max_cycles);
    } else if no_fuse {
        vm.run_nofuse(max_cycles);
    } else {
        vm.run(max_cycles);
    }
    let dt = t0.elapsed().as_secs_f64();
    let sps = vm.cycle as f64 / dt;
    eprintln!(
        "  ran {} cycles in {:.3}s ({:.3}M steps/s); halted={} exit={}  mode={}",
        vm.cycle,
        dt,
        sps / 1e6,
        vm.halted,
        vm.exit_code,
        mode
    );
    if vm.iters > 0 && vm.iters != vm.cycle {
        eprintln!(
            "  dispatch iters={} ({:.1}% of cycles; superinstructions folded {} steps)",
            vm.iters,
            100.0 * vm.iters as f64 / vm.cycle as f64,
            vm.cycle - vm.iters
        );
    }
    if vm.macro_steps > 0 {
        // render superinstructions COLLAPSE logical steps: vm.cycle already
        // counts each macro as 1.  The equivalent per-op step count (what the
        // baseline transformer would have had to verify) is cycle + folded - macro.
        let equiv = vm.cycle + vm.folded_cycles - vm.macro_steps;
        eprintln!(
            "  loopfuse: {} macro-step(s) stood in for {} per-op cycles; \
             logical steps {} -> {} (equiv per-op {}, {:.1}x fewer verifier steps)",
            vm.macro_steps,
            vm.folded_cycles,
            equiv,
            vm.cycle,
            equiv,
            equiv as f64 / vm.cycle as f64
        );
    }

    if let Some(c) = &cap {
        eprintln!(
            "  capture: {} frame records, {} bytes ({} B/step)",
            c.count,
            c.buf.len(),
            if c.count > 0 { c.buf.len() / c.count as usize } else { 0 }
        );
        if let Some(p) = &cap_out {
            File::create(p).unwrap().write_all(&c.buf).unwrap();
            eprintln!("  wrote capture buffer -> {}", p);
        }
    }

    // ---- present-boundary / per-frame step report -------------------------
    if !vm.present_boundaries.is_empty() {
        eprintln!("  present boundaries (cumulative loopfuse logical steps): {:?}",
            vm.present_boundaries);
        let pb = &vm.present_boundaries;
        let fb = &vm.folded_boundaries;
        let bb = &vm.blit_boundaries;
        let cb = &vm.copy_boundaries;
        // the emit path folded per frame = 64000 px * 58 ops + 7 (the failed test);
        // this is the ~3.71M-cycle I_FinishUpdate emit the host takes over.
        const EMIT_FOLDED: u64 = 64000 * 58 + 7; // 3,712,007
        for k in 1..pb.len() {
            let loopfuse_frame = pb[k] - pb[k - 1];
            let folded_frame = fb[k] - fb[k - 1];
            let baseline_frame = loopfuse_frame + folded_frame;
            let blit_steps = bb[k] - bb[k - 1]; // emit macro-steps (offloaded to host)
            let copy_steps = cb[k] - cb[k - 1]; // V_DrawPatch render-macro steps
            // HOST-PRESENT transformer per-frame steps: the emit blit macro-step is
            // executed by the HOST (read FB straight from memory), so it is NOT a
            // transformer/verifier step.  It also removes the ~3.71M emit CYCLES /
            // 128K putchar TOKEN-emits from the frame entirely.
            let host_present_frame = loopfuse_frame - blit_steps;
            let sim_steps = loopfuse_frame - blit_steps - copy_steps; // pure game-sim per-op
            eprintln!(
                "  FRAME[{}] steady per-frame VERIFIER steps: baseline={} | loopfuse={} | +host-present={}",
                k, baseline_frame, loopfuse_frame, host_present_frame
            );
            eprintln!(
                "           baseline->loopfuse {:.1}x (folded {} per-op cycles into macros: \
                 emit {} [I_FinishUpdate] + {} [V_DrawPatch])",
                baseline_frame as f64 / loopfuse_frame as f64, folded_frame,
                EMIT_FOLDED, folded_frame - EMIT_FOLDED
            );
            eprintln!(
                "           HOST-PRESENT: the {} emit macro-step(s) run on the HOST (read {}-byte FB \
                 from memory); the ~3.71M emit cycles / 128K putchar TOKEN-emits leave the verifier entirely",
                blit_steps, 320 * 200
            );
            eprintln!(
                "           residual {} host-present steps = {} game-sim per-op + {} V_DrawPatch render-macro (DRAWSPAN) steps",
                host_present_frame, sim_steps, copy_steps
            );
        }
    }
    // ---- host-present report + framebuffer dump ----------------------------
    if host_present {
        eprintln!(
            "  host-present: {} frame(s) presented (read straight from VM memory, \
             ZERO putchar emit steps); last framebuffer = {} bytes, sha256={}",
            vm.present_count,
            vm.presented.len(),
            sha256_hex(&vm.presented)
        );
    }
    if let Some(p) = &present_out {
        File::create(p).unwrap().write_all(&vm.presented).unwrap();
        eprintln!(
            "  wrote host-read framebuffer ({} bytes) -> {}",
            vm.presented.len(),
            p
        );
    }
    if let Some(p) = &dump_stdout {
        File::create(p).unwrap().write_all(&vm.stdout).unwrap();
        eprintln!("  wrote VM stdout buffer ({} bytes) -> {}", vm.stdout.len(), p);
    }

    // report final register state (machine-readable for the gate)
    eprintln!(
        "FINAL cycle={} pc={} sp={} bp={} ax={} exit={} stdout_len={} stdout_sha256={}{}",
        vm.cycle,
        vm.pc,
        vm.sp,
        vm.bp,
        vm.ax,
        vm.exit_code,
        vm.stdout.len(),
        sha256_hex(&vm.stdout),
        if vm.drop_stdout { " (keys mode: stdout not retained)" } else { "" }
    );

    if emit_frame {
        if let Some(frame) = extract_frame(&vm.stdout) {
            let mut with_nl = frame.to_vec();
            with_nl.push(b'\n');
            let digest = sha256_hex(&with_nl);
            println!("FRAME_LEN {}", frame.len());
            println!("FRAME_SHA256 {}", digest);
        } else {
            println!("FRAME_SHA256 none");
        }
    }
}

mod sha256 {
    // public-domain style minimal SHA-256, no deps.
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    pub fn hex(data: &[u8]) -> String {
        let mut h: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
            0x5be0cd19,
        ];
        let bitlen = (data.len() as u64).wrapping_mul(8);
        let mut msg = data.to_vec();
        msg.push(0x80);
        while msg.len() % 64 != 56 {
            msg.push(0);
        }
        msg.extend_from_slice(&bitlen.to_be_bytes());
        for chunk in msg.chunks_exact(64) {
            let mut w = [0u32; 64];
            for i in 0..16 {
                w[i] = u32::from_be_bytes([
                    chunk[i * 4],
                    chunk[i * 4 + 1],
                    chunk[i * 4 + 2],
                    chunk[i * 4 + 3],
                ]);
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[i - 7])
                    .wrapping_add(s1);
            }
            let mut a = h[0];
            let mut b = h[1];
            let mut c = h[2];
            let mut d = h[3];
            let mut e = h[4];
            let mut f = h[5];
            let mut g = h[6];
            let mut hh = h[7];
            for i in 0..64 {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ ((!e) & g);
                let t1 = hh
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(K[i])
                    .wrapping_add(w[i]);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let t2 = s0.wrapping_add(maj);
                hh = g;
                g = f;
                f = e;
                e = d.wrapping_add(t1);
                d = c;
                c = b;
                b = a;
                a = t1.wrapping_add(t2);
            }
            h[0] = h[0].wrapping_add(a);
            h[1] = h[1].wrapping_add(b);
            h[2] = h[2].wrapping_add(c);
            h[3] = h[3].wrapping_add(d);
            h[4] = h[4].wrapping_add(e);
            h[5] = h[5].wrapping_add(f);
            h[6] = h[6].wrapping_add(g);
            h[7] = h[7].wrapping_add(hh);
        }
        let mut out = String::with_capacity(64);
        for v in h.iter() {
            out.push_str(&format!("{:08x}", v));
        }
        out
    }
}
