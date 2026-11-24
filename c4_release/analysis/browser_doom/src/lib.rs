// lib.rs -- browser_doom c4 VM.
//
// Two build surfaces from ONE VM core (src/vm.rs):
//   * native (feature "std", default): the rlib is used by the CLI verifier in
//     src/main.rs (byte-exact gate vs c4vm.py).
//   * wasm32-unknown-unknown (--no-default-features): a `#![no_std]` cdylib that
//     exports a raw C ABI the hand-written JS glue drives -- no wasm-bindgen, no
//     std (the wasm32 std sysroot is not installed in this environment).
//
// The wasm module keeps ALL VM state in a single boxed struct behind a global
// pointer, and exposes: init, load_image, load_wad, step (n cycles), the register
// getters, framebuffer pointer/len, key input, and stdout access. The JS side
// reads the framebuffer straight out of wasm linear memory and blits it to a
// canvas with the Doom PLAYPAL palette.

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod fold;
pub mod vm;

#[cfg(target_arch = "wasm32")]
use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use vm::{Host, Vm, WordCfg, MASK, W32, W64};

// =====================  IMAGE (C4IMG64 / C4IMG32) parsing  =================
// TWO on-disk formats, selected by the 8-byte magic:
//   * C4IMG64 (64-bit VALUES, c4vm.py): header 40 bytes (u32 n_code, u32 n_data,
//     u64 data_base, u64 stack_top, u64 mem_size) then n_code 9-byte records,
//     n_data data bytes, then a u32 n_argc + n_argc (idx:u32, argc:u32) pairs.
//   * C4IMG32 (32-bit VALUES, c4vm32.py; the DOOM E1M1 gameplay port is byte-exact
//     on THIS stack): header 8 + six u32s (n_code, n_data, data_base, stack_top,
//     mem_size, n_argc), then n_code 9-byte records, n_data data bytes, then
//     n_argc (idx:u32, argc:u32) pairs.  Same 9-byte (op:i8, imm:i64) record.
// The parsed Image carries a WordCfg (W64/W32) so the VM runs the matching VALUE
// width -- everything else (image record layout, addressing) is identical.
pub struct Image {
    pub n_code: usize,
    pub ops: Vec<u8>,
    pub imms: Vec<i64>,
    pub data: Vec<u8>,
    pub data_base: u64,
    pub stack_top: u64,
    pub mem_size: u64,
    pub argc_at: Vec<u32>,
    pub word: WordCfg,
}

fn rd_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn rd_u64(b: &[u8], o: usize) -> u64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[o..o + 8]);
    u64::from_le_bytes(a)
}
fn rd_i64(b: &[u8], o: usize) -> i64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[o..o + 8]);
    i64::from_le_bytes(a)
}

pub fn parse_image(raw: &[u8]) -> Result<Image, &'static str> {
    if raw.len() < 40 {
        return Err("too short");
    }
    if &raw[..8] == b"C4IMG64\0" {
        parse_c4img64(raw)
    } else if &raw[..8] == b"C4IMG32\0" {
        parse_c4img32(raw)
    } else {
        Err("bad magic")
    }
}

fn parse_c4img64(raw: &[u8]) -> Result<Image, &'static str> {
    let n_code = rd_u32(raw, 8) as usize;
    let n_data = rd_u32(raw, 12) as usize;
    let data_base = rd_u64(raw, 16);
    let stack_top = rd_u64(raw, 24);
    let mem_size = rd_u64(raw, 32);
    let mut ops = vec![0u8; n_code];
    let mut imms = vec![0i64; n_code];
    let mut off = 40usize;
    for i in 0..n_code {
        ops[i] = raw[off]; // op stored as i8; values 0..=65 are unchanged as u8
        imms[i] = rd_i64(raw, off + 1);
        off += 9;
    }
    let data = raw[off..off + n_data].to_vec();
    off += n_data;
    let mut argc_at = vec![0u32; n_code];
    if off + 4 <= raw.len() {
        let n_argc = rd_u32(raw, off) as usize;
        off += 4;
        for _ in 0..n_argc {
            let idx = rd_u32(raw, off) as usize;
            let ac = rd_u32(raw, off + 4);
            if idx < n_code {
                argc_at[idx] = ac;
            }
            off += 8;
        }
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
        word: W64,
    })
}

fn parse_c4img32(raw: &[u8]) -> Result<Image, &'static str> {
    // header: 8-byte magic then SIX u32s (n_code, n_data, data_base, stack_top,
    // mem_size, n_argc); then n_code 9-byte (op:i8, imm:i64) records; n_data data
    // bytes; then n_argc (idx:u32, argc:u32) pairs (AFTER the data, count in hdr).
    if raw.len() < 32 {
        return Err("c4img32 too short");
    }
    let n_code = rd_u32(raw, 8) as usize;
    let n_data = rd_u32(raw, 12) as usize;
    let data_base = rd_u32(raw, 16) as u64;
    let stack_top = rd_u32(raw, 20) as u64;
    let mem_size = rd_u32(raw, 24) as u64;
    let n_argc = rd_u32(raw, 28) as usize;
    let mut ops = vec![0u8; n_code];
    let mut imms = vec![0i64; n_code];
    let mut off = 32usize;
    for i in 0..n_code {
        ops[i] = raw[off];
        imms[i] = rd_i64(raw, off + 1);
        off += 9;
    }
    let data = raw[off..off + n_data].to_vec();
    off += n_data;
    let mut argc_at = vec![0u32; n_code];
    for _ in 0..n_argc {
        if off + 8 > raw.len() {
            break;
        }
        let idx = rd_u32(raw, off) as usize;
        let ac = rd_u32(raw, off + 4);
        if idx < n_code {
            argc_at[idx] = ac;
        }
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
        word: W32,
    })
}

// =====================  in-memory file host  ==============================
// A single virtual file (the WAD) is registered under its path; open() matches
// by suffix so both "doom1.wad" and "./doom1.wad" resolve. stdout is captured
// into a Vec. Byte-exact to c4vm.py's syscalls (open/read/lseek/close/fstat,
// putchar, getchar) over an in-memory buffer.
pub struct MemFile {
    pub name: Vec<u8>, // e.g. b"doom1.wad"
    pub bytes: Vec<u8>,
    pub pos: usize,
    pub open: bool,
}

pub struct MemHost {
    pub files: Vec<MemFile>, // index 0.. ; fd = 3 + index
    pub stdout: Vec<u8>,
    pub stdin: Vec<u8>,
    pub stdin_pos: usize,
}

impl MemHost {
    pub fn new() -> Self {
        MemHost {
            files: Vec::new(),
            stdout: Vec::new(),
            stdin: Vec::new(),
            stdin_pos: 0,
        }
    }
    pub fn add_file(&mut self, name: &[u8], bytes: Vec<u8>) {
        self.files.push(MemFile {
            name: name.to_vec(),
            bytes,
            pos: 0,
            open: false,
        });
    }
    fn fd_index(&self, fd: u64) -> Option<usize> {
        if fd < 3 {
            return None;
        }
        let i = (fd - 3) as usize;
        if i < self.files.len() {
            Some(i)
        } else {
            None
        }
    }
}

impl Default for MemHost {
    fn default() -> Self {
        Self::new()
    }
}

fn path_matches(name: &[u8], req: &[u8]) -> bool {
    // match by basename suffix so "./doom1.wad" == "doom1.wad"
    req.ends_with(name) || name.ends_with(req)
}

impl Host for MemHost {
    fn open(&mut self, path: &[u8]) -> u64 {
        for (i, f) in self.files.iter_mut().enumerate() {
            if path_matches(&f.name, path) {
                f.pos = 0;
                f.open = true;
                return 3 + i as u64;
            }
        }
        MASK // -1
    }
    fn read(&mut self, fd: u64, dst: &mut [u8]) -> u64 {
        if fd == 0 {
            let avail = self.stdin.len().saturating_sub(self.stdin_pos);
            let take = dst.len().min(avail);
            dst[..take].copy_from_slice(&self.stdin[self.stdin_pos..self.stdin_pos + take]);
            self.stdin_pos += take;
            return take as u64;
        }
        match self.fd_index(fd) {
            Some(i) => {
                let f = &mut self.files[i];
                let avail = f.bytes.len().saturating_sub(f.pos);
                let take = dst.len().min(avail);
                dst[..take].copy_from_slice(&f.bytes[f.pos..f.pos + take]);
                f.pos += take;
                take as u64
            }
            None => MASK,
        }
    }
    fn close(&mut self, fd: u64) -> u64 {
        if let Some(i) = self.fd_index(fd) {
            self.files[i].open = false;
        }
        0
    }
    fn lseek(&mut self, fd: u64, off: i64, whence: u64) -> u64 {
        match self.fd_index(fd) {
            Some(i) => {
                let f = &mut self.files[i];
                let base = match whence {
                    0 => 0i64,
                    1 => f.pos as i64,
                    2 => f.bytes.len() as i64,
                    _ => 0,
                };
                let newpos = base + off;
                if newpos < 0 {
                    return MASK;
                }
                f.pos = newpos as usize;
                f.pos as u64
            }
            None => MASK,
        }
    }
    fn fstat_size(&mut self, fd: u64) -> Option<u64> {
        self.fd_index(fd).map(|i| self.files[i].bytes.len() as u64)
    }
    fn putchar(&mut self, c: u8) {
        self.stdout.push(c);
    }
    fn getchar(&mut self) -> u64 {
        if self.stdin_pos < self.stdin.len() {
            let c = self.stdin[self.stdin_pos] as u64;
            self.stdin_pos += 1;
            c
        } else {
            MASK
        }
    }
}

// =====================  Machine (owns memory + image + host)  ==============
pub struct Machine {
    pub mem: Vec<u8>,
    pub ops: Vec<u8>,
    pub imms: Vec<i64>,
    pub argc_at: Vec<u32>,
    pub n_code: usize,
    pub stack_top: u64,
    pub ax: u64,
    pub sp: u64,
    pub bp: u64,
    pub pc: u64,
    pub cycle: u64,
    pub halted: bool,
    pub exit_code: i64,
    pub host: MemHost,
    pub screens0_addr: u64, // resolved framebuffer address (0 = unknown)
    pub word: WordCfg,      // VALUE-width config (W32 for the C4IMG32 E1M1 image)
    // ---- render-superinstruction fold state (crate::fold) ----
    pub fuse: Option<fold::LoopFuse>, // built lazily on first fold step
    pub fold_present: bool,           // host-present (memory->canvas, no hex emit)
    pub presented: Vec<u8>,           // last finished framebuffer (host-present)
    pub present_ct: u64,              // # framebuffer presents (blit macros)
}

impl Machine {
    pub fn from_image(img: Image, host: MemHost) -> Machine {
        let mut mem = vec![0u8; img.mem_size as usize];
        let db = img.data_base as usize;
        mem[db..db + img.data.len()].copy_from_slice(&img.data);
        Machine {
            mem,
            ops: img.ops,
            imms: img.imms,
            argc_at: img.argc_at,
            n_code: img.n_code,
            stack_top: img.stack_top,
            ax: 0,
            sp: img.stack_top,
            bp: img.stack_top,
            pc: 0,
            cycle: 0,
            halted: false,
            exit_code: 0,
            host,
            screens0_addr: 0,
            word: img.word,
            fuse: None,
            fold_present: false,
            presented: Vec::new(),
            present_ct: 0,
        }
    }

    /// Run up to `n` MORE cycles (bounded slice) WITH the render superinstruction
    /// fold.  The fold table is built once on first call (O(n_code) scan).  When
    /// `fold_present` is set, the framebuffer emit is offloaded to `presented`
    /// (memory->canvas) with zero hex output.  Returns cycles actually run.
    pub fn step_fold(&mut self, n: u64) -> u64 {
        if self.halted {
            return 0;
        }
        let start = self.cycle;
        let target = self.cycle + n;
        // build the fold table once.
        if self.fuse.is_none() {
            let probe = Vm {
                mem: &mut self.mem,
                ops: &self.ops,
                imms: &self.imms,
                argc_at: &self.argc_at,
                n_code: self.n_code,
                ax: 0,
                sp: 0,
                bp: 0,
                pc: 0,
                cycle: 0,
                halted: false,
                exit_code: 0,
                w: self.word,
            };
            // Under std (the native verifier) an optional C4_FOLD_MASK selects
            // which macro families are active (byte-exact bisection).  The wasm
            // build always uses the full fold.
            #[cfg(feature = "std")]
            let mask = std::env::var("C4_FOLD_MASK")
                .ok()
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(fold::M_BYTE_EXACT);
            #[cfg(not(feature = "std"))]
            let mask = fold::M_BYTE_EXACT;
            self.fuse = Some(fold::LoopFuse::build_masked(&probe, mask));
        }
        // move the fuse table out for the run (disjoint from mem/host borrows),
        // then put it back -- avoids a whole-`self` immutable borrow.
        let fuse = self.fuse.take().unwrap();
        {
            let mut vm = Vm {
                mem: &mut self.mem,
                ops: &self.ops,
                imms: &self.imms,
                argc_at: &self.argc_at,
                n_code: self.n_code,
                ax: self.ax,
                sp: self.sp,
                bp: self.bp,
                pc: self.pc,
                cycle: self.cycle,
                halted: self.halted,
                exit_code: self.exit_code,
                w: self.word,
            };
            vm.run_fold(
                target,
                &fuse,
                self.fold_present,
                &mut self.presented,
                &mut self.present_ct,
                &mut self.host,
            );
            self.ax = vm.ax;
            self.sp = vm.sp;
            self.bp = vm.bp;
            self.pc = vm.pc;
            self.cycle = vm.cycle;
            self.halted = vm.halted;
            self.exit_code = vm.exit_code;
        }
        self.fuse = Some(fuse);
        self.cycle - start
    }

    /// Run up to `n` MORE cycles (bounded slice). Returns cycles actually run.
    pub fn step(&mut self, n: u64) -> u64 {
        if self.halted {
            return 0;
        }
        let start = self.cycle;
        let target = self.cycle + n;
        {
            let mut vm = Vm {
                mem: &mut self.mem,
                ops: &self.ops,
                imms: &self.imms,
                argc_at: &self.argc_at,
                n_code: self.n_code,
                ax: self.ax,
                sp: self.sp,
                bp: self.bp,
                pc: self.pc,
                cycle: self.cycle,
                halted: self.halted,
                exit_code: self.exit_code,
                w: self.word,
            };
            vm.run(target, &mut self.host);
            self.ax = vm.ax;
            self.sp = vm.sp;
            self.bp = vm.bp;
            self.pc = vm.pc;
            self.cycle = vm.cycle;
            self.halted = vm.halted;
            self.exit_code = vm.exit_code;
        }
        self.cycle - start
    }
}

// =====================  raw wasm C-ABI exports  ============================
// A single global Machine behind a raw pointer. The JS glue calls these; there
// is NO wasm-bindgen. Buffers (image, wad) are staged into wasm memory via
// alloc()/the returned pointer, then handed to load_*.
#[cfg(target_arch = "wasm32")]
mod wasm_api {
    use super::*;
    use core::ptr;

    static mut MACHINE: *mut Machine = ptr::null_mut();
    static mut PENDING_IMAGE: Option<Vec<u8>> = None;
    static mut PENDING_HOST: Option<MemHost> = None;

    // simple staging: JS asks for a scratch buffer of `len`, writes bytes into
    // wasm memory at the returned ptr, then calls the consumer with (ptr,len).
    #[no_mangle]
    pub extern "C" fn bd_alloc(len: usize) -> *mut u8 {
        let mut v: Vec<u8> = Vec::with_capacity(len);
        unsafe {
            v.set_len(len);
        }
        let ptr = v.as_mut_ptr();
        core::mem::forget(v);
        ptr
    }

    #[no_mangle]
    pub extern "C" fn bd_free(ptr: *mut u8, len: usize) {
        unsafe {
            let _ = Vec::from_raw_parts(ptr, len, len);
        }
    }

    /// Register the c4img image bytes (previously written at ptr via bd_alloc).
    #[no_mangle]
    pub extern "C" fn bd_set_image(ptr: *const u8, len: usize) {
        let raw = unsafe { core::slice::from_raw_parts(ptr, len) }.to_vec();
        unsafe {
            PENDING_IMAGE = Some(raw);
        }
    }

    /// Register the WAD bytes under the name "doom1.wad".
    #[no_mangle]
    pub extern "C" fn bd_set_wad(ptr: *const u8, len: usize) {
        let bytes = unsafe { core::slice::from_raw_parts(ptr, len) }.to_vec();
        let host = unsafe { PENDING_HOST.get_or_insert_with(MemHost::new) };
        host.add_file(b"doom1.wad", bytes);
    }

    /// Build the machine from the staged image + host. Returns 1 on success.
    #[no_mangle]
    pub extern "C" fn bd_init() -> i32 {
        let raw = unsafe { PENDING_IMAGE.take() };
        let host = unsafe { PENDING_HOST.take() }.unwrap_or_default();
        let raw = match raw {
            Some(r) => r,
            None => return 0,
        };
        let img = match parse_image(&raw) {
            Ok(i) => i,
            Err(_) => return 0,
        };
        let m = Box::new(Machine::from_image(img, host));
        unsafe {
            MACHINE = Box::into_raw(m);
        }
        1
    }

    #[inline]
    fn machine() -> &'static mut Machine {
        unsafe { &mut *MACHINE }
    }

    /// Run up to n cycles; returns cycles actually run.
    #[no_mangle]
    pub extern "C" fn bd_step(n: u64) -> u64 {
        machine().step(n)
    }

    /// DRAFT SPAN: run up to n ops, recording the per-step 9xu32 verify record
    /// into the buffer at `out` (previously allocated with bd_alloc, len >= n*36).
    /// Returns the number of ops executed. The WebGPU verifier consumes this
    /// buffer directly (writeBuffer -> cellw.wgsl).
    #[no_mangle]
    pub extern "C" fn bd_draft_span(out: *mut u8, n: u64) -> u32 {
        let m = machine();
        if m.halted {
            return 0;
        }
        let out = unsafe { core::slice::from_raw_parts_mut(out, (n as usize) * 36) };
        let mut vm = Vm {
            mem: &mut m.mem,
            ops: &m.ops,
            imms: &m.imms,
            argc_at: &m.argc_at,
            n_code: m.n_code,
            ax: m.ax,
            sp: m.sp,
            bp: m.bp,
            pc: m.pc,
            cycle: m.cycle,
            halted: m.halted,
            exit_code: m.exit_code,
            w: m.word,
        };
        let ran = vm.run_draft(n, &mut m.host, out);
        m.ax = vm.ax; m.sp = vm.sp; m.bp = vm.bp; m.pc = vm.pc;
        m.cycle = vm.cycle; m.halted = vm.halted; m.exit_code = vm.exit_code;
        ran
    }

    /// Run up to n cycles WITH the render-superinstruction fold (byte-exact).
    #[no_mangle]
    pub extern "C" fn bd_step_fold(n: u64) -> u64 {
        machine().step_fold(n)
    }

    /// Enable/disable host-present (framebuffer memory->canvas, no hex emit).
    #[no_mangle]
    pub extern "C" fn bd_set_fold_present(on: i32) {
        machine().fold_present = on != 0;
    }

    /// Pointer/len of the last host-presented framebuffer (64000 palette idx).
    #[no_mangle]
    pub extern "C" fn bd_presented_ptr() -> *const u8 {
        machine().presented.as_ptr()
    }
    #[no_mangle]
    pub extern "C" fn bd_presented_len() -> usize {
        machine().presented.len()
    }
    /// Count of framebuffer presents so far (blit macro-steps).
    #[no_mangle]
    pub extern "C" fn bd_present_ct() -> u64 {
        machine().present_ct
    }

    #[no_mangle]
    pub extern "C" fn bd_cycle() -> u64 {
        machine().cycle
    }
    #[no_mangle]
    pub extern "C" fn bd_halted() -> i32 {
        machine().halted as i32
    }
    #[no_mangle]
    pub extern "C" fn bd_pc() -> u64 {
        machine().pc
    }
    #[no_mangle]
    pub extern "C" fn bd_sp() -> u64 {
        machine().sp
    }
    #[no_mangle]
    pub extern "C" fn bd_bp() -> u64 {
        machine().bp
    }
    #[no_mangle]
    pub extern "C" fn bd_ax() -> u64 {
        machine().ax
    }

    // ---- stdout access (the hex framebuffer + engine log go here) ----
    #[no_mangle]
    pub extern "C" fn bd_stdout_ptr() -> *const u8 {
        machine().host.stdout.as_ptr()
    }
    #[no_mangle]
    pub extern "C" fn bd_stdout_len() -> usize {
        machine().host.stdout.len()
    }

    /// Drop the first `n` bytes of stdout (bytes the host has already consumed)
    /// so the buffer stays bounded over a long session.  Never called by the
    /// VM itself; a host that does not call it sees the old behaviour.
    #[no_mangle]
    pub extern "C" fn bd_stdout_drain(n: usize) {
        let s = &mut machine().host.stdout;
        let n = n.min(s.len());
        s.drain(..n);
    }
    /// Drop the stdin bytes the VM has already read (same purpose).
    #[no_mangle]
    pub extern "C" fn bd_stdin_compact() {
        let h = &mut machine().host;
        let p = h.stdin_pos.min(h.stdin.len());
        h.stdin.drain(..p);
        h.stdin_pos = 0;
    }

    // ---- direct framebuffer access (screens[0], 64000 bytes of palette idx) --
    // JS resolves screens[0] once (via bd_set_fb_addr) from the engine, then
    // reads 64000 bytes straight out of VM memory each frame -- no hex parse.
    #[no_mangle]
    pub extern "C" fn bd_set_fb_addr(addr: u64) {
        machine().screens0_addr = addr;
    }
    #[no_mangle]
    pub extern "C" fn bd_fb_ptr() -> *const u8 {
        let m = machine();
        let a = m.screens0_addr as usize;
        if a == 0 || a + 64000 > m.mem.len() {
            core::ptr::null()
        } else {
            m.mem[a..].as_ptr()
        }
    }
    /// Read the pointer stored at the c4 global `screens` (a c4 int* array); the
    /// engine stores screens[0] at *screens. JS passes the address of the c4
    /// global `screens` and we dereference one 8-byte word to get screens[0].
    #[no_mangle]
    pub extern "C" fn bd_deref_word(addr: u64) -> u64 {
        let m = machine();
        let a = addr as usize;
        if a + 8 > m.mem.len() {
            return 0;
        }
        let mut b = [0u8; 8];
        b.copy_from_slice(&m.mem[a..a + 8]);
        u64::from_le_bytes(b)
    }

    // ---- input: append bytes to the VM stdin (getchar) ----
    #[no_mangle]
    pub extern "C" fn bd_feed_input(byte: u8) {
        machine().host.stdin.push(byte);
    }
}

// panic handler for no_std wasm builds.
#[cfg(all(not(feature = "std"), target_arch = "wasm32"))]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

// bump allocator for no_std wasm (no std sysroot => no default allocator).
#[cfg(all(not(feature = "std"), target_arch = "wasm32"))]
mod walloc {
    use core::alloc::{GlobalAlloc, Layout};
    use core::cell::UnsafeCell;

    struct Bump {
        // next free offset into the heap region we grow via memory.grow
        next: UnsafeCell<usize>,
        end: UnsafeCell<usize>,
    }
    unsafe impl Sync for Bump {}

    const PAGE: usize = 65536;

    #[global_allocator]
    static A: Bump = Bump {
        next: UnsafeCell::new(0),
        end: UnsafeCell::new(0),
    };

    unsafe impl GlobalAlloc for Bump {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let align = layout.align().max(8);
            let size = layout.size();
            let next = self.next.get();
            let end = self.end.get();
            if *next == 0 {
                // initialize: current memory size is the base
                let cur = core::arch::wasm32::memory_size(0) * PAGE;
                *next = cur;
                *end = cur;
            }
            let aligned = (*next + align - 1) & !(align - 1);
            let new_next = aligned + size;
            if new_next > *end {
                let need = new_next - *end;
                let pages = (need + PAGE - 1) / PAGE;
                let prev = core::arch::wasm32::memory_grow(0, pages);
                if prev == usize::MAX {
                    return core::ptr::null_mut();
                }
                *end += pages * PAGE;
            }
            *next = new_next;
            aligned as *mut u8
        }
        unsafe fn dealloc(&self, _ptr: *mut u8, _layout: Layout) {
            // bump allocator: no per-alloc free (the VM allocates once at load).
        }
    }
}
