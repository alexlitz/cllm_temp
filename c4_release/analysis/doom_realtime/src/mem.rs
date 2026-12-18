//! Byte-addressed paged memory (64 KiB pages over the 32-bit space); port of web/mem.js.
//! *[draft -- AI-written, pending review]*

pub const PAGE: usize = 1 << 16;

pub struct PagedMem {
    pub pages: Vec<Option<Box<[u8]>>>,
}

impl Default for PagedMem {
    fn default() -> Self {
        Self::new()
    }
}

impl PagedMem {
    pub fn new() -> Self {
        let mut pages = Vec::with_capacity(PAGE);
        pages.resize_with(PAGE, || None);
        PagedMem { pages }
    }
    #[inline(always)]
    pub fn page(&mut self, p: usize) -> &mut [u8] {
        let slot = unsafe { self.pages.get_unchecked_mut(p & 0xffff) };
        if slot.is_none() {
            *slot = Some(vec![0u8; PAGE].into_boxed_slice());
        }
        slot.as_mut().unwrap()
    }
    #[inline(always)]
    pub fn get_byte(&self, a: u32) -> u8 {
        match unsafe { self.pages.get_unchecked((a >> 16) as usize) } {
            None => 0,
            Some(pg) => unsafe { *pg.get_unchecked((a & 0xffff) as usize) },
        }
    }
    #[inline(always)]
    pub fn set_byte(&mut self, a: u32, v: u8) {
        let pg = self.page((a >> 16) as usize);
        unsafe { *pg.get_unchecked_mut((a & 0xffff) as usize) = v };
    }
    /// little-endian word of bytes a..a+3 (addresses mod 2^32)
    #[inline(always)]
    pub fn word(&self, a: u32) -> u32 {
        let off = (a & 0xffff) as usize;
        if off <= 0xfffc {
            match unsafe { self.pages.get_unchecked((a >> 16) as usize) } {
                None => 0,
                Some(pg) => u32::from_le_bytes(unsafe { [*pg.get_unchecked(off), *pg.get_unchecked(off + 1), *pg.get_unchecked(off + 2), *pg.get_unchecked(off + 3)] }),
            }
        } else {
            (self.get_byte(a) as u32)
                | (self.get_byte(a.wrapping_add(1)) as u32) << 8
                | (self.get_byte(a.wrapping_add(2)) as u32) << 16
                | (self.get_byte(a.wrapping_add(3)) as u32) << 24
        }
    }
    pub fn write_bytes_raw(&mut self, a: u32, bytes: &[u8]) {
        for (i, &b) in bytes.iter().enumerate() {
            self.set_byte(a.wrapping_add(i as u32), b);
        }
    }
    pub fn clone_deep(&self) -> PagedMem {
        PagedMem { pages: self.pages.clone() }
    }
}

/// The draft's memory: one flat lazily-zeroed array over [0, flat_len) plus paged memory
/// for anything outside it.  Same byte semantics as PagedMem (the draft is untrusted, so
/// its representation is free).
pub struct FlatMem {
    pub flat: &'static mut [u8],
    pub other: PagedMem,
}

/// A zero-filled region that is never written until used: on wasm32 fresh pages from
/// memory.grow (zero by definition; the allocator's calloc would memset them), natively
/// alloc_zeroed (lazily zeroed pages from the kernel).  Leaked: these live as long as the
/// worker / process.
pub fn zeroed_region(bytes: usize) -> *mut u8 {
    #[cfg(target_arch = "wasm32")]
    {
        let pages = bytes.div_ceil(65536).max(1);
        let old = core::arch::wasm32::memory_grow(0, pages);
        if old == usize::MAX {
            panic!("wasm memory.grow failed");
        }
        (old * 65536) as *mut u8
    }
    // Natively: an anonymous private mapping.  The kernel zero-fills each page on first
    // touch, so only pages actually used count in RSS.  (std::alloc::alloc_zeroed with a
    // 4096-byte alignment goes through aligned_alloc + memset on glibc, which touched every
    // page of the 269 MB flat array in every verifier / draft copy.)  Same contents: zeros.
    #[cfg(not(target_arch = "wasm32"))]
    unsafe {
        extern "C" {
            fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
        }
        const PROT_RW: i32 = 0x1 | 0x2;
        const MAP_PRIVATE_ANON_NORESERVE: i32 = 0x02 | 0x20 | 0x4000;
        let p = mmap(std::ptr::null_mut(), bytes.max(8), PROT_RW, MAP_PRIVATE_ANON_NORESERVE, -1, 0);
        assert!(!p.is_null() && p as isize != -1, "mmap failed");
        p
    }
}

/// A zeroed table of 65,536 u32 (the per-64-KiB-page stamp tables of the verifier and of
/// Dedup).  Natively an anonymous mapping, so only the touched 4 KiB pages count in RSS (a
/// boxed `vec![0u32; 65536]` comes from glibc calloc, which memsets all 256 KiB when the chunk
/// is carved from a thread arena: that was ~40 KB of RSS per frame of guest heap growth in the
/// soak).  Leaked: tables live as long as their verifier, which lives as long as the process.
pub fn zeroed_table() -> &'static mut [u32] {
    #[cfg(target_arch = "wasm32")]
    {
        Box::leak(vec![0u32; 65536].into_boxed_slice())
    }
    #[cfg(not(target_arch = "wasm32"))]
    unsafe {
        std::slice::from_raw_parts_mut(zeroed_region(65536 * 4) as *mut u32, 65536)
    }
}

/// Give a zeroed table's pages back to the kernel: it reads as zeros again, and its resident
/// pages are released (natively madvise(MADV_DONTNEED) on the private anonymous mapping; on
/// wasm32 a plain fill).
pub fn release_table(t: &mut [u32]) {
    #[cfg(target_arch = "wasm32")]
    {
        t.fill(0);
    }
    #[cfg(not(target_arch = "wasm32"))]
    unsafe {
        extern "C" {
            fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
        }
        const MADV_DONTNEED: i32 = 4;
        if madvise(t.as_mut_ptr() as *mut u8, t.len() * 4, MADV_DONTNEED) != 0 {
            t.fill(0);
        }
    }
}

impl FlatMem {
    pub fn new(flat_len: usize) -> Self {
        let p = zeroed_region(flat_len);
        FlatMem { flat: unsafe { std::slice::from_raw_parts_mut(p, flat_len) }, other: PagedMem::new() }
    }
    pub fn from_paged(p: &PagedMem, flat_len: usize) -> Self {
        let mut m = FlatMem::new(flat_len);
        for (i, pg) in p.pages.iter().enumerate() {
            if let Some(pg) = pg {
                for (o, &b) in pg.iter().enumerate() {
                    if b != 0 {
                        m.set_byte(((i << 16) | o) as u32, b);
                    }
                }
            }
        }
        m
    }
    #[inline(always)]
    pub fn get_byte(&self, a: u32) -> u8 {
        match self.flat.get(a as usize) {
            Some(&b) => b,
            None => self.other.get_byte(a),
        }
    }
    #[inline(always)]
    pub fn set_byte(&mut self, a: u32, v: u8) {
        match self.flat.get_mut(a as usize) {
            Some(b) => *b = v,
            None => self.other.set_byte(a, v),
        }
    }
    #[inline(always)]
    pub fn word(&self, a: u32) -> u32 {
        let i = a as usize;
        if i + 4 <= self.flat.len() {
            u32::from_le_bytes(unsafe { *(self.flat.as_ptr().add(i) as *const [u8; 4]) })
        } else {
            (self.get_byte(a) as u32)
                | (self.get_byte(a.wrapping_add(1)) as u32) << 8
                | (self.get_byte(a.wrapping_add(2)) as u32) << 16
                | (self.get_byte(a.wrapping_add(3)) as u32) << 24
        }
    }
    #[inline(always)]
    pub fn set_word(&mut self, a: u32, v: u32) {
        let i = a as usize;
        if i + 4 <= self.flat.len() {
            unsafe { *(self.flat.as_mut_ptr().add(i) as *mut [u8; 4]) = v.to_le_bytes() };
        } else {
            for k in 0..4u32 {
                self.set_byte(a.wrapping_add(k), (v >> (8 * k)) as u8);
            }
        }
    }
    pub fn write_bytes_raw(&mut self, a: u32, bytes: &[u8]) {
        for (i, &b) in bytes.iter().enumerate() {
            self.set_byte(a.wrapping_add(i as u32), b);
        }
    }
    /// set byte a to v, returning the old byte
    #[inline(always)]
    pub fn replace(&mut self, a: u32, v: u8) -> u8 {
        match self.flat.get_mut(a as usize) {
            Some(b) => std::mem::replace(b, v),
            None => {
                let old = self.other.get_byte(a);
                self.other.set_byte(a, v);
                old
            }
        }
    }
    /// bytes a..a+3 <- v (little-endian), returning the old bytes, if all four are flat
    #[inline(always)]
    pub fn replace4(&mut self, a: u32, v: u32) -> Option<[u8; 4]> {
        let i = a as usize;
        if i + 4 <= self.flat.len() {
            let p = unsafe { self.flat.as_mut_ptr().add(i) as *mut [u8; 4] };
            Some(unsafe { std::ptr::replace(p, v.to_le_bytes()) })
        } else {
            None
        }
    }
}
