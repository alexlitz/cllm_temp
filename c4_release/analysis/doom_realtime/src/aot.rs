//! Optional AOT-compiled UNTRUSTED draft (aot/gen_aot.py -> a shared library loaded with
//! dlopen).  Native only.  *[draft -- AI-written, pending review]*
#![cfg(not(target_arch = "wasm32"))]
use std::ffi::{c_char, c_void, CString};

#[repr(C)]
pub struct St {
    pub pc: u32,
    pub ax: u32,
    pub sp: u32,
    pub bp: u32,
    pub mem: *mut u8,
    pub mem_len: u64,
    pub stamp: *mut u32,
    pub gen: u32,
    pub addrs: *mut u32,
    pub naddrs: u64,
    pub states: *mut u32,
    pub t: u64,
    pub t_end: u64,
}
pub const AOT_BUDGET: u32 = 0;
pub const AOT_SLOW: u32 = 1;

extern "C" {
    fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

#[derive(Clone, Copy)]
pub struct Aot {
    pub run: unsafe extern "C" fn(*mut St) -> u32,
    pub n: u32,
}
unsafe impl Send for Aot {}

impl Aot {
    pub fn load(path: &str) -> Result<Aot, String> {
        unsafe {
            let c = CString::new(path).unwrap();
            let h = dlopen(c.as_ptr(), 2 /* RTLD_NOW */);
            if h.is_null() {
                return Err(format!("dlopen {path}: {:?}", std::ffi::CStr::from_ptr(dlerror())));
            }
            let r = dlsym(h, c"aot_run".as_ptr());
            let n = dlsym(h, c"aot_n".as_ptr());
            if r.is_null() || n.is_null() {
                return Err("aot symbols missing".into());
            }
            let nf: unsafe extern "C" fn() -> u32 = std::mem::transmute(n);
            Ok(Aot { run: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut St) -> u32>(r), n: nf() })
        }
    }
}
