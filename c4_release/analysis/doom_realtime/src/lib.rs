//! doom_rt: native / WASM sound speculative pipeline for Doom on the llmvm-fp64 step.
//! A port of analysis/web_canonical/web/ (fp64_step.js, verifier.js, doom_io.js,
//! program.js, draft.js) to Rust, so the same verifier code runs natively (threads) and in
//! the browser (wasm32).  *[draft -- AI-written, pending review]*

#[cfg(not(target_arch = "wasm32"))]
pub mod aot;
pub mod battery;
pub mod draft;
pub mod fp64;
#[cfg(not(target_arch = "wasm32"))]
pub mod gpu;
pub mod io;
pub mod json;
pub mod keys;
pub mod limb;
pub mod macros;
pub mod mem;
#[cfg(not(target_arch = "wasm32"))]
pub mod mirror;
#[cfg(not(target_arch = "wasm32"))]
pub mod peer;
pub mod pipeline;
pub mod program;
#[cfg(not(target_arch = "wasm32"))]
pub mod roundio;
pub mod sha256;
pub mod verifier;
#[cfg(not(target_arch = "wasm32"))]
pub mod view;
#[cfg(target_arch = "wasm32")]
pub mod wasm;

/// One round of draft proposals (the message web/draft.js sends; all of it untrusted).
#[derive(Clone, Debug, Default)]
pub struct Round {
    pub start: [f64; 4],
    pub ext0: String,
    pub states: Vec<u32>,
    pub seg_len: Vec<i32>,
    pub seg_ext: Vec<String>,
    pub outs: Vec<Vec<u8>>,
    pub d_addr: Vec<u32>,
    pub d_val: Vec<u8>,
    pub d_off: Vec<i32>,
    pub end_ext: String,
    pub halted: bool,
    pub need_input: Option<u32>,
    pub n: usize,
}
