//! Closed-loop input peer (`--input-peer`): something on the other side SEES each verified
//! frame and sends key events whenever it likes.  *[draft -- AI-written, pending review]*
//!
//! Transport (one peer at a time; a new connection replaces the old one, so a peer may
//! disconnect and reconnect at any time):
//!   tcp:HOST:PORT   the pipeline LISTENS on HOST:PORT (use 127.0.0.1; no public port)
//!   unix:PATH       the pipeline listens on a unix socket
//!   cmd:SHELL CMD   the pipeline spawns `sh -c CMD`; the peer's stdin/stdout are the channel
//!
//! Messages: tag u8, payload length u32 LE, payload (all little-endian).
//!  pipeline -> peer
//!   'H' hello : u32 version (1), u32 width, u32 height, u32 scale, 768 B palette (PLAYPAL 0), f64 t
//!   'F' frame : u32 k, f64 t, f32 fps (verified frames in the last 1 s), f32 internal latency
//!               p50 ms, f32 p95 ms (last 200 events), u32 frames dropped for this peer so far,
//!               width*height palette indices (only VERIFIED frames are ever sent)
//!   'A' ack   : u64 seq, u32 kb, f64 t_arrival, f64 t_commit -- the peer's event `seq` went into
//!               input batch kb; frame kb is the first verified frame computed after reading it
//!   'E' end   : UTF-8 reason (the run is over)
//!  peer -> pipeline
//!   'K' key   : u64 seq, f64 peer_time, u8 type (0 down, 1 up), u8 doom keycode
//! `t` is seconds since the pipeline started.  The pipeline never blocks on the peer: frames
//! wait in a small per-peer queue and the oldest queued frame is dropped when it is full
//! (counted); acks are never dropped while the peer is connected.

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

pub enum Msg {
    Frame { k: u32, t: f64, fps: f32, p50: f32, p95: f32, px: Arc<Vec<u8>> },
    Ack { seq: u64, kb: u32, ta: f64, tc: f64 },
    End(String),
}

#[derive(Default)]
struct Q {
    q: VecDeque<Msg>,
    frames: usize,
    closed: bool,
    gen: u64,
}

pub struct Hub {
    q: Arc<(Mutex<Q>, Condvar)>,
    pub dropped: Arc<AtomicU64>,
    pub connects: Arc<AtomicU64>,
    pub keys: Arc<AtomicU64>,
    cap: usize,
    pub scale: usize,
}

fn put(w: &mut dyn Write, tag: u8, p: &[u8]) -> std::io::Result<()> {
    let mut h = [0u8; 5];
    h[0] = tag;
    h[1..5].copy_from_slice(&(p.len() as u32).to_le_bytes());
    w.write_all(&h)?;
    w.write_all(p)
}

/// a small kernel send buffer (about 2 frames): otherwise a slow peer's socket buffers hold
/// tens of seconds of frames and it plays against stale frames; with this the backlog stays in
/// the pipeline's queue, where the oldest frame is dropped
fn small_sndbuf(fd: i32) {
    extern "C" {
        fn setsockopt(fd: i32, level: i32, name: i32, val: *const u8, len: u32) -> i32;
    }
    const SOL_SOCKET: i32 = 1;
    const SO_SNDBUF: i32 = 7;
    let v: i32 = 160_000;
    unsafe {
        setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &v as *const i32 as *const u8, 4);
    }
}

fn downsample(px: &[u8], scale: usize) -> Vec<u8> {
    if scale <= 1 || px.len() < 64000 {
        return px.to_vec();
    }
    let (w, h) = (320 / scale, 200 / scale);
    let mut o = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            o.push(px[(y * scale) * 320 + x * scale]);
        }
    }
    o
}

impl Hub {
    /// start listening / spawn the peer.  `on_key(seq, peer_time, type, code)` is called from the
    /// reader thread for every key event; `t0` is the pipeline's clock origin.
    pub fn start<F>(spec: &str, pal: Vec<[u8; 3]>, scale: usize, cap: usize, t0: std::time::Instant, on_key: F) -> Hub
    where
        F: Fn(u64, f64, u8, u8) + Send + Sync + 'static,
    {
        let hub = Hub {
            q: Arc::new((Mutex::new(Q::default()), Condvar::new())),
            dropped: Arc::new(AtomicU64::new(0)),
            connects: Arc::new(AtomicU64::new(0)),
            keys: Arc::new(AtomicU64::new(0)),
            cap: cap.max(1),
            scale: scale.max(1),
        };
        let on_key = Arc::new(on_key);
        let (q, dropped, connects, keys) = (hub.q.clone(), hub.dropped.clone(), hub.connects.clone(), hub.keys.clone());
        let scale = hub.scale;
        let mut hello = Vec::new();
        hello.extend_from_slice(&1u32.to_le_bytes());
        hello.extend_from_slice(&((320 / scale) as u32).to_le_bytes());
        hello.extend_from_slice(&((200 / scale) as u32).to_le_bytes());
        hello.extend_from_slice(&(scale as u32).to_le_bytes());
        for c in pal.iter().take(256) {
            hello.extend_from_slice(c);
        }
        hello.resize(16 + 768, 0);
        // one connection: a reader thread (keys in) and this writer loop (queue out)
        let serve = move |mut rd: Box<dyn Read + Send>, mut wr: Box<dyn Write + Send>| {
            let my_gen = {
                let mut g = q.0.lock().unwrap();
                g.gen += 1;
                g.q.clear(); // a new peer starts from the next frame
                g.frames = 0;
                q.1.notify_all();
                g.gen
            };
            connects.fetch_add(1, Ordering::SeqCst);
            let ok = on_key.clone();
            let kq = keys.clone();
            std::thread::spawn(move || {
                let mut h = [0u8; 5];
                loop {
                    if rd.read_exact(&mut h).is_err() {
                        return;
                    }
                    let n = u32::from_le_bytes(h[1..5].try_into().unwrap()) as usize;
                    if n > 1 << 20 {
                        return;
                    }
                    let mut p = vec![0u8; n];
                    if rd.read_exact(&mut p).is_err() {
                        return;
                    }
                    if h[0] == b'K' && n >= 18 {
                        let seq = u64::from_le_bytes(p[0..8].try_into().unwrap());
                        let pt = f64::from_le_bytes(p[8..16].try_into().unwrap());
                        kq.fetch_add(1, Ordering::SeqCst);
                        ok(seq, pt, p[16], p[17]);
                    }
                }
            });
            let mut hl = hello.clone();
            hl.extend_from_slice(&t0.elapsed().as_secs_f64().to_le_bytes());
            if put(&mut wr, b'H', &hl).and_then(|_| wr.flush()).is_err() {
                return;
            }
            loop {
                let m = {
                    let mut g = q.0.lock().unwrap();
                    loop {
                        if g.gen != my_gen {
                            return; // replaced by a newer connection
                        }
                        if let Some(m) = g.q.pop_front() {
                            if matches!(m, Msg::Frame { .. }) {
                                g.frames -= 1;
                            }
                            break m;
                        }
                        if g.closed {
                            return;
                        }
                        g = q.1.wait(g).unwrap();
                    }
                };
                let r = match m {
                    Msg::Frame { k, t, fps, p50, p95, px } => {
                        let mut p = Vec::with_capacity(28 + px.len());
                        p.extend_from_slice(&k.to_le_bytes());
                        p.extend_from_slice(&t.to_le_bytes());
                        p.extend_from_slice(&fps.to_le_bytes());
                        p.extend_from_slice(&p50.to_le_bytes());
                        p.extend_from_slice(&p95.to_le_bytes());
                        p.extend_from_slice(&(dropped.load(Ordering::SeqCst) as u32).to_le_bytes());
                        p.extend_from_slice(&px);
                        put(&mut wr, b'F', &p)
                    }
                    Msg::Ack { seq, kb, ta, tc } => {
                        let mut p = Vec::with_capacity(28);
                        p.extend_from_slice(&seq.to_le_bytes());
                        p.extend_from_slice(&kb.to_le_bytes());
                        p.extend_from_slice(&ta.to_le_bytes());
                        p.extend_from_slice(&tc.to_le_bytes());
                        put(&mut wr, b'A', &p)
                    }
                    Msg::End(s) => {
                        let _ = put(&mut wr, b'E', s.as_bytes());
                        let _ = wr.flush();
                        return;
                    }
                };
                if r.and_then(|_| wr.flush()).is_err() {
                    return; // peer gone: wait for the next connection
                }
            }
        };
        let serve = Arc::new(serve);
        if let Some(addr) = spec.strip_prefix("tcp:") {
            let l = std::net::TcpListener::bind(addr).unwrap_or_else(|e| panic!("--input-peer tcp:{addr}: {e}"));
            eprintln!("input peer: listening on tcp {addr}");
            std::thread::spawn(move || {
                for s in l.incoming().flatten() {
                    let _ = s.set_nodelay(true);
                    small_sndbuf(std::os::fd::AsRawFd::as_raw_fd(&s));
                    let r = s.try_clone().unwrap();
                    let sv = serve.clone();
                    std::thread::spawn(move || sv(Box::new(r), Box::new(s)));
                }
            });
        } else if let Some(path) = spec.strip_prefix("unix:") {
            let _ = std::fs::remove_file(path);
            let l = std::os::unix::net::UnixListener::bind(path).unwrap_or_else(|e| panic!("--input-peer unix:{path}: {e}"));
            eprintln!("input peer: listening on unix {path}");
            std::thread::spawn(move || {
                for s in l.incoming().flatten() {
                    small_sndbuf(std::os::fd::AsRawFd::as_raw_fd(&s));
                    let r = s.try_clone().unwrap();
                    let sv = serve.clone();
                    std::thread::spawn(move || sv(Box::new(r), Box::new(s)));
                }
            });
        } else if let Some(cmd) = spec.strip_prefix("cmd:") {
            let mut ch = std::process::Command::new("sh")
                .arg("-c")
                .arg(cmd)
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .spawn()
                .unwrap_or_else(|e| panic!("--input-peer cmd: {e}"));
            let (wi, ro) = (ch.stdin.take().unwrap(), ch.stdout.take().unwrap());
            std::thread::spawn(move || {
                serve(Box::new(ro), Box::new(wi));
                let _ = ch.wait();
            });
        } else {
            panic!("--input-peer: tcp:HOST:PORT | unix:PATH | cmd:COMMAND");
        }
        hub
    }

    /// queue a verified frame for the peer (never blocks; drops the oldest queued frame)
    pub fn frame(&self, k: u32, t: f64, fps: f32, p50: f32, p95: f32, px: &[u8]) {
        let px = Arc::new(downsample(px, self.scale));
        let mut g = self.q.0.lock().unwrap();
        if g.frames >= self.cap {
            if let Some(i) = g.q.iter().position(|m| matches!(m, Msg::Frame { .. })) {
                g.q.remove(i);
                g.frames -= 1;
                self.dropped.fetch_add(1, Ordering::SeqCst);
            }
        }
        g.q.push_back(Msg::Frame { k, t, fps, p50, p95, px });
        g.frames += 1;
        self.q.1.notify_all();
    }
    pub fn ack(&self, seq: u64, kb: u32, ta: f64, tc: f64) {
        let mut g = self.q.0.lock().unwrap();
        // bounded even if no peer is draining: keep the newest 100k acks
        if g.q.len() > 100_000 {
            if let Some(i) = g.q.iter().position(|m| matches!(m, Msg::Ack { .. })) {
                g.q.remove(i);
            }
        }
        g.q.push_back(Msg::Ack { seq, kb, ta, tc });
        self.q.1.notify_all();
    }
    pub fn end(&self, why: &str) {
        let mut g = self.q.0.lock().unwrap();
        g.q.push_back(Msg::End(why.to_string()));
        g.closed = true;
        self.q.1.notify_all();
    }
    /// let the writer flush the end message (bounded wait)
    pub fn drain(&self, max_s: f64) {
        let t = std::time::Instant::now();
        while t.elapsed().as_secs_f64() < max_s {
            if self.q.0.lock().unwrap().q.is_empty() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
}
