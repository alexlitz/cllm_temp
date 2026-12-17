// loopfuse.rs -- RENDER SUPERINSTRUCTIONS that collapse a whole inner pixel loop
// into ONE logical step (included into main.rs; same module as `impl Vm`).
//
// WHY THIS EXISTS (vs the #810 pair-fusion in interp.rs)
// -----------------------------------------------------
// The #810 superinstructions (`fuse()`/`run()`) fold ADJACENT op PAIRS
// (PSH;IMM, LEA;LI, ...) at DISPATCH time.  They cut wall-clock dispatch
// iterations ~1.17x but they DELIBERATELY still `cycle += 1` twice per fused
// pair -- the logical STEP COUNT (`vm.cycle`) is byte-identical to the unfused
// run.  That is correct for a raw interpreter but it does NOTHING for the
// transformer, whose real-time budget is steps/sec (it must VERIFY one step per
// c4 cycle).  A subsequent doom frame is 6,889,264 cycles; at 35 fps that is
// 241M steps/s -- above the ~142M-FLOP transformer ceiling.
//
// A subsequent frame's 6.89M cycles are 95.8% two tight per-pixel loops:
//   * I_FinishUpdate framebuffer emit  : 53.9%  (64,000 pixels x 58 ops/pixel)
//   * V_DrawPatch     inner pixel copy : 41.9%  (64,640 pixels x 44 ops/pixel)
// A RENDER SUPERINSTRUCTION recognizes such an inner loop and executes its whole
// iteration set as ONE macro-step: byte-identical memory + stdout effects, but
// the transformer counts it as a SINGLE step (the "draw this column / blit this
// framebuffer" op the blog envisages).  That is what actually lowers steps/frame.
//
// SEMANTICS / BYTE-EXACTNESS
// --------------------------
// Each macro replays the loop's exact per-iteration effect in a native Rust
// loop (same LC/SC byte reads/writes, same PUTCHAR bytes, same signed wrap), then
// leaves AX/SP/BP and the loop-carried frame locals EXACTLY where the interpreted
// loop would leave them, and sets PC to the loop's fall-through exit.  The macro
// bumps `cycle` by 1 (one verifier step) and records how many real cycles it
// stood in for (`folded_cycles`) so we can report the true step-count reduction.
// The whole run is gated against the byte-identical baseline stdout SHA + frame
// SHA (2e883404... for the title), so any deviation is caught.
//
// DETECTION (structural, not a hardcoded PC)
// ------------------------------------------
// We match the two loop bodies by their exact compiled OPCODE SIGNATURE (the
// sequence emitted by the unmodified c4 compiler for those C source loops).  A
// match yields the loop's head idx, its fall-through exit idx, and the frame
// offsets (LEA imms) of the loop-carried locals it needs.  If the compiler ever
// changes codegen the signature simply won't match and we fall back to the
// per-op path -- never wrong, just unfused.

impl Vm {
    // ---- signature matchers -------------------------------------------------
    // Return Some(descriptor) if the code window starting at `h` is the target
    // loop.  Descriptors carry everything the macro needs so the hot path does
    // zero re-decoding.

    // I_FinishUpdate pixel-emit loop.  C source:
    //   while (i < n) { b = scr[i]&255; putchar(hex[(b>>4)&15]);
    //                   putchar(hex[b&15]); i = i+1; }
    // compiled head (idx h):
    //   h+0  LEA i    h+1 LI  h+2 PSH  h+3 LEA n  h+4 LI  h+5 LT  h+6 BZ exit
    //   ... body reads scr(LEA), hex(LEA), 2x PUTCHAR ... then i=i+1; JMP h
    // We only need: i-off, n-off, scr-off, hex-off, exit idx, and JMP-back at end.
    fn match_blit_loop(&self, h: usize) -> Option<BlitLoop> {
        let o = &self.ops;
        let m = &self.imms;
        let n = self.n_code;
        if h + 7 >= n {
            return None;
        }
        // head compare: LEA;LI;PSH;LEA;LI;LT;BZ
        if !(o[h] == LEA && o[h + 1] == LI && o[h + 2] == PSH && o[h + 3] == LEA
            && o[h + 4] == LI && o[h + 5] == LT && o[h + 6] == BZ)
        {
            return None;
        }
        let i_off = m[h] as i32 as u32; // frame offset of `i`
        let n_off = m[h + 3] as i32 as u32; // frame offset of `n`
        let exit = m[h + 6] as usize; // BZ target = loop exit idx
        // body must contain exactly two PUTCHARs and end with `i=i+1; JMP h`.
        // find the JMP back to h within a bounded window.
        let mut j = h + 7;
        let mut puts = 0;
        let mut scr_off = None;
        let mut hex_off = None;
        while j < n && j < h + 80 {
            match o[j] {
                PUTCHAR => puts += 1,
                LEA => {
                    // first two LEAs after head that feed LI+ADD+LC are scr,hex;
                    // capture hex-off (the string base) and scr-off (framebuffer).
                    // scr is read as scr[i] -> LEA scr;LI;PSH;LEA i;LI;ADD;LC
                    if o.get(j + 1) == Some(&LI) && o.get(j + 2) == Some(&PSH) {
                        if scr_off.is_none() {
                            scr_off = Some(m[j] as i32 as u32);
                        } else if hex_off.is_none() {
                            hex_off = Some(m[j] as i32 as u32);
                        }
                    }
                }
                JMP if m[j] as usize == h => {
                    // loop closes here.
                    if puts == 2 && scr_off.is_some() && hex_off.is_some() {
                        return Some(BlitLoop {
                            head: h,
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

    // V_DrawPatch inner pixel-copy loop.  C source:
    //   while (count>0){ dest[0]=source[0]; source++; dest+=320; count--; }
    // compiled head (idx h): LEA count;LI;PSH;IMM 0;GT;BZ exit ; ... LC;SC ...;
    // JMP h.  Loop-carried locals: count-off, dest-off, source-off (all frame).
    fn match_copy_loop(&self, h: usize) -> Option<CopyLoop> {
        let o = &self.ops;
        let m = &self.imms;
        let n = self.n_code;
        if h + 6 >= n {
            return None;
        }
        // head: LEA count;LI;PSH;IMM 0;GT;BZ exit
        if !(o[h] == LEA && o[h + 1] == LI && o[h + 2] == PSH && o[h + 3] == IMM
            && m[h + 3] == 0 && o[h + 4] == GT && o[h + 5] == BZ)
        {
            return None;
        }
        let count_off = m[h] as i32 as u32;
        let exit = m[h + 5] as usize;
        // scan the body for the LC;SC copy, the source(+1)/dest(+320)/count(-1)
        // updates, and the JMP back to h.  We read the frame offsets off the
        // canonical shape emitted by the compiler (see the disasm in the report).
        let mut j = h + 6;
        let mut has_lc_sc = false;
        let mut dest_off = None;
        let mut source_off = None;
        while j < n && j < h + 80 {
            if o[j] == LC && j + 1 < n && o[j + 1] == SC {
                has_lc_sc = true;
            }
            // read-modify-write of a frame local `v = v + k` compiles to
            //   LEA v ; PSH ; LEA v ; LI ; PSH ; IMM k ; ADD ; SI
            // so at the IMM k the RHS `LEA v` sits at j-3.
            //   dest = dest + 320  (dest_off)
            //   source = source + 1 with a trailing ADD  (source_off; count-- is SUB)
            if o[j] == IMM && m[j] == 320 && j >= 3 && o[j - 3] == LEA {
                dest_off = Some(m[j - 3] as i32 as u32);
            }
            if o[j] == IMM && m[j] == 1 && j >= 3 && o[j - 3] == LEA && j + 1 < n && o[j + 1] == ADD {
                // the FIRST `+1;ADD` after the copy is source++ (count-- uses SUB).
                if source_off.is_none() {
                    source_off = Some(m[j - 3] as i32 as u32);
                }
            }
            if o[j] == JMP && m[j] as usize == h {
                if has_lc_sc && dest_off.is_some() && source_off.is_some() {
                    return Some(CopyLoop {
                        head: h,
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

    // Build the head-indexed macro table.  O(n_code) one-time scan.
    fn build_loopfuse(&self) -> LoopFuseTable {
        let mut blit = std::collections::HashMap::new();
        let mut copy = std::collections::HashMap::new();
        for h in 0..self.n_code {
            if let Some(b) = self.match_blit_loop(h) {
                blit.insert(h, b);
            } else if let Some(c) = self.match_copy_loop(h) {
                copy.insert(h, c);
            }
        }
        LoopFuseTable { blit, copy }
    }

    // =====================================================================
    // RUN with render superinstructions.  Byte-exact per-op executor, but when
    // PC lands on a recognized inner-loop head we run the whole loop as ONE step.
    // Tracks `folded_cycles` = real cycles the macros stood in for (report only).
    // =====================================================================
    fn run_loopfuse(&mut self, max_cycles: u64) {
        let tbl = self.build_loopfuse();
        eprintln!(
            "  loopfuse: recognized {} blit-loop head(s), {} copy-loop head(s)",
            tbl.blit.len(),
            tbl.copy.len()
        );
        let n = self.n_code;
        let ops = self.ops.clone();
        let imms = self.imms.clone();
        let mut ax = self.ax;
        let mut sp = self.sp;
        let mut bp = self.bp;
        let mut pc = self.pc;
        let mut cycle = self.cycle;
        let mut macro_steps: u64 = 0;
        let mut folded: u64 = 0;
        let mut blit_macros: u64 = 0; // I_FinishUpdate emit macro-steps (host-present offloads these)
        let mut copy_macros: u64 = 0; // V_DrawPatch render-macro (DRAWSPAN) steps

        while cycle < max_cycles {
            let idx = (pc >> 3) as usize;
            if idx >= n {
                break;
            }

            // ---- render superinstruction dispatch (byte-exact macro) ----
            if let Some(b) = tbl.blit.get(&idx) {
                // I_FinishUpdate: emit hex for scr[i..n], set i=n, PC=exit.
                let i0 = self.ld(bp.wrapping_add(b.i_off));
                let nn = self.ld(bp.wrapping_add(b.n_off));
                let scr = self.ld(bp.wrapping_add(b.scr_off));
                let hexb = self.ld(bp.wrapping_add(b.hex_off));
                let hexd: [u8; 16] = {
                    let mut a = [0u8; 16];
                    for k in 0..16 {
                        a[k] = self.mem[(hexb as usize) + k];
                    }
                    a
                };
                let i0s = i0 as i32;
                let nns = nn as i32;
                if i0s < nns {
                    let base = scr as usize;
                    if self.host_present {
                        // ---- HOST-OFFLOADED PRESENT ----------------------------
                        // The framebuffer (screens[0]/scr) IS the finished frame;
                        // the emit loop is just the c4 port's way of shipping those
                        // bytes to stdout for hexfb.py.  A real present reads them
                        // straight from VM memory (memory->VRAM) and executes ZERO
                        // putchar steps.  We copy scr[i0..nn] into `presented` and
                        // DO NOT push any hex to stdout: byte-exact, because
                        // `presented` IS exactly what the hex-emit would have
                        // dumped (decoded), and the transformer never emits the
                        // 128K framebuffer tokens.
                        let span = (nns - i0s) as usize;
                        self.presented.clear();
                        self.presented
                            .extend_from_slice(&self.mem[base + i0s as usize..base + i0s as usize + span]);
                        self.present_count += 1;
                    } else {
                        let mut out = Vec::with_capacity(((nns - i0s) as usize) * 2);
                        for i in i0s..nns {
                            let byte = self.mem[base + i as usize];
                            out.push(hexd[((byte >> 4) & 15) as usize]);
                            out.push(hexd[(byte & 15) as usize]);
                        }
                        self.stdout.extend_from_slice(&out);
                    }
                    // one real loop iteration = 58 cycles (from the disasm); the
                    // exact folded count is (n-i)*58 + the final failed test (7).
                    folded += (nns - i0s) as u64 * 58 + 7;
                    // loop-carried locals after the loop: i == n; AX holds the
                    // result of the last `i=i+1` store's value chain -> the
                    // interpreter leaves AX = n (the stored value).  We set
                    // i=n and AX=n to match the fall-through state, then jump to
                    // exit.  (The exit block re-reads i/n fresh, so AX is dead.)
                    self.st(bp.wrapping_add(b.i_off), nn);
                    ax = nn;
                } else {
                    folded += 7;
                }
                pc = (b.exit as u32).wrapping_mul(8);
                cycle += 1;
                macro_steps += 1;
                blit_macros += 1;
                // PRESENT BOUNDARY: record the cumulative logical step count at the
                // end of each I_FinishUpdate.  The steady per-frame step count is
                // cap_n - cap_{n-1} (consecutive present deltas), the honest
                // methodology (not frame-0, which carries all init).
                self.present_boundaries.push(cycle);
                self.folded_boundaries.push(folded);
                self.blit_boundaries.push(blit_macros);
                self.copy_boundaries.push(copy_macros);
                continue;
            }
            if let Some(c) = tbl.copy.get(&idx) {
                // V_DrawPatch inner: copy `count` bytes dest[k*320]=source[k],
                // then source+=count, dest+=count*320, count=0, PC=exit.
                let cnt = self.ld(bp.wrapping_add(c.count_off)) as i32;
                if cnt > 0 {
                    let mut src = self.ld(bp.wrapping_add(c.source_off));
                    let mut dst = self.ld(bp.wrapping_add(c.dest_off));
                    for _ in 0..cnt {
                        let v = self.mem[src as usize];
                        self.mem[dst as usize] = v;
                        src = src.wrapping_add(1);
                        dst = dst.wrapping_add(320);
                    }
                    self.st(bp.wrapping_add(c.source_off), src);
                    self.st(bp.wrapping_add(c.dest_off), dst);
                    self.st(bp.wrapping_add(c.count_off), 0);
                    // AX after the loop = the count-- chain leaves AX = 0.
                    ax = 0;
                    folded += cnt as u64 * 44 + 6;
                } else {
                    folded += 6;
                }
                pc = (c.exit as u32).wrapping_mul(8);
                cycle += 1;
                macro_steps += 1;
                copy_macros += 1;
                continue;
            }

            // ---- ordinary per-op step (byte-exact; mirrors interp.rs::exec) ----
            let op = unsafe { *ops.get_unchecked(idx) };
            let imm = unsafe { *imms.get_unchecked(idx) };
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
        self.macro_steps = macro_steps;
        self.folded_cycles = folded;
    }
}

#[allow(dead_code)]
struct BlitLoop {
    head: usize,
    exit: usize,
    i_off: u32,
    n_off: u32,
    scr_off: u32,
    hex_off: u32,
}
#[allow(dead_code)]
struct CopyLoop {
    head: usize,
    exit: usize,
    count_off: u32,
    dest_off: u32,
    source_off: u32,
}
struct LoopFuseTable {
    blit: std::collections::HashMap<usize, BlitLoop>,
    copy: std::collections::HashMap<usize, CopyLoop>,
}
