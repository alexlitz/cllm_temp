// c4vm.js -- browser/node glue for the raw-wasm c4 VM (browser_doom.wasm).
//
// The wasm module has NO imports and NO wasm-bindgen: it exports a small C ABI
// (bd_alloc/bd_set_image/bd_set_wad/bd_init/bd_step/bd_stdout_* /bd_feed_input/
// register getters) plus its `memory`. This module wraps those exports into a
// small JS class that:
//   * stages the .c4img image and doom1.wad into wasm linear memory,
//   * steps the VM in bounded slices,
//   * scans stdout for the next 128000-hex framebuffer line and decodes it to
//     64000 palette indices,
//   * feeds keyboard input records ([type, keycode]) into the VM stdin.
//
// Works in the browser (fetch) and in node (fs), so the same code paths are
// measured headless and served.

export class C4Doom {
  constructor(wasm) {
    this.w = wasm.instance.exports;
    this.mem = () => new Uint8Array(this.w.memory.buffer);
    this.scanned = 0; // stdout bytes already consumed by frame scanner
    this.frameCount = 0;
  }

  static async load(wasmBytes) {
    // instantiate with no imports (module is fully self-contained)
    const wasm = await WebAssembly.instantiate(wasmBytes, {});
    return new C4Doom(wasm);
  }

  // stage `bytes` into wasm memory, return {ptr,len}
  _stage(bytes) {
    const len = bytes.length;
    const ptr = this.w.bd_alloc(len);
    new Uint8Array(this.w.memory.buffer, ptr, len).set(bytes);
    return { ptr, len };
  }

  // image: Uint8Array of the .c4img; wad: Uint8Array of doom1.wad
  init(imageBytes, wadBytes) {
    const img = this._stage(imageBytes);
    this.w.bd_set_image(img.ptr, img.len);
    const wad = this._stage(wadBytes);
    this.w.bd_set_wad(wad.ptr, wad.len);
    const ok = this.w.bd_init();
    if (ok !== 1) throw new Error("bd_init failed");
    // staged buffers were copied into the machine; free the scratch.
    this.w.bd_free(img.ptr, img.len);
    this.w.bd_free(wad.ptr, wad.len);
  }

  step(n) {
    return this.w.bd_step(BigInt(n));
  }
  // Step WITH the render-superinstruction fold (byte-exact BLIT+COPY+VPCLEAR).
  stepFold(n) {
    return this.w.bd_step_fold(BigInt(n));
  }
  // Enable host-present: the framebuffer is copied to a buffer we read directly
  // (memory->canvas), emitting NO 128000-hex line -- a big WASM win (skips the
  // emit cycles AND the JS hex parse).  Frames come via runToNextFramePresented.
  setFoldPresent(on) {
    this.w.bd_set_fold_present(on ? 1 : 0);
  }
  presentCount() {
    return Number(this.w.bd_present_ct());
  }
  cycle() {
    return Number(this.w.bd_cycle());
  }
  halted() {
    return this.w.bd_halted() !== 0;
  }

  // feed one input record ([type, keycode]) into VM stdin.
  feedRecord(type, keycode) {
    this.w.bd_feed_input(type & 0xff);
    this.w.bd_feed_input(keycode & 0xff);
  }
  // end-of-batch sentinel so the VM's per-tic read() returns promptly.
  feedSentinel() {
    this.w.bd_feed_input(0xff);
    this.w.bd_feed_input(0x00);
  }

  // current stdout as a Uint8Array VIEW (valid until next step reallocs memory).
  _stdout() {
    const ptr = this.w.bd_stdout_ptr();
    const len = this.w.bd_stdout_len();
    return new Uint8Array(this.w.memory.buffer, ptr, len);
  }

  // Drop stdout bytes already scanned and stdin bytes already read, so neither
  // buffer grows over a long session (needs a wasm built with bd_stdout_drain;
  // a no-op on older builds).
  drainConsumed() {
    if (this.w.bd_stdout_drain && this.scanned > 0) {
      this.w.bd_stdout_drain(this.scanned);
      this.scanned = 0;
    }
    if (this.w.bd_stdin_compact) this.w.bd_stdin_compact();
  }

  // scan stdout from `this.scanned` for the next complete 128000-hex frame line;
  // return a Uint8Array(64000) of palette indices, or null if none yet.
  scanFrame() {
    const out = this._stdout();
    let i = this.scanned;
    const n = out.length;
    while (i < n) {
      // find newline
      let j = i;
      while (j < n && out[j] !== 10) j++;
      if (j >= n) return null; // incomplete line
      const lineLen = j - i;
      if (lineLen >= 100000 && this._isHex(out, i, 64)) {
        // decode hex -> bytes
        const fb = new Uint8Array(lineLen >> 1);
        let k = i;
        for (let p = 0; p < fb.length; p++) {
          fb[p] = (this._hx(out[k]) << 4) | this._hx(out[k + 1]);
          k += 2;
        }
        this.scanned = j + 1;
        this.frameCount++;
        this.drainConsumed();
        return fb;
      }
      i = j + 1;
      this.scanned = i;
    }
    return null;
  }

  _isHex(buf, off, count) {
    for (let k = 0; k < count; k++) {
      const c = buf[off + k];
      const ok =
        (c >= 48 && c <= 57) || (c >= 97 && c <= 102); // 0-9 a-f
      if (!ok) return false;
    }
    return true;
  }
  _hx(c) {
    return c <= 57 ? c - 48 : c - 87; // '0'..'9' | 'a'..'f'
  }

  // Run until the NEXT frame line appears (or halt / budget). Returns the frame
  // (Uint8Array 64000) or null. `slice` = cycles per inner step; `maxCycles` cap.
  // NOTE: the default cap used to be 4e9 cycles TOTAL, which froze a live page
  // after ~650 frames; the default is now "no cap" (cycle is a u64 in the VM).
  runToNextFrame(slice = 1_000_000, maxCyclesTotal = Number.MAX_SAFE_INTEGER) {
    while (!this.halted() && this.cycle() < maxCyclesTotal) {
      const ran = this.step(slice);
      if (ran === 0n || ran === 0) break;
      const fb = this.scanFrame();
      if (fb) return fb;
    }
    // one last scan (in case the frame completed exactly at the boundary)
    return this.scanFrame();
  }

  // Read the current host-presented framebuffer (64000 palette idx) as a VIEW.
  presentedFrame() {
    const ptr = this.w.bd_presented_ptr();
    const len = this.w.bd_presented_len();
    if (len < 64000) return null;
    // return a COPY (the view is invalidated by the next step's mem growth).
    return new Uint8Array(this.w.memory.buffer, ptr, 64000).slice();
  }

  // Run WITH the fold + host-present until the NEXT framebuffer present appears.
  // Returns the presented frame (Uint8Array 64000) or null.  No stdout / hex.
  runToNextPresent(slice = 2_000_000, maxCyclesTotal = Number.MAX_SAFE_INTEGER) {
    this.setFoldPresent(true);
    const startCt = this.presentCount();
    while (!this.halted() && this.cycle() < maxCyclesTotal) {
      const ran = this.stepFold(slice);
      if (ran === 0n || ran === 0) break;
      if (this.presentCount() > startCt) {
        this.frameCount++;
        // present path: the engine's log lines are not needed by the page
        this.scanned = this.w.bd_stdout_len();
        this.drainConsumed();
        return this.presentedFrame();
      }
    }
    if (this.presentCount() > startCt) {
      this.frameCount++;
      return this.presentedFrame();
    }
    return null;
  }
}
