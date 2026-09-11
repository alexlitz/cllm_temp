// fly_paint.js -- the fly-agent PAINTS the byte-exact framebuffer.
//
// This is the browser-live version of analysis/videos/fly_plays_doom.py: a
// fly-agent sweeps a boustrophedon (snake) raster over the 320x200 frame and
// DEPOSITS each pixel-cell's BYTE-EXACT Doom colour (the value the wasm VM
// produced). A yellow star = the brush; a fading trail = the flight path.
//
// HONEST: the PIXEL VALUES are the real byte-exact VM frame; the fly's flight
// is the embodied RENDER-ORDER -- a visualisation layer over the VM frame. Only
// the paint ORDER/granularity is subsampled (STRIDE-blocks per stop), never the
// values. Toggling the overlay off shows the raw VM frame directly.

export class FlyPainter {
  // ctx: the 2D context of the display canvas (W x H, pixelated).
  constructor(ctx, W, H, palette, { stride = 8, stopsPerRender = 40 } = {}) {
    this.ctx = ctx; this.W = W; this.H = H; this.palette = palette;
    this.stride = stride; this.stopsPerRender = stopsPerRender;
    this.stops = this._boustrophedon(stride);
    this.img = ctx.createImageData(W, H);   // the canvas the fly paints onto
    this.fb = null;                          // current byte-exact framebuffer
    this.cursor = 0;                         // index into stops for current frame
    this.trail = [];                         // recent brush cells (fading trail)
    this.stats = { stops: 0, px: 0, x: 0, y: 0 };
  }

  _boustrophedon(stride) {
    const stops = [];
    const ny = Math.ceil(this.H / stride), nx = Math.ceil(this.W / stride);
    for (let j = 0; j < ny; j++) {
      const by = j * stride;
      if (j % 2 === 0) for (let i = 0; i < nx; i++) stops.push([i * stride, by]);
      else for (let i = nx - 1; i >= 0; i--) stops.push([i * stride, by]);
    }
    return stops;
  }

  // start painting a NEW byte-exact frame: clear the canvas, reset the sweep.
  setFrame(fb) {
    this.fb = fb;
    this.cursor = 0;
    this.trail.length = 0;
    this.stats = { stops: 0, px: 0, x: 0, y: 0 };
    // clear to black
    const px = this.img.data;
    for (let i = 0; i < px.length; i += 4) { px[i] = px[i + 1] = px[i + 2] = 0; px[i + 3] = 255; }
  }

  frameDone() { return this.fb === null || this.cursor >= this.stops.length; }

  // paint the raw frame instantly (no fly) -- for the "raw frame" toggle.
  paintRaw(fb) {
    const px = this.img.data, pal = this.palette;
    for (let i = 0; i < fb.length; i++) {
      const c = pal[fb[i]]; const o = i << 2;
      px[o] = c[0]; px[o + 1] = c[1]; px[o + 2] = c[2]; px[o + 3] = 255;
    }
    this.ctx.putImageData(this.img, 0, 0);
  }

  // advance the fly by `stopsPerRender` blocks, depositing byte-exact colour;
  // returns the current brush cell {x,y} (or null if idle).
  tick() {
    if (this.frameDone()) { this._blit(); return null; }
    const { stride, W, H, fb, palette: pal } = this;
    const px = this.img.data;
    let lastX = this.stats.x, lastY = this.stats.y;
    const end = Math.min(this.stops.length, this.cursor + this.stopsPerRender);
    for (; this.cursor < end; this.cursor++) {
      const [bx, by] = this.stops[this.cursor];
      const y2 = Math.min(H, by + stride), x2 = Math.min(W, bx + stride);
      for (let y = by; y < y2; y++) {
        for (let x = bx; x < x2; x++) {
          const idx = y * W + x; const c = pal[fb[idx]]; const o = idx << 2;
          px[o] = c[0]; px[o + 1] = c[1]; px[o + 2] = c[2]; px[o + 3] = 255;
        }
      }
      this.stats.stops++; this.stats.px += (y2 - by) * (x2 - bx);
      lastX = bx + stride / 2; lastY = by + stride / 2;
    }
    this.stats.x = lastX; this.stats.y = lastY;
    this.trail.push([lastX, lastY]);
    if (this.trail.length > 48) this.trail.shift();
    this._blit();
    this._drawBrush(lastX, lastY);
    return { x: lastX, y: lastY };
  }

  _blit() { this.ctx.putImageData(this.img, 0, 0); }

  // draw the flight trail + the fly-brush star ON TOP of the painted pixels.
  _drawBrush(cx, cy) {
    const ctx = this.ctx;
    ctx.save();
    // fading trail
    ctx.lineWidth = 1; ctx.strokeStyle = "rgba(255,225,77,0.35)";
    ctx.beginPath();
    for (let i = 0; i < this.trail.length; i++) {
      const [x, y] = this.trail[i];
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
    // the fly: a little star/asterisk brush
    ctx.translate(cx, cy);
    ctx.strokeStyle = "#000"; ctx.lineWidth = 1.4;
    ctx.fillStyle = "#ffe14d";
    ctx.beginPath();
    const R = 4.2, r = 1.8, spikes = 5;
    for (let k = 0; k < spikes * 2; k++) {
      const ang = (Math.PI * k) / spikes - Math.PI / 2;
      const rad = k % 2 === 0 ? R : r;
      const x = Math.cos(ang) * rad, y = Math.sin(ang) * rad;
      if (k === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.closePath(); ctx.fill(); ctx.stroke();
    ctx.restore();
  }

  progress() { return this.stops.length ? this.cursor / this.stops.length : 1; }
}
