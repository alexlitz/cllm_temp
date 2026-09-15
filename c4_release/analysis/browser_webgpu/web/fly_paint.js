// fly_paint.js -- the fly-agent PAINTS the byte-exact framebuffer.
//
// This is the browser-live version of analysis/videos/fly_plays_doom.py: a
// fly-agent sweeps a boustrophedon (snake) raster over the 320x200 frame and
// DEPOSITS each pixel-cell's BYTE-EXACT Doom colour (the value the wasm VM
// produced). A procedural Drosophila (drawFly, below) = the brush; a fading
// trail = the flight path.
//
// HONEST: the PIXEL VALUES are the real byte-exact VM frame; the fly's flight
// is the embodied RENDER-ORDER -- a visualisation layer over the VM frame. Only
// the paint ORDER/granularity is subsampled (STRIDE-blocks per stop), never the
// values. Toggling the overlay off shows the raw VM frame directly.

// ---- drawFly: a PROCEDURAL top-down Drosophila melanogaster --------------
// The browser twin of analysis/videos/fly_sprite.py (same 100x100 model
// space, same colours/proportions). Body points UP in model space; rotate
// by `angleDeg` (0 = up, clockwise on screen). `flap` in [-1,1] sweeps the
// wings (pass Math.sin for a wing-beat). Pure canvas paths, no assets.
export const FLY_COL = {
  eye: "#d84215", eyeHi: "rgba(245,130,70,.8)",
  head: "#2b2118", thorax: "#4a3b30", thoraxD: "#342921",
  abdomen: "#c9a76b", stripe: "#402e1d", leg: "#241a12",
  wing: "rgba(232,196,122,.59)", wingV: "rgba(210,170,95,.85)",
};

export function drawFly(ctx, x, y, scale, angleDeg, flap) {
  const k = scale / 100;
  const flapDeg = (flap || 0) * 26;
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate((angleDeg || 0) * Math.PI / 180);
  ctx.scale(k, k);
  ctx.lineCap = "round";
  const ell = (cx, cy, rx, ry, fill, stroke, lw) => {
    ctx.beginPath();
    ctx.ellipse(cx, cy, rx, ry, 0, 0, 2 * Math.PI);
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw || 1; ctx.stroke(); }
  };
  const wing = (side) => {
    const ax = side * 6, ay = -6;                       // attach at thorax
    const pts = [[ax, ay], [side * 17, 2], [side * 34, 30], [side * 30, 38], [side * 12, 10]];
    const a = flapDeg * side * Math.PI / 180;
    ctx.beginPath();
    pts.forEach(([px, py], i) => {
      const rx = ax + (px - ax) * Math.cos(a) - (py - ay) * Math.sin(a);
      const ry = ay + (px - ax) * Math.sin(a) + (py - ay) * Math.cos(a);
      i ? ctx.lineTo(rx, ry) : ctx.moveTo(rx, ry);
    });
    ctx.closePath();
    ctx.fillStyle = FLY_COL.wing; ctx.fill();
    ctx.strokeStyle = FLY_COL.wingV; ctx.lineWidth = 1; ctx.stroke();
    ctx.beginPath(); ctx.moveTo(ax, ay - 3); ctx.lineTo(side * 30, 33);
    ctx.lineWidth = 0.8; ctx.stroke();
  };

  // wings BEHIND the body
  wing(-1); wing(1);

  // six legs (fore / mid / hind, both sides)
  ctx.strokeStyle = FLY_COL.leg; ctx.lineWidth = 1.4;
  ctx.beginPath(); ctx.moveTo(-12, -10); ctx.lineTo(-26, -16); ctx.lineTo(-30, -20); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(12, -10); ctx.lineTo(26, -16); ctx.lineTo(30, -20); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(-12, -3); ctx.lineTo(-26, -2); ctx.lineTo(-28, 4); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(12, -3); ctx.lineTo(26, -2); ctx.lineTo(28, 4); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(-12, 4); ctx.lineTo(-24, 18); ctx.lineTo(-24, 26); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(12, 4); ctx.lineTo(24, 18); ctx.lineTo(24, 26); ctx.stroke();

  // halteres
  ell(-15, 12, 2, 2, FLY_COL.head);
  ell(15, 12, 2, 2, FLY_COL.head);

  // abdomen (tan, striped, dark tip)
  ell(0, 26, 13, 16, FLY_COL.abdomen, FLY_COL.stripe, 0.8);
  [-8, -1, 6].forEach((sy, i) => {
    ctx.beginPath();
    ctx.ellipse(0, sy + 12, [9, 10, 8.5][i], 2.4, 0, 0, Math.PI);
    ctx.fillStyle = "rgba(64,46,29,.92)"; ctx.fill();
  });
  ell(0, 39, 7, 4, FLY_COL.stripe);

  // thorax (dark, bristle hints)
  ell(0, -5, 15, 14, FLY_COL.thorax, FLY_COL.thoraxD, 1);
  ctx.strokeStyle = FLY_COL.thoraxD; ctx.lineWidth = 0.9;
  ctx.beginPath(); ctx.moveTo(0, -10); ctx.lineTo(0, 8); ctx.stroke();
  [[-1,-11],[-1,-5],[-1,1],[-1,7],[1,-11],[1,-5],[1,1],[1,7]].forEach(([s, by]) => {
    ctx.beginPath(); ctx.moveTo(s * 12.5, by); ctx.lineTo(s * 17, by - 2.5); ctx.stroke();
  });

  // head + big red compound eyes
  ell(0, -18, 12, 8, FLY_COL.head, FLY_COL.leg, 0.8);
  ell(-12, -18, 6, 7, FLY_COL.eye);
  ell(12, -18, 6, 7, FLY_COL.eye);
  ell(-12, -20, 2.4, 2.6, FLY_COL.eyeHi);
  ell(12, -20, 2.4, 2.6, FLY_COL.eyeHi);
  // antennae
  ctx.strokeStyle = FLY_COL.leg; ctx.lineWidth = 0.9;
  ctx.beginPath(); ctx.moveTo(-4, -25); ctx.quadraticCurveTo(-8, -32, -11, -38); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(4, -25); ctx.quadraticCurveTo(8, -32, 11, -38); ctx.stroke();

  ctx.restore();
}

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
    this._heading = 0; this._px = 0; this._py = 0; this._t = 0;  // fly sprite state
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

  // draw the flight trail + THE FLY (a real Drosophila sprite, drawFly above)
  // ON TOP of the painted pixels — rotated toward the flight direction, wings
  // beating while it moves.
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
    // flight direction -> heading (0 = up, clockwise); smooth between stops.
    const dx = cx - this._px, dy = cy - this._py;
    this._px = cx; this._py = cy;
    if (dx !== 0 || dy !== 0) {
      const hd = Math.atan2(dy, dx) * 180 / Math.PI + 90;  // up = 0
      let d = ((hd - this._heading + 540) % 360) - 180;
      this._heading += d * 0.5;
    }
    this._t = (this._t || 0) + 1;
    const flap = Math.sin(this._t * 0.9);                 // wing-beat
    drawFly(ctx, cx, cy, 16, this._heading, flap);
    ctx.restore();
  }

  progress() { return this.stops.length ? this.cursor / this.stops.length : 1; }
}
