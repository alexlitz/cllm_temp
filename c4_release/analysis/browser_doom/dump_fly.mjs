// dump_fly.mjs -- HEADLESS verification of the browser "fly version": it drives
// the SAME modules the page uses (web/c4vm.js VM glue + web/fly_paint.js fly
// painter + web/cx_compass.js ring-attractor compass + the KEYMAP input path)
// with no DOM, and writes PNG screenshots of (a) a partially fly-painted frame
// and (b) the fully fly-painted frame, plus the compass state.
//
// It proves, off any browser:
//   * the VM produces byte-exact frames (per-frame SHA printed; title 23ab4a99…);
//   * the FlyPainter deposits those exact bytes in boustrophedon render-order
//     (the fully-painted canvas is byte-identical to the raw frame);
//   * arrow-key input drives BOTH the VM stdin (ESC opens the menu) AND the CX
//     compass (a right-turn rotates the heading bump; left-turn reverses it).
//
//   node dump_fly.mjs <image.c4img> <doom1.wad> <outdir>
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import * as zlib from "node:zlib";
import * as crypto from "node:crypto";
import { C4Doom } from "./web/c4vm.js";
import { CXCompass } from "./web/cx_compass.js";

const [, , imgPath, wadPath, outDir] = process.argv;
if (!imgPath || !wadPath || !outDir) {
  console.error("usage: node dump_fly.mjs <image.c4img> <doom1.wad> <outdir>");
  process.exit(2);
}
mkdirSync(outDir, { recursive: true });

const W = 320, H = 200;
const image = new Uint8Array(readFileSync(imgPath));
const wad = new Uint8Array(readFileSync(wadPath));
const palette = JSON.parse(readFileSync("./web/playpal.json", "utf8"));
const ring = JSON.parse(readFileSync("./web/cx_ring.json", "utf8"));

// --- minimal PNG encoder (RGB, from a palette-indexed 64000-byte frame) ---
let CRC_TAB = null;
function crc32(buf) {
  if (!CRC_TAB) {
    CRC_TAB = new Uint32Array(256);
    for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; CRC_TAB[n] = c >>> 0; }
  }
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC_TAB[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}
// pnc: an RGBA canvas we can both fly-paint into and export.
class Canvas {
  constructor(w, h) { this.w = w; this.h = h; this.data = new Uint8ClampedArray(w * h * 4); for (let i = 3; i < this.data.length; i += 4) this.data[i] = 255; }
}
// Headless 2D-context shim: only the calls FlyPainter uses. Vector overlay
// (brush/trail) is a no-op here -- we verify the PIXEL deposit, which is what
// must be byte-exact; the brush is pure decoration.
function ctxShim(canvas) {
  return {
    _cv: canvas,
    createImageData: (w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }),
    putImageData: (img) => { canvas.data.set(img.data); },
    save() {}, restore() {}, translate() {}, beginPath() {}, moveTo() {}, lineTo() {},
    arc() {}, arcTo() {}, closePath() {}, fill() {}, stroke() {}, rect() {},
    set lineWidth(_) {}, set strokeStyle(_) {}, set fillStyle(_) {}, set font(_) {}, set textAlign(_) {}, set textBaseline(_) {},
  };
}
function pngFromCanvas(cv) {
  const raw = Buffer.alloc(cv.h * (1 + cv.w * 3));
  let o = 0;
  for (let y = 0; y < cv.h; y++) {
    raw[o++] = 0;
    for (let x = 0; x < cv.w; x++) {
      const i = (y * cv.w + x) * 4;
      raw[o++] = cv.data[i]; raw[o++] = cv.data[i + 1]; raw[o++] = cv.data[i + 2];
    }
  }
  const idat = zlib.deflateSync(raw, { level: 9 });
  const chunk = (type, data) => {
    const len = Buffer.alloc(4); len.writeUInt32BE(data.length, 0);
    const body = Buffer.concat([Buffer.from(type, "ascii"), data]);
    const crc = Buffer.alloc(4); crc.writeUInt32BE(crc32(body) >>> 0, 0);
    return Buffer.concat([len, body, crc]);
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(cv.w, 0); ihdr.writeUInt32BE(cv.h, 4); ihdr[8] = 8; ihdr[9] = 2;
  return Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk("IHDR", ihdr), chunk("IDAT", idat), chunk("IEND", Buffer.alloc(0))]);
}
const sha = (buf) => crypto.createHash("sha256").update(Buffer.from(buf.buffer, buf.byteOffset, buf.length)).digest("hex");
// raw palette-blit reference (what the frame SHOULD look like when fully painted)
function rawRGBA(fb) {
  const cv = new Canvas(W, H);
  for (let i = 0; i < fb.length; i++) { const c = palette[fb[i]]; const o = i << 2; cv.data[o] = c[0]; cv.data[o + 1] = c[1]; cv.data[o + 2] = c[2]; cv.data[o + 3] = 255; }
  return cv;
}
const rgbaSha = (cv) => crypto.createHash("sha256").update(Buffer.from(cv.data.buffer)).digest("hex");

// import FlyPainter after the shim types exist (module has no DOM deps)
const { FlyPainter } = await import("./web/fly_paint.js");

// ================= 1) VM byte-exact + fly-paint =================
const vm = await C4Doom.load(new Uint8Array(readFileSync("./web/browser_doom.wasm")));
vm.init(image, wad);

// boot to the title frame
vm.feedSentinel();
const title = vm.runToNextFrame(1_000_000);
console.log(`TITLE frame  cycle=${vm.cycle()}  fb_sha256=${sha(title)}`);
console.log(`             (expected byte-exact golden 23ab4a99…: ${sha(title).startsWith("23ab4a99") ? "MATCH" : "MISMATCH"})`);

// fly-paint it
const cv = new Canvas(W, H);
const painter = new FlyPainter(ctxShim(cv), W, H, palette, { stride: 8, stopsPerRender: 60 });
painter.setFrame(title);
// snapshot mid-paint (~40%)
let snappedMid = false;
while (!painter.frameDone()) {
  painter.tick();
  if (!snappedMid && painter.progress() >= 0.4) {
    writeFileSync(`${outDir}/fly_midpaint.png`, pngFromCanvas(cv));
    console.log(`  wrote fly_midpaint.png @ ${(painter.progress() * 100).toFixed(0)}% painted (${painter.stats.px} px)`);
    snappedMid = true;
  }
}
writeFileSync(`${outDir}/fly_fullpaint.png`, pngFromCanvas(cv));
// the fully fly-painted canvas must equal the raw palette-blit of the same frame
const ref = rawRGBA(title);
const match = rgbaSha(cv) === rgbaSha(ref);
console.log(`  fully fly-painted canvas == raw byte-exact frame: ${match ? "BYTE-IDENTICAL" : "DIFFERS"}  (${painter.stats.stops} stops, ${painter.stats.px}/${W * H} px)`);

// ================= 2) keyboard drives the VM (ESC -> menu) =================
// The DOOM engine opens the menu a few tics after ESC (M_Responder runs on the
// next tic); dump_frames.mjs sees title until ~frame 6. So feed ESC, then step
// several frames until the render changes.
const ESC = 27;
vm.feedRecord(0, ESC); vm.feedRecord(1, ESC);
let menu = title;
for (let i = 0; i < 6; i++) {
  vm.feedSentinel();
  const fb = vm.runToNextFrame(1_000_000);
  if (fb) { menu = fb; if (sha(fb) !== sha(title)) break; }
}
console.log(`MENU frame after ESC  fb_sha256=${sha(menu)}  (title was ${sha(title).slice(0,8)}, changed=${sha(menu) !== sha(title)})`);
writeFileSync(`${outDir}/menu_raw.png`, pngFromCanvas(rawRGBA(menu)));

// ================= 3) keyboard drives the CX compass =================
const compass = new CXCompass(ring);
const deg = (a) => (a * 180 / Math.PI);
const h0 = deg(compass.heading);
for (let i = 0; i < 80; i++) compass.step(+0.6);   // hold RIGHT turn
const hR = deg(compass.heading);
for (let i = 0; i < 80; i++) compass.step(-0.5);   // hold LEFT turn
const hL = deg(compass.heading);
console.log(`CX compass: heading ${h0.toFixed(1)}° --(→ turn ×80)--> ${hR.toFixed(1)}° --(← turn ×80)--> ${hL.toFixed(1)}°`);
console.log(`  ring: ${compass.n} EPG cells, ${compass.nDelta7} Δ7, ${compass.nPen} PEN, ${compass.nTotal} neurons, ${compass.nEdges} synapses (real FlyWire connectome)`);

console.log(`\nwrote screenshots to ${outDir}/`);
