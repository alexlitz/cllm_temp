// render_frontend_test.mjs -- exercise the EXACT frontend render path (the same
// c4vm.js glue + playpal.json palette + wasm the browser uses), headless, and
// write the resulting RGBA frame to a PNG. Proves index.html would draw this.
//
//   node render_frontend_test.mjs <image.c4img> <doom1.wad> <nframes> [input]
// input = "frame:type:code,..." (e.g. "5:0:27" = ESC keydown at frame 5)
import { readFileSync, writeFileSync } from "node:fs";
import * as zlib from "node:zlib";
import * as crypto from "node:crypto";
import { C4Doom } from "./web/c4vm.js";

const [, , imgPath, wadPath, nfArg, inputArg] = process.argv;
const image = new Uint8Array(readFileSync(imgPath));
const wad = new Uint8Array(readFileSync(wadPath));
const palette = JSON.parse(readFileSync("./web/playpal.json", "utf8"));
const NF = parseInt(nfArg || "8", 10);
const sched = {};
for (const tok of (inputArg || "").split(",")) {
  if (!tok.trim()) continue;
  const [f, t, c] = tok.split(":").map(Number);
  (sched[f] ||= []).push([t, c]);
}

const wasmBytes = new Uint8Array(readFileSync("./web/browser_doom.wasm"));
const vm = await C4Doom.load(wasmBytes);
vm.init(image, wad);

const W = 320, H = 200;
function toPng(fb) {
  // palette-blit exactly like index.html drawFrame, then encode a PNG (RGB).
  const raw = Buffer.alloc(H * (1 + W * 3));
  let o = 0;
  for (let y = 0; y < H; y++) {
    raw[o++] = 0; // filter none
    for (let x = 0; x < W; x++) {
      const c = palette[fb[y * W + x]];
      raw[o++] = c[0]; raw[o++] = c[1]; raw[o++] = c[2];
    }
  }
  const idat = zlib.deflateSync(raw, { level: 9 });
  const chunk = (type, data) => {
    const len = Buffer.alloc(4); len.writeUInt32BE(data.length, 0);
    const tb = Buffer.from(type, "ascii");
    const body = Buffer.concat([tb, data]);
    const crc = Buffer.alloc(4); crc.writeUInt32BE(crc32(body) >>> 0, 0);
    return Buffer.concat([len, body, crc]);
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(W, 0); ihdr.writeUInt32BE(H, 4);
  ihdr[8] = 8; ihdr[9] = 2; // 8-bit, RGB
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk("IHDR", ihdr), chunk("IDAT", idat), chunk("IEND", Buffer.alloc(0)),
  ]);
}
let CRC_TAB = null;
function crc32(buf) {
  if (!CRC_TAB) {
    CRC_TAB = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
      let c = n;
      for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
      CRC_TAB[n] = c >>> 0;
    }
  }
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC_TAB[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}
const sha = (fb) => crypto.createHash("sha256").update(Buffer.from(fb.buffer, fb.byteOffset, fb.length)).digest("hex");

let last = null;
for (let f = 0; f < NF; f++) {
  for (const [t, c] of (sched[f] || [])) vm.feedRecord(t, c);
  vm.feedSentinel();
  const fb = vm.runToNextFrame(1_000_000);
  if (!fb) { console.log(`(no frame ${f})`); break; }
  console.log(`FRAME ${f} cycle=${vm.cycle()} sha256=${sha(fb)}`);
  last = fb;
}
if (last) {
  const png = toPng(last);
  const outPath = "./web/_frontend_render.png";
  writeFileSync(outPath, png);
  console.log(`wrote ${outPath} (${png.length} bytes) from the frontend render path`);
}
