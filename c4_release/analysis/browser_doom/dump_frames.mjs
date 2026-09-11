// dump_frames.mjs -- render a SEQUENCE of byte-exact c4 Doom frames to numbered
// PNGs through the EXACT frontend path (web/c4vm.js glue + web/playpal.json
// palette + web/browser_doom.wasm), for assembly into a video.
//
// It boots the interactive image, renders the byte-exact TITLE, feeds ESC to
// open the DOOM menu, then feeds arrow-key presses to move the skull cursor --
// every frame comes from the real VM (no mockups). Per-frame SHA-256 is printed
// so title frames can be gated against the golden 23ab4a99... (title-line SHA
// 2e883404...).
//
//   node dump_frames.mjs <image.c4img> <doom1.wad> <outdir>
//
// Input schedule is defined below (SCHED). Frames are held (repeated) after
// key events so the video dwells on each state.
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import * as zlib from "node:zlib";
import * as crypto from "node:crypto";
import { C4Doom } from "./web/c4vm.js";

const [, , imgPath, wadPath, outDir] = process.argv;
if (!imgPath || !wadPath || !outDir) {
  console.error("usage: node dump_frames.mjs <image.c4img> <doom1.wad> <outdir>");
  process.exit(2);
}
mkdirSync(outDir, { recursive: true });

const image = new Uint8Array(readFileSync(imgPath));
const wad = new Uint8Array(readFileSync(wadPath));
const palette = JSON.parse(readFileSync("./web/playpal.json", "utf8"));

// linuxdoom keycodes (doomdef.h), matching web/index.html KEYMAP + play_doom.py.
const ESC = 27, ENTER = 13, DOWN = 0xaf, UP = 0xad;
const DN = 0, UPEV = 1; // event type: 0=keydown, 1=keyup

// Per-VM-frame input schedule: frame index -> [[type, code], ...].
// Frames 0-4 are boot->title (byte-exact 23ab4a99). ESC at frame 5 opens the
// menu; then arrow-DOWN / arrow-UP presses walk the skull cursor down the menu
// (New Game / Options / Load / Save / Quit) and back up.
const SCHED = {
  5:  [[DN, ESC], [UPEV, ESC]],     // ESC -> open DOOM menu
  8:  [[DN, DOWN], [UPEV, DOWN]],   // skull down 1 (Options)
  11: [[DN, DOWN], [UPEV, DOWN]],   // skull down 2 (Load Game)
  14: [[DN, DOWN], [UPEV, DOWN]],   // skull down 3 (Save Game / Quit)
  17: [[DN, DOWN], [UPEV, DOWN]],   // skull down 4 (Quit Game)
  20: [[DN, UP], [UPEV, UP]],       // skull up 1
  23: [[DN, UP], [UPEV, UP]],       // skull up 2
};
const NF = 27; // total VM frames to render

const W = 320, H = 200;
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
    const body = Buffer.concat([Buffer.from(type, "ascii"), data]);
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
const sha = (fb) => crypto.createHash("sha256")
  .update(Buffer.from(fb.buffer, fb.byteOffset, fb.length)).digest("hex");

const wasmBytes = new Uint8Array(readFileSync("./web/browser_doom.wasm"));
const vm = await C4Doom.load(wasmBytes);
vm.init(image, wad);

const manifest = [];
for (let f = 0; f < NF; f++) {
  for (const [t, c] of (SCHED[f] || [])) vm.feedRecord(t, c);
  vm.feedSentinel();
  const fb = vm.runToNextFrame(1_000_000);
  if (!fb) { console.log(`(no frame ${f}; halted=${vm.halted()})`); break; }
  const s = sha(fb);
  const png = toPng(fb);
  const name = `frame_${String(f).padStart(3, "0")}.png`;
  writeFileSync(`${outDir}/${name}`, png);
  const evt = (SCHED[f] || []).map(([t, c]) => `${t === 0 ? "dn" : "up"}:${c}`).join(",");
  console.log(`FRAME ${String(f).padStart(2)} cycle=${vm.cycle()} sha256=${s.slice(0, 16)} ${evt ? "<< " + evt : ""}`);
  manifest.push({ frame: f, file: name, sha256: s, cycle: vm.cycle(), input: evt });
}
writeFileSync(`${outDir}/manifest.json`, JSON.stringify(manifest, null, 2));
console.log(`wrote ${manifest.length} frames to ${outDir}/`);
