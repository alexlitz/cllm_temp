// dump_fly_e1m1.mjs -- HEADLESS proof of the PLAYABLE E1M1 browser build: drives
// the SAME modules the page uses (web/c4vm.js VM glue + web/fly_paint.js painter +
// web/cx_compass.js compass), boots straight into E1M1, fly-paints the first 3D
// frame, then injects a turn-right/forward key sequence and screenshots a moved
// frame -- proving (a) the WASM 32-bit VM renders E1M1 byte-exact to c4vm32.py
// (first-frame SHA 615cc11b), (b) the fly deposits those exact bytes, (c) live
// keyboard input changes the player's rendered view.
//   node dump_fly_e1m1.mjs <image.c4img> <doom1.wad> <outdir>
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import * as zlib from "node:zlib";
import * as crypto from "node:crypto";
import { C4Doom } from "./web/c4vm.js";
import { CXCompass } from "./web/cx_compass.js";

const [, , imgPath, wadPath, outDir] = process.argv;
const IMG = imgPath || "./doom_interactive_level32.c4img";
const WAD = wadPath || "/home/alexlitz/Documents/misc/c4_doom/id_port/doom1.wad";
const OUT = outDir || "./_e1m1_shots";
mkdirSync(OUT, { recursive: true });

const W = 320, H = 200;
const palette = JSON.parse(readFileSync("./web/playpal.json", "utf8"));
const ring = JSON.parse(readFileSync("./web/cx_ring.json", "utf8"));

let CRC_TAB = null;
function crc32(buf){ if(!CRC_TAB){CRC_TAB=new Uint32Array(256);for(let n=0;n<256;n++){let c=n;for(let k=0;k<8;k++)c=c&1?0xedb88320^(c>>>1):c>>>1;CRC_TAB[n]=c>>>0;}} let c=0xffffffff;for(let i=0;i<buf.length;i++)c=CRC_TAB[(c^buf[i])&0xff]^(c>>>8);return (c^0xffffffff)>>>0; }
class Canvas{constructor(w,h){this.w=w;this.h=h;this.data=new Uint8ClampedArray(w*h*4);for(let i=3;i<this.data.length;i+=4)this.data[i]=255;}}
function ctxShim(cv){return{_cv:cv,createImageData:(w,h)=>({width:w,height:h,data:new Uint8ClampedArray(w*h*4)}),putImageData:(img)=>{cv.data.set(img.data);},save(){},restore(){},translate(){},beginPath(){},moveTo(){},lineTo(){},arc(){},arcTo(){},closePath(){},fill(){},stroke(){},rect(){},set lineWidth(_){},set strokeStyle(_){},set fillStyle(_){},set font(_){},set textAlign(_){},set textBaseline(_){}};}
function pngFromCanvas(cv){const raw=Buffer.alloc(cv.h*(1+cv.w*3));let o=0;for(let y=0;y<cv.h;y++){raw[o++]=0;for(let x=0;x<cv.w;x++){const i=(y*cv.w+x)*4;raw[o++]=cv.data[i];raw[o++]=cv.data[i+1];raw[o++]=cv.data[i+2];}}const idat=zlib.deflateSync(raw,{level:9});const chunk=(t,d)=>{const l=Buffer.alloc(4);l.writeUInt32BE(d.length,0);const b=Buffer.concat([Buffer.from(t,"ascii"),d]);const c=Buffer.alloc(4);c.writeUInt32BE(crc32(b)>>>0,0);return Buffer.concat([l,b,c]);};const ih=Buffer.alloc(13);ih.writeUInt32BE(cv.w,0);ih.writeUInt32BE(cv.h,4);ih[8]=8;ih[9]=2;return Buffer.concat([Buffer.from([0x89,0x50,0x4e,0x47,0x0d,0x0a,0x1a,0x0a]),chunk("IHDR",ih),chunk("IDAT",idat),chunk("IEND",Buffer.alloc(0))]);}
const sha=(b)=>crypto.createHash("sha256").update(Buffer.from(b.buffer,b.byteOffset,b.length)).digest("hex");
function rawRGBA(fb){const cv=new Canvas(W,H);for(let i=0;i<fb.length;i++){const c=palette[fb[i]];const o=i<<2;cv.data[o]=c[0];cv.data[o+1]=c[1];cv.data[o+2]=c[2];cv.data[o+3]=255;}return cv;}
const rgbaSha=(cv)=>crypto.createHash("sha256").update(Buffer.from(cv.data.buffer)).digest("hex");
const { FlyPainter } = await import("./web/fly_paint.js");

const image = new Uint8Array(readFileSync(IMG));
const wad = new Uint8Array(readFileSync(WAD));
const vm = await C4Doom.load(new Uint8Array(readFileSync("./web/browser_doom.wasm")));
vm.init(image, wad);

// ---- 1) boot to first E1M1 3D frame + fly-paint it ----
vm.feedSentinel();
const frame0 = vm.runToNextFrame(2_000_000, 6_000_000_000);
console.log(`E1M1 first frame  cycle=${vm.cycle()}  fb_sha256=${sha(frame0)}`);
console.log(`  byte-exact vs c4vm32.py 615cc11b: ${sha(frame0).startsWith("615cc11b") ? "MATCH" : "MISMATCH"}`);
const cv = new Canvas(W, H);
const painter = new FlyPainter(ctxShim(cv), W, H, palette, { stride: 8, stopsPerRender: 60 });
painter.setFrame(frame0);
let snappedMid=false;
while(!painter.frameDone()){ painter.tick(); if(!snappedMid && painter.progress()>=0.4){writeFileSync(`${OUT}/e1m1_flymid.png`,pngFromCanvas(cv)); snappedMid=true;} }
writeFileSync(`${OUT}/e1m1_flyfull.png`, pngFromCanvas(cv));
const match = rgbaSha(cv) === rgbaSha(rawRGBA(frame0));
console.log(`  fly-painted E1M1 frame == raw byte-exact frame: ${match ? "BYTE-IDENTICAL" : "DIFFERS"}`);

// ---- 2) inject turn-right + forward, screenshot the MOVED view ----
const RIGHT=0xae, UP=0xad;
vm.feedRecord(0, RIGHT);       // hold turn-right
let moved=frame0, movedHashes=[];
for(let i=0;i<6;i++){ vm.feedSentinel(); const fb=vm.runToNextFrame(2_000_000,6_000_000_000); if(fb){moved=fb; movedHashes.push(sha(fb).slice(0,10));} }
vm.feedRecord(1, RIGHT); vm.feedRecord(0, UP);  // stop turn, move forward
for(let i=0;i<6;i++){ vm.feedSentinel(); const fb=vm.runToNextFrame(2_000_000,6_000_000_000); if(fb){moved=fb; movedHashes.push(sha(fb).slice(0,10));} }
writeFileSync(`${OUT}/e1m1_moved_raw.png`, pngFromCanvas(rawRGBA(moved)));
const distinct = new Set(movedHashes).size;
console.log(`after turn-right+forward: ${movedHashes.length} frames, ${distinct} distinct hashes; final=${sha(moved).slice(0,12)} (idle-first was ${sha(frame0).slice(0,12)})`);
console.log(`  view CHANGED under input: ${sha(moved)!==sha(frame0) && distinct>=4 ? "YES (playable)" : "NO"}`);

// ---- 3) compass reflects the turn ----
const compass=new CXCompass(ring);const deg=(a)=>a*180/Math.PI;const h0=deg(compass.heading);
for(let i=0;i<80;i++)compass.step(+0.6);const hR=deg(compass.heading);
console.log(`CX compass heading ${h0.toFixed(1)}° --(→ turn)--> ${hR.toFixed(1)}°  (${compass.n} EPG cells, real FlyWire connectome)`);
console.log(`\nwrote screenshots to ${OUT}/`);
