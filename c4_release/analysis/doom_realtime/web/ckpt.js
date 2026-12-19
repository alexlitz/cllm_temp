// ckpt.js -- the checkpoint wire format header (src/wasm.rs), for the orchestrator (no wasm).
// *[draft -- AI-written, pending review]*
// header of a checkpoint (wire format in src/wasm.rs): the fields the orchestrator routes on,
// plus the byte offsets of start[] and of d_val (for the negative controls)
export function ckptHeader(u8) {
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  let i = 0;
  const u32 = () => { const x = dv.getUint32(i, true); i += 4; return x; };
  const skipBytes = () => { const n = u32(); i += (n + 3) & ~3; return n; };
  const r = u32(); u32(); u32();
  const startOff = i; i += 16;
  u32(); skipBytes();
  const n = dv.getFloat64(i, true); i += 8;
  i += 16;
  const halted = u32() !== 0, ni = u32();
  const na = u32(); i += 4 * na;
  const dValOff = i + 4, nVal = u32(); i += (nVal + 3) & ~3;
  return { r, n, halted, needInput: ni === 0 ? null : ni - 1, startOff, dValOff, nVal };
}

