// mem.js -- byte-addressed paged memory (64 KiB pages over the 32-bit space).
// *[draft -- AI-written, pending review]*
// Used by the draft (untrusted) and, wrapped by LaneMem in verifier.js, by the lanes.

const T32 = 4294967296;

export class PagedMem {
  constructor() { this.pages = new Array(65536).fill(null); }
  page(p) {
    let pg = this.pages[p];
    if (pg === null) { pg = new Uint8Array(65536); this.pages[p] = pg; }
    return pg;
  }
  getByte(a) { const pg = this.pages[a >>> 16]; return pg === null ? 0 : pg[a & 0xffff]; }
  setByte(a, v) { this.page(a >>> 16)[a & 0xffff] = v; }
  // little-endian word of bytes a..a+3 (addresses mod 2^32); a is a u32
  word(a) {
    const off = a & 0xffff;
    if (off <= 0xfffc) {
      const pg = this.pages[a >>> 16];
      if (pg === null) return 0;
      return (pg[off] | (pg[off + 1] << 8) | (pg[off + 2] << 16)) + pg[off + 3] * 16777216;
    }
    return this.getByte(a) + this.getByte((a + 1) % T32) * 256 +
      this.getByte((a + 2) % T32) * 65536 + this.getByte((a + 3) % T32) * 16777216;
  }
  writeBytesRaw(a, bytes) { for (let i = 0; i < bytes.length; i++) this.setByte((a + i) % T32, bytes[i]); }
  // {page index: Uint8Array} of non-zero pages (for digests)
  snapshotNonzero() {
    const out = new Map();
    for (let p = 0; p < 65536; p++) {
      const pg = this.pages[p];
      if (pg === null) continue;
      for (let i = 0; i < 65536; i++) if (pg[i]) { out.set(p, pg); break; }
    }
    return out;
  }
}
