/* qprint.c -- the quine's inner program: the bytecode the frame network runs.
 * *[draft -- AI-written, pending review]*  docs/CHECKLIST_ONNX_BUNDLER_QUINE.md
 *
 * Its data rows (input section, from 0x10000) are: u32 nT, u32 nP, T (nT bytes), P (nP bytes).
 * It prints T, replacing byte 1 with the C-literal escape of T and byte 2 with that of P.  With T the
 * quine's text (holes marked 1 and 2) and P its payload, the printed text is the quine's source.
 * Output is the raw PRTF primitive: printf(c) compiles to PSH; PRTF; ADJ with AX = c, and the
 * neural I/O frame emits </think> BYTE(AX & 255) <think> (docs/IO_05B.md).  No libc, no globals,
 * no string literals (so the data segment is exactly the rows above).
 * Escape rule = bundler.c_literal: bytes 32..126 except '"', '\\', '?' raw, all others \ooo.
 */
int main() {
  char *d; char *tab; int nt; int np; char *t; char *te; char *s; char *se; int c; int b;
  d = (char *)65536;
  tab = (char *)7340032;           /* 0x700000: clear of the data rows, the stack and the I/O regions */
  nt = (d[0] & 255) | ((d[1] & 255) << 8) | ((d[2] & 255) << 16);
  np = (d[4] & 255) | ((d[5] & 255) << 8) | ((d[6] & 255) << 16);
  b = 0;
  while (b < 256) { tab[b] = b >= 32 && b < 127 && b != 34 && b != 92 && b != 63; b = b + 1; }
  t = d + 8; te = t + nt;
  while (t < te) {
    c = *t;
    s = 0; se = 0;
    if (c == 1) { s = d + 8; se = te; }
    else if (c == 2) { s = te; se = te + np; }
    else printf(c);
    while (s < se) {
      b = *s & 255;
      if (tab[b]) printf(b);
      else { printf(92); printf(48 + (b >> 6)); printf(48 + ((b >> 3) & 7)); printf(48 + (b & 7)); }
      s = s + 1;
    }
    t = t + 1;
  }
  return 0;
}
