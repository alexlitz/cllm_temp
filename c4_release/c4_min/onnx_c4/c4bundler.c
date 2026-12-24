/* c4bundler.c -- the bundler, written in the C4 subset of C.
 * *[draft -- AI-written, pending review]*  docs/CHECKLIST_ONNX_BUNDLER_QUINE.md
 *
 * Reads on stdin (a container of three files and two numbers, each length-prefixed u32 LE):
 *   runtime source text (softfloat.c + exp64.c + c4onnx.c), the step graph (.onnx bytes),
 *   the c4 compiler's listing of the target program (NCODE, the code words, NDATA, the data
 *   bytes; one unsigned decimal per line -- system_prompt.c's output), then u32 flags,
 *   u32 max_tokens.
 * Writes bundle.c on stdout: the runtime text, then a main() whose string literal is the payload
 * (c4onnx.c's input format) carrying the model and the loaded bytecode.  The loader is the
 * package's (api._load_words without the argv prologue, as run_corpus1096.compile_case):
 * imm = signed 24-bit field; abi.tag_syscalls folds a syscall's following ADJ argc into its imm
 * and turns LEA / ENT / ADJ byte offsets into slots.  Output must equal bundler.py's byte for byte.
 * Builds with src/compiler32.py and with gcc -m32 -fwrapv.  No '/' or '%' on negative values.
 */
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

char *IN; int IN_LEN; int ON;

int u32(int p) {
  return (IN[p] & 255) | ((IN[p + 1] & 255) << 8) | ((IN[p + 2] & 255) << 16) | ((IN[p + 3] & 255) << 24);
}

/* Output is collected in OB and written 4,000 bytes at a time as the FORMAT of one printf (a '%' is doubled),
 * instead of one printf("%c") per byte: the same bytes, about 10,000 calls instead of 37.8 million for a 0.5B
 * bundle (wave 14: on the Python reference c4 VM every call is logged by the file runner, and the payload copy
 * doubled the memory cells; the first run was KILLED_MEMORY at 5 GB).  The output never holds a NUL byte. */
char *OB; int OBN;
int ob_flush() { if (OBN) { OB[OBN] = 0; printf(OB); OBN = 0; } return 0; }
int pc(int c) {
  if (c == '%') { OB[OBN] = '%'; OBN = OBN + 1; }
  OB[OBN] = c; OBN = OBN + 1;
  if (OBN >= 4000) ob_flush();
  return 0;
}

int ps(char *s) { while (*s) { pc(*s); s = s + 1; } return 0; }

int pdec(int v) {                  /* v >= 0 */
  int d; int q;
  d = 1; while (d * 10 <= v && d < 1000000000) d = d * 10;
  while (d > 0) { q = v / d; pc('0' + q); v = v - q * d; d = d / 10; }
  return 0;
}

int safe(int b) { return b >= 32 && b < 127 && b != '"' && b != '\\' && b != '?'; }

int esc(int c) {                   /* one payload byte inside the string literal */
  c = c & 255;
  if (safe(c)) pc(c);
  else { pc('\\'); pc('0' + ((c >> 6) & 7)); pc('0' + ((c >> 3) & 7)); pc('0' + (c & 7)); }
  return 0;
}

int put_u32(int v) { esc(v); esc(v >> 8); esc(v >> 16); esc(v >> 24); return 0; }

int main() {
  int cap; int n; int r; int p; int rt; int rtn; int ox; int on; int lp; int ln; int flags; int maxtok;
  int *W; int nw; int v; int c; int q; int ncode; int ndata; int i; int op; int imm; int *OP; int *IM;
  cap = 1 << 24;
  OB = malloc(4200); OBN = 0;
  IN = malloc(cap + 16);
  n = 0; r = 1;
  while (r > 0 && n < cap) { r = read(0, IN + n, 65536); if (r > 0) n = n + r; }
  IN_LEN = n;
  p = 0;
  rtn = u32(p); rt = p + 4; p = rt + rtn;
  on = u32(p); ox = p + 4; p = ox + on;
  ln = u32(p); lp = p + 4; p = lp + ln;
  flags = u32(p); maxtok = u32(p + 4);
  /* parse the listing: unsigned decimals (mod 2^32) */
  W = malloc(4 * (ln + 2)); nw = 0; q = 0;
  while (q < ln) {
    c = IN[lp + q];
    if (c >= '0' && c <= '9') {
      v = 0;
      while (q < ln && IN[lp + q] >= '0' && IN[lp + q] <= '9') { v = v * 10 + (IN[lp + q] - '0'); q = q + 1; }
      W[nw] = v; nw = nw + 1;
    } else q = q + 1;
  }
  ncode = W[0];
  ndata = W[ncode + 1];
  if (ndata != 0) { printf("data segment: needs the I/O build (input section); not bundled by this mode\n"); return 1; }
  /* loader: op, signed 24-bit imm, tag_syscalls */
  OP = malloc(4 * ncode + 4); IM = malloc(4 * ncode + 4);
  i = 0;
  while (i < ncode) {
    OP[i] = W[1 + i] & 255;
    imm = (W[1 + i] >> 8) & 16777215;
    if (imm & 8388608) imm = imm - 16777216;
    IM[i] = imm;
    i = i + 1;
  }
  i = 0;
  while (i < ncode) {
    op = OP[i]; imm = IM[i];
    if ((op == 30 || op == 31 || op == 32 || op == 33) && i + 1 < ncode && OP[i + 1] == 7) imm = IM[i + 1] >> 2;
    if (op == 0 || op == 6 || op == 7) {
      if (imm & 3) { printf("unaligned LEA/ENT/ADJ imm\n"); return 1; }
      imm = imm >> 2;
    }
    W[i] = imm;                    /* reuse W for the tagged imms */
    i = i + 1;
  }
  /* bundle.c: the runtime text, then main() whose string literal is the payload, written straight from the
   * container (no copy of the payload is held) */
  ON = 20 + on + 4 + 8 * ncode + 12;
  i = 0; while (i < rtn) { pc(IN[rt + i] & 255); i = i + 1; }
  ps("/* bundle main: the payload below is the step graph (.onnx) + the program bytecode. */\n");
  ps("int main(int argc, char **argv) {\n");
  ps("  init_consts();\n");
  ps("  load_bytes(\"");
  esc('C'); esc('4'); esc('O'); esc('B');
  put_u32(1); put_u32(flags); put_u32(maxtok); put_u32(on);
  i = 0; while (i < on) { esc(IN[ox + i]); i = i + 1; }
  put_u32(ncode);
  i = 0; while (i < ncode) { put_u32(OP[i]); put_u32(W[i]); i = i + 1; }
  put_u32(0); put_u32(0); put_u32(0);
  ps("\", "); pdec(ON); ps(");\n");
  ps("  return run_payload(0);\n");
  ps("}\n");
  ob_flush();
  return 0;
}
