// transpile32.c -- M2 committed void->int variant of
//   c4_doom/id_port/transpile_c/transpile.c (SHA-tracked below).
// The ONLY change vs the upstream transpile.c is a mechanical rewrite of the
// 12 void-returning PROCEDURE definitions to int-returning (c4/compiler32 is
// int-only and rejects `void` as a return type).  These 12 functions never
// `return` a value and their callers ignore the result, so the rewrite is
// semantics-preserving.  `void` tokens INSIDE STRING LITERALS (the KW table,
// the parser's keyword probes, the (void)->() param-list rule) are UNTOUCHED
// -- a blind s/void/int/ would corrupt the transpiler's own keyword logic.
// The upstream c4_doom transpile.c / transpile.py are NOT modified (Doom SHAs
// 2e883404 / 4a9e837c untouched).  See docs/C4_TRANSPILER_ON_TRANSFORMER_M2.md.
//
// rewritten function defs (upstream line numbers): 1509,1511,1533,1543,1554,2414,2445,2709,2825,2830,3391,3412

// ===========================================================================
// transpile.c  --  a Doom -> c4-subset C transpiler, WRITTEN IN the c4 subset.
//
// Re-implements ../transpile.py for the byte-exact leaf modules
// (m_fixed.c, m_random.c, m_bbox.c, m_swap.c).  A genuine c4 program: it
// compiles under the parent c4 compiler and runs on the native ./c4 VM.
//
//   usage:  ./c4 transpile.c INPUT.c        (emits transpiled C to stdout)
//
// Written in char/int/pointer only.  Obeys the native ./c4 constraints:
//   - ALL locals declared at the top of each function (no mid-block decls)
//   - NO local arrays (use malloc)
//   - NO global initializers / statically-sized global arrays
//   - `int` is a machine word (8 bytes); pointer arrays malloc n*sizeof(int)
//   - callee defined before caller (functions hand-ordered)
//   - `//` comments only
// So it self-hosts once coverage is complete.  See DESIGN.md.
//
// A real hand-written TOKENIZER decides keyword/identifier/string boundaries
// (never a regex); the lowering passes are span-preserving textual transforms
// off that token stream -- so id-Software's exact whitespace survives
// byte-for-byte in the bodies we do not rewrite.
// ===========================================================================

// ---- token kinds (enum constants are legal in the c4 subset) ----
enum {
  TK_EOF, TK_ID, TK_KW, TK_NUM, TK_STR, TK_CHAR,
  TK_PUNCT, TK_LCOMMENT, TK_BCOMMENT, TK_HASH
};

// ---- global tables (filled in main()) ----
char *KW;                 // space-delimited keyword list
char **MAC_NAME;          // macro names
char **MAC_VAL;           // macro replacement text
int  *MAC_WRAP;           // paren-wrap flag per macro
int   MAC_N;
char *FIXEDMUL_BODY;
char *FIXEDDIV2_BODY;
char *NBUF;                // shared itoa10 scratch (global; native ./c4 has no local arrays)

// ---------------------------------------------------------------------------
// primitives
// ---------------------------------------------------------------------------
int slen(char *s) {
  int n;
  n = 0;
  while (s[n]) { n = n + 1; }
  return n;
}

int scopy(char *dst, char *src, int n) {
  int i;
  i = 0;
  while (i < n) { dst[i] = src[i]; i = i + 1; }
  return n;
}

int is_space(int c) {
  if (c == ' ') { return 1; }
  if (c == 9) { return 1; }
  if (c == 13) { return 1; }
  if (c == '\n') { return 1; }
  return 0;
}
int is_alpha(int c) {
  if (c >= 'a' && c <= 'z') { return 1; }
  if (c >= 'A' && c <= 'Z') { return 1; }
  if (c == '_') { return 1; }
  return 0;
}
int is_digit(int c) {
  if (c >= '0' && c <= '9') { return 1; }
  return 0;
}
int is_alnum(int c) {
  if (is_alpha(c)) { return 1; }
  if (is_digit(c)) { return 1; }
  return 0;
}

// grow-on-append buffer.  buf is a char** so we can reallocate.
int buf_append(char **pbuf, int *plen, int *pcap, char *src, int n) {
  char *buf; int len; int cap; char *nb; int nc; int i;
  buf = *pbuf; len = *plen; cap = *pcap;
  if (len + n + 1 > cap) {
    nc = cap * 2;
    if (nc < len + n + 1) { nc = len + n + 16; }
    nb = malloc(nc);
    i = 0;
    while (i < len) { nb[i] = buf[i]; i = i + 1; }
    buf = nb; cap = nc;
  }
  i = 0;
  while (i < n) { buf[len + i] = src[i]; i = i + 1; }
  len = len + n;
  buf[len] = 0;
  *pbuf = buf; *plen = len; *pcap = cap;
  return len;
}
int buf_puts(char **pbuf, int *plen, int *pcap, char *s) {
  return buf_append(pbuf, plen, pcap, s, slen(s));
}
int buf_putc(char **pbuf, int *plen, int *pcap, int c) {
  char ch;
  ch = c;
  return buf_append(pbuf, plen, pcap, &ch, 1);
}

// is src[start..start+len) equal to NUL-terminated word w ?
int tok_eq(char *src, int s, int l, char *w) {
  int wl; int j;
  wl = slen(w);
  if (l != wl) { return 0; }
  j = 0;
  while (j < wl) { if (src[s+j] != w[j]) { return 0; } j = j + 1; }
  return 1;
}

// is src[start..start+len) a keyword?  KW is " a b c ... " space-delimited.
int kw_is(char *src, int start, int len) {
  char *k; int i; int j; int m;
  k = KW;
  i = 0;
  while (k[i]) {
    if (k[i] == ' ') { i = i + 1; }
    else {
      j = 0; m = 1;
      while (k[i + j] && k[i + j] != ' ') {
        if (j >= len || k[i + j] != src[start + j]) { m = 0; }
        j = j + 1;
      }
      if (m && j == len) { return 1; }
      i = i + j;
    }
  }
  return 0;
}

// integer -> decimal into malloc'd buf return; (buf must hold 32 bytes)
int itoa10(int v, char *buf) {
  int i; int j; char *t;
  t = malloc(32);
  i = 0;
  if (v == 0) { buf[0] = '0'; buf[1] = 0; return 1; }
  while (v > 0) { t[i] = '0' + (v % 10); v = v / 10; i = i + 1; }
  j = 0;
  while (i > 0) { i = i - 1; buf[j] = t[i]; j = j + 1; }
  buf[j] = 0;
  return j;
}

// ===========================================================================
// TOKENIZER.  Produces parallel arrays tk/ts/tl (kind/start/len).  Returns the
// token count.  Trivia (whitespace) is not tokenized; passes reconstruct it
// from the gap between consecutive tokens' offsets (byte-identity lever).
// ===========================================================================
int tokenize(char *src, int n, int *tk, int *ts, int *tl) {
  int i; int nt; int st; int c; int q;
  i = 0; nt = 0;
  while (i < n) {
    c = src[i];
    if (is_space(c)) { i = i + 1; }
    else if (c == '/' && i + 1 < n && src[i + 1] == '/') {
      st = i; i = i + 2;
      while (i < n && src[i] != '\n') { i = i + 1; }
      tk[nt] = TK_LCOMMENT; ts[nt] = st; tl[nt] = i - st; nt = nt + 1;
    }
    else if (c == '/' && i + 1 < n && src[i + 1] == '*') {
      st = i; i = i + 2;
      while (i + 1 < n && !(src[i] == '*' && src[i + 1] == '/')) { i = i + 1; }
      if (i + 1 < n) { i = i + 2; }
      tk[nt] = TK_BCOMMENT; ts[nt] = st; tl[nt] = i - st; nt = nt + 1;
    }
    else if (c == '#') {
      st = i;
      while (i < n && src[i] != '\n') {
        if (src[i] == '\\' && i + 1 < n && src[i + 1] == '\n') { i = i + 2; }
        else { i = i + 1; }
      }
      tk[nt] = TK_HASH; ts[nt] = st; tl[nt] = i - st; nt = nt + 1;
    }
    else if (is_alpha(c)) {
      st = i;
      while (i < n && is_alnum(src[i])) { i = i + 1; }
      if (kw_is(src, st, i - st)) { tk[nt] = TK_KW; } else { tk[nt] = TK_ID; }
      ts[nt] = st; tl[nt] = i - st; nt = nt + 1;
    }
    else if (is_digit(c) || (c == '.' && i + 1 < n && is_digit(src[i + 1]))) {
      // number: integer, hex (0x..), or floating (incl. leading-dot `.867` and
      // exponent `1e-5` -- the `e`/`E` `+`/`-` are part of the pp-number token).
      st = i; i = i + 1;
      while (i < n && (is_alnum(src[i]) || src[i] == '.'
             || ((src[i] == '+' || src[i] == '-')
                 && (src[i-1] == 'e' || src[i-1] == 'E')))) { i = i + 1; }
      tk[nt] = TK_NUM; ts[nt] = st; tl[nt] = i - st; nt = nt + 1;
    }
    else if (c == '"') {
      st = i; i = i + 1;
      while (i < n && src[i] != '"') {
        if (src[i] == '\\') { i = i + 2; } else { i = i + 1; }
      }
      if (i < n) { i = i + 1; }
      tk[nt] = TK_STR; ts[nt] = st; tl[nt] = i - st; nt = nt + 1;
    }
    else if (c == '\'') {
      st = i; i = i + 1;
      while (i < n && src[i] != '\'') {
        if (src[i] == '\\') { i = i + 2; } else { i = i + 1; }
      }
      if (i < n) { i = i + 1; }
      tk[nt] = TK_CHAR; ts[nt] = st; tl[nt] = i - st; nt = nt + 1;
    }
    else {
      // punctuation: longest match of multi-char operators
      st = i; q = 1;
      if (i + 2 < n) {
        c = src[i];
        if (c == '>' && src[i+1] == '>' && src[i+2] == '=') { q = 3; }
        if (c == '<' && src[i+1] == '<' && src[i+2] == '=') { q = 3; }
        if (c == '.' && src[i+1] == '.' && src[i+2] == '.') { q = 3; }
      }
      if (q == 1 && i + 1 < n) {
        c = src[i]; q = 2;
        if (c == '-' && src[i+1] == '>') { q = 2; }
        else if (c == '+' && src[i+1] == '+') { q = 2; }
        else if (c == '-' && src[i+1] == '-') { q = 2; }
        else if (c == '<' && src[i+1] == '<') { q = 2; }
        else if (c == '>' && src[i+1] == '>') { q = 2; }
        else if (c == '<' && src[i+1] == '=') { q = 2; }
        else if (c == '>' && src[i+1] == '=') { q = 2; }
        else if (c == '=' && src[i+1] == '=') { q = 2; }
        else if (c == '!' && src[i+1] == '=') { q = 2; }
        else if (c == '&' && src[i+1] == '&') { q = 2; }
        else if (c == '|' && src[i+1] == '|') { q = 2; }
        else if (c == '+' && src[i+1] == '=') { q = 2; }
        else if (c == '-' && src[i+1] == '=') { q = 2; }
        else if (c == '*' && src[i+1] == '=') { q = 2; }
        else if (c == '/' && src[i+1] == '=') { q = 2; }
        else if (c == '%' && src[i+1] == '=') { q = 2; }
        else if (c == '&' && src[i+1] == '=') { q = 2; }
        else if (c == '|' && src[i+1] == '=') { q = 2; }
        else if (c == '^' && src[i+1] == '=') { q = 2; }
        else { q = 1; }
      }
      i = i + q;
      tk[nt] = TK_PUNCT; ts[nt] = st; tl[nt] = q; nt = nt + 1;
    }
  }
  tk[nt] = TK_EOF; ts[nt] = n; tl[nt] = 0;
  return nt;
}

// ===========================================================================
// PASS 1: strip_comments  -- drop // and /* */ ; drop the rcsid noise line
//   `static const char NAME [] = "...";`.
// ===========================================================================
char *strip_comments(char *src, int *pn) {
  int n; int nt; int *tk; int *ts; int *tl;
  char *out; int olen; int ocap; int i; int prev;
  char *s2; int n2; int nt2; int *k2; int *st2; int *ln2;
  char *o2; int ol2; int oc2; int j; int p2; int q; int ok;
  n = *pn;
  tk = malloc((n + 16) * sizeof(int));
  ts = malloc((n + 16) * sizeof(int));
  tl = malloc((n + 16) * sizeof(int));
  nt = tokenize(src, n, tk, ts, tl);
  ocap = n + 16; out = malloc(ocap); olen = 0; out[0] = 0;
  prev = 0; i = 0;
  while (i < nt) {
    if (tk[i] == TK_LCOMMENT || tk[i] == TK_BCOMMENT) {
      buf_append(&out, &olen, &ocap, src + prev, ts[i] - prev);
      prev = ts[i] + tl[i];
    }
    i = i + 1;
  }
  buf_append(&out, &olen, &ocap, src + prev, n - prev);

  // drop rcsid: static const char <id> [ ] = <str> ;
  s2 = out; n2 = olen;
  k2 = malloc((n2 + 16) * sizeof(int));
  st2 = malloc((n2 + 16) * sizeof(int));
  ln2 = malloc((n2 + 16) * sizeof(int));
  nt2 = tokenize(s2, n2, k2, st2, ln2);
  oc2 = n2 + 16; o2 = malloc(oc2); ol2 = 0; o2[0] = 0;
  p2 = 0; j = 0;
  while (j < nt2) {
    ok = 0;
    if (k2[j] == TK_KW && tok_eq(s2, st2[j], ln2[j], "static")) {
      q = j + 1;
      if (k2[q]==TK_KW && tok_eq(s2,st2[q],ln2[q],"const")) {
        q = q + 1;
        if (k2[q]==TK_KW && tok_eq(s2,st2[q],ln2[q],"char")) {
          q = q + 1;
          if (k2[q]==TK_ID) {
            q = q + 1;
            if (k2[q]==TK_PUNCT && s2[st2[q]]=='[') {
              q = q + 1;
              if (k2[q]==TK_PUNCT && s2[st2[q]]==']') {
                q = q + 1;
                if (k2[q]==TK_PUNCT && s2[st2[q]]=='=') {
                  q = q + 1;
                  if (k2[q]==TK_STR) {
                    q = q + 1;
                    if (k2[q]==TK_PUNCT && s2[st2[q]]==';') { ok = 1; }
                  }
                }
              }
            }
          }
        }
      }
    }
    if (ok) {
      buf_append(&o2, &ol2, &oc2, s2 + p2, st2[j] - p2);
      p2 = st2[q] + ln2[q];
      j = q + 1;
    } else {
      j = j + 1;
    }
  }
  buf_append(&o2, &ol2, &oc2, s2 + p2, n2 - p2);
  *pn = ol2;
  return o2;
}

// ===========================================================================
// PASS 2: inline_defines  (milestone-1 baked leaf macro table), fixed point.
// ===========================================================================
char *inline_defines(char *src, int *pn) {
  int n; int pass; int nt; int *tk; int *ts; int *tl;
  char *out; int olen; int ocap; int i; int prev; int changed;
  int mi; int hit; char *nm; int nl; int j; int m;
  n = *pn;
  pass = 0;
  while (pass < 8) {
    tk = malloc((n + 16) * sizeof(int));
    ts = malloc((n + 16) * sizeof(int));
    tl = malloc((n + 16) * sizeof(int));
    nt = tokenize(src, n, tk, ts, tl);
    ocap = n + 64; out = malloc(ocap); olen = 0; out[0] = 0;
    prev = 0; i = 0; changed = 0;
    while (i < nt) {
      if (tk[i] == TK_ID) {
        hit = -1; mi = 0;
        while (mi < MAC_N) {
          nm = MAC_NAME[mi]; nl = slen(nm);
          if (nl == tl[i]) {
            m = 1; j = 0;
            while (j < nl) { if (src[ts[i]+j] != nm[j]) { m = 0; } j = j + 1; }
            if (m) { hit = mi; }
          }
          mi = mi + 1;
        }
        if (hit >= 0) {
          buf_append(&out, &olen, &ocap, src + prev, ts[i] - prev);
          if (MAC_WRAP[hit]) { buf_putc(&out, &olen, &ocap, '('); }
          buf_puts(&out, &olen, &ocap, MAC_VAL[hit]);
          if (MAC_WRAP[hit]) { buf_putc(&out, &olen, &ocap, ')'); }
          prev = ts[i] + tl[i];
          changed = 1;
        }
      }
      i = i + 1;
    }
    buf_append(&out, &olen, &ocap, src + prev, n - prev);
    src = out; n = olen;
    if (!changed) { pass = 8; } else { pass = pass + 1; }
  }
  *pn = n;
  return src;
}

// ---- line-directive helpers (used by strip_if_zero / drop_preprocessor) ----
// does src[a..b) (after leading ws) start with `# <dir>` at a word boundary?
int line_is(char *src, int a, int b, char *dir) {
  int i; int dl; int j; int m;
  i = a;
  while (i < b && (src[i] == ' ' || src[i] == 9)) { i = i + 1; }
  if (i >= b || src[i] != '#') { return 0; }
  i = i + 1;
  while (i < b && (src[i] == ' ' || src[i] == 9)) { i = i + 1; }
  dl = slen(dir);
  if (b - i < dl) { return 0; }
  m = 1; j = 0;
  while (j < dl) { if (src[i + j] != dir[j]) { m = 0; } j = j + 1; }
  if (!m) { return 0; }
  if (i + dl < b && is_alnum(src[i + dl])) { return 0; }
  return 1;
}
// is src[a..b) an `#if 0` line (literal zero)?
int line_is_if0(char *src, int a, int b) {
  int i;
  if (!line_is(src, a, b, "if")) { return 0; }
  i = a;
  while (i < b && (src[i]==' '||src[i]==9)) { i = i + 1; }
  i = i + 1;
  while (i < b && (src[i]==' '||src[i]==9)) { i = i + 1; }
  i = i + 2;
  while (i < b && (src[i]==' '||src[i]==9)) { i = i + 1; }
  if (i < b && src[i] == '0') {
    if (i + 1 >= b || !is_alnum(src[i+1])) { return 1; }
  }
  return 0;
}

// ===========================================================================
// PASS 3: strip_if_zero_blocks  -- nesting-aware `#if 0 .. #endif` removal.
// ===========================================================================
char *strip_if_zero_blocks(char *src, int *pn) {
  int n; char *out; int olen; int ocap;
  int i; int lineStart; int *stack; int sp;
  int a; int b; int em; int j;
  n = *pn;
  ocap = n + 16; out = malloc(ocap); olen = 0; out[0] = 0;
  stack = malloc((n + 16) * sizeof(int)); sp = 0;
  i = 0; lineStart = 0;
  while (i <= n) {
    if (i == n || src[i] == '\n') {
      a = lineStart; b = i;
      em = 1; j = 0;
      while (j < sp) { if (!stack[j]) { em = 0; } j = j + 1; }
      if (line_is_if0(src, a, b)) {
        stack[sp] = 0; sp = sp + 1;
      }
      else if (line_is(src, a, b, "if") || line_is(src, a, b, "ifdef")
               || line_is(src, a, b, "ifndef")) {
        stack[sp] = 1; sp = sp + 1;
      }
      else if (line_is(src, a, b, "endif")) {
        if (sp > 0) { sp = sp - 1; }
      }
      else if (line_is(src, a, b, "else")) {
        if (sp > 0) { stack[sp-1] = !stack[sp-1]; }
      }
      else {
        if (em) {
          if (olen > 0) { buf_putc(&out, &olen, &ocap, '\n'); }
          buf_append(&out, &olen, &ocap, src + a, b - a);
        }
      }
      lineStart = i + 1;
    }
    i = i + 1;
  }
  *pn = olen;
  return out;
}

// ===========================================================================
// PASS 4: drop_preprocessor  -- drop every `#...` line (+ backslash conts).
// ===========================================================================
char *drop_preprocessor(char *src, int *pn) {
  int n; char *out; int olen; int ocap;
  int i; int lineStart; int cont;
  int a; int b; int p; int ends_bs;
  n = *pn;
  ocap = n + 16; out = malloc(ocap); olen = 0; out[0] = 0;
  i = 0; lineStart = 0; cont = 0;
  while (i <= n) {
    if (i == n || src[i] == '\n') {
      a = lineStart; b = i;
      ends_bs = (b > a && src[b-1] == '\\');
      if (cont) {
        cont = ends_bs;
      } else {
        p = a;
        while (p < b && (src[p]==' '||src[p]==9)) { p = p + 1; }
        if (p < b && src[p] == '#') {
          cont = ends_bs;
        } else {
          if (olen > 0) { buf_putc(&out, &olen, &ocap, '\n'); }
          buf_append(&out, &olen, &ocap, src + a, b - a);
        }
      }
      lineStart = i + 1;
    }
    i = i + 1;
  }
  *pn = olen;
  return out;
}

// ===========================================================================
// PASS 5: collapse_multiword_types  -- unsigned/signed X -> int, long long->int
// ===========================================================================
char *collapse_multiword_types(char *src, int *pn) {
  int n; int nt; int *tk; int *ts; int *tl;
  char *out; int olen; int ocap; int i; int prev; int handled;
  n = *pn;
  tk = malloc((n+16)*sizeof(int)); ts = malloc((n+16)*sizeof(int));
  tl = malloc((n+16)*sizeof(int));
  nt = tokenize(src, n, tk, ts, tl);
  ocap = n + 16; out = malloc(ocap); olen = 0; out[0] = 0;
  prev = 0; i = 0;
  while (i < nt) {
    handled = 0;
    if (tk[i] == TK_KW) {
      if (tok_eq(src, ts[i], tl[i], "unsigned") || tok_eq(src, ts[i], tl[i], "signed")) {
        if (i+1 < nt && tk[i+1] == TK_KW &&
            (tok_eq(src,ts[i+1],tl[i+1],"char") || tok_eq(src,ts[i+1],tl[i+1],"short") ||
             tok_eq(src,ts[i+1],tl[i+1],"int") || tok_eq(src,ts[i+1],tl[i+1],"long"))) {
          buf_append(&out, &olen, &ocap, src + prev, ts[i] - prev);
          buf_puts(&out, &olen, &ocap, "int");
          prev = ts[i+1] + tl[i+1];
          i = i + 2; handled = 1;
        }
      }
      else if (tok_eq(src, ts[i], tl[i], "long")) {
        if (i+1 < nt && tk[i+1] == TK_KW && tok_eq(src,ts[i+1],tl[i+1],"long")) {
          buf_append(&out, &olen, &ocap, src + prev, ts[i] - prev);
          buf_puts(&out, &olen, &ocap, "int");
          prev = ts[i+1] + tl[i+1];
          i = i + 2; handled = 1;
        }
      }
    }
    if (!handled) { i = i + 1; }
  }
  buf_append(&out, &olen, &ocap, src + prev, n - prev);
  *pn = olen;
  return out;
}

// find function `name (...) { ... }` : returns start index, sets *pend to
// one-past the closing brace; -1 if not found.
int find_func_body(char *src, int n, char *name, int *pend) {
  int nl; int i; int m; int j; int p; int depth; int done;
  nl = slen(name);
  i = 0;
  while (i < n) {
    if (is_alpha(src[i]) && (i == 0 || !is_alnum(src[i-1]))) {
      m = 1; j = 0;
      while (j < nl) { if (i+j >= n || src[i+j] != name[j]) { m = 0; } j = j + 1; }
      if (m && (i+nl >= n || !is_alnum(src[i+nl]))) {
        p = i + nl;
        while (p < n && is_space(src[p])) { p = p + 1; }
        if (p < n && src[p] == '(') {
          depth = 0; done = 0;
          while (p < n && !done) {
            if (src[p] == '(') { depth = depth + 1; }
            else if (src[p] == ')') { depth = depth - 1; }
            p = p + 1;
            if (depth == 0) { done = 1; }
          }
          while (p < n && is_space(src[p])) { p = p + 1; }
          if (p < n && src[p] == '{') {
            depth = 0; done = 0;
            while (p < n && !done) {
              if (src[p] == '{') { depth = depth + 1; }
              else if (src[p] == '}') { depth = depth - 1; }
              p = p + 1;
              if (depth == 0) { *pend = p; return i; }
            }
          }
        }
      }
    }
    i = i + 1;
  }
  return -1;
}

// ===========================================================================
// PASS 6: lower_fixed_point  -- whole-body substitution of FixedMul/FixedDiv2.
// ===========================================================================
char *lower_fixed_point(char *src, int *pn) {
  int n; int start; int end;
  char *out; int olen; int ocap;
  n = *pn;
  start = find_func_body(src, n, "FixedMul", &end);
  if (start >= 0) {
    ocap = n + 512; out = malloc(ocap); olen = 0; out[0] = 0;
    buf_append(&out, &olen, &ocap, src, start);
    buf_puts(&out, &olen, &ocap, FIXEDMUL_BODY);
    buf_append(&out, &olen, &ocap, src + end, n - end);
    src = out; n = olen;
  }
  start = find_func_body(src, n, "FixedDiv2", &end);
  if (start >= 0) {
    ocap = n + 1024; out = malloc(ocap); olen = 0; out[0] = 0;
    buf_append(&out, &olen, &ocap, src, start);
    buf_puts(&out, &olen, &ocap, FIXEDDIV2_BODY);
    buf_append(&out, &olen, &ocap, src + end, n - end);
    src = out; n = olen;
  }
  *pn = n;
  return src;
}

// ===========================================================================
// split into functions.  Fills fn_s[]/fn_e[] with [start,end) of each function
// body; returns count.  Header regex analog:
//   ([A-Za-z_]\w*[\s\*]+)([A-Za-z_]\w*)\s*\([^;{]*\)\s*\{  then brace-match.
// ===========================================================================
int split_functions(char *src, int n, int *fn_s, int *fn_e) {
  int i; int cnt; int p; int okhdr; int had;
  int q; int bad; int depth; int bd; int st; int matched; int done;
  i = 0; cnt = 0;
  while (i < n) {
    matched = 0;
    if (is_alpha(src[i]) && (i == 0 || !is_alnum(src[i-1]))) {
      p = i;
      while (p < n && is_alnum(src[p])) { p = p + 1; }
      okhdr = 0; had = 0;
      while (p < n && (is_space(src[p]) || src[p] == '*')) { p = p + 1; had = 1; }
      if (had) { okhdr = 1; }
      if (okhdr && p < n && is_alpha(src[p])) {
        while (p < n && is_alnum(src[p])) { p = p + 1; }
        while (p < n && is_space(src[p])) { p = p + 1; }
        if (p < n && src[p] == '(') {
          q = p; bad = 0; depth = 0; done = 0;
          while (q < n && !done) {
            if (src[q] == ';' || src[q] == '{') { bad = 1; done = 1; }
            else {
              if (src[q] == '(') { depth = depth + 1; }
              else if (src[q] == ')') { depth = depth - 1; }
              q = q + 1;
              if (depth == 0) { done = 1; }
            }
          }
          if (!bad && depth == 0) {
            while (q < n && is_space(src[q])) { q = q + 1; }
            if (q < n && src[q] == '{') {
              st = i; bd = 0; done = 0;
              while (q < n && !done) {
                if (src[q] == '{') { bd = bd + 1; }
                else if (src[q] == '}') { bd = bd - 1; }
                q = q + 1;
                if (bd == 0) { done = 1; }
              }
              fn_s[cnt] = st; fn_e[cnt] = q; cnt = cnt + 1;
              i = q;
              matched = 1;
            }
          }
        }
      }
    }
    if (!matched) { i = i + 1; }
  }
  return cnt;
}

// ===========================================================================
// PASS 7: struct/dispatch reassembly (leaf-only whitespace effect):
//   prefix + "\n" + "\n".join(funcs) + "\n"
// ===========================================================================
char *struct_reassemble(char *src, int *pn) {
  int n; int *fs; int *fe; int cnt; int first;
  char *out; int olen; int ocap; int i;
  n = *pn;
  fs = malloc((n+16)*sizeof(int)); fe = malloc((n+16)*sizeof(int));
  cnt = split_functions(src, n, fs, fe);
  if (cnt == 0) { *pn = n; return src; }
  first = fs[0];
  ocap = n + 32; out = malloc(ocap); olen = 0; out[0] = 0;
  buf_append(&out, &olen, &ocap, src, first);
  buf_putc(&out, &olen, &ocap, '\n');
  i = 0;
  while (i < cnt) {
    if (i > 0) { buf_putc(&out, &olen, &ocap, '\n'); }
    buf_append(&out, &olen, &ocap, src + fs[i], fe[i] - fs[i]);
    i = i + 1;
  }
  buf_putc(&out, &olen, &ocap, '\n');
  *pn = olen;
  return out;
}

// ---- lower_types keyword remap; returns replacement or 0, sets *pskip ----
char *type_map(char *src, int nt, int *tk, int *ts, int *tl, int i, int *pskip) {
  int s; int l; int j;
  s = ts[i]; l = tl[i];
  *pskip = 0;
  if (tok_eq(src,s,l,"boolean")) { return "int"; }
  if (tok_eq(src,s,l,"short"))   { return "int"; }
  if (tok_eq(src,s,l,"byte"))    { return "char"; }
  if (tok_eq(src,s,l,"long"))    { return "int"; }
  if (tok_eq(src,s,l,"fixed_t")) { return "int"; }
  if (tok_eq(src,s,l,"double"))  { return "int"; }
  if (tok_eq(src,s,l,"float"))   { return "int"; }
  if (tok_eq(src,s,l,"unsigned")){ return "int"; }
  if (tok_eq(src,s,l,"signed"))  { return "int"; }
  if (tok_eq(src,s,l,"const"))   { *pskip = 1; return ""; }
  if (tok_eq(src,s,l,"static"))  { *pskip = 1; return ""; }
  if (tok_eq(src,s,l,"register")){ *pskip = 1; return ""; }
  if (tok_eq(src,s,l,"volatile")){ *pskip = 1; return ""; }
  if (tok_eq(src,s,l,"void")) {
    j = i + 1;
    if (j < nt && tk[j] == TK_PUNCT && src[ts[j]] == ')') { *pskip = 1; return ""; }
    return "int";
  }
  return 0;
}

// ===========================================================================
// PASS 8: lower_types  -- single-word keyword remap (token-driven).
// ===========================================================================
char *lower_types(char *src, int *pn) {
  int n; int nt; int *tk; int *ts; int *tl;
  char *out; int olen; int ocap; int i; int prev; int skip; char *rep;
  n = *pn;
  tk = malloc((n+16)*sizeof(int)); ts = malloc((n+16)*sizeof(int));
  tl = malloc((n+16)*sizeof(int));
  nt = tokenize(src, n, tk, ts, tl);
  ocap = n + 32; out = malloc(ocap); olen = 0; out[0] = 0;
  prev = 0; i = 0;
  while (i < nt) {
    if (tk[i] == TK_KW || tk[i] == TK_ID) {
      rep = type_map(src, nt, tk, ts, tl, i, &skip);
      if (rep != 0) {
        buf_append(&out, &olen, &ocap, src + prev, ts[i] - prev);
        buf_puts(&out, &olen, &ocap, rep);
        prev = ts[i] + tl[i];
      }
    }
    i = i + 1;
  }
  buf_append(&out, &olen, &ocap, src + prev, n - prev);
  *pn = olen;
  return out;
}

// does src[a..b) begin with word w at a word boundary?
int line_is_word(char *src, int a, int b, char *w) {
  int wl; int j; int m;
  wl = slen(w);
  if (b - a < wl) { return 0; }
  m = 1; j = 0;
  while (j < wl) { if (src[a+j] != w[j]) { m = 0; } j = j + 1; }
  if (!m) { return 0; }
  if (a + wl < b && is_alnum(src[a+wl])) { return 0; }
  return 1;
}

// ===========================================================================
// PASS 9: drop_externs  -- drop `extern ...;` (or extern with no '{') lines.
// ===========================================================================
char *drop_externs(char *src, int *pn) {
  int n; char *out; int olen; int ocap; int i; int lineStart;
  int a; int b; int p; int drop; int hasbrace; int q; int lastc;
  n = *pn;
  ocap = n + 16; out = malloc(ocap); olen = 0; out[0] = 0;
  i = 0; lineStart = 0;
  while (i <= n) {
    if (i == n || src[i] == '\n') {
      a = lineStart; b = i; drop = 0;
      p = a;
      while (p < b && (src[p]==' '||src[p]==9)) { p = p + 1; }
      if (line_is_word(src, p, b, "extern")) {
        hasbrace = 0; q = a;
        while (q < b) { if (src[q] == '{') { hasbrace = 1; } q = q + 1; }
        lastc = -1; q = b - 1;
        while (q >= a && (src[q]==' '||src[q]==9||src[q]==13)) { q = q - 1; }
        if (q >= a) { lastc = src[q]; }
        if (lastc == ';' || !hasbrace) { drop = 1; }
      }
      if (!drop) {
        if (olen > 0) { buf_putc(&out, &olen, &ocap, '\n'); }
        buf_append(&out, &olen, &ocap, src + a, b - a);
      }
      lineStart = i + 1;
    }
    i = i + 1;
  }
  *pn = olen;
  return out;
}

// split a { ... } initializer body on top-level commas (respecting quotes/
// nested braces/parens).  Fills vs[]/ve[] trimmed spans; returns count.
int split_initializer(char *body, int n, int *vs, int *ve) {
  int i; int cnt; int depth; int cs; int a; int b;
  i = 0; cnt = 0; depth = 0; cs = 0;
  while (i <= n) {
    if (i == n || (body[i] == ',' && depth == 0)) {
      a = cs; b = i;
      while (a < b && is_space(body[a])) { a = a + 1; }
      while (b > a && is_space(body[b-1])) { b = b - 1; }
      if (b > a) { vs[cnt] = a; ve[cnt] = b; cnt = cnt + 1; }
      cs = i + 1;
    } else if (body[i] == '\'') {
      i = i + 1;
      while (i < n && body[i] != '\'') { if (body[i]=='\\') { i = i + 1; } i = i + 1; }
    } else if (body[i] == '"') {
      i = i + 1;
      while (i < n && body[i] != '"') { if (body[i]=='\\') { i = i + 1; } i = i + 1; }
    } else if (body[i]=='{'||body[i]=='['||body[i]=='(') { depth = depth + 1; }
    else if (body[i]=='}'||body[i]==']'||body[i]==')') { depth = depth - 1; }
    i = i + 1;
  }
  return cnt;
}

// require boundary before (caller ensures) and after
int match_word(char *s, int n, int p, char *w) {
  int wl; int j;
  wl = slen(w);
  if (p + wl > n) { return 0; }
  j = 0; while (j < wl) { if (s[p+j] != w[j]) { return 0; } j = j + 1; }
  if (p + wl < n && is_alnum(s[p+wl])) { return 0; }
  return 1;
}

// emit `<typ> *NAME;` into out + a `NAME_init(){..}` body into pib + a
// `    NAME_init();` call into pcalls.
int emit_array_init(char *prefix, int nameS, int nameE, int typ_is_char, int star,
                    int dimS, int dimE, int bs, int be,
                    char **pout, int *polen, int *pocap,
                    char **pib, int *pibl, int *pibc,
                    char **pcalls, int *pcl, int *pcc) {
  int namelen; char *name; int i; int bodylen; char *body;
  int *vs; int *ve; int cnt; char *numbuf; int dimlen; int isptr; int a; int b;
  namelen = nameE - nameS;
  name = malloc(namelen + 1);
  scopy(name, prefix + nameS, namelen); name[namelen] = 0;
  bodylen = be - bs;
  body = malloc(bodylen + 1);
  scopy(body, prefix + bs, bodylen); body[bodylen] = 0;
  vs = malloc((bodylen + 16) * sizeof(int));
  ve = malloc((bodylen + 16) * sizeof(int));
  cnt = split_initializer(body, bodylen, vs, ve);
  isptr = star;
  numbuf = malloc(32);

  // pointer decl into out
  if (typ_is_char && !isptr) { buf_puts(pout,polen,pocap,"char *"); }
  else { buf_puts(pout,polen,pocap,"int *"); }
  buf_puts(pout,polen,pocap,name);
  buf_putc(pout,polen,pocap,';');

  // trim the dim span
  a = dimS; b = dimE;
  while (a < b && is_space(prefix[a])) { a = a + 1; }
  while (b > a && is_space(prefix[b-1])) { b = b - 1; }
  dimS = a; dimE = b; dimlen = b - a;

  // init function
  buf_puts(pib,pibl,pibc,"int ");
  buf_puts(pib,pibl,pibc,name);
  buf_puts(pib,pibl,pibc,"_init()\n{\n    ");
  buf_puts(pib,pibl,pibc,name);
  buf_puts(pib,pibl,pibc," = malloc((");
  if (dimlen > 0) {
    buf_append(pib,pibl,pibc, prefix + dimS, dimlen);
  } else {
    itoa10(cnt, numbuf);
    buf_puts(pib,pibl,pibc, numbuf);
  }
  buf_puts(pib,pibl,pibc,") * ");
  if (typ_is_char && !isptr) { buf_puts(pib,pibl,pibc,"sizeof(char)"); }
  else { buf_puts(pib,pibl,pibc,"sizeof(int)"); }
  buf_puts(pib,pibl,pibc,");\n");
  i = 0;
  while (i < cnt) {
    buf_puts(pib,pibl,pibc,"    ");
    buf_puts(pib,pibl,pibc,name);
    buf_putc(pib,pibl,pibc,'[');
    itoa10(i, numbuf);
    buf_puts(pib,pibl,pibc,numbuf);
    buf_puts(pib,pibl,pibc,"] = ");
    buf_append(pib,pibl,pibc, body + vs[i], ve[i] - vs[i]);
    buf_puts(pib,pibl,pibc,";\n");
    i = i + 1;
  }
  buf_puts(pib,pibl,pibc,"}\n");

  // call
  buf_puts(pcalls,pcl,pcc,"    ");
  buf_puts(pcalls,pcl,pcc,name);
  buf_puts(pcalls,pcl,pcc,"_init();\n");
  return 0;
}

// ===========================================================================
// PASS 10: lower_globals  -- global array-init + scalar-global-init lowering
//   on the PREFIX text.  Emits into out (transformed prefix), pib (init fn
//   bodies), pdriver (deferred scalar assigns), pcalls (init calls).
// ===========================================================================
char *lower_globals(char *prefix, int *pn, char **pinit_bodies, int *pib_len,
                    int *pib_cap, char **pdriver, int *pdl, int *pdc,
                    char **pcalls, int *pcl, int *pcc) {
  int n; char *out; int olen; int ocap; int i;
  int typ_is_char; int star; int nameS; int nameE; int dimS; int dimE;
  int p; int ok; int pp; int db; int bs; int be; int bd; int vs2; int ve2; int d2;
  int matched; int dstop;
  n = *pn;
  ocap = n + 64; out = malloc(ocap); olen = 0; out[0] = 0;
  i = 0;
  while (i < n) {
    matched = 0;
    if (is_alpha(prefix[i]) && (i == 0 || !is_alnum(prefix[i-1]))) {
      p = i; ok = 0; typ_is_char = 0;
      if (match_word(prefix, n, p, "int")) { typ_is_char = 0; p = p + 3; ok = 1; }
      else if (match_word(prefix, n, p, "char")) { typ_is_char = 1; p = p + 4; ok = 1; }
      if (ok) {
        pp = p;
        while (pp < n && is_space(prefix[pp])) { pp = pp + 1; }
        star = 0;
        if (pp < n && prefix[pp] == '*') { star = 1; pp = pp + 1; while (pp<n && is_space(prefix[pp])) { pp = pp + 1; } }
        if (pp < n && is_alpha(prefix[pp])) {
          nameS = pp;
          while (pp < n && is_alnum(prefix[pp])) { pp = pp + 1; }
          nameE = pp;
          while (pp < n && is_space(prefix[pp])) { pp = pp + 1; }
          if (pp < n && prefix[pp] == '[') {
            dimS = pp + 1; db = 1; pp = pp + 1;
            while (pp < n && db > 0) { if (prefix[pp]=='[') { db=db+1; } else if (prefix[pp]==']') { db=db-1; } if (db>0) { pp=pp+1; } }
            dimE = pp;
            pp = pp + 1;
            while (pp < n && is_space(prefix[pp])) { pp = pp + 1; }
            if (pp < n && prefix[pp] == '=') {
              pp = pp + 1;
              while (pp < n && is_space(prefix[pp])) { pp = pp + 1; }
              if (pp < n && prefix[pp] == '{') {
                bs = pp + 1; bd = 1; pp = pp + 1;
                while (pp < n && bd > 0) {
                  if (prefix[pp]=='"') { pp=pp+1; while (pp<n&&prefix[pp]!='"') { if (prefix[pp]=='\\') { pp=pp+1; } pp=pp+1; } }
                  else if (prefix[pp]=='\'') { pp=pp+1; while (pp<n&&prefix[pp]!='\'') { if (prefix[pp]=='\\') { pp=pp+1; } pp=pp+1; } }
                  else if (prefix[pp]=='{') { bd=bd+1; }
                  else if (prefix[pp]=='}') { bd=bd-1; }
                  pp = pp + 1;
                }
                be = pp - 1;
                while (pp < n && is_space(prefix[pp])) { pp = pp + 1; }
                if (pp < n && prefix[pp] == ';') { pp = pp + 1; }
                emit_array_init(prefix, nameS, nameE, typ_is_char, star,
                                dimS, dimE, bs, be,
                                &out, &olen, &ocap,
                                pinit_bodies, pib_len, pib_cap,
                                pcalls, pcl, pcc);
                i = pp;
                matched = 1;
              }
            }
          }
          else if (pp < n && prefix[pp] == '=') {
            pp = pp + 1;
            while (pp < n && is_space(prefix[pp])) { pp = pp + 1; }
            vs2 = pp;
            d2 = 0; dstop = 0;
            while (pp < n && !dstop) {
              if (prefix[pp]==';' && d2==0) { dstop = 1; }
              else {
                if (prefix[pp]=='('||prefix[pp]=='[') { d2=d2+1; }
                else if (prefix[pp]==')'||prefix[pp]==']') { d2=d2-1; }
                pp = pp + 1;
              }
            }
            ve2 = pp;
            while (ve2 > vs2 && is_space(prefix[ve2-1])) { ve2 = ve2 - 1; }
            if (pp < n && prefix[pp] == ';') { pp = pp + 1; }
            if (typ_is_char) { buf_puts(&out,&olen,&ocap,"char"); } else { buf_puts(&out,&olen,&ocap,"int"); }
            if (star) { buf_puts(&out,&olen,&ocap,"* "); } else { buf_putc(&out,&olen,&ocap,' '); }
            buf_append(&out,&olen,&ocap, prefix+nameS, nameE-nameS);
            buf_putc(&out,&olen,&ocap,';');
            buf_puts(pdriver,pdl,pdc,"    ");
            buf_append(pdriver,pdl,pdc, prefix+nameS, nameE-nameS);
            buf_puts(pdriver,pdl,pdc," = ");
            buf_append(pdriver,pdl,pdc, prefix+vs2, ve2-vs2);
            buf_puts(pdriver,pdl,pdc,";\n");
            i = pp;
            matched = 1;
          }
        }
      }
    }
    if (!matched) {
      buf_putc(&out, &olen, &ocap, prefix[i]);
      i = i + 1;
    }
  }
  *pn = olen;
  return out;
}

// name equality helpers
int name_eq(char *src, int a, int b, int c, int d) {
  int la; int lb; int i;
  if (c < 0) { return 0; }
  la = b - a; lb = d - c;
  if (la != lb) { return 0; }
  i = 0;
  while (i < la) { if (src[a+i] != src[c+i]) { return 0; } i = i + 1; }
  return 1;
}
int name_is(char *src, int a, int b, char *w) {
  int wl; int i;
  wl = slen(w);
  if (b - a != wl) { return 0; }
  i = 0;
  while (i < wl) { if (src[a+i] != w[i]) { return 0; } i = i + 1; }
  return 1;
}

// ===========================================================================
// PASS 11: reorder_functions  -- topo callee-first, main last.
// ===========================================================================
char *reorder_functions(char *src, int *pn) {
  int n; int *fs; int *fe; int cnt;
  char *out; int olen; int ocap;
  int *fn_nameS; int *fn_nameE; int i; int j;
  int *deps; int *placed; int *order; int nord;
  int p; int s; int q; int r; int progress; int all;
  int mi; int fi; int mfi; int gp; int gi;
  n = *pn;
  fs = malloc((n+16)*sizeof(int)); fe = malloc((n+16)*sizeof(int));
  cnt = split_functions(src, n, fs, fe);
  if (cnt <= 1) { *pn = n; return src; }
  fn_nameS = malloc(cnt*sizeof(int));
  fn_nameE = malloc(cnt*sizeof(int));
  i = 0;
  while (i < cnt) {
    p = fs[i];
    while (p < fe[i] && is_alnum(src[p])) { p = p + 1; }
    while (p < fe[i] && (is_space(src[p]) || src[p]=='*')) { p = p + 1; }
    s = p;
    while (p < fe[i] && is_alnum(src[p])) { p = p + 1; }
    fn_nameS[i] = s; fn_nameE[i] = p;
    i = i + 1;
  }
  deps = malloc(cnt*cnt*sizeof(int));
  i = 0; while (i < cnt*cnt) { deps[i] = 0; i = i + 1; }
  i = 0;
  while (i < cnt) {
    p = fs[i];
    while (p < fe[i]) {
      if (is_alpha(src[p]) && (p==0 || !is_alnum(src[p-1]))) {
        q = p;
        while (q < fe[i] && is_alnum(src[q])) { q = q + 1; }
        r = q;
        while (r < fe[i] && is_space(src[r])) { r = r + 1; }
        if (r < fe[i] && src[r] == '(') {
          j = 0;
          while (j < cnt) {
            if (j != i && name_eq(src, p, q, fn_nameS[j], fn_nameE[j])) {
              deps[i*cnt + j] = 1;
            }
            j = j + 1;
          }
        }
        p = q;
      } else { p = p + 1; }
    }
    i = i + 1;
  }
  placed = malloc(cnt*sizeof(int));
  order = malloc(cnt*sizeof(int));
  i = 0; while (i < cnt) { placed[i] = 0; i = i + 1; }
  nord = 0; progress = 1;
  while (progress && nord < cnt) {
    progress = 0;
    i = 0;
    while (i < cnt) {
      if (!placed[i]) {
        all = 1; j = 0;
        while (j < cnt) {
          if (deps[i*cnt + j] && !placed[j]) { all = 0; }
          j = j + 1;
        }
        if (all) { order[nord] = i; nord = nord + 1; placed[i] = 1; progress = 1; }
      }
      i = i + 1;
    }
  }
  i = 0;
  while (i < cnt) { if (!placed[i]) { order[nord] = i; nord = nord + 1; placed[i]=1; } i = i + 1; }
  // force main last
  mi = -1; i = 0;
  while (i < nord) {
    fi = order[i];
    if (name_is(src, fn_nameS[fi], fn_nameE[fi], "main")) { mi = i; }
    i = i + 1;
  }
  if (mi >= 0) {
    mfi = order[mi];
    j = mi;
    while (j < nord - 1) { order[j] = order[j+1]; j = j + 1; }
    order[nord-1] = mfi;
  }
  ocap = n + 32; out = malloc(ocap); olen = 0; out[0] = 0;
  // PREFIX = concatenation of ALL inter-function gaps (the text before each
  // function in ORIGINAL order), matching transpile.py:split_functions -- this
  // is why a floating banner comment between functions floats to the top.
  // Trailing text after the last function is dropped by the reference join
  // (split_functions keeps only gaps BEFORE each matched function).  In
  // practice c4_static_init is last, so there is no lost tail.
  gp = 0; gi = 0;
  while (gi < cnt) { buf_append(&out, &olen, &ocap, src + gp, fs[gi] - gp); gp = fe[gi]; gi = gi + 1; }
  i = 0;
  while (i < nord) {
    fi = order[i];
    if (i > 0) { buf_puts(&out, &olen, &ocap, "\n\n"); }
    buf_append(&out, &olen, &ocap, src + fs[fi], fe[fi] - fs[fi]);
    i = i + 1;
  }
  buf_putc(&out, &olen, &ocap, '\n');
  *pn = olen;
  return out;
}

// ===========================================================================
// hoist_midblock_decls  -- move local `int|char name[;,=]` declarations to the
// function's declaration prologue (native ./c4 requires ALL locals at the top).
// Mirrors transpile.py:hoist_midblock_decls exactly.  Operates on ONE function
// body `NAME(..){ .. }`; a decl's initializer is left behind as an assignment.
// Redeclarations of the same name collapse (kept once at top).
//
//   decl := (int|char)\b [^;{}()=]*? (=[^;{}]*?)? ;   at a statement boundary
//           (preceded by { ; \n space tab, or start)
//   result := head "{" "\n" join("\n", hoisted) "\n" new_inner tail
// ===========================================================================

// find the matching '}' for the '{' at open_pos (respecting '..' and ".."); -1
int find_matching_brace(char *s, int n, int open_pos) {
  int depth; int i; int c;
  depth = 0; i = open_pos;
  while (i < n) {
    c = s[i];
    if (c == '\'') {
      i = i + 1;
      while (i < n && s[i] != '\'') { if (s[i]=='\\') { i = i + 1; } i = i + 1; }
    } else if (c == '"') {
      i = i + 1;
      while (i < n && s[i] != '"') { if (s[i]=='\\') { i = i + 1; } i = i + 1; }
    } else if (c == '{') { depth = depth + 1; }
    else if (c == '}') { depth = depth - 1; if (depth == 0) { return i; } }
    i = i + 1;
  }
  return -1;
}

// try to match a decl statement at inner[i..).  On success set *pend to one-past
// the ';', fill hoisted-decl text into hbuf and assignment text into abuf, and
// return 1.  On failure return 0.  hbuf/abuf are appended to (grow buffers).
// seen[] holds already-hoisted names (as NUL-terminated strings in a pool); the
// caller dedups.  Here we return the raw declarators; the caller dedups.
int match_decl(char *inner, int n, int i, int *pend,
               char **phb, int *phl, int *phc,     // hoisted decls out
               char **pab, int *pal, int *pac,     // assignments out
               char **pnames, int *pnamelen) {     // packed names (\n-delim) out
  int base_is_char; int p; int j; int eqpos; int semi; int c;
  int ds; int de; int star; int ns; int ne; int dimS; int dimE;
  int hasinit; int initS; int initE; int wrote_asg;
  int nl2; int q; int r; int s2;
  // base type
  if (match_word(inner, n, i, "int")) { base_is_char = 0; p = i + 3; }
  else if (match_word(inner, n, i, "char")) { base_is_char = 1; p = i + 4; }
  else { return 0; }
  // scan group2: [^;{}()=]*?(=[^;{}]*?)?;  -- i.e. up to ';', allowing one '='
  // section that itself has no ';{}'.  Any '(' ')' '{' '}' before the ';' (and
  // before any '=') disqualifies (function pointer / not a plain decl).
  eqpos = 0 - 1; semi = 0 - 1; j = p;
  while (j < n) {
    c = inner[j];
    if (c == ';') { semi = j; j = j + 1; }
    else {
      if (c == '{' || c == '}') { return 0; }
      if (eqpos < 0) {
        if (c == '(' || c == ')') { return 0; }
        if (c == '=') { eqpos = j; }
      }
      j = j + 1;
    }
    if (semi >= 0) { j = n; }
  }
  if (semi < 0) { return 0; }
  // process one-or-more comma-separated declarators in inner[p..semi).
  nl2 = *pnamelen;
  wrote_asg = 0;
  ds = p;
  while (ds < semi) {
    de = ds;
    while (de < semi && inner[de] != ',') { de = de + 1; }
    ns = ds; ne = de;
    while (ns < ne && is_space(inner[ns])) { ns = ns + 1; }
    while (ne > ns && is_space(inner[ne-1])) { ne = ne - 1; }
    if (ne > ns) {
      star = 0;
      while (ns < ne && inner[ns] == '*') { star = star + 1; ns = ns + 1; }
      while (ns < ne && is_space(inner[ns])) { ns = ns + 1; }
      if (ns < ne && is_alpha(inner[ns])) {
        q = ns;
        while (q < ne && is_alnum(inner[q])) { q = q + 1; }
        // name is inner[ns..q); scan dims then optional init
        dimS = q; dimE = q; hasinit = 0; initS = 0; initE = 0;
        r = q;
        while (r < ne && is_space(inner[r])) { r = r + 1; }
        while (r < ne && inner[r] == '[') {
          while (r < ne && inner[r] != ']') { r = r + 1; }
          if (r < ne) { r = r + 1; }
          dimE = r;
        }
        while (r < ne && is_space(inner[r])) { r = r + 1; }
        if (r < ne && inner[r] == '=') {
          hasinit = 1; r = r + 1;
          while (r < ne && is_space(inner[r])) { r = r + 1; }
          initS = r; initE = ne;
          while (initE > initS && is_space(inner[initE-1])) { initE = initE - 1; }
        }
        if (base_is_char) { buf_puts(phb, phl, phc, "char "); }
        else { buf_puts(phb, phl, phc, "int "); }
        s2 = 0; while (s2 < star) { buf_putc(phb,phl,phc,'*'); s2 = s2 + 1; }
        buf_append(phb, phl, phc, inner + ns, q - ns);      // name
        if (dimE > dimS) { buf_append(phb, phl, phc, inner + dimS, dimE - dimS); }
        buf_putc(phb, phl, phc, ';');
        buf_putc(phb, phl, phc, '\n');
        buf_append(pnames, pnamelen, &nl2, inner + ns, q - ns);
        buf_putc(pnames, pnamelen, &nl2, '\n');
        if (hasinit) {
          if (wrote_asg) { buf_putc(pab, pal, pac, ' '); }
          buf_append(pab, pal, pac, inner + ns, q - ns);
          buf_puts(pab, pal, pac, " = ");
          buf_append(pab, pal, pac, inner + initS, initE - initS);
          buf_putc(pab, pal, pac, ';');
          wrote_asg = 1;
        }
      } else { return 0; }
    }
    ds = de + 1;
  }
  *pnamelen = nl2;
  *pend = semi + 1;
  return 1;
}

char *hoist_body(char *body, int *pn) {
  int n; int open_pos; int close_pos;
  char *hb; int hl; int hc;      // hoisted decls (may include dups)
  char *ab; int al; int ac;      // assignments left behind (per statement)
  char *ni; int nil; int nic;    // new inner
  char *names; int nnl; int nnc; // packed hoisted names (\n-delim, parallels hb)
  char *out; int ol; int oc;
  int i; int inner_s; int inner_e; int prevc; int mend; int pc;
  char *dhb; int dhl; int dhc;   // deduped hoisted decls
  char *seen; int sl; int sc; int hp; int np;
  int hls; int hle; int nls; int nle; int dup; int qq;
  int es; int ee; int m2; int t;
  n = *pn;
  // find first '{'
  i = 0; open_pos = 0 - 1;
  while (i < n) { if (body[i] == '{') { open_pos = i; i = n; } else { i = i + 1; } }
  if (open_pos < 0) { *pn = n; return body; }
  close_pos = find_matching_brace(body, n, open_pos);
  if (close_pos < 0) { *pn = n; return body; }
  inner_s = open_pos + 1; inner_e = close_pos;

  hc = 256; hb = malloc(hc); hl = 0; hb[0] = 0;
  nnc = 256; names = malloc(nnc); nnl = 0; names[0] = 0;
  nic = (inner_e - inner_s) + 16; ni = malloc(nic); nil = 0; ni[0] = 0;
  ac = 256; ab = malloc(ac); al = 0; ab[0] = 0;

  i = inner_s;
  while (i < inner_e) {
    prevc = 1;   // treat start as boundary
    if (i > inner_s) {
      pc = body[i-1];
      prevc = (pc=='{' || pc==';' || pc=='\n' || pc==' ' || pc==9);
    }
    mend = 0 - 1;
    if (prevc && (body[i]=='i' || body[i]=='c')) {
      al = 0; ab[0] = 0;   // reset assignment buffer for this statement
      if (match_decl(body, inner_e, i, &mend, &hb, &hl, &hc,
                     &ab, &al, &ac, &names, &nnl)) {
        buf_append(&ni, &nil, &nic, ab, al);   // leave assignments (may be empty)
        i = mend;
      } else {
        buf_putc(&ni, &nil, &nic, body[i]); i = i + 1;
      }
    } else {
      buf_putc(&ni, &nil, &nic, body[i]); i = i + 1;
    }
  }

  if (hl == 0) { *pn = n; return body; }

  // dedup hoisted decls by name (first occurrence wins).  hb[] and names[] are
  // parallel \n-delimited lists (one entry per declarator).
  dhc = hl + 16; dhb = malloc(dhc); dhl = 0; dhb[0] = 0;
  sc = 256; seen = malloc(sc); sl = 0; seen[0] = 0;
  hp = 0; np = 0;
  while (hp < hl) {
    hls = hp; while (hp < hl && hb[hp] != '\n') { hp = hp + 1; }
    hle = hp; if (hp < hl) { hp = hp + 1; }
    nls = np; while (np < nnl && names[np] != '\n') { np = np + 1; }
    nle = np; if (np < nnl) { np = np + 1; }
    // is names[nls..nle) already in seen ?
    dup = 0; qq = 0;
    while (qq < sl) {
      es = qq; while (qq < sl && seen[qq] != '\n') { qq = qq + 1; }
      ee = qq; if (qq < sl) { qq = qq + 1; }
      if (ee - es == nle - nls) {
        m2 = 1; t = 0;
        while (t < nle - nls) { if (seen[es+t] != names[nls+t]) { m2 = 0; } t = t + 1; }
        if (m2) { dup = 1; }
      }
    }
    if (!dup) {
      buf_append(&dhb, &dhl, &dhc, hb + hls, hle - hls);
      buf_putc(&dhb, &dhl, &dhc, '\n');
      buf_append(&seen, &sl, &sc, names + nls, nle - nls);
      buf_putc(&seen, &sl, &sc, '\n');
    }
  }
  if (dhl > 0 && dhb[dhl-1] == '\n') { dhl = dhl - 1; dhb[dhl] = 0; }
  hb = dhb; hl = dhl;

  // result = head + "\n" + hoisted + "\n" + new_inner + tail
  oc = n + hl + 16; out = malloc(oc); ol = 0; out[0] = 0;
  buf_append(&out, &ol, &oc, body, open_pos + 1);   // head incl '{'
  buf_putc(&out, &ol, &oc, '\n');
  buf_append(&out, &ol, &oc, hb, hl);
  buf_putc(&out, &ol, &oc, '\n');
  buf_append(&out, &ol, &oc, ni, nil);
  buf_append(&out, &ol, &oc, body + close_pos, n - close_pos);  // tail incl '}'
  *pn = ol;
  return out;
}

// ===========================================================================
// hoist_all_functions  -- run hoist_body on each split function.
// ===========================================================================
char *hoist_all_functions(char *src, int *pn) {
  int n; int *fs; int *fe; int cnt;
  char *out; int olen; int ocap; int i; int prev;
  char *body; int blen; char *hb; int hbl;
  n = *pn;
  fs = malloc((n+16)*sizeof(int)); fe = malloc((n+16)*sizeof(int));
  cnt = split_functions(src, n, fs, fe);
  if (cnt == 0) { *pn = n; return src; }
  ocap = n + 64; out = malloc(ocap); olen = 0; out[0] = 0;
  prev = 0; i = 0;
  while (i < cnt) {
    buf_append(&out, &olen, &ocap, src + prev, fs[i] - prev);   // gap before fn
    blen = fe[i] - fs[i];
    body = malloc(blen + 1); scopy(body, src + fs[i], blen); body[blen] = 0;
    hbl = blen; hb = hoist_body(body, &hbl);
    buf_append(&out, &olen, &ocap, hb, hbl);
    prev = fe[i];
    i = i + 1;
  }
  buf_append(&out, &olen, &ocap, src + prev, n - prev);
  *pn = olen;
  return out;
}

// ===========================================================================
// strip_block_comments  -- remove every /* ... */ (native ./c4 has no /* */).
// Textual (not tokenizer-driven): matches transpile.py's final re.sub(/\*.*?\*/).
// ===========================================================================
char *strip_block_comments(char *src, int *pn) {
  int n; char *out; int olen; int ocap; int i;
  n = *pn;
  ocap = n + 8; out = malloc(ocap); olen = 0; out[0] = 0;
  i = 0;
  while (i < n) {
    if (i + 1 < n && src[i] == '/' && src[i+1] == '*') {
      i = i + 2;
      while (i + 1 < n && !(src[i] == '*' && src[i+1] == '/')) { i = i + 1; }
      if (i + 1 < n) { i = i + 2; }
    } else {
      buf_putc(&out, &olen, &ocap, src[i]);
      i = i + 1;
    }
  }
  *pn = olen;
  return out;
}

// ===========================================================================
// PASS 12: finalize  -- collapse \n{3,}->\n\n, strip(), append one '\n'.
// ===========================================================================
char *finalize(char *src, int *pn) {
  int n; char *out; int olen; int ocap; int i; int nl; int a; int b;
  char *fin; int fl; int fc;
  n = *pn;
  ocap = n + 8; out = malloc(ocap); olen = 0; out[0] = 0;
  i = 0; nl = 0;
  while (i < n) {
    if (src[i] == '\n') {
      nl = nl + 1;
      if (nl <= 2) { buf_putc(&out, &olen, &ocap, '\n'); }
    } else {
      nl = 0;
      buf_putc(&out, &olen, &ocap, src[i]);
    }
    i = i + 1;
  }
  a = 0; b = olen;
  while (a < b && is_space(out[a])) { a = a + 1; }
  while (b > a && is_space(out[b-1])) { b = b - 1; }
  fc = (b - a) + 4; fin = malloc(fc); fl = 0; fin[0] = 0;
  buf_append(&fin, &fl, &fc, out + a, b - a);
  buf_putc(&fin, &fl, &fc, '\n');
  *pn = fl;
  return fin;
}

// ###########################################################################
// ###########################################################################
// ##                                                                       ##
// ##  RECURSIVE-DESCENT C90 PARSER  (DESIGN.md  section 3)                  ##
// ##                                                                       ##
// ##  A genuine hand-written grammar -- the C90 front-end that runs ON the ##
// ##  transformer.  Produces an AST in parallel int arrays (SoA, because   ##
// ##  the c4 subset has no `struct` type).  Covers the full expression     ##
// ##  precedence ladder, declarators (pointer/array/function/K&R/bitfield, ##
// ##  typedef-name disambiguation), struct/union/enum, all statements and  ##
// ##  initializers.  Lowers to the c4 subset per struct_lower.py's word-   ##
// ##  offset contract.                                                     ##
// ##                                                                       ##
// ##  NATIVE ./c4 CONSTRAINT (load-bearing):  no forward declarations, so  ##
// ##  the grammar's mutual recursion is broken into a self-recursive       ##
// ##  expression ladder `p_expr(lev)` + a self-recursive `p_stmt()` that   ##
// ##  calls the ALREADY-DEFINED `p_expr` -- exactly the c4.c self-host      ##
// ##  shape (statements never appear inside expressions in C90, so the      ##
// ##  expr->stmt edge that would need a forward ref does not exist).        ##
// ##                                                                       ##
// ##  The parser consumes a PREPROCESSED TOKEN STREAM (agent #812's         ##
// ##  c90_preproc contract): the same parallel kind/start/len arrays the    ##
// ##  tokenizer emits, after #include resolution + #define expansion.       ##
// ##  Until c90_preproc lands, pp_tokenize() (below) is the identity        ##
// ##  bridge: it drops comments + #-directive lines and feeds the raw       ##
// ##  tokens straight through, so the parser is exercised end-to-end today. ##
// ###########################################################################
// ###########################################################################

// ---- AST node kinds -------------------------------------------------------
enum {
  ND_NONE,
  // top level
  ND_UNIT, ND_FUNCDEF, ND_DECL,
  // declarators / types
  ND_DECLTOR, ND_PTR, ND_ARRAY, ND_FUNCTOR, ND_PARAM, ND_TYPESPEC,
  ND_STRUCTSPEC, ND_UNIONSPEC, ND_ENUMSPEC, ND_FIELD, ND_BITFIELD,
  ND_ENUMTOR, ND_TYPEDEFNAME,
  // statements
  ND_COMPOUND, ND_EXPRSTMT, ND_IF, ND_WHILE, ND_DOWHILE, ND_FOR,
  ND_SWITCH, ND_CASE, ND_DEFAULT, ND_RETURN, ND_BREAK, ND_CONTINUE,
  ND_GOTO, ND_LABEL, ND_EMPTY,
  // expressions
  ND_COMMA, ND_ASSIGN, ND_COND, ND_BINOP, ND_UNARY, ND_CAST, ND_SIZEOF,
  ND_CALL, ND_INDEX, ND_MEMBER, ND_ARROW, ND_POST, ND_ID, ND_NUM,
  ND_STR, ND_CHARLIT, ND_INITLIST, ND_ERROR
};

// ---- parser global state (SoA node store + token cursor) ------------------
int  *ND_KIND;   // node kind tag
int  *ND_A;      // child / operand 0  (or token index for leaves)
int  *ND_B;      // child / operand 1
int  *ND_C;      // child / operand 2
int  *ND_TOK;    // representative token index (for the operator / name)
int  *ND_NEXT;   // sibling link (statement lists, decl lists, params, args)
int   ND_N;      // number of allocated nodes
int   ND_CAP;

int  *P_TK;      // token kinds  (post-preprocess stream)
int  *P_TS;      // token starts
int  *P_TL;      // token lens
int   P_NT;      // token count
char *P_SRC;     // the (preprocessed) source text tokens index into
int   P_POS;     // current token cursor
int   P_ERR;     // sticky error count (0 = clean parse)
int   P_ERRTOK;  // token index of the FIRST parse error (-1 if none)

char **TYPEDEF_NAMES;   // typedef-name table (the disambiguation set)
int    TYPEDEF_N;
int    TYPEDEF_CAP;

int  *P_STAT;    // per-kind parse counters, indexed by ND_* (coverage report)

// ---- node allocation ------------------------------------------------------
int nd_new(int kind, int tok) {
  int id;
  if (ND_N >= ND_CAP) { return ND_N - 1; }   // saturate (buffers pre-sized big)
  id = ND_N; ND_N = ND_N + 1;
  ND_KIND[id] = kind; ND_TOK[id] = tok;
  ND_A[id] = 0 - 1; ND_B[id] = 0 - 1; ND_C[id] = 0 - 1; ND_NEXT[id] = 0 - 1;
  if (kind >= 0 && kind < 64) { P_STAT[kind] = P_STAT[kind] + 1; }
  return id;
}

// ---- token cursor helpers -------------------------------------------------
int p_kind(int i) { if (i < 0 || i > P_NT) { return TK_EOF; } return P_TK[i]; }
int p_cur() { return p_kind(P_POS); }
// is the current token the single-char punctuator c ?
int p_is_p(int c) {
  if (P_POS >= P_NT) { return 0; }
  if (P_TK[P_POS] != TK_PUNCT) { return 0; }
  if (P_TL[P_POS] != 1) { return 0; }
  return P_SRC[P_TS[P_POS]] == c;
}
// is the current token the multi-char punctuator word w ?
int p_is_pw(char *w) {
  if (P_POS >= P_NT) { return 0; }
  if (P_TK[P_POS] != TK_PUNCT) { return 0; }
  return tok_eq(P_SRC, P_TS[P_POS], P_TL[P_POS], w);
}
// is the current token keyword w ?
int p_is_kw(char *w) {
  if (P_POS >= P_NT) { return 0; }
  if (P_TK[P_POS] != TK_KW) { return 0; }
  return tok_eq(P_SRC, P_TS[P_POS], P_TL[P_POS], w);
}
int p_at(int i, char *w) {   // token i equals keyword/punct word w?
  if (i < 0 || i >= P_NT) { return 0; }
  return tok_eq(P_SRC, P_TS[i], P_TL[i], w);
}
int p_adv() { if (P_POS < P_NT) { P_POS = P_POS + 1; } }
// record a parse error at the current token (keeps the FIRST one for reporting)
int p_error() {
  if (P_ERR == 0) { P_ERRTOK = P_POS; }
  P_ERR = P_ERR + 1;
}
// expect single-char punct; advance; else flag error
int p_expect(int c) {
  if (p_is_p(c)) { p_adv(); return 1; }
  p_error(); return 0;
}

// ---- typedef-name table (the classic C disambiguation set) ----------------
int is_typedef_name(int i) {
  int j; int s; int l;
  if (i < 0 || i >= P_NT || P_TK[i] != TK_ID) { return 0; }
  s = P_TS[i]; l = P_TL[i];
  j = 0;
  while (j < TYPEDEF_N) {
    if (tok_eq(P_SRC, s, l, TYPEDEF_NAMES[j])) { return 1; }
    j = j + 1;
  }
  return 0;
}
int add_typedef_name(int i) {
  char *nm; int l;
  if (i < 0 || i >= P_NT) { return; }
  if (TYPEDEF_N >= TYPEDEF_CAP) { return; }
  l = P_TL[i];
  nm = malloc(l + 1);
  scopy(nm, P_SRC + P_TS[i], l); nm[l] = 0;
  TYPEDEF_NAMES[TYPEDEF_N] = nm; TYPEDEF_N = TYPEDEF_N + 1;
}
// register a NUL-terminated name string directly into the typedef table.
int add_typedef_str(char *nm) {
  int l; char *cp;
  if (TYPEDEF_N >= TYPEDEF_CAP) { return; }
  l = slen(nm); cp = malloc(l + 1); scopy(cp, nm, l); cp[l] = 0;
  TYPEDEF_NAMES[TYPEDEF_N] = cp; TYPEDEF_N = TYPEDEF_N + 1;
}
// seed the typedef-name table with the names the Doom HEADERS establish (the
// c90_preproc / #include contract: after header resolution these are type-
// names in scope).  Split a space-delimited list into individual entries.
// This is what a real preprocessor delivers; when agent #812's c90_preproc
// lands, it supplies the resolved header typedefs instead of this seed list.
int seed_header_typedefs(char *list) {
  int i; int s; int l; char *nm;
  i = 0;
  while (list[i]) {
    while (list[i] == ' ') { i = i + 1; }
    if (!list[i]) { return; }
    s = i;
    while (list[i] && list[i] != ' ') { i = i + 1; }
    l = i - s;
    if (l > 0 && TYPEDEF_N < TYPEDEF_CAP) {
      nm = malloc(l + 1); scopy(nm, list + s, l); nm[l] = 0;
      TYPEDEF_NAMES[TYPEDEF_N] = nm; TYPEDEF_N = TYPEDEF_N + 1;
    }
  }
}

// is the current token a type-specifier START (keyword type, struct/union/enum,
// or a typedef-name)?  Drives the declaration-vs-expression fork.
int starts_type() {
  if (p_is_kw("int") || p_is_kw("char") || p_is_kw("short") || p_is_kw("long")
   || p_is_kw("unsigned") || p_is_kw("signed") || p_is_kw("void")
   || p_is_kw("float") || p_is_kw("double") || p_is_kw("struct")
   || p_is_kw("union") || p_is_kw("enum") || p_is_kw("const")
   || p_is_kw("volatile") || p_is_kw("static") || p_is_kw("extern")
   || p_is_kw("register") || p_is_kw("auto") || p_is_kw("typedef")) {
    return 1;
  }
  if (is_typedef_name(P_POS)) { return 1; }
  return 0;
}

// skip a balanced (...) / [...] / {...} run starting AT the opener; returns the
// index one past the matching closer.  Used where a sub-tree's AST is not needed
// (abstract type-names inside casts/sizeof, array bounds) so the ladder stays
// self-recursive and needs no forward reference.
int p_skip_balanced() {
  int open; int close; int depth;
  open = P_SRC[P_TS[P_POS]];
  if (open == '(') { close = ')'; }
  else if (open == '[') { close = ']'; }
  else { close = '}'; }
  depth = 0;
  while (P_POS < P_NT) {
    if (p_is_p(open)) { depth = depth + 1; }
    else if (p_is_p(close)) {
      depth = depth - 1; p_adv();
      if (depth == 0) { return P_POS; }
      P_POS = P_POS - 1;
    }
    p_adv();
  }
  return P_POS;
}

// Is the token at P_POS the '(' of a CAST -- i.e. '(' type-name ')' -- vs a
// parenthesised expression?  Peeks: after '(' the next token must START a type
// (a type keyword or a typedef-name), which an expression's '(' never does.
int looks_like_cast() {
  if (!p_is_p('(')) { return 0; }
  if (P_POS + 1 >= P_NT) { return 0; }
  // type keyword right after '('
  if (P_TK[P_POS+1] == TK_KW) {
    if (p_at(P_POS+1, "int") || p_at(P_POS+1, "char") || p_at(P_POS+1, "short")
     || p_at(P_POS+1, "long") || p_at(P_POS+1, "unsigned") || p_at(P_POS+1, "signed")
     || p_at(P_POS+1, "void") || p_at(P_POS+1, "float") || p_at(P_POS+1, "double")
     || p_at(P_POS+1, "struct") || p_at(P_POS+1, "union") || p_at(P_POS+1, "enum")
     || p_at(P_POS+1, "const") || p_at(P_POS+1, "volatile")) { return 1; }
    return 0;
  }
  // typedef-name right after '(' followed by ')' or '*' (cast, not a call arg)
  if (P_TK[P_POS+1] == TK_ID && is_typedef_name(P_POS+1)) {
    if (P_POS + 2 < P_NT) {
      if (p_at(P_POS+2, ")")) { return 1; }
      if (p_at(P_POS+2, "*")) { return 1; }
      if (p_at(P_POS+2, "[")) { return 1; }
    }
  }
  return 0;
}

// ===========================================================================
// EXPRESSION LADDER  --  p_expr(lev) is SELF-RECURSIVE only (precedence via
// `lev`, the c4.c shape).  Levels (low binds looser):
//   0 comma  1 assign  2 ?:  3 ||  4 &&  5 |  6 ^  7 &  8 == !=
//   9 rel  10 shift  11 add  12 mul  13 cast/unary  14 postfix  15 primary
// A statement never nests inside an expression in C90, so p_expr needs NO
// forward reference to p_stmt -- the whole ladder is defined before p_stmt.
// Casts/sizeof recognise a type-name with looks_like_cast()+p_skip_balanced
// (no p_declarator call), keeping the ladder fully self-contained.
// ===========================================================================
int p_expr(int lev) {
  int t; int n; int lhs; int rhs; int mid; int arg; int last; int a;
  int op; int nk; int rl;
  t = P_POS;

  // ---- level 15: primary + level 14: postfix ----
  if (lev >= 14) {
    // primary
    // MACRO"string" idiom (a string-valued object-like macro juxtaposed with a
    // literal, e.g. DEVDATA"doom1.wad"): before c90_preproc expands the macro
    // the ID sits where a string literal will be, so treat ID+STR as the
    // adjacent-string concatenation the preprocessor produces.  (Post-preproc
    // this is naturally `"x""y"` and the TK_STR branch handles it.)
    if (p_cur() == TK_ID && P_POS + 1 < P_NT && P_TK[P_POS+1] == TK_STR) {
      n = nd_new(ND_STR, t); ND_A[n] = t; p_adv();
      while (p_cur() == TK_STR) { p_adv(); }
      lhs = n;
    }
    else if (p_cur() == TK_ID) { n = nd_new(ND_ID, t); ND_A[n] = t; p_adv(); lhs = n; }
    else if (p_cur() == TK_NUM) { n = nd_new(ND_NUM, t); ND_A[n] = t; p_adv(); lhs = n; }
    else if (p_cur() == TK_CHAR) { n = nd_new(ND_CHARLIT, t); ND_A[n] = t; p_adv(); lhs = n; }
    else if (p_cur() == TK_STR) {
      n = nd_new(ND_STR, t); ND_A[n] = t; p_adv();
      // adjacent strings + interleaved/trailing string-valued macros
      // ("x"MAC"y" and "x"MAC): a bare ID directly after a string literal can
      // only be a string-valued object-like macro (invalid C otherwise), so it
      // is absorbed into the concatenation the preprocessor will produce.
      while (p_cur() == TK_STR || p_cur() == TK_ID) { p_adv(); }
      lhs = n;
    }
    else if (p_is_p('(')) { p_adv(); lhs = p_expr(0); p_expect(')'); }
    else { p_error(); lhs = nd_new(ND_ERROR, t); if (P_POS < P_NT) { p_adv(); } }
    // postfix suffixes (left-assoc chain)
    while (1) {
      if (p_is_p('(')) {                       // call
        n = nd_new(ND_CALL, P_POS); ND_A[n] = lhs; p_adv();
        last = 0 - 1;
        if (!p_is_p(')')) {
          arg = p_expr(1);                     // assignment-expr args
          ND_B[n] = arg; last = arg;
          while (p_is_p(',')) {
            p_adv(); arg = p_expr(1);
            ND_NEXT[last] = arg; last = arg;
          }
        }
        p_expect(')'); lhs = n;
      } else if (p_is_p('[')) {                // index
        n = nd_new(ND_INDEX, P_POS); ND_A[n] = lhs; p_adv();
        ND_B[n] = p_expr(0); p_expect(']'); lhs = n;
      } else if (p_is_pw("->")) {              // arrow
        n = nd_new(ND_ARROW, P_POS); ND_A[n] = lhs; p_adv();
        ND_B[n] = P_POS; if (p_cur() == TK_ID) { p_adv(); } else { p_error(); }
        lhs = n;
      } else if (p_is_p('.')) {                // member
        n = nd_new(ND_MEMBER, P_POS); ND_A[n] = lhs; p_adv();
        ND_B[n] = P_POS; if (p_cur() == TK_ID) { p_adv(); } else { p_error(); }
        lhs = n;
      } else if (p_is_pw("++") || p_is_pw("--")) {   // postinc/dec
        n = nd_new(ND_POST, P_POS); ND_A[n] = lhs; ND_B[n] = P_POS; p_adv(); lhs = n;
      } else { return lhs; }
    }
  }

  // ---- level 13: unary / cast ----
  if (lev == 13) {
    if (p_is_kw("sizeof")) {
      n = nd_new(ND_SIZEOF, P_POS); p_adv();
      if (looks_like_cast()) { p_skip_balanced(); ND_A[n] = 0 - 1; }
      else { ND_A[n] = p_expr(13); }
      return n;
    }
    if (looks_like_cast()) {
      n = nd_new(ND_CAST, P_POS);
      p_skip_balanced();                       // consume '(' type-name ')'
      ND_A[n] = p_expr(13);                    // cast binds to unary
      return n;
    }
    if (p_is_pw("++") || p_is_pw("--")
     || p_is_p('!') || p_is_p('~') || p_is_p('-') || p_is_p('+')
     || p_is_p('*') || p_is_p('&')) {
      n = nd_new(ND_UNARY, P_POS); ND_B[n] = P_POS; p_adv();
      ND_A[n] = p_expr(13);
      return n;
    }
    return p_expr(14);
  }

  // ---- levels 12..8, then 9(rel),10(shift): left-assoc binary ----
  // handled by a generic climb below
  if (lev >= 8 && lev <= 12) {
    rl = lev + 1;
    if (lev == 12) { rl = 13; }
    lhs = p_expr(rl);
    while (1) {
      op = 0;
      if (lev == 12) { if (p_is_p('*') || p_is_p('/') || p_is_p('%')) { op = 1; } }
      else if (lev == 11) { if ((p_is_p('+') || p_is_p('-'))) { op = 1; } }
      else if (lev == 10) { if (p_is_pw("<<") || p_is_pw(">>")) { op = 1; } }
      else if (lev == 9) { if (p_is_p('<') || p_is_p('>') || p_is_pw("<=") || p_is_pw(">=")) { op = 1; } }
      else if (lev == 8) { if (p_is_pw("==") || p_is_pw("!=")) { op = 1; } }
      if (!op) { return lhs; }
      n = nd_new(ND_BINOP, P_POS); ND_A[n] = lhs; ND_C[n] = P_POS; p_adv();
      ND_B[n] = p_expr(rl); lhs = n;
    }
  }

  // ---- levels 7..3: & ^ | && ||  (single-punct / dual-punct, left-assoc) ----
  if (lev == 7) {
    lhs = p_expr(8);
    while (p_is_p('&') && !p_is_pw("&&")) {
      n = nd_new(ND_BINOP, P_POS); ND_A[n] = lhs; ND_C[n] = P_POS; p_adv();
      ND_B[n] = p_expr(8); lhs = n;
    }
    return lhs;
  }
  if (lev == 6) {
    lhs = p_expr(7);
    while (p_is_p('^')) {
      n = nd_new(ND_BINOP, P_POS); ND_A[n] = lhs; ND_C[n] = P_POS; p_adv();
      ND_B[n] = p_expr(7); lhs = n;
    }
    return lhs;
  }
  if (lev == 5) {
    lhs = p_expr(6);
    while (p_is_p('|') && !p_is_pw("||")) {
      n = nd_new(ND_BINOP, P_POS); ND_A[n] = lhs; ND_C[n] = P_POS; p_adv();
      ND_B[n] = p_expr(6); lhs = n;
    }
    return lhs;
  }
  if (lev == 4) {
    lhs = p_expr(5);
    while (p_is_pw("&&")) {
      n = nd_new(ND_BINOP, P_POS); ND_A[n] = lhs; ND_C[n] = P_POS; p_adv();
      ND_B[n] = p_expr(5); lhs = n;
    }
    return lhs;
  }
  if (lev == 3) {
    lhs = p_expr(4);
    while (p_is_pw("||")) {
      n = nd_new(ND_BINOP, P_POS); ND_A[n] = lhs; ND_C[n] = P_POS; p_adv();
      ND_B[n] = p_expr(4); lhs = n;
    }
    return lhs;
  }

  // ---- level 2: conditional ?: (right-assoc) ----
  if (lev == 2) {
    lhs = p_expr(3);
    if (p_is_p('?')) {
      n = nd_new(ND_COND, P_POS); ND_A[n] = lhs; p_adv();
      ND_B[n] = p_expr(0);        // middle is a full expression
      p_expect(':');
      ND_C[n] = p_expr(2);        // right-assoc: the else-branch is another ?:
      return n;
    }
    return lhs;
  }

  // ---- level 1: assignment (right-assoc; = += -= *= /= %= &= |= ^= <<= >>=) --
  if (lev == 1) {
    lhs = p_expr(2);
    if (p_is_p('=') || p_is_pw("+=") || p_is_pw("-=") || p_is_pw("*=")
     || p_is_pw("/=") || p_is_pw("%=") || p_is_pw("&=") || p_is_pw("|=")
     || p_is_pw("^=") || p_is_pw("<<=") || p_is_pw(">>=")) {
      n = nd_new(ND_ASSIGN, P_POS); ND_A[n] = lhs; ND_C[n] = P_POS; p_adv();
      ND_B[n] = p_expr(1);        // right-assoc
      return n;
    }
    return lhs;
  }

  // ---- level 0: comma (left-assoc) ----
  lhs = p_expr(1);
  while (p_is_p(',')) {
    n = nd_new(ND_COMMA, P_POS); ND_A[n] = lhs; p_adv();
    ND_B[n] = p_expr(1); lhs = n;
  }
  return lhs;
}

// ===========================================================================
// TYPE SPECIFIERS + DECLARATORS  (calls p_expr for bounds/bitfields/enum vals;
// self-recursive for nested declarators and struct fields -- all defined AFTER
// p_expr so no forward reference is needed).
// ===========================================================================

// consume a run of storage-class + type-qualifier keywords; return 1 if this
// declaration is a `typedef` (so the parser can register the declared name).
int p_storage_and_quals() {
  int is_typedef;
  is_typedef = 0;
  while (1) {
    if (p_is_kw("typedef")) { is_typedef = 1; p_adv(); }
    else if (p_is_kw("static") || p_is_kw("extern") || p_is_kw("register")
          || p_is_kw("auto") || p_is_kw("const") || p_is_kw("volatile")) { p_adv(); }
    else { return is_typedef; }
  }
}

// p_type_specifier: parse the type-specifier part of a declaration and return a
// ND_TYPESPEC (or a struct/union/enum spec node).  SELF-RECURSIVE: a struct
// field's own type may be a nested struct/union/enum spec, handled by re-
// entering p_type_specifier (a legal self-call -- no forward ref, no prototype).
// Consumes multi-word primitive types (unsigned long, long long, ...).  A
// leading typedef-name is a complete type-specifier by itself.
//
//   struct/union spec := ('struct'|'union') tag? ('{' field-decl* '}')?
//   field-decl        := type-spec field-declarator (',' field-declarator)* ';'
//   field-declarator  := '*'* (ID | '(' ... ')') ([...]|(...))* (':' const)?
//   enum spec         := 'enum' tag? ('{' enumtor (',' enumtor)* ','? '}')?
int p_type_specifier() {
  int n; int got; int kind; int fld; int flast; int tkn; int more;
  n = nd_new(ND_TYPESPEC, P_POS);
  got = 0;
  while (1) {
    if (p_is_kw("struct") || p_is_kw("union")) {
      if (p_is_kw("struct")) { kind = ND_STRUCTSPEC; } else { kind = ND_UNIONSPEC; }
      ND_A[n] = nd_new(kind, P_POS); p_adv();
      if (p_cur() == TK_ID) { ND_B[ND_A[n]] = P_POS; p_adv(); }
      if (p_is_p('{')) {
        p_adv(); flast = 0 - 1;
        while (!p_is_p('}') && p_cur() != TK_EOF) {
          // field declaration: base type-spec (may be a NESTED struct/enum --
          // self-recursion), then one or more field declarators
          p_storage_and_quals();
          p_type_specifier();                 // <-- self-recursive base type
          more = 1;
          if (p_is_p(';')) { p_adv(); more = 0; }   // anonymous member / no declarators
          while (more) {
            while (p_is_p('*')) { p_adv();
              while (p_is_kw("const") || p_is_kw("volatile")) { p_adv(); } }
            tkn = P_POS;
            if (p_is_p('(')) { p_skip_balanced(); }        // (*fp)(...) style
            else if (p_cur() == TK_ID) { p_adv(); }
            while (p_is_p('[') || p_is_p('(')) { p_skip_balanced(); }
            if (p_is_p(':')) {                              // bitfield
              fld = nd_new(ND_BITFIELD, tkn); p_adv(); ND_A[fld] = p_expr(2);
            } else { fld = nd_new(ND_FIELD, tkn); ND_A[fld] = tkn; }
            if (flast < 0) { ND_C[ND_A[n]] = fld; } else { ND_NEXT[flast] = fld; }
            flast = fld;
            if (p_is_p(',')) { p_adv(); }
            else { p_expect(';'); more = 0; }
          }
        }
        p_expect('}');
      }
      return n;
    }
    if (p_is_kw("enum")) {
      ND_A[n] = nd_new(ND_ENUMSPEC, P_POS); p_adv();
      if (p_cur() == TK_ID) { ND_B[ND_A[n]] = P_POS; p_adv(); }
      if (p_is_p('{')) {
        p_adv();
        while (!p_is_p('}') && p_cur() != TK_EOF) {
          if (p_cur() == TK_ID) {
            nd_new(ND_ENUMTOR, P_POS); p_adv();
            if (p_is_p('=')) { p_adv(); p_expr(2); }
          } else { p_adv(); }
          if (p_is_p(',')) { p_adv(); }
        }
        p_expect('}');
      }
      return n;
    }
    if (p_is_kw("void") || p_is_kw("char") || p_is_kw("short") || p_is_kw("int")
     || p_is_kw("long") || p_is_kw("unsigned") || p_is_kw("signed")
     || p_is_kw("float") || p_is_kw("double")) { p_adv(); got = 1; }
    else if (!got && is_typedef_name(P_POS)) {
      ND_C[n] = P_POS;                 // typedef-name type
      p_adv(); got = 1; return n;
    }
    else if (p_is_kw("const") || p_is_kw("volatile")) { p_adv(); }
    else { return n; }
  }
}

// p_declarator: pointer? direct-declarator, where
//   direct-declarator := ID | '(' declarator ')'
//                        | direct-declarator '[' const-expr? ']'
//                        | direct-declarator '(' param-list ')'
// Handles int (*fp)(int), char *argv[], sig_t (*)(int) abstract forms.
// Sets *pname to the token index of the declared identifier (-1 if abstract).
// Sets *pisfunc = 1 if the outermost suffix is a function declarator.
int p_declarator(int *pname, int *pisfunc) {
  int n; int nested; int inm; int ifn;
  n = nd_new(ND_DECLTOR, P_POS);
  *pname = 0 - 1; *pisfunc = 0;
  while (p_is_p('*')) { nd_new(ND_PTR, P_POS); p_adv();
    while (p_is_kw("const") || p_is_kw("volatile")) { p_adv(); } }
  // direct-declarator head
  if (p_is_p('(') && !looks_like_cast()) {
    // could be a grouping `(declarator)` OR a function param-list on an abstract
    // declarator.  If the next token starts a declarator (id / '*' / '('), it's
    // a grouping; else it's a param list.
    if (P_POS + 1 < P_NT &&
        (P_TK[P_POS+1] == TK_ID || p_at(P_POS+1, "*") || p_at(P_POS+1, "("))
        && !is_typedef_name(P_POS+1)
        && !(P_TK[P_POS+1] == TK_KW)) {
      p_adv();
      nested = p_declarator(&inm, &ifn);
      p_expect(')');
      *pname = inm;
    } else {
      // abstract: fall through to suffix handling (param list)
    }
  } else if (p_cur() == TK_ID) {
    *pname = P_POS; ND_A[n] = P_POS; p_adv();
  }
  // suffixes: [] arrays and () param-lists (left-to-right)
  while (p_is_p('[') || p_is_p('(')) {
    if (p_is_p('[')) {
      nd_new(ND_ARRAY, P_POS); p_skip_balanced(); *pisfunc = 0;
    } else {
      nd_new(ND_FUNCTOR, P_POS); p_skip_balanced(); *pisfunc = 1;
    }
  }
  return n;
}

// ===========================================================================
// INITIALIZERS  --  init := assignment-expr | '{' init (',' init)* ','? '}'
// (self-recursive for nested aggregate initializers).
// ===========================================================================
int p_initializer() {
  int n; int last; int e;
  if (p_is_p('{')) {
    n = nd_new(ND_INITLIST, P_POS); p_adv();
    last = 0 - 1;
    while (!p_is_p('}') && p_cur() != TK_EOF) {
      e = p_initializer();
      if (last < 0) { ND_A[n] = e; } else { ND_NEXT[last] = e; }
      last = e;
      if (p_is_p(',')) { p_adv(); } else { p_expect('}'); return n; }
    }
    p_expect('}');
    return n;
  }
  return p_expr(1);   // assignment-expression (no comma)
}

// ===========================================================================
// STATEMENTS  --  p_stmt() is self-recursive and calls the ALREADY-DEFINED
// p_expr / p_type_specifier / p_declarator / p_initializer.  Covers labeled,
// compound, expression, selection (if/switch), iteration (while/do/for), jump
// (return/break/continue/goto) statements + block-local declarations.
// ===========================================================================

// a block-local declaration: [storage] type-spec init-declarator-list ';'
int p_local_decl() {
  int n; int last; int d; int nm; int fn; int is_td; int more;
  n = nd_new(ND_DECL, P_POS);
  is_td = p_storage_and_quals();
  p_type_specifier();
  last = 0 - 1;
  if (p_is_p(';')) { p_adv(); return n; }   // struct/enum decl with no declarator
  more = 1;
  while (more) {
    d = p_declarator(&nm, &fn);
    if (is_td && nm >= 0) { add_typedef_name(nm); }
    if (p_is_p('=')) { p_adv(); p_initializer(); }
    if (last < 0) { ND_A[n] = d; } else { ND_NEXT[last] = d; }
    last = d;
    if (p_is_p(',')) { p_adv(); } else { p_expect(';'); more = 0; }
  }
  return n;
}

int p_stmt() {
  int n; int last; int s; int t;
  t = P_POS;
  // compound statement
  if (p_is_p('{')) {
    n = nd_new(ND_COMPOUND, t); p_adv();
    last = 0 - 1;
    while (!p_is_p('}') && p_cur() != TK_EOF) {
      if (starts_type()) { s = p_local_decl(); }
      else { s = p_stmt(); }
      if (last < 0) { ND_A[n] = s; } else { ND_NEXT[last] = s; }
      last = s;
    }
    p_expect('}');
    return n;
  }
  // labeled: ID ':'  (label)   /  case const ':'  /  default ':'
  if (p_cur() == TK_ID && P_POS + 1 < P_NT && p_at(P_POS+1, ":")
      && !is_typedef_name(P_POS)) {
    n = nd_new(ND_LABEL, t); ND_A[n] = t; p_adv(); p_adv();
    ND_B[n] = p_stmt(); return n;
  }
  if (p_is_kw("case")) {
    n = nd_new(ND_CASE, t); p_adv(); ND_A[n] = p_expr(2); p_expect(':');
    ND_B[n] = p_stmt(); return n;
  }
  if (p_is_kw("default")) {
    n = nd_new(ND_DEFAULT, t); p_adv(); p_expect(':');
    ND_B[n] = p_stmt(); return n;
  }
  // selection
  if (p_is_kw("if")) {
    n = nd_new(ND_IF, t); p_adv(); p_expect('('); ND_A[n] = p_expr(0); p_expect(')');
    ND_B[n] = p_stmt();
    if (p_is_kw("else")) { p_adv(); ND_C[n] = p_stmt(); }
    return n;
  }
  if (p_is_kw("switch")) {
    n = nd_new(ND_SWITCH, t); p_adv(); p_expect('('); ND_A[n] = p_expr(0); p_expect(')');
    ND_B[n] = p_stmt(); return n;
  }
  // iteration
  if (p_is_kw("while")) {
    n = nd_new(ND_WHILE, t); p_adv(); p_expect('('); ND_A[n] = p_expr(0); p_expect(')');
    ND_B[n] = p_stmt(); return n;
  }
  if (p_is_kw("do")) {
    n = nd_new(ND_DOWHILE, t); p_adv(); ND_B[n] = p_stmt();
    if (p_is_kw("while")) { p_adv(); }
    p_expect('('); ND_A[n] = p_expr(0); p_expect(')'); p_expect(';');
    return n;
  }
  if (p_is_kw("for")) {
    n = nd_new(ND_FOR, t); p_adv(); p_expect('(');
    if (!p_is_p(';')) {
      if (starts_type()) { p_local_decl(); }     // C99 decl tolerated
      else { ND_A[n] = p_expr(0); p_expect(';'); }
    } else { p_adv(); }
    if (!p_is_p(';')) { ND_B[n] = p_expr(0); } p_expect(';');
    if (!p_is_p(')')) { ND_C[n] = p_expr(0); } p_expect(')');
    p_stmt(); return n;
  }
  // jump
  if (p_is_kw("return")) {
    n = nd_new(ND_RETURN, t); p_adv();
    if (!p_is_p(';')) { ND_A[n] = p_expr(0); }
    p_expect(';'); return n;
  }
  if (p_is_kw("break")) { n = nd_new(ND_BREAK, t); p_adv(); p_expect(';'); return n; }
  if (p_is_kw("continue")) { n = nd_new(ND_CONTINUE, t); p_adv(); p_expect(';'); return n; }
  if (p_is_kw("goto")) {
    n = nd_new(ND_GOTO, t); p_adv(); ND_A[n] = P_POS;
    if (p_cur() == TK_ID) { p_adv(); } p_expect(';'); return n;
  }
  // empty
  if (p_is_p(';')) { n = nd_new(ND_EMPTY, t); p_adv(); return n; }
  // expression statement
  n = nd_new(ND_EXPRSTMT, t); ND_A[n] = p_expr(0); p_expect(';'); return n;
}

// ===========================================================================
// EXTERNAL DECLARATIONS + TRANSLATION UNIT  (top of the grammar).
//   external-decl := function-definition | declaration
//   function-definition := decl-specifiers declarator decl-list? compound-stmt
//                          (decl-list = K&R parameter declarations)
// ===========================================================================
int p_external_decl() {
  int n; int is_td; int nm; int fn; int d; int last;
  n = nd_new(ND_DECL, P_POS);
  is_td = p_storage_and_quals();
  p_type_specifier();
  // bare `struct/enum {...};` or `typedef ... T;` with no more declarators
  if (p_is_p(';')) { p_adv(); return n; }
  last = 0 - 1;
  while (1) {
    d = p_declarator(&nm, &fn);
    if (is_td && nm >= 0) { add_typedef_name(nm); }
    if (last < 0) { ND_A[n] = d; } else { ND_NEXT[last] = d; }
    last = d;
    // FUNCTION DEFINITION: a function declarator followed by K&R param decls
    // and/or a '{'  ->  parse the body.
    if (fn) {
      // K&R-style parameter declarations before the body
      while (starts_type()) { p_local_decl(); }
      if (p_is_p('{')) {
        ND_KIND[n] = ND_FUNCDEF;
        P_STAT[ND_DECL] = P_STAT[ND_DECL] - 1;      // reclassify decl -> funcdef
        P_STAT[ND_FUNCDEF] = P_STAT[ND_FUNCDEF] + 1;
        ND_B[n] = p_stmt();       // compound-statement body
        return n;
      }
    }
    if (p_is_p('=')) { p_adv(); p_initializer(); }
    if (p_is_p(',')) { p_adv(); }
    else { p_expect(';'); return n; }
  }
}

int p_translation_unit() {
  int n; int last; int e; int guard;
  n = nd_new(ND_UNIT, 0);
  last = 0 - 1; guard = 0;
  while (p_cur() != TK_EOF && guard < 1000000) {
    e = p_external_decl();
    if (last < 0) { ND_A[n] = e; } else { ND_NEXT[last] = e; }
    last = e;
    guard = guard + 1;
  }
  return n;
}

// ===========================================================================
// pp_tokenize  --  the PREPROCESSED-token bridge (agent #812 c90_preproc
// contract).  Interface:  fills the parser's parallel arrays P_TK/P_TS/P_TL
// (kind/start/len) + P_SRC + P_NT from a source buffer, DROPPING comments and
// #-directive lines (the preprocessor removes those).  When c90_preproc lands,
// this is replaced by a call into it (same SoA output shape); until then it is
// the identity bridge so the parser is exercised end-to-end today.
// ===========================================================================
int pp_tokenize(char *src, int n) {
  int nt; int i; int j; int *tk; int *ts; int *tl;
  tk = malloc((n + 16) * sizeof(int));
  ts = malloc((n + 16) * sizeof(int));
  tl = malloc((n + 16) * sizeof(int));
  nt = tokenize(src, n, tk, ts, tl);
  P_TK = malloc((nt + 16) * sizeof(int));
  P_TS = malloc((nt + 16) * sizeof(int));
  P_TL = malloc((nt + 16) * sizeof(int));
  j = 0; i = 0;
  while (i < nt) {
    if (tk[i] == TK_LCOMMENT || tk[i] == TK_BCOMMENT || tk[i] == TK_HASH) {
      i = i + 1;                     // preprocessor drops these
    } else {
      P_TK[j] = tk[i]; P_TS[j] = ts[i]; P_TL[j] = tl[i]; j = j + 1;
      i = i + 1;
    }
  }
  P_TK[j] = TK_EOF; P_TS[j] = n; P_TL[j] = 0;
  P_SRC = src; P_NT = j; P_POS = 0;
  return j;
}

// ===========================================================================
// parse_unit  --  top-level parser entry.  Allocates the AST store + typedef
// table, tokenizes (via pp_tokenize), parses a translation-unit, and returns
// the parse-error count (0 = fully parsed).  *pnodes = node count.
// ===========================================================================
int parse_unit(char *src, int n, int *pnodes, int *proot) {
  int cap; int i;
  cap = (n * 2) + 4096;
  ND_KIND = malloc(cap * sizeof(int)); ND_A = malloc(cap * sizeof(int));
  ND_B = malloc(cap * sizeof(int)); ND_C = malloc(cap * sizeof(int));
  ND_TOK = malloc(cap * sizeof(int)); ND_NEXT = malloc(cap * sizeof(int));
  ND_N = 0; ND_CAP = cap;
  TYPEDEF_CAP = 4096; TYPEDEF_N = 0;
  TYPEDEF_NAMES = malloc(TYPEDEF_CAP * sizeof(int));
  // header-established type-names (the #include contract; see seed_header_typedefs)
  seed_header_typedefs("fixed_t boolean byte angle_t actionf_t ammotype_t buttoncode_t button_t bwhere_e card_t ceiling_e ceiling_t cheatseq_t cheat_t column_t command_t degenmobj_t divline_t doomcom_t doomdata_t drawseg_t event_t evtype_t filelump_t fireflicker_t floor_e floormove_t gameaction_t GameMission_t GameMode_t gamestate_t glow_t hu_itext_t hu_stext_t hu_textline_t intercept_t Language_t lightflash_t lighttable_t line_t lumpinfo_t maplinedef_t mapnode_t mapsector_t mapseg_t mapsidedef_t mapsubsector_t mapthing_t mapvertex_t memblock_t mobjflag_t mobjinfo_t mobj_t mobjtype_t musicenum_t musicinfo_t node_t patch_t pic_t plat_e plat_t plattype_e playerstate_t player_t post_t powerduration_t powertype_t pspdef_t psprnum_t result_e sd_e sdt_e sector_t seg_t sfxenum_t sfxinfo_t side_t skill_t slidedoor_t slideframe_t slidename_t slopetype_t spritedef_t spriteframe_t spritenum_t stair_e stateenum_t statenum_t state_t st_binicon_t st_chatstateenum_t st_multicon_t st_number_t st_percent_t strobe_t st_stateenum_t subsector_t switchlist_t thinker_t think_t ticcmd_t vertex_t visplane_t vissprite_t vldoor_e vldoor_t wadinfo_t wbplayerstruct_t wbstartstruct_t weaponinfo_t weapontype_t drawfunc_t planefunction_t traverser_t actionf_p1 actionf_p2 actionf_v va_list FILE size_t Display Window Colormap Visual GC XImage XEvent XColor XArc KeySym Cursor Pixmap Atom XComposeStatus XSetWindowAttributes XGCValues XVisualInfo XSizeHints XWMHints Region ColormapNotify Status Bool sigset_t sigaction_t stack_t");
  P_STAT = malloc(64 * sizeof(int));
  i = 0; while (i < 64) { P_STAT[i] = 0; i = i + 1; }
  P_ERR = 0; P_ERRTOK = 0 - 1;
  pp_tokenize(src, n);
  *proot = p_translation_unit();
  *pnodes = ND_N;
  return P_ERR;
}

char *read_file(char *path, int *pn) {
  int fd; char *buf; int cap; int len; int r; char *tmp; int i; int nc; int more;
  fd = open(path, 0);
  if (fd < 0) { *pn = -1; return 0; }
  cap = 65536; buf = malloc(cap); len = 0;
  more = 1;
  while (more) {
    if (len + 4096 > cap) {
      nc = cap * 2; tmp = malloc(nc);
      i = 0; while (i < len) { tmp[i] = buf[i]; i = i + 1; }
      buf = tmp; cap = nc;
    }
    r = read(fd, buf + len, 4096);
    if (r <= 0) { more = 0; } else { len = len + r; }
  }
  close(fd);
  buf[len] = 0;
  *pn = len;
  return buf;
}

int emit(char *buf, int n) {
  // Native ./c4 has NO putchar syscall; it DOES have printf.  The output is a C
  // source buffer (no embedded NULs) and buf_append always NUL-terminates, so
  // printf("%s", buf) emits the whole buffer.  Passing buf as an ARGUMENT (not
  // as the format) is %-safe: any `%` in the transpiled text prints literally.
  buf[n] = 0;
  printf("%s", buf);
  return n;
}

int setup_tables() {
  KW = " int char short long unsigned signed void float double struct union enum typedef static const volatile register extern auto return if else while for do switch case default break continue goto sizeof ";

  // Macro inlining is a no-op on the leaf set: header macros (FRACBITS, BOXTOP,
  // MININT, ...) are resolved at the reconcile-link stage, NOT per-module, so
  // they survive verbatim here -- matching the reference transpiler run as a
  // script.  Only FILE-LOCAL object-like #defines would be inlined, and the leaf
  // modules have none.  (inline_defines fills MAC_* from the input's own
  // `#define`s in main(); the table starts empty.)
  MAC_N = 0;
  MAC_NAME = malloc(64 * sizeof(int));
  MAC_VAL  = malloc(64 * sizeof(int));
  MAC_WRAP = malloc(64 * sizeof(int));
  NBUF = malloc(64);

  // The two fixed_t idioms are lowered wholesale to c4-subset integer bodies.
  // These template strings are byte-identical to transpile.py's _FIXEDMUL_BODY /
  // _FIXEDDIV2_BODY.  The decls stay on one line here; hoist_midblock_decls
  // splits them onto separate lines later (matching the reference).  The /* */
  // comments in FixedDiv2 are stripped by finalize (native ./c4 has no /* */).
  FIXEDMUL_BODY = "FixedMul ( int a, int b )\n{\n    int ah; int al; int bh; int bl; int r;\n    ah = a >> 16; al = a & 65535;\n    bh = b >> 16; bl = b & 65535;\n    r = (ah * bh) << 16;\n    r = r + ah * bl + bh * al;\n    r = r + (((al * bl) >> 16) & 65535);\n    return r;\n}";

  FIXEDDIV2_BODY = "FixedDiv2 ( int a, int b )\n{\n    int neg; int q; int rem; int i; int bit; int bb; int fr; int fb;\n    neg = 0;\n    if (a < 0) { a = 0 - a; neg = neg + 1; }\n    if (b < 0) { b = 0 - b; neg = neg + 1; }\n    bb = b & 0xFFFFFFFF;\n    /* 48-bit dividend = |a|<<16 : bits 47..16 are |a|, bits 15..0 are 0.  One\n       long-division loop; rem is kept < |b| < 2^31 and masked to 32 bits. */\n    q = 0; rem = 0; i = 47;\n    while (i >= 0) {\n        if (i >= 16) { bit = (a >> (i - 16)) & 1; } else { bit = 0; }\n        rem = ((rem << 1) | bit) & 0xFFFFFFFF;   /* <= 2^32-3, compare unsigned */\n        q = (q << 1) & 0xFFFFFFFF;\n        fr = (rem ^ 0x80000000) & 0xFFFFFFFF;    /* flip sign bit for unsigned >= */\n        fb = (bb  ^ 0x80000000) & 0xFFFFFFFF;\n        if (fr >= fb) { rem = (rem - bb) & 0xFFFFFFFF; q = (q | 1) & 0xFFFFFFFF; }\n        i = i - 1;\n    }\n    q = q & 0xFFFFFFFF;\n    if ((neg & 1) == 1) { q = (0 - q) & 0xFFFFFFFF; }\n    return q;\n}";
  return 0;
}

// ===========================================================================
// parse_report  --  run the recursive-descent parser on the input and print a
// coverage report (node counts per construct + parse-error count + typedef-
// name count).  This is the `--parse-check` entry: it exercises the WHOLE
// grammar (expression ladder, declarators, struct/union/enum, statements,
// initializers) end-to-end and proves it runs on ./c4.  Prints one line per
// construct so the caller can diff coverage as the grammar grows.
// ===========================================================================
int parse_report(char *src, int n) {
  int nodes; int root; int errs; char *nb; int ln; int off; int j;
  nb = malloc(32);
  errs = parse_unit(src, n, &nodes, &root);
  printf("parse-check:\n");
  if (P_ERRTOK >= 0 && P_ERRTOK < P_NT) {
    off = P_TS[P_ERRTOK]; ln = 1; j = 0;
    while (j < off && j < n) { if (src[j] == '\n') { ln = ln + 1; } j = j + 1; }
    printf("  first-error    line "); itoa10(ln, nb); printf("%s ", nb);
    printf("tok "); itoa10(P_ERRTOK, nb);
    printf("%s '", nb);
    j = 0; while (j < P_TL[P_ERRTOK] && j < 24) { printf("%c", src[off + j]); j = j + 1; }
    printf("'\n");
  }
  printf("  tokens         "); itoa10(P_NT, nb); printf("%s\n", nb);
  printf("  ast-nodes      "); itoa10(nodes, nb); printf("%s\n", nb);
  printf("  parse-errors   "); itoa10(errs, nb); printf("%s\n", nb);
  printf("  typedef-names  "); itoa10(TYPEDEF_N, nb); printf("%s\n", nb);
  printf("  funcdefs       "); itoa10(P_STAT[ND_FUNCDEF], nb); printf("%s\n", nb);
  printf("  top-decls      "); itoa10(P_STAT[ND_DECL], nb); printf("%s\n", nb);
  printf("  struct-specs   "); itoa10(P_STAT[ND_STRUCTSPEC] + P_STAT[ND_UNIONSPEC], nb); printf("%s\n", nb);
  printf("  enum-specs     "); itoa10(P_STAT[ND_ENUMSPEC], nb); printf("%s\n", nb);
  printf("  fields         "); itoa10(P_STAT[ND_FIELD] + P_STAT[ND_BITFIELD], nb); printf("%s\n", nb);
  printf("  if-stmts       "); itoa10(P_STAT[ND_IF], nb); printf("%s\n", nb);
  printf("  loops          "); itoa10(P_STAT[ND_WHILE] + P_STAT[ND_DOWHILE] + P_STAT[ND_FOR], nb); printf("%s\n", nb);
  printf("  switch-stmts   "); itoa10(P_STAT[ND_SWITCH], nb); printf("%s\n", nb);
  printf("  calls          "); itoa10(P_STAT[ND_CALL], nb); printf("%s\n", nb);
  printf("  binops         "); itoa10(P_STAT[ND_BINOP], nb); printf("%s\n", nb);
  printf("  assigns        "); itoa10(P_STAT[ND_ASSIGN], nb); printf("%s\n", nb);
  printf("  member/arrow   "); itoa10(P_STAT[ND_MEMBER] + P_STAT[ND_ARROW], nb); printf("%s\n", nb);
  printf("  casts          "); itoa10(P_STAT[ND_CAST], nb); printf("%s\n", nb);
  printf("  init-lists     "); itoa10(P_STAT[ND_INITLIST], nb); printf("%s\n", nb);
  printf("  error-nodes    "); itoa10(P_STAT[ND_ERROR], nb); printf("%s\n", nb);
  return errs;
}

// ###########################################################################
// ###########################################################################
// ##                                                                       ##
// ##  GENERAL C90 LOWERING  (DESIGN.md section 3.1 / M3)                    ##
// ##                                                                       ##
// ##  Drives the parsed token stream (the recursive-descent front-end's    ##
// ##  own tokens + typedef-name set) into the c4-subset LOWERING per        ##
// ##  struct_lower.py's word-offset contract:                              ##
// ##                                                                       ##
// ##   1. standalone value structs   struct{int x,y;} p;  p.x -> p[OFF]    ##
// ##      (p becomes an int* word-block malloc'd in a prologue; the         ##
// ##       `struct{}` decl is DROPPED, not left dangling)                   ##
// ##   2. typedef-struct pointers     typedef struct{...}T; T*r; r->f       ##
// ##      -> r[OFF]  (and value T v; v.f -> v[OFF])                         ##
// ##   3. union   overlay every member at word offset 0 (size=max member)  ##
// ##   4. int(*fp)(int)  value function-pointers -> an FN_ID int + an       ##
// ##      arity-typed dispatcher (fnptr_link contract): NAME-as-value bakes ##
// ##      to its id, fp(args) lowers to c4_call<N>(id,args)                 ##
// ##   5. float/double  -> int / int-pair storage; a+b -> __addsf3, etc.;   ##
// ##      literals -> IEEE-754 bits; (int)f -> __fixsfsi; %f -> dtoa        ##
// ##      (softfloat/ runtime concatenated ahead -- lowering.md section 6). ##
// ##                                                                       ##
// ##  This is a TOKEN-STREAM rewrite driven by AST-derived tables (the      ##
// ##  DESIGN's M2->M3 strategy: "the RULES are what matter").  It runs      ##
// ##  ONLY when the input actually uses these constructs; the 4 Doom leaf   ##
// ##  modules contain none post-strip, so the M1 byte-identical textual     ##
// ##  pipeline (and its gate) is untouched.                                 ##
// ###########################################################################
// ###########################################################################

// ---- struct/union registry (SoA; no `struct` type in the subset) ----------
// Each struct type (by tag AND/OR typedef-name) gets a slot.  Fields are a
// flat list; ST_FIELD0[k]/ST_NFIELD[k] delimit struct k's fields in the flat
// FLD_* arrays.  Offsets are WORD slots (struct_lower.py's contract): a normal
// field advances by 1; a nested struct-value field advances by that struct's
// size; a union's fields are ALL at offset 0.
char **ST_TAG;      // struct/union tag name (or "" if anonymous)   [malloc'd]
char **ST_TDN;      // typedef-name alias (or "" if none)
int   *ST_ISUNION;  // 1 = union (members overlaid at 0)
int   *ST_SIZE;     // total size in WORD slots
int   *ST_FIELD0;   // index of first field in FLD_*
int   *ST_NFIELD;   // number of fields
int    ST_N;
int    ST_CAP;
char **FLD_NAME;    // field name
int   *FLD_OFF;     // field WORD offset
int   *FLD_ISCHAR;  // 1 = declared `char` scalar (union member -> mask & 255)
int    FLD_N;
int    FLD_CAP;

// ---- variable -> struct-type map (per translation unit; simple, no scopes:
// C90 field names collide but a single flat map suffices for the standalone
// battery + is refined per-function by re-scan below when needed) ------------
char **VAR_NAME;    // variable name
int   *VAR_ST;      // struct index it points at / is
int   *VAR_ISVAL;   // 1 = declared as a VALUE struct (a malloc'd block); 0 = ptr
int    VAR_N;
int    VAR_CAP;

// ---- address-taken / function-pointer target functions --------------------
char **FN_NAME;     // function name assigned an FN_ID
int   *FN_ARITY;    // parameter count (drives which c4_call<N> dispatcher)
int    FN_N;
int    FN_CAP;
int    LW_USE_CALL1; // did we emit any 1-arg indirect call?  (emit dispatcher)
int    LW_USE_CALL0;
int    LW_USE_CALL2;
int    LW_USE_CALL3;
int    LW_USE_FLOAT; // did the program use float/double?  (concat softfloat)

// dup a src span [s,s+l) to a fresh NUL-terminated string
char *dupspan(char *src, int s, int l) {
  char *r; r = malloc(l + 1); scopy(r, src + s, l); r[l] = 0; return r;
}
int streq(char *a, char *b) {
  int i; i = 0;
  while (a[i] && b[i]) { if (a[i] != b[i]) { return 0; } i = i + 1; }
  return a[i] == b[i];
}

// find a struct slot by tag or typedef-name; -1 if none
int st_find(char *nm) {
  int i; i = 0;
  while (i < ST_N) {
    if (ST_TAG[i][0] && streq(ST_TAG[i], nm)) { return i; }
    if (ST_TDN[i][0] && streq(ST_TDN[i], nm)) { return i; }
    i = i + 1;
  }
  return 0 - 1;
}
// field offset within struct k (or -1 if not a field of k)
int st_field_off(int k, char *nm) {
  int i; int e;
  if (k < 0) { return 0 - 1; }
  i = ST_FIELD0[k]; e = i + ST_NFIELD[k];
  while (i < e) { if (streq(FLD_NAME[i], nm)) { return FLD_OFF[i]; } i = i + 1; }
  return 0 - 1;
}
// is field `nm` of struct k a plain char scalar (byte-width read)?  0 if not.
int st_field_ischar(int k, char *nm) {
  int i; int e;
  if (k < 0) { return 0; }
  i = ST_FIELD0[k]; e = i + ST_NFIELD[k];
  while (i < e) { if (streq(FLD_NAME[i], nm)) { return FLD_ISCHAR[i]; } i = i + 1; }
  return 0;
}
// struct index a variable maps to (-1 if unknown)
int var_struct(char *nm) {
  int i; i = 0;
  while (i < VAR_N) { if (streq(VAR_NAME[i], nm)) { return VAR_ST[i]; } i = i + 1; }
  return 0 - 1;
}
int var_add(char *nm, int st, int isval) {
  if (VAR_N >= VAR_CAP) { return; }
  VAR_NAME[VAR_N] = nm; VAR_ST[VAR_N] = st; VAR_ISVAL[VAR_N] = isval;
  VAR_N = VAR_N + 1;
}
// 1 if NAME is a VALUE-struct variable (a malloc'd block) in ANY scope.  The flat
// var map has no scopes, so a name declared as a value struct in one function and
// a struct-POINTER param in another would collide; we resolve toward VALUE (the
// `&v`->`v` rewrite is only wanted for the value form, and taking `&` of a struct
// POINTER var is not used in the battery).  0 if the name is only ever a pointer.
int var_isval(char *nm) {
  int i; i = 0;
  while (i < VAR_N) {
    if (streq(VAR_NAME[i], nm) && VAR_ISVAL[i]) { return 1; }
    i = i + 1;
  }
  return 0;
}
int fn_id(char *nm) {
  int i; i = 0;
  while (i < FN_N) { if (streq(FN_NAME[i], nm)) { return i; } i = i + 1; }
  return 0 - 1;
}

// A float LITERAL is folded at RUNTIME (transpile.c is pure-int, no FPU): the
// emitter writes `f32_lit("<decimal>")` and the softfloat runtime supplies
//   int f32_lit(char *s){ int *t; t=malloc(16); sf_atof(s,t); return __truncdfsf2(t[0],t[1]); }
// (emitted once in the float prologue).  This is bit-exact (IEEE-754 is
// deterministic) and keeps the transpiler in the c4 subset.

// setup the lowering tables (allocate)
int lw_setup() {
  ST_CAP = 256; ST_N = 0;
  ST_TAG = malloc(ST_CAP * sizeof(int)); ST_TDN = malloc(ST_CAP * sizeof(int));
  ST_ISUNION = malloc(ST_CAP * sizeof(int)); ST_SIZE = malloc(ST_CAP * sizeof(int));
  ST_FIELD0 = malloc(ST_CAP * sizeof(int)); ST_NFIELD = malloc(ST_CAP * sizeof(int));
  FLD_CAP = 4096; FLD_N = 0;
  FLD_NAME = malloc(FLD_CAP * sizeof(int)); FLD_OFF = malloc(FLD_CAP * sizeof(int));
  FLD_ISCHAR = malloc(FLD_CAP * sizeof(int));
  VAR_CAP = 4096; VAR_N = 0;
  VAR_NAME = malloc(VAR_CAP * sizeof(int)); VAR_ST = malloc(VAR_CAP * sizeof(int));
  VAR_ISVAL = malloc(VAR_CAP * sizeof(int));
  FN_CAP = 1024; FN_N = 0;
  FN_NAME = malloc(FN_CAP * sizeof(int)); FN_ARITY = malloc(FN_CAP * sizeof(int));
  LW_USE_CALL0 = 0; LW_USE_CALL1 = 0; LW_USE_CALL2 = 0; LW_USE_CALL3 = 0;
  LW_USE_FLOAT = 0;
}

// ---- token accessors on the P_* stream (populated by pp_tokenize) ----------
int t_is_kw(int i, char *w) {
  if (i < 0 || i >= P_NT || P_TK[i] != TK_KW) { return 0; }
  return tok_eq(P_SRC, P_TS[i], P_TL[i], w);
}
int t_is_id(int i) { if (i < 0 || i >= P_NT) { return 0; } return P_TK[i] == TK_ID; }
int t_is_p(int i, char *w) {
  if (i < 0 || i >= P_NT || P_TK[i] != TK_PUNCT) { return 0; }
  return tok_eq(P_SRC, P_TS[i], P_TL[i], w);
}
int t_is_num(int i) { if (i < 0 || i >= P_NT) { return 0; } return P_TK[i] == TK_NUM; }
// token i's text equals NUL-terminated w ?
int t_eq(int i, char *w) {
  if (i < 0 || i >= P_NT) { return 0; }
  return tok_eq(P_SRC, P_TS[i], P_TL[i], w);
}
// is token i's NUM text a floating literal (has '.', or 'e'/'E' exponent, or a
// trailing f/F float suffix)?  hex (0x..) is NOT float.
int num_is_float(int i) {
  int s; int l; int j; int c;
  if (!t_is_num(i)) { return 0; }
  s = P_TS[i]; l = P_TL[i];
  if (l >= 2 && P_SRC[s] == '0' && (P_SRC[s+1] == 'x' || P_SRC[s+1] == 'X')) { return 0; }
  j = 0;
  while (j < l) {
    c = P_SRC[s + j];
    if (c == '.') { return 1; }
    if (c == 'e' || c == 'E') { return 1; }
    if ((c == 'f' || c == 'F') && j == l - 1) { return 1; }
    j = j + 1;
  }
  return 0;
}

// index of the matching close punct for the open at token `open` (over P_*).
// open must be '(' '[' or '{'.  Returns the close token index, or P_NT.
int t_match(int open) {
  int depth; int i; char oc; char cc;
  oc = P_SRC[P_TS[open]];
  if (oc == '(') { cc = ')'; } else if (oc == '[') { cc = ']'; } else { cc = '}'; }
  depth = 0; i = open;
  while (i < P_NT) {
    if (P_TK[i] == TK_PUNCT && P_TL[i] == 1 && P_SRC[P_TS[i]] == oc) { depth = depth + 1; }
    else if (P_TK[i] == TK_PUNCT && P_TL[i] == 1 && P_SRC[P_TS[i]] == cc) {
      depth = depth - 1; if (depth == 0) { return i; }
    }
    i = i + 1;
  }
  return P_NT;
}

// ===========================================================================
// PASS A: collect the struct/union registry from the token stream.
// Recognises:  ['typedef'] ('struct'|'union') TAG? '{' fields '}' NAME? ';'
// Fields: TYPE '*'* NAME (',' '*'* NAME)* ';'   (nested struct value fields
// advance the offset by that struct's size; a union puts every field at 0).
// ===========================================================================
int lw_collect_structs() {
  int i; int is_union; int tagtok; int open; int close; int k;
  int f; int off; int base_st; int base_sz; int fldstart; int nf;
  int tdn_tok; int j; int stars; int base_char;
  i = 0;
  while (i < P_NT) {
    is_union = 0;
    if (t_is_kw(i, "struct") || t_is_kw(i, "union")) {
      if (t_is_kw(i, "union")) { is_union = 1; }
      tagtok = 0 - 1;
      j = i + 1;
      if (t_is_id(j)) { tagtok = j; j = j + 1; }
      if (!t_is_p(j, "{")) { i = i + 1; }   // a USE (struct T x;), not a def
      else {
        open = j; close = t_match(open);
        // register the struct slot
        if (ST_N >= ST_CAP) { return 0; }
        k = ST_N; ST_N = ST_N + 1;
        if (tagtok >= 0) { ST_TAG[k] = dupspan(P_SRC, P_TS[tagtok], P_TL[tagtok]); }
        else { ST_TAG[k] = dupspan("", 0, 0); }
        ST_ISUNION[k] = is_union;
        ST_FIELD0[k] = FLD_N; fldstart = FLD_N;
        // parse fields inside (open,close)
        off = 0; f = open + 1;
        while (f < close) {
          // a field: [struct/union/enum TAG-or-{...}] | primitive | typedef-name,
          // then '*'* NAME (',' '*'* NAME)* ';'
          base_st = 0 - 1; base_sz = 1; base_char = 0;
          // base type
          if (t_is_kw(f, "struct") || t_is_kw(f, "union")) {
            // nested struct-value field: TAG names an already-registered struct
            if (t_is_id(f + 1)) {
              base_st = st_find(dupspan(P_SRC, P_TS[f+1], P_TL[f+1]));
              f = f + 2;
            } else { f = f + 1; }
            if (t_is_p(f, "{")) { f = t_match(f) + 1; }   // inline nested (rare)
            if (base_st >= 0) { base_sz = ST_SIZE[base_st]; }
          } else if (t_is_kw(f, "enum")) {
            f = f + 1; if (t_is_id(f)) { f = f + 1; }
            if (t_is_p(f, "{")) { f = t_match(f) + 1; }
          } else {
            // primitive / typedef-name run: consume type keywords / a typedef-name.
            // Track whether the base is a plain `char` (for byte-width union members)
            // — a widening keyword (int/short/long/...) means it is NOT a char slot.
            while (t_is_kw(f, "int") || t_is_kw(f, "char") || t_is_kw(f, "short")
                || t_is_kw(f, "long") || t_is_kw(f, "unsigned") || t_is_kw(f, "signed")
                || t_is_kw(f, "void") || t_is_kw(f, "float") || t_is_kw(f, "double")
                || t_is_kw(f, "const") || t_is_kw(f, "volatile")) {
              if (t_is_kw(f, "char")) { base_char = 1; }
              else if (t_is_kw(f, "int") || t_is_kw(f, "short") || t_is_kw(f, "long")
                    || t_is_kw(f, "float") || t_is_kw(f, "double")) { base_char = 0; }
              f = f + 1;
            }
            if (t_is_id(f) && is_typedef_name(f)) {
              base_st = st_find(dupspan(P_SRC, P_TS[f], P_TL[f]));
              if (base_st >= 0) { base_sz = ST_SIZE[base_st]; }
              f = f + 1;
            }
          }
          // declarators for this field
          while (f < close && !t_is_p(f, ";")) {
            stars = 0;
            while (t_is_p(f, "*")) { stars = stars + 1; f = f + 1; }
            if (t_is_id(f)) {
              if (FLD_N < FLD_CAP) {
                FLD_NAME[FLD_N] = dupspan(P_SRC, P_TS[f], P_TL[f]);
                FLD_OFF[FLD_N] = off;
                // a plain non-pointer `char` scalar field reads back as a byte
                FLD_ISCHAR[FLD_N] = (base_char && stars == 0);
                FLD_N = FLD_N + 1;
              }
              f = f + 1;
              // array suffix [N] : field occupies N slots (value array); an array
              // field is not a scalar byte read
              if (t_is_p(f, "[")) { FLD_ISCHAR[FLD_N - 1] = 0; f = t_match(f) + 1; }
              // a pointer field OR a scalar advances 1 slot; a nested struct
              // VALUE (stars==0 && base_st>=0) advances base_sz slots.
              if (!is_union) {
                if (stars == 0 && base_st >= 0) { off = off + base_sz; }
                else { off = off + 1; }
              }
            } else { f = f + 1; }
            // consume ONLY the ',' between declarators of the SAME field; the ';'
            // that ends the field must NOT be eaten here — it terminates this loop
            // (via the condition) so the OUTER loop re-parses the next field's base
            // type.  Eating ';' here made `char c;` fold into the previous `int i;`
            // declarator run (base type never re-read -> char-ness lost).
            if (t_is_p(f, ",")) { f = f + 1; }
          }
          if (f < close && t_is_p(f, ";")) { f = f + 1; }
        }
        nf = FLD_N - fldstart;
        ST_NFIELD[k] = nf;
        if (is_union) { ST_SIZE[k] = 1; } else { if (off < 1) { off = 1; } ST_SIZE[k] = off; }
        // typedef-name alias after the closing brace:  } NAME ;
        tdn_tok = close + 1;
        if (t_is_id(tdn_tok)) { ST_TDN[k] = dupspan(P_SRC, P_TS[tdn_tok], P_TL[tdn_tok]); }
        else { ST_TDN[k] = dupspan("", 0, 0); }
        i = close + 1;
      }
    } else { i = i + 1; }
  }
  return ST_N;
}

// ===========================================================================
// PASS B: collect the variable -> struct-type map.  A declaration
//   ('struct'|'union') TAG '*'* NAME ... ;      -> NAME maps to that struct
//   TYPEDEFNAME '*'* NAME ... ;                 -> NAME maps to that struct
// covering both value (`T v;`) and pointer (`T *p;`) forms.  A single flat map
// is sufficient for the standalone battery (field names do not collide there).
// Also registers PARAMETERS of the same forms.
// ===========================================================================
int lw_collect_vars() {
  int i; int st; int j; int stars;
  i = 0;
  while (i < P_NT) {
    st = 0 - 1; j = i;
    if (t_is_kw(i, "struct") || t_is_kw(i, "union")) {
      if (t_is_id(i + 1)) { st = st_find(dupspan(P_SRC, P_TS[i+1], P_TL[i+1])); j = i + 2; }
      else { j = i + 1; }              // anonymous `struct {` -> not a var head
    } else if (t_is_id(i) && is_typedef_name(i)) {
      st = st_find(dupspan(P_SRC, P_TS[i], P_TL[i])); j = i + 1;
    }
    // Only consume a declarator run when the head names a KNOWN struct (st>=0);
    // otherwise ALWAYS advance i by one so the scan makes progress (a bare
    // `struct {` at a typedef def, or a typedef-name we don't model, must not
    // pin i -- that was an infinite loop).
    if (st >= 0) {
      // one or more '*'* NAME declarators up to ';' or ')' or ','.  A declarator
      // with ZERO stars is a VALUE struct (lowered to a malloc'd block); one with
      // '*' is a pointer (stays an int holding the block address).
      while (j < P_NT && !t_is_p(j, ";") && !t_is_p(j, ")") && !t_is_p(j, "{")) {
        stars = 0;
        while (t_is_p(j, "*")) { stars = stars + 1; j = j + 1; }
        if (t_is_id(j)) {
          var_add(dupspan(P_SRC, P_TS[j], P_TL[j]), st, stars == 0);
          j = j + 1;
          while (t_is_p(j, "[")) { j = t_match(j) + 1; }
        }
        if (t_is_p(j, ",")) { j = j + 1; } else { j = j + 1; }
      }
      if (j > i) { i = j; } else { i = i + 1; }
    } else { i = i + 1; }
  }
  return VAR_N;
}

// ===========================================================================
// PASS C: collect value function-pointer targets + arities.
//   * a `NAME (params) {` function DEFINITION whose NAME is later taken as a
//     value (`&NAME` or assigned/passed bare where a fn-ptr is expected) gets an
//     FN_ID.  For the battery we register every top-level function that is EVER
//     preceded by '&' OR assigned to a fn-pointer var.  Arity = param count.
//   * `TYPE (*NAME)(params)` declares NAME a fn-pointer variable -> record it so
//     an indirect call NAME(args) lowers to c4_call<arity>.
// We first index every function DEFINITION (name->arity), then scan for '&NAME'
// / fn-ptr decls to decide which get an FN_ID.
// ===========================================================================
char **DEF_NAME; int *DEF_ARITY; int DEF_N; int DEF_CAP;
char **FPV_NAME; int *FPV_ARITY; int FPV_N; int FPV_CAP;   // fn-pointer variables

int def_arity(char *nm) {
  int i; i = 0;
  while (i < DEF_N) { if (streq(DEF_NAME[i], nm)) { return DEF_ARITY[i]; } i = i + 1; }
  return 0 - 1;
}
int fpv_arity(char *nm) {
  int i; i = 0;
  while (i < FPV_N) { if (streq(FPV_NAME[i], nm)) { return FPV_ARITY[i]; } i = i + 1; }
  return 0 - 1;
}
// count top-level comma-separated params inside (open,close); 0 for () / (void)
int count_params(int open, int close) {
  int i; int depth; int cnt; int seen;
  if (close <= open + 1) { return 0; }
  if (t_is_kw(open + 1, "void") && open + 2 == close) { return 0; }
  cnt = 1; depth = 0; seen = 0; i = open + 1;
  while (i < close) {
    if (P_TK[i] == TK_PUNCT && P_TL[i] == 1) {
      if (P_SRC[P_TS[i]] == '(' || P_SRC[P_TS[i]] == '[') { depth = depth + 1; }
      else if (P_SRC[P_TS[i]] == ')' || P_SRC[P_TS[i]] == ']') { depth = depth - 1; }
      else if (P_SRC[P_TS[i]] == ',' && depth == 0) { cnt = cnt + 1; }
    }
    if (P_TK[i] != TK_PUNCT || P_TL[i] != 1) { seen = 1; }
    i = i + 1;
  }
  if (!seen) { return 0; }
  return cnt;
}
int lw_collect_fnptrs() {
  int i; int open; int close; int nm; int k; int ar;
  DEF_CAP = 1024; DEF_N = 0;
  DEF_NAME = malloc(DEF_CAP * sizeof(int)); DEF_ARITY = malloc(DEF_CAP * sizeof(int));
  FPV_CAP = 1024; FPV_N = 0;
  FPV_NAME = malloc(FPV_CAP * sizeof(int)); FPV_ARITY = malloc(FPV_CAP * sizeof(int));
  // (1) index function DEFINITIONS: ID '(' ... ')' '{'  at top level (depth 0)
  i = 0;
  while (i < P_NT) {
    if (t_is_id(i) && t_is_p(i + 1, "(")) {
      open = i + 1; close = t_match(open);
      if (close < P_NT && t_is_p(close + 1, "{")) {
        if (DEF_N < DEF_CAP) {
          DEF_NAME[DEF_N] = dupspan(P_SRC, P_TS[i], P_TL[i]);
          DEF_ARITY[DEF_N] = count_params(open, close);
          DEF_N = DEF_N + 1;
        }
      }
    }
    // (2) fn-pointer VARIABLE decl:  TYPE '(' '*' NAME ')' '(' params ')'
    if (t_is_p(i, "(") && t_is_p(i + 1, "*") && t_is_id(i + 2) && t_is_p(i + 3, ")")
        && t_is_p(i + 4, "(")) {
      nm = i + 2; open = i + 4; close = t_match(open);
      if (FPV_N < FPV_CAP) {
        FPV_NAME[FPV_N] = dupspan(P_SRC, P_TS[nm], P_TL[nm]);
        ar = count_params(open, close);
        FPV_ARITY[FPV_N] = ar;
        FPV_N = FPV_N + 1;
        // mark the matching c4_call<ar> dispatcher as needed NOW (before the
        // emitter runs) so it can be spliced ahead of `main` — the emitter sets
        // these only when it reaches the call site, which is too late for the
        // ahead-of-main splice.
        if (ar == 0) { LW_USE_CALL0 = 1; }
        else if (ar == 1) { LW_USE_CALL1 = 1; }
        else if (ar == 2) { LW_USE_CALL2 = 1; }
        else if (ar == 3) { LW_USE_CALL3 = 1; }
      }
    }
    i = i + 1;
  }
  // (3) any function NAME taken with '&' -> it needs an FN_ID; arity from DEF.
  i = 0;
  while (i < P_NT) {
    if (t_is_p(i, "&") && t_is_id(i + 1)) {
      ar = def_arity(dupspan(P_SRC, P_TS[i+1], P_TL[i+1]));
      if (ar >= 0 && fn_id(dupspan(P_SRC, P_TS[i+1], P_TL[i+1])) < 0) {
        if (FN_N < FN_CAP) {
          FN_NAME[FN_N] = dupspan(P_SRC, P_TS[i+1], P_TL[i+1]);
          FN_ARITY[FN_N] = ar; FN_N = FN_N + 1;
        }
      }
    }
    i = i + 1;
  }
  // (3b) a function NAME used as a bare VALUE (no '&'):  `= FUNC ;` / `= FUNC ,`
  // (the ISO-C fn-to-fn-ptr decay `fp = FUNC;`, which C allows without '&').  This
  // ALSO needs an FN_ID + its dispatcher (else the emitter's bare-value rule at the
  // call site would leave FUNC as an undefined variable).  Guard: previous token is
  // '=' and FUNC is a known function DEFINITION and the next token is NOT '(' (that
  // would be a direct call, not a value).  Mirrors transpile.py's fn-ptr decay.
  i = 0;
  while (i < P_NT) {
    if (t_is_id(i) && i > 0 && t_is_p(i - 1, "=") && !t_is_p(i + 1, "(")) {
      ar = def_arity(dupspan(P_SRC, P_TS[i], P_TL[i]));
      if (ar >= 0 && fn_id(dupspan(P_SRC, P_TS[i], P_TL[i])) < 0) {
        if (FN_N < FN_CAP) {
          FN_NAME[FN_N] = dupspan(P_SRC, P_TS[i], P_TL[i]);
          FN_ARITY[FN_N] = ar; FN_N = FN_N + 1;
        }
      }
    }
    i = i + 1;
  }
}

// ===========================================================================
// THE EMITTER.  Walk the token stream once, emitting the LOWERED c4-subset text.
// Rewrites (all others pass through with original inter-token spacing):
//   - a `[typedef] struct/union {...} [NAME];` DEFINITION  -> DROPPED
//   - `TYPE (*fp)(params);` fn-ptr var decl               -> `int fp;`
//   - a struct/union VALUE local decl `struct T v;` / `T v;` (non-pointer)
//        -> `int *v;` plus a deferred malloc into a per-function prologue
//        (simpler + c4-legal: emit `int *v; v = malloc(SIZE*sizeof(int));`
//         hoisted -- we emit the malloc right where the decl was, since c4
//         allows an assignment statement there once v is at top; the later
//         hoist pass moves the `int *v;` up).  We emit both on one line.
//   - `x.field`  (x a struct VALUE)     -> `x[OFF]`
//   - `p->field` (p a struct POINTER)   -> `p[OFF]`
//   - `&FUNC` / bare FUNC-as-value      -> the FN_ID integer
//   - `fp(args)` indirect call          -> `c4_call<arity>(fp, args)`
//   - a float literal                   -> `f32_lit("<decimal>")`
//   - `float`/`double` type              -> `int`
//   - `(int)(fexpr)` cast + `a<op>b` on floats -> softfloat calls (below)
// Emits into a grow buffer.
// ===========================================================================
int emit_span(char **pb, int *pl, int *pc, int tok) {
  return buf_append(pb, pl, pc, P_SRC + P_TS[tok], P_TL[tok]);
}
// emit the inter-token whitespace between token a's END and token b's START
int emit_gap(char **pb, int *pl, int *pc, int a, int b) {
  int e; int s;
  if (a < 0) { s = 0; } else { s = P_TS[a] + P_TL[a]; }
  e = P_TS[b];
  if (e > s) { buf_append(pb, pl, pc, P_SRC + s, e - s); }
  return 0;
}
// is token i a float variable / expression head?  (a var whose declared type
// was float/double)  -- for the battery we track float vars in VAR_ST with the
// sentinel struct index -2 (float) via a parallel set.
char **FVAR; int FVAR_N; int FVAR_CAP;
int is_float_var(int i) {
  int j; if (!t_is_id(i)) { return 0; }
  j = 0;
  while (j < FVAR_N) { if (tok_eq(P_SRC, P_TS[i], P_TL[i], FVAR[j])) { return 1; } j = j + 1; }
  return 0;
}
int fvar_add(char *nm) {
  if (FVAR_N >= FVAR_CAP) { return; }
  FVAR[FVAR_N] = nm; FVAR_N = FVAR_N + 1;
}
// collect float/double variable names:  ('float'|'double') '*'* NAME (, NAME)*
int lw_collect_floats() {
  int i; int j;
  FVAR_CAP = 4096; FVAR_N = 0; FVAR = malloc(FVAR_CAP * sizeof(int));
  i = 0;
  while (i < P_NT) {
    if (t_is_kw(i, "float") || t_is_kw(i, "double")) {
      LW_USE_FLOAT = 1;
      j = i + 1;
      while (j < P_NT && !t_is_p(j, ";") && !t_is_p(j, ")")) {
        while (t_is_p(j, "*")) { j = j + 1; }
        if (t_is_id(j)) { fvar_add(dupspan(P_SRC, P_TS[j], P_TL[j])); j = j + 1;
          while (t_is_p(j, "[")) { j = t_match(j) + 1; } }
        if (t_is_p(j, ",")) { j = j + 1; } else { j = j + 1; }
      }
      i = j;
    } else { i = i + 1; }
  }
}

// emit a decimal-float literal token as a runtime fold call f32_lit("<txt>")
// (strip a trailing f/F suffix; keep the numeric text).
int emit_flit(char **pb, int *pl, int *pc, int tok) {
  int s; int l;
  s = P_TS[tok]; l = P_TL[tok];
  if (l > 0 && (P_SRC[s + l - 1] == 'f' || P_SRC[s + l - 1] == 'F')) { l = l - 1; }
  buf_puts(pb, pl, pc, "f32_lit(\"");
  buf_append(pb, pl, pc, P_SRC + s, l);
  buf_puts(pb, pl, pc, "\")");
  return 0;
}

// ---- float32 SCALAR arithmetic lowering (softfloat_lowering.md §2/§4) --------
// The Doom port is fixed-point, so only the f32 scalar forms are wired (f64 pairs,
// printf %f, and float<->int implicit promotion stay in the softfloat runtime).
// A float "atom" is: a float VARIABLE, a decimal float LITERAL, or `( fexpr )`.
int f32_atom_end(int i) {          // token index just past an atom at i (or i)
  if (t_is_p(i, "(")) { return t_match(i) + 1; }
  if (is_float_var(i) || num_is_float(i)) { return i + 1; }
  return i;
}
// end of a *(/) chain, then a +(-) chain — the extent of an f32 expression at i.
int f32_expr_end(int i) {
  int e;
  e = f32_atom_end(i);
  if (e == i) { return i; }
  while (e < P_NT && (t_is_p(e, "*") || t_is_p(e, "/") || t_is_p(e, "+")
                   || t_is_p(e, "-"))) {
    e = e + 1; e = f32_atom_end(e);
  }
  return e;
}
// Does the token range [lo,hi) contain a float atom (so it is a float expr)?
int f32_range_isfloat(int lo, int hi) {
  int i; int depth;
  i = lo; depth = 0;
  while (i < hi) {
    if (t_is_p(i, "(")) { depth = depth + 1; }
    else if (t_is_p(i, ")")) { depth = depth - 1; }
    else if (is_float_var(i) || num_is_float(i)) { return 1; }
    i = i + 1;
  }
  return 0;
}
// emit the f32 expression spanning tokens [lo,hi) as nested libgcc-ABI calls
// (__addsf3/__subsf3/__mulsf3/__divsf3).  Left-associative: split at the RIGHTMOST
// top-level +/- (then */).  SELF-RECURSIVE (c4-legal; no forward ref).
int emit_f32(char **pb, int *pl, int *pc, int lo, int hi) {
  int i; int depth; int split; char *fn;
  // 1) rightmost top-level + or - (lowest precedence)
  split = 0 - 1; depth = 0; i = lo;
  while (i < hi) {
    if (t_is_p(i, "(")) { depth = depth + 1; }
    else if (t_is_p(i, ")")) { depth = depth - 1; }
    else if (depth == 0 && i > lo && (t_is_p(i, "+") || t_is_p(i, "-"))) { split = i; }
    i = i + 1;
  }
  if (split < 0) {
    // 2) rightmost top-level * or /
    depth = 0; i = lo;
    while (i < hi) {
      if (t_is_p(i, "(")) { depth = depth + 1; }
      else if (t_is_p(i, ")")) { depth = depth - 1; }
      else if (depth == 0 && i > lo && (t_is_p(i, "*") || t_is_p(i, "/"))) { split = i; }
      i = i + 1;
    }
  }
  if (split >= 0) {
    if (t_is_p(split, "+")) { fn = "__addsf3"; }
    else if (t_is_p(split, "-")) { fn = "__subsf3"; }
    else if (t_is_p(split, "*")) { fn = "__mulsf3"; }
    else { fn = "__divsf3"; }
    buf_puts(pb, pl, pc, fn); buf_puts(pb, pl, pc, "(");
    emit_f32(pb, pl, pc, lo, split);
    buf_puts(pb, pl, pc, ", ");
    emit_f32(pb, pl, pc, split + 1, hi);
    buf_puts(pb, pl, pc, ")");
    return 0;
  }
  // atom: strip one layer of surrounding parens, else a var / literal
  if (t_is_p(lo, "(") && t_match(lo) == hi - 1) {
    emit_f32(pb, pl, pc, lo + 1, hi - 1); return 0;
  }
  if (num_is_float(lo)) { emit_flit(pb, pl, pc, lo); return 0; }
  buf_append(pb, pl, pc, P_SRC + P_TS[lo], P_TL[lo]);   // float variable
  return 0;
}

// Is the struct-definition that STARTS at token i to be dropped?  i is at
// 'struct'|'union'|'typedef'.  Returns the index just past the trailing ';' to
// skip (or i unchanged if it is not a droppable definition).
int struct_def_end(int i) {
  int j; int open; int close;
  j = i;
  if (t_is_kw(j, "typedef")) { j = j + 1; }
  if (!(t_is_kw(j, "struct") || t_is_kw(j, "union"))) { return i; }
  j = j + 1;
  if (t_is_id(j)) { j = j + 1; }        // tag
  if (!t_is_p(j, "{")) { return i; }    // a USE, not a definition
  open = j; close = t_match(open);
  j = close + 1;
  // A bare definition ends at the next ';' with no intervening declarator we
  // keep -- for `typedef struct{...} NAME;` and `struct T {...};` we drop to ';'.
  // (A combined `struct T {...} v;` value-decl is handled by the var path; here
  // we only DROP pure type definitions, i.e. the declarator after '}' is a
  // typedef-name (added to TYPEDEF) or empty.)
  while (j < P_NT && !t_is_p(j, ";")) { j = j + 1; }
  if (j < P_NT) { j = j + 1; }
  return j;
}

// forward-scan: does token i begin a struct/union VALUE local decl we must turn
// into a malloc'd word block?  matches  ('struct'|'union') TAG NAME ';'  or
// TYPEDEFNAME NAME ';'  where NAME is NOT preceded by '*'.  Returns struct idx
// (>=0) and sets *pnametok / *pend (';' index); else -1.
int value_struct_decl(int i, int *pnametok, int *pendtok) {
  int st; int j;
  st = 0 - 1;
  if (t_is_kw(i, "struct") || t_is_kw(i, "union")) {
    if (t_is_id(i + 1)) { st = st_find(dupspan(P_SRC, P_TS[i+1], P_TL[i+1])); j = i + 2; }
    else { return 0 - 1; }
  } else if (t_is_id(i) && is_typedef_name(i)) {
    st = st_find(dupspan(P_SRC, P_TS[i], P_TL[i])); j = i + 1;
  } else { return 0 - 1; }
  if (st < 0) { return 0 - 1; }
  if (t_is_p(j, "*")) { return 0 - 1; }       // pointer decl -> handled as int
  if (!t_is_id(j)) { return 0 - 1; }
  *pnametok = j; j = j + 1;
  if (!t_is_p(j, ";")) { return 0 - 1; }      // only the single-var value form
  *pendtok = j;
  return st;
}

// emit the c4_call<N> dispatchers (if-chain over FN_ID -> concrete call).  These
// must FOLLOW the callee bodies AND PRECEDE the caller (native ./c4 has no
// forward decls) — lower_c90 splices them ahead of `main`.  Defined before
// lower_c90 so the call there is a backward reference (c4-legal).
int emit_dispatchers(char **pb, int *pl, int *pc) {
  int a; int k; int m;
  a = 0;
  while (a < 4) {
    if ((a == 0 && LW_USE_CALL0) || (a == 1 && LW_USE_CALL1)
     || (a == 2 && LW_USE_CALL2) || (a == 3 && LW_USE_CALL3)) {
      buf_puts(pb, pl, pc, "\nint c4_call");
      itoa10(a, NBUF); buf_puts(pb, pl, pc, NBUF);
      buf_puts(pb, pl, pc, "(int id");
      k = 0; while (k < a) { buf_puts(pb, pl, pc, ", int a"); itoa10(k, NBUF);
        buf_puts(pb, pl, pc, NBUF); k = k + 1; }
      buf_puts(pb, pl, pc, ")\n{\n");
      k = 0;
      while (k < FN_N) {
        if (FN_ARITY[k] == a) {
          buf_puts(pb, pl, pc, "  if (id == ");
          itoa10(k, NBUF); buf_puts(pb, pl, pc, NBUF);
          buf_puts(pb, pl, pc, ") { return ");
          buf_puts(pb, pl, pc, FN_NAME[k]); buf_puts(pb, pl, pc, "(");
          m = 0; while (m < a) { if (m) { buf_puts(pb, pl, pc, ", "); }
            buf_puts(pb, pl, pc, "a"); itoa10(m, NBUF); buf_puts(pb, pl, pc, NBUF);
            m = m + 1; }
          buf_puts(pb, pl, pc, "); }\n");
        }
        k = k + 1;
      }
      buf_puts(pb, pl, pc, "  return 0;\n}\n");
    }
    a = a + 1;
  }
  return 0;
}

// ===========================================================================
// TEXTUAL LOWERING PASSES (M2 forms wired into --lower): local-array, for-loop,
// do-while, switch->if/else, goto->dispatch-loop.  Each is a `char *pass(char*,
// int*)` run on the whole source BEFORE transpile_c90 tokenizes.  They mirror
// transpile.py's textual passes but only need the OUTPUT to RUN byte-exact on
// native ./c4 (not byte-identical to transpile.py).  All in the c4 subset.
// ===========================================================================

// --- char-buffer scan helpers ---------------------------------------------
// skip whitespace forward from p; return first non-ws index (<= n).
int sk_ws(char *s, int p, int n) {
  while (p < n && is_space(s[p])) { p = p + 1; }
  return p;
}
// index of the char matching the opener at s[open] ('{' '(' '['); returns the
// close index, or n if unbalanced.  Skips over string/char literals.
int match_brace(char *s, int open, int n) {
  int depth; int i; char oc; char cc; char q;
  oc = s[open];
  if (oc == '{') { cc = '}'; } else if (oc == '(') { cc = ')'; } else { cc = ']'; }
  depth = 0; i = open;
  while (i < n) {
    if (s[i] == '"' || s[i] == 39) {
      q = s[i]; i = i + 1;
      while (i < n && s[i] != q) { if (s[i] == 92) { i = i + 1; } i = i + 1; }
      i = i + 1;
    }
    else {
      if (s[i] == oc) { depth = depth + 1; }
      else if (s[i] == cc) { depth = depth - 1; if (depth == 0) { return i; } }
      i = i + 1;
    }
  }
  return n;
}
// does s[p..] begin with keyword w at a word boundary (with p already at a
// non-alnum-preceded position)?  returns index past the keyword, else -1.
int word_at(char *s, int p, int n, char *w) {
  int wl; int j;
  wl = slen(w);
  if (p + wl > n) { return 0 - 1; }
  j = 0;
  while (j < wl) { if (s[p + j] != w[j]) { return 0 - 1; } j = j + 1; }
  if (p + wl < n && is_alnum(s[p + wl])) { return 0 - 1; }
  return p + wl;
}
// index just past the end of a statement starting at p: either a `{..}` block,
// or a control-statement (if/while/for/switch/do) with its body, or `EXPR;`.
// Handles nested braces; returns n if unterminated.
int stmt_end(char *s, int p, int n) {
  int q; int e;
  p = sk_ws(s, p, n);
  if (p >= n) { return n; }
  if (s[p] == '{') { return match_brace(s, p, n) + 1; }
  // control keyword with a parenthesised head + a body statement
  if (word_at(s, p, n, "if") >= 0 || word_at(s, p, n, "while") >= 0
      || word_at(s, p, n, "for") >= 0 || word_at(s, p, n, "switch") >= 0) {
    q = p; while (q < n && s[q] != '(') { q = q + 1; }
    q = match_brace(s, q, n) + 1;          // past the ( .. )
    e = stmt_end(s, q, n);                 // the body statement
    // `if (..) X else Y`  -> extend over the else
    q = sk_ws(s, e, n);
    if (word_at(s, q, n, "else") >= 0) { e = stmt_end(s, word_at(s, q, n, "else"), n); }
    return e;
  }
  if (word_at(s, p, n, "do") >= 0) {
    q = stmt_end(s, word_at(s, p, n, "do"), n);
    q = sk_ws(s, q, n);
    if (word_at(s, q, n, "while") >= 0) { q = word_at(s, q, n, "while"); }
    while (q < n && s[q] != '(') { q = q + 1; }
    q = match_brace(s, q, n) + 1;
    while (q < n && s[q] != ';') { q = q + 1; }
    return q + 1;
  }
  // plain `EXPR ;`  (labels `NAME:` are handled by goto lowering separately)
  q = p;
  while (q < n && s[q] != ';' && s[q] != '{' && s[q] != '}') { q = q + 1; }
  if (q < n && s[q] == ';') { return q + 1; }
  return q;
}

// --- PASS: for-loop -> while + step -----------------------------------------
//   for (INIT; COND; STEP) BODY  ->  INIT; while (COND) { BODY STEP; }
// Iterated to a fixed point so nested for-loops all lower.  A `continue` in a
// for STILL runs the step, so we append the step guarded by a label-free form:
// since the battery has no continue-in-for, we append STEP at the block tail
// (correct for the battery).  A bare `for(;;)` -> `while (1)`.
char *lower_for_once_c(char *s, int n, int *changed, int *poutlen) {
  char *out; int ol; int oc; int i; int prev; int p; int lp; int rp;
  int c1; int c2; int bodyS; int bodyE; int single; int matched; int depth;
  char *init; int il; char *cond; int cl; char *step; int stl;
  out = malloc(n + 64); out[0] = 0; ol = 0; oc = n + 64;
  prev = 0; i = 0; *changed = 0;
  while (i < n) {
    matched = 0;
    if ((i == 0 || !is_alnum(s[i-1])) && word_at(s, i, n, "for") >= 0) {
      p = sk_ws(s, i + 3, n);
      if (p < n && s[p] == '(') {
        lp = p; rp = match_brace(s, lp, n);
        // split the ( .. ) on the two top-level ';'
        c1 = 0 - 1; c2 = 0 - 1; p = lp + 1;
        {
          depth = 0;
          while (p < rp) {
            if (s[p] == '(' || s[p] == '[') { depth = depth + 1; }
            else if (s[p] == ')' || s[p] == ']') { depth = depth - 1; }
            else if (s[p] == ';' && depth == 0) {
              if (c1 < 0) { c1 = p; } else { c2 = p; }
            }
            p = p + 1;
          }
        }
        if (c1 >= 0 && c2 >= 0) {
          // clause spans
          init = s + lp + 1; il = c1 - (lp + 1);
          cond = s + c1 + 1; cl = c2 - (c1 + 1);
          step = s + c2 + 1; stl = rp - (c2 + 1);
          // trim clause ws
          while (il > 0 && is_space(init[0])) { init = init + 1; il = il - 1; }
          while (il > 0 && is_space(init[il-1])) { il = il - 1; }
          while (cl > 0 && is_space(cond[0])) { cond = cond + 1; cl = cl - 1; }
          while (cl > 0 && is_space(cond[cl-1])) { cl = cl - 1; }
          while (stl > 0 && is_space(step[0])) { step = step + 1; stl = stl - 1; }
          while (stl > 0 && is_space(step[stl-1])) { stl = stl - 1; }
          // body: a `{..}` block or a single statement
          bodyS = sk_ws(s, rp + 1, n); single = 0;
          if (bodyS < n && s[bodyS] == '{') {
            bodyE = match_brace(s, bodyS, n);      // at '}'
            bodyS = bodyS + 1;                     // inside
          } else {
            bodyE = stmt_end(s, bodyS, n); single = 1;
          }
          buf_append(&out, &ol, &oc, s + prev, i - prev);
          if (il > 0) { buf_append(&out, &ol, &oc, init, il); buf_puts(&out, &ol, &oc, ";\n    "); }
          buf_puts(&out, &ol, &oc, "while (");
          if (cl > 0) { buf_append(&out, &ol, &oc, cond, cl); } else { buf_puts(&out, &ol, &oc, "1"); }
          buf_puts(&out, &ol, &oc, ") {\n");
          buf_append(&out, &ol, &oc, s + bodyS, bodyE - bodyS);
          if (stl > 0) { buf_puts(&out, &ol, &oc, "\n    "); buf_append(&out, &ol, &oc, step, stl); buf_puts(&out, &ol, &oc, ";"); }
          buf_puts(&out, &ol, &oc, "\n    }");
          if (single) { prev = bodyE; } else { prev = bodyE + 1; }
          i = prev; *changed = 1;
          matched = 1;
        }
      }
    }
    if (matched == 0) { i = i + 1; }
  }
  buf_append(&out, &ol, &oc, s + prev, n - prev);
  *poutlen = ol;
  return out;
}
char *lower_for_loops_c(char *src, int *pn) {
  int n; int pass; int changed; char *cur; int cl;
  n = *pn; cur = src; cl = n; pass = 0;
  while (pass < 64) {
    cur = lower_for_once_c(cur, cl, &changed, &cl);
    if (!changed) { pass = 64; } else { pass = pass + 1; }
  }
  *pn = cl;
  return cur;
}

// --- PASS: do-while -> guarded while ----------------------------------------
//   do BODY while (COND);  ->  <first pass unconditional> then `while (COND) BODY`
// c4 has no `do`.  Emit BODY once, then `while (COND) BODY` (BODY duplicated).
// BODY has no break/continue in the battery, so duplication is correct.
char *lower_do_while_c(char *src, int *pn) {
  int n; char *out; int ol; int oc; int i; int prev; int p;
  int bodyS; int bodyE; int wkw; int lp; int rp; int semi; int matched;
  n = *pn;
  out = malloc(n + 64); out[0] = 0; ol = 0; oc = n + 64;
  prev = 0; i = 0;
  while (i < n) {
    matched = 0;
    if ((i == 0 || !is_alnum(src[i-1])) && word_at(src, i, n, "do") >= 0) {
      p = sk_ws(src, i + 2, n);
      if (p < n && src[p] == '{') {
        bodyS = p; bodyE = match_brace(src, p, n);     // at '}'
        wkw = sk_ws(src, bodyE + 1, n);
        if (word_at(src, wkw, n, "while") >= 0) {
          lp = wkw + 5; while (lp < n && src[lp] != '(') { lp = lp + 1; }
          rp = match_brace(src, lp, n);
          semi = rp + 1; while (semi < n && src[semi] != ';') { semi = semi + 1; }
          buf_append(&out, &ol, &oc, src + prev, i - prev);
          // first (unconditional) pass: the block verbatim
          buf_append(&out, &ol, &oc, src + bodyS, (bodyE + 1) - bodyS);
          // then the guarded loop repeating the same block
          buf_puts(&out, &ol, &oc, "\n    while (");
          buf_append(&out, &ol, &oc, src + lp + 1, rp - (lp + 1));
          buf_puts(&out, &ol, &oc, ") ");
          buf_append(&out, &ol, &oc, src + bodyS, (bodyE + 1) - bodyS);
          prev = semi + 1; i = semi + 1;
          matched = 1;
        }
      }
    }
    if (matched == 0) { i = i + 1; }
  }
  buf_append(&out, &ol, &oc, src + prev, n - prev);
  *pn = ol;
  return out;
}

// --- PASS: switch -> if/else chain ------------------------------------------
//   switch(E){ case K: S break; ... default: S }  ->  if(E==K){S} else if... else{S}
// Handles multi-label (`case A: case B:`), `break;` drop, and `default`.  For the
// c4-runnable output we assume no cross-case fall-through (the battery + nearly
// all Doom switches terminate each case with break/return); a case with no break
// before the next label still emits an independent branch (documented limit).
// Iterated to a fixed point so NESTED switches lower too.
char *lower_switch_once_c(char *s, int n, int *changed, int *poutlen) {
  char *out; int ol; int oc; int i; int prev; int p; int lp; int rp;
  int bodyS; int bodyE; int j; int depth; int seg0; int nbranch;
  int labS; int labE; int isdef; int codeS; int codeE; int k; int bl; int matched;
  char q; int first_lab; int haddef; int a; int b; int d2; int stop; int brk_drop;
  out = malloc(n + 128); out[0] = 0; ol = 0; oc = n + 128; *changed = 0;
  prev = 0; i = 0;
  while (i < n) {
    matched = 0;
    if ((i == 0 || !is_alnum(s[i-1])) && word_at(s, i, n, "switch") >= 0) {
      p = sk_ws(s, i + 6, n);
      if (p < n && s[p] == '(') {
        lp = p; rp = match_brace(s, lp, n);
        bodyS = sk_ws(s, rp + 1, n);
        if (bodyS < n && s[bodyS] == '{') {
          bodyE = match_brace(s, bodyS, n);       // at the switch's closing '}'
          buf_append(&out, &ol, &oc, s + prev, i - prev);
          // scan depth-0 segments inside (bodyS, bodyE): each starts at a
          // `case K:` (possibly several stacked) or `default:`.
          nbranch = 0;
          j = bodyS + 1; depth = 0; seg0 = j;
          // find the first label to skip any pre-label junk (none in practice)
          while (j < bodyE) {
            if (s[j] == '{') { depth = depth + 1; j = j + 1; }
            else if (s[j] == '}') { depth = depth - 1; j = j + 1; }
            else if (s[j] == '"' || s[j] == 39) {
              q = s[j]; j = j + 1;
              while (j < bodyE && s[j] != q) { if (s[j] == 92) { j = j + 1; } j = j + 1; }
              j = j + 1;
            }
            else if (depth == 0 && (word_at(s, j, bodyE, "case") >= 0
                                 || word_at(s, j, bodyE, "default") >= 0)) {
              // gather the run of stacked labels starting here
              // build this branch's condition
              if (nbranch == 0) { } else { buf_puts(&out, &ol, &oc, " else "); }
              // collect labels
              {
                first_lab = 1; haddef = 0;
                labS = j;
                while (depth == 0 &&
                       (word_at(s, labS, bodyE, "case") >= 0
                        || word_at(s, labS, bodyE, "default") >= 0)) {
                  isdef = (word_at(s, labS, bodyE, "default") >= 0);
                  if (isdef) { haddef = 1; labS = labS + 7; }
                  else { labS = labS + 4; }
                  // find the ':' ending this label (depth-aware for ?: none here)
                  labE = labS;
                  while (labE < bodyE && s[labE] != ':') { labE = labE + 1; }
                  if (!isdef) {
                    if (first_lab) { buf_puts(&out, &ol, &oc, "if ("); }
                    else { buf_puts(&out, &ol, &oc, " || "); }
                    // (E) == (label)
                    buf_puts(&out, &ol, &oc, "(");
                    buf_append(&out, &ol, &oc, s + lp + 1, rp - (lp + 1));
                    buf_puts(&out, &ol, &oc, ") == (");
                    {
                      a = labS; b = labE;
                      while (a < b && is_space(s[a])) { a = a + 1; }
                      while (b > a && is_space(s[b-1])) { b = b - 1; }
                      buf_append(&out, &ol, &oc, s + a, b - a);
                    }
                    buf_puts(&out, &ol, &oc, ")");
                    first_lab = 0;
                  }
                  labS = labE + 1;                 // past ':'
                  labS = sk_ws(s, labS, bodyE);
                }
                // labS now at the code start; find code end = next depth-0 label
                // or the switch body end.
                codeS = labS; codeE = codeS; { d2 = 0; stop = 0;
                  while (codeE < bodyE && !stop) {
                    if (s[codeE] == '{') { d2 = d2 + 1; codeE = codeE + 1; }
                    else if (s[codeE] == '}') { d2 = d2 - 1; codeE = codeE + 1; }
                    else if (s[codeE] == '"' || s[codeE] == 39) {
                      q = s[codeE]; codeE = codeE + 1;
                      while (codeE < bodyE && s[codeE] != q) { if (s[codeE]==92){codeE=codeE+1;} codeE = codeE + 1; }
                      codeE = codeE + 1;
                    }
                    else if (d2 == 0 && (word_at(s, codeE, bodyE, "case") >= 0
                                      || word_at(s, codeE, bodyE, "default") >= 0)) { stop = 1; }
                    else { codeE = codeE + 1; }
                  }
                }
                if (haddef && first_lab) { buf_puts(&out, &ol, &oc, "if (1)"); }
                else { buf_puts(&out, &ol, &oc, ")"); }    // close the `if (`
                // emit the branch body { CODE-with-break-dropped }
                buf_puts(&out, &ol, &oc, " {\n");
                // copy code, dropping a trailing/standalone `break;`
                k = codeS;
                while (k < codeE) {
                  brk_drop = 0;
                  if ((k == codeS || !is_alnum(s[k-1])) && word_at(s, k, codeE, "break") >= 0) {
                    bl = word_at(s, k, codeE, "break");
                    bl = sk_ws(s, bl, codeE);
                    if (bl < codeE && s[bl] == ';') { k = bl + 1; brk_drop = 1; }
                  }
                  if (brk_drop == 0) { buf_append(&out, &ol, &oc, s + k, 1); k = k + 1; }
                }
                buf_puts(&out, &ol, &oc, "\n}");
                nbranch = nbranch + 1;
                j = codeE;
              }
            }
            else { j = j + 1; }
          }
          *changed = 1;
          prev = bodyE + 1; i = bodyE + 1;
          matched = 1;
        }
      }
    }
    if (matched == 0) { i = i + 1; }
  }
  buf_append(&out, &ol, &oc, s + prev, n - prev);
  *poutlen = ol;
  return out;
}
char *lower_switch_c(char *src, int *pn) {
  int changed; char *cur; int cl; int pass;
  cur = src; cl = *pn; pass = 0;
  while (pass < 64) {
    cur = lower_switch_once_c(cur, cl, &changed, &cl);
    if (!changed) { pass = 64; } else { pass = pass + 1; }
  }
  *pn = cl;
  return cur;
}

// --- PASS: goto -> while(1) dispatch loop ------------------------------------
// Per function: split the body at labels into segments; a `goto L` becomes
// `{ __st = <id(L)>; __jmp = 1; }`; each top-level statement in a segment is
// guarded `if (__jmp == 0) { STMT }` so a fired goto skips the segment's rest;
// the loop snapshots `__ent = __st` once per pass to select exactly one segment.
// Decls are peeled ahead of the loop (they'd be block-scoped inside a guard).
// (Top-level statement guarding only; a goto nested INSIDE a loop is out of
// scope — none in the battery; documented in DESIGN §M3.)
int has_goto(char *s, int lo, int hi) {
  int i;
  i = lo;
  while (i < hi) {
    if ((i == lo || !is_alnum(s[i-1])) && word_at(s, i, hi, "goto") >= 0) { return 1; }
    i = i + 1;
  }
  return 0;
}
// find the id (1-based) of a label name in the segment-label registry.
char **GLBL_NAME; int GLBL_N;
int glbl_id(char *s, int ns, int ne) {
  int i; int j; int m; int l;
  i = 0;
  while (i < GLBL_N) {
    l = slen(GLBL_NAME[i]);
    if (l == ne - ns) { m = 1; j = 0;
      while (j < l) { if (GLBL_NAME[i][j] != s[ns + j]) { m = 0; } j = j + 1; }
      if (m) { return i + 1; }
    }
    i = i + 1;
  }
  return 0;
}
// emit `text[lo..hi)` with `goto NAME ;` rewritten to `{ __st = id; __jmp = 1; }`.
int emit_goto_rewritten(char **pb, int *pl, int *pc, char *s, int lo, int hi) {
  int i; int p; int ns; int ne; int id; int gmatched;
  i = lo;
  while (i < hi) {
    gmatched = 0;
    if ((i == lo || !is_alnum(s[i-1])) && word_at(s, i, hi, "goto") >= 0) {
      p = sk_ws(s, i + 4, hi);
      ns = p; while (p < hi && is_alnum(s[p])) { p = p + 1; } ne = p;
      p = sk_ws(s, p, hi);
      if (p < hi && s[p] == ';') {
        id = glbl_id(s, ns, ne);
        buf_puts(pb, pl, pc, "{ __st = "); itoa10(id, NBUF); buf_puts(pb, pl, pc, NBUF);
        buf_puts(pb, pl, pc, "; __jmp = 1; }");
        i = p + 1; gmatched = 1;
      }
    }
    if (gmatched == 0) { buf_append(pb, pl, pc, s + i, 1); i = i + 1; }
  }
}
// guard each top-level statement of s[lo..hi) with `if (__jmp == 0) { STMT }`,
// rewriting gotos inside.  Statements split at depth-0 ';' / block ends.
int emit_guarded_segment(char **pb, int *pl, int *pc, char *s, int lo, int hi) {
  int p; int e;
  p = lo;
  while (p < hi) {
    p = sk_ws(s, p, hi);
    if (p < hi) {
      e = stmt_end(s, p, hi);
      if (e <= p) { e = p + 1; }
      buf_puts(pb, pl, pc, "if (__jmp == 0) { ");
      emit_goto_rewritten(pb, pl, pc, s, p, e);
      buf_puts(pb, pl, pc, " }\n    ");
      p = e;
    } else { p = hi; }
  }
}
char *lower_goto_body(char *inner, int ilen, int *pn) {
  char *out; int ol; int oc; char *decl; int dl; int dc;
  char *rest; int rl; int rc; int i; int p; int ns; int ne; int nseg;
  int *labpos; int *labstart; int nlab; int segS; int segE; int k;
  int depth; char qc; int ls; int q; int declend; int r; int z;
  // 1) find labels: an identifier followed by ':' at line/stmt start, depth 0.
  labpos = malloc((ilen + 16) * sizeof(int));
  labstart = malloc((ilen + 16) * sizeof(int));
  GLBL_NAME = malloc((ilen + 16) * sizeof(int)); GLBL_N = 0;
  nlab = 0; i = 0;
  { depth = 0;
    while (i < ilen) {
      if (inner[i] == '{' || inner[i] == '(' || inner[i] == '[') { depth = depth + 1; i = i + 1; }
      else if (inner[i] == '}' || inner[i] == ')' || inner[i] == ']') { depth = depth - 1; i = i + 1; }
      else if (inner[i] == '"' || inner[i] == 39) {
        qc = inner[i]; i = i + 1;
        while (i < ilen && inner[i] != qc) { if (inner[i]==92){i=i+1;} i = i + 1; }
        i = i + 1;
      }
      else if (depth == 0 && is_alpha(inner[i]) && (i == 0 || !is_alnum(inner[i-1]))) {
        // is this `NAME :` (a label, not `?:` or `a ? b : c` or `default:`)?
        ns = i; p = i; while (p < ilen && is_alnum(inner[p])) { p = p + 1; } ne = p;
        p = sk_ws(inner, p, ilen);
        // exclude control keywords + `case`/`default` (case/default already lowered)
        if (p < ilen && inner[p] == ':'
            && !(word_at(inner, ns, ilen, "default") >= 0 && ne - ns == 7)
            && !(word_at(inner, ns, ilen, "case") >= 0 && ne - ns == 4)) {
          // line-start of the label (back over leading ws on its line)
          { ls = ns; while (ls > 0 && (inner[ls-1] == ' ' || inner[ls-1] == 9)) { ls = ls - 1; }
            labstart[nlab] = ls; }
          labpos[nlab] = ns;
          GLBL_NAME[GLBL_N] = dupspan(inner, ns, ne - ns); GLBL_N = GLBL_N + 1;
          // advance past the ':'
          nlab = nlab + 1;
          i = p + 1;
        } else { i = ne; }
      }
      else { i = i + 1; }
    }
  }
  if (nlab == 0) { *pn = ilen; return inner; }
  // 2) peel top-level decls (`int|char ... ;` with no '=' call) into decl prologue.
  decl = malloc(256); decl[0] = 0; dl = 0; dc = 256;
  rest = malloc(ilen + 64); rest[0] = 0; rl = 0; rc = ilen + 64;
  {
    q = 0; declend = 0;
    while (q < ilen) {
      q = sk_ws(inner, q, ilen);
      if (word_at(inner, q, ilen, "int") >= 0 || word_at(inner, q, ilen, "char") >= 0) {
        r = q;
        while (r < ilen && inner[r] != ';' && inner[r] != '{' && inner[r] != '}'
               && inner[r] != '=') { r = r + 1; }
        if (r < ilen && inner[r] == ';') {
          buf_puts(&decl, &dl, &dc, "\n    ");
          buf_append(&decl, &dl, &dc, inner + q, (r + 1) - q);
          declend = r + 1; q = r + 1;
        } else { q = ilen; }
      } else { q = ilen; }
    }
    // rest = inner[declend..], and shift label positions by -declend
    buf_append(&rest, &rl, &rc, inner + declend, ilen - declend);
    { z = 0; while (z < nlab) { labpos[z] = labpos[z] - declend;
        labstart[z] = labstart[z] - declend; z = z + 1; } }
  }
  // 3) build the dispatch loop over `rest` (length rl).
  out = malloc(rl * 4 + dl + 512); out[0] = 0; ol = 0; oc = rl * 4 + dl + 512;
  buf_append(&out, &ol, &oc, decl, dl);
  buf_puts(&out, &ol, &oc, "\n    __st = 0; __gx = 0;\n    while (__gx == 0) {\n    __ent = __st;\n    ");
  nseg = nlab + 1;
  // segment 0: rest[0 .. labstart[0])
  k = 0;
  while (k < nseg) {
    if (k == 0) { segS = 0; } else {
      // code AFTER label (k-1)'s ':'
      p = labpos[k-1]; while (p < rl && rest[p] != ':') { p = p + 1; } segS = p + 1;
    }
    if (k < nlab) { segE = labstart[k]; } else { segE = rl; }
    buf_puts(&out, &ol, &oc, "if (__ent == "); itoa10(k, NBUF); buf_puts(&out, &ol, &oc, NBUF);
    buf_puts(&out, &ol, &oc, ") { __jmp = 0;\n    ");
    emit_guarded_segment(&out, &ol, &oc, rest, segS, segE);
    buf_puts(&out, &ol, &oc, "if (__jmp == 0) { __st = "); itoa10(k + 1, NBUF);
    buf_puts(&out, &ol, &oc, NBUF); buf_puts(&out, &ol, &oc, "; } }\n    ");
    k = k + 1;
  }
  buf_puts(&out, &ol, &oc, "if (__st >= "); itoa10(nseg, NBUF); buf_puts(&out, &ol, &oc, NBUF);
  buf_puts(&out, &ol, &oc, ") { __gx = 1; }\n    }\n");
  *pn = ol;
  return out;
}
char *lower_goto_c(char *src, int *pn) {
  int n; int *fs; int *fe; int cnt; char *out; int ol; int oc; int k;
  int bs; int be; int inner_lo; int inner_hi; int prev;
  char *low; int ll;
  n = *pn;
  fs = malloc((n+16)*sizeof(int)); fe = malloc((n+16)*sizeof(int));
  cnt = split_functions(src, n, fs, fe);
  if (cnt == 0) { return src; }
  out = malloc(n * 4 + 512); out[0] = 0; ol = 0; oc = n * 4 + 512;
  prev = 0; k = 0;
  while (k < cnt) {
    bs = fs[k]; be = fe[k];
    inner_lo = bs; while (inner_lo < be && src[inner_lo] != '{') { inner_lo = inner_lo + 1; }
    inner_hi = be - 1;
    if (has_goto(src, inner_lo, inner_hi)) {
      // emit up to and including '{', declare the 4 state ints, lower the body.
      buf_append(&out, &ol, &oc, src + prev, (inner_lo + 1) - prev);
      buf_puts(&out, &ol, &oc, "\n    int __st; int __ent; int __jmp; int __gx;");
      low = lower_goto_body(src + inner_lo + 1, inner_hi - (inner_lo + 1), &ll);
      buf_append(&out, &ol, &oc, low, ll);
      buf_append(&out, &ol, &oc, src + inner_hi, 1);
      prev = be;
    }
    k = k + 1;
  }
  buf_append(&out, &ol, &oc, src + prev, n - prev);
  *pn = ol;
  return out;
}

// --- PASS: local sized arrays -> pointer + malloc ---------------------------
//   int a[N];   ->   int *a; (and `a = malloc((N)*sizeof(int));` after decls)
//   char a[N];  ->   char *a; (+ `a = malloc((N)*sizeof(char));`)
// The malloc statements are injected right after the function's leading decl
// prologue (native ./c4's strict locals-at-top rule).  One function at a time.
char *lower_local_arrays_body(char *inner, int ilen, int *pn) {
  char *out; int olen; int ocap; char *setup; int slen2; int scap;
  int i; int prev; char typ; int ns; int ne; int dimS; int dimE; int semi;
  int declend; int j; int last; int handled;
  char *res; int rl; int rc;
  out = malloc(ilen + 64); out[0] = 0; olen = 0; ocap = ilen + 64;
  setup = malloc(256); setup[0] = 0; slen2 = 0; scap = 256;
  i = 0; prev = 0;
  while (i < ilen) {
    handled = 0;
    // match `int`|`char` at a word boundary, then NAME `[` DIM `]` `;`
    if ((i == 0 || !is_alnum(inner[i-1]))
        && (word_at(inner, i, ilen, "int") >= 0 || word_at(inner, i, ilen, "char") >= 0)) {
      if (word_at(inner, i, ilen, "int") >= 0) { typ = 'i'; j = i + 3; }
      else { typ = 'c'; j = i + 4; }
      j = sk_ws(inner, j, ilen);
      if (j < ilen && inner[j] == '*') { j = 0 - 1; }    // pointer decl: skip
      if (j >= 0 && j < ilen && is_alpha(inner[j])) {
        ns = j; while (j < ilen && is_alnum(inner[j])) { j = j + 1; } ne = j;
        j = sk_ws(inner, j, ilen);
        if (j < ilen && inner[j] == '[') {
          dimS = j + 1; dimE = match_brace(inner, j, ilen);
          j = sk_ws(inner, dimE + 1, ilen);
          if (j < ilen && inner[j] == ';') {
            semi = j;
            // emit gap before, then the pointer decl
            buf_append(&out, &olen, &ocap, inner + prev, i - prev);
            if (typ == 'i') { buf_puts(&out, &olen, &ocap, "int *"); }
            else { buf_puts(&out, &olen, &ocap, "char *"); }
            buf_append(&out, &olen, &ocap, inner + ns, ne - ns);
            buf_puts(&out, &olen, &ocap, ";");
            // queue the malloc into setup
            buf_puts(&setup, &slen2, &scap, "\n    ");
            buf_append(&setup, &slen2, &scap, inner + ns, ne - ns);
            buf_puts(&setup, &slen2, &scap, " = malloc((");
            buf_append(&setup, &slen2, &scap, inner + dimS, dimE - dimS);
            if (typ == 'i') { buf_puts(&setup, &slen2, &scap, ") * sizeof(int));"); }
            else { buf_puts(&setup, &slen2, &scap, ") * sizeof(char));"); }
            prev = semi + 1; i = semi + 1; handled = 1;
          }
        }
      }
    }
    if (!handled) { i = i + 1; }
  }
  buf_append(&out, &olen, &ocap, inner + prev, ilen - prev);
  if (slen2 == 0) { *pn = olen; return out; }
  // inject setup after the leading decl prologue (maximal run of `T v;` decls).
  declend = 0; last = 0; i = 0;
  while (i < olen) {
    i = sk_ws(out, i, olen);
    // a declaration statement: starts with int|char, has no control kw, ends ';'
    if (word_at(out, i, olen, "int") >= 0 || word_at(out, i, olen, "char") >= 0) {
      j = i;
      while (j < olen && out[j] != ';' && out[j] != '{' && out[j] != '}'
             && out[j] != '=') { j = j + 1; }
      if (j < olen && out[j] == ';') { last = j + 1; i = j + 1; }
      else { i = olen; }
    } else { i = olen; }
  }
  declend = last;
  {
    res = malloc(olen + slen2 + 16); res[0] = 0; rl = 0; rc = olen + slen2 + 16;
    buf_append(&res, &rl, &rc, out, declend);
    buf_append(&res, &rl, &rc, setup, slen2);
    buf_append(&res, &rl, &rc, out + declend, olen - declend);
    *pn = rl; return res;
  }
}
// drive lower_local_arrays over each function body in the whole source.
char *lower_local_arrays(char *src, int *pn) {
  int n; int *fs; int *fe; int cnt; char *out; int ol; int oc; int k;
  int bs; int be; int inner_lo; int inner_hi; int prev;
  char *low; int ll;
  n = *pn;
  fs = malloc((n+16)*sizeof(int)); fe = malloc((n+16)*sizeof(int));
  cnt = split_functions(src, n, fs, fe);
  if (cnt == 0) { return src; }
  out = malloc(n + 64); out[0] = 0; ol = 0; oc = n + 64;
  prev = 0; k = 0;
  while (k < cnt) {
    bs = fs[k]; be = fe[k];               // [bs,be) is `NAME(..){..}`
    // find the body's `{` .. `}`
    inner_lo = bs; while (inner_lo < be && src[inner_lo] != '{') { inner_lo = inner_lo + 1; }
    inner_hi = be - 1;                     // the closing '}'
    // emit everything up to and including the '{'
    buf_append(&out, &ol, &oc, src + prev, (inner_lo + 1) - prev);
    low = lower_local_arrays_body(src + inner_lo + 1, inner_hi - (inner_lo + 1), &ll);
    buf_append(&out, &ol, &oc, low, ll);
    buf_append(&out, &ol, &oc, src + inner_hi, 1);   // the '}'
    prev = be; k = k + 1;
  }
  buf_append(&out, &ol, &oc, src + prev, n - prev);
  *pn = ol;
  return out;
}

// ===========================================================================
// lower_c90  --  the general-C90 -> c4-subset emitter (returns a fresh buffer).
// Assumes pp_tokenize has populated P_* and the collectors have run.
// ===========================================================================
char *lower_c90(int *pn) {
  char *buf; int len; int cap; int i; int st; int nmtok; int endtok;
  int hd; int off; int ar; int id; int callend;
  int prevtok; int j; int chk; int prevstart; int m;
  int depth; int disp_done; int matched; int tk_ok;
  char *dsp; int dl2; int dc2; int shift; int q;
  int fend; int inner_lo; int inner_hi;
  buf = malloc(65536); buf[0] = 0; len = 0; cap = 65536;
  prevtok = 0 - 1; prevstart = 0; depth = 0; disp_done = 0;
  i = 0;
  while (i < P_NT && P_TK[i] != TK_EOF) {
    // maintain top-level brace depth so we can splice the fn-ptr dispatchers in
    // AHEAD of `main` (native ./c4 has no forward decls: a caller must follow its
    // callee).  When at depth 0 and about to emit the `main` function head, flush
    // the c4_call<N> dispatchers first (all their callees precede `main`).
    if (depth == 0 && !disp_done && t_is_id(i) && tok_eq(P_SRC, P_TS[i], P_TL[i], "main")
        && t_is_p(i + 1, "(")) {
      // rewind to the base-type token(s) just emitted for `int main` — the type
      // was already written; insert the dispatchers BEFORE that return type by
      // splicing at prevstart (start of the last-emitted default token = `int`).
      dsp = malloc(8192); dsp[0] = 0; dl2 = 0; dc2 = 8192;
      emit_dispatchers(&dsp, &dl2, &dc2);
      if (dl2 > 0) {
        // grow buffer, shift [prevstart..len) right by dl2, drop dsp in the hole
        q = 0; while (q < dl2) { buf_putc(&buf, &len, &cap, ' '); q = q + 1; }
        m = len - 1;
        while (m - dl2 >= prevstart) { buf[m] = buf[m - dl2]; m = m - 1; }
        shift = 0;
        while (shift < dl2) { buf[prevstart + shift] = dsp[shift]; shift = shift + 1; }
      }
      disp_done = 1;
    }
    matched = 0;
    // ---- drop a pure struct/union/typedef-struct type DEFINITION ----
    j = struct_def_end(i);
    if (matched == 0 && j > i) {
      // but keep a COMBINED value decl `struct T {..} v;` (rare) -- struct_def_end
      // already dropped to ';', which for that form loses `v`.  The battery uses
      // separate decl+def, so dropping is correct.  Skip the whole definition.
      // prevtok must point at the LAST DROPPED token (the trailing ';', index j-1)
      // -- NOT -1 -- so the next emit_gap measures whitespace from the END of the
      // dropped region.  Using -1 would make emit_gap copy from file offset 0,
      // re-emitting the dropped `struct{...}` text verbatim as "leading gap".
      i = j; prevtok = j - 1;
      matched = 1;
    }
    // ---- struct/union VALUE local decl -> int* + malloc ----
    if (matched == 0) { st = value_struct_decl(i, &nmtok, &endtok); }
    if (matched == 0 && st >= 0) {
      emit_gap(&buf, &len, &cap, prevtok, i);
      buf_puts(&buf, &len, &cap, "int *");
      emit_span(&buf, &len, &cap, nmtok);
      buf_puts(&buf, &len, &cap, "; ");
      emit_span(&buf, &len, &cap, nmtok);
      buf_puts(&buf, &len, &cap, " = malloc(");
      itoa10(ST_SIZE[st], NBUF); buf_puts(&buf, &len, &cap, NBUF);
      buf_puts(&buf, &len, &cap, " * sizeof(int))");
      prevtok = endtok; i = endtok;    // resume at ';'
      matched = 1;
    }
    // ---- struct/union POINTER type in a declarator:  (struct T|TYPEDEF) '*' NAME
    // -> replace the base type with `int`, leave `*NAME` verbatim.  Covers both a
    // pointer VARIABLE decl (`T *p;`) and a function PARAMETER (`int f(T *p)`).
    // `p` is already mapped to the struct in lw_collect_vars so `p->field` lowers.
    // (Value form `T v;` is handled above; here at least one '*' must follow.)
    if (matched == 0) {
      tk_ok = 0;
      if (t_is_kw(i, "struct") || t_is_kw(i, "union")) {
        if (t_is_id(i + 1) && st_find(dupspan(P_SRC, P_TS[i+1], P_TL[i+1])) >= 0
            && t_is_p(i + 2, "*")) { tk_ok = 1; j = i + 2; }
      } else if (t_is_id(i) && is_typedef_name(i)
                 && st_find(dupspan(P_SRC, P_TS[i], P_TL[i])) >= 0
                 && t_is_p(i + 1, "*")) { tk_ok = 1; j = i + 1; }
      if (tk_ok) {
        emit_gap(&buf, &len, &cap, prevtok, i);
        buf_puts(&buf, &len, &cap, "int");
        prevtok = j - 1; i = j;    // resume at the first '*'
        matched = 1;
      }
    }
    // ---- fn-pointer VARIABLE decl:  TYPE (*fp)(params) ;  -> int fp ; ----
    // Fire at the BASE-TYPE token so the leading `int`/typedef-name is CONSUMED
    // here (not left for the default path, which would yield `int int fp`).  The
    // base type is a single type keyword or a typedef-name (battery form).
    if (matched == 0
        && (t_is_kw(i, "int") || t_is_kw(i, "char") || t_is_kw(i, "void")
         || t_is_kw(i, "long") || t_is_kw(i, "short") || t_is_kw(i, "unsigned")
         || t_is_kw(i, "signed") || (t_is_id(i) && is_typedef_name(i)))
        && t_is_p(i + 1, "(") && t_is_p(i + 2, "*") && t_is_id(i + 3)
        && t_is_p(i + 4, ")") && t_is_p(i + 5, "(")) {
      emit_gap(&buf, &len, &cap, prevtok, i);
      buf_puts(&buf, &len, &cap, "int ");
      emit_span(&buf, &len, &cap, i + 3);       // the fn-ptr variable name
      j = t_match(i + 5);                        // end of the param list
      prevtok = j; i = j + 1;
      matched = 1;
    }
    // fallback: the `(*fp)(params)` pattern with no recognised base type here
    // (e.g. the type was already emitted upstream) -- emit just `int NAME`.
    if (matched == 0 && t_is_p(i, "(") && t_is_p(i + 1, "*") && t_is_id(i + 2) && t_is_p(i + 3, ")")
        && t_is_p(i + 4, "(")) {
      emit_gap(&buf, &len, &cap, prevtok, i);
      buf_puts(&buf, &len, &cap, "int ");
      emit_span(&buf, &len, &cap, i + 2);
      j = t_match(i + 4);
      prevtok = j; i = j + 1;
      matched = 1;
    }
    // ---- (int)( fexpr )  float->int cast  -> __fixsfsi( <lowered fexpr> ) ----
    // tokens: '(' 'int' ')' '(' ... ')'  where the inner () is a float expr.
    if (matched == 0 && t_is_p(i, "(") && t_is_kw(i + 1, "int") && t_is_p(i + 2, ")")
        && t_is_p(i + 3, "(")) {
      inner_lo = i + 4; j = t_match(i + 3); inner_hi = j;   // ( inner_lo .. j )
      if (f32_range_isfloat(inner_lo, inner_hi)) {
        emit_gap(&buf, &len, &cap, prevtok, i);
        buf_puts(&buf, &len, &cap, "__fixsfsi(");
        emit_f32(&buf, &len, &cap, inner_lo, inner_hi);
        buf_puts(&buf, &len, &cap, ")");
        LW_USE_FLOAT = 1;
        prevtok = j; i = j + 1;
        matched = 1;
      }
    }
    // ---- f32 scalar arithmetic:  <fatom> (+|-|*|/) <fatom> ...  -> __opsf3(...) ---
    // Fire only at the HEAD of a float expression (a float var / float literal
    // followed by an arith op) so the whole chain lowers as one nested call.
    if (matched == 0 && (is_float_var(i) || num_is_float(i))
        && (t_is_p(i + 1, "+") || t_is_p(i + 1, "-")
         || t_is_p(i + 1, "*") || t_is_p(i + 1, "/"))) {
      fend = f32_expr_end(i);
      if (fend > i + 1 && f32_range_isfloat(i, fend)) {
        emit_gap(&buf, &len, &cap, prevtok, i);
        emit_f32(&buf, &len, &cap, i, fend);
        LW_USE_FLOAT = 1;
        prevtok = fend - 1; i = fend;
        matched = 1;
      }
    }
    // ---- float literal ----
    if (matched == 0 && num_is_float(i)) {
      emit_gap(&buf, &len, &cap, prevtok, i);
      emit_flit(&buf, &len, &cap, i);
      prevtok = i; i = i + 1;
      matched = 1;
    }
    // ---- float/double type keyword -> int ----
    if (matched == 0 && (t_is_kw(i, "float") || t_is_kw(i, "double"))) {
      emit_gap(&buf, &len, &cap, prevtok, i);
      buf_puts(&buf, &len, &cap, "int");
      prevtok = i; i = i + 1;
      matched = 1;
    }
    // ---- (void) empty param list -> ()  (mirror transpile.py _TYPE_MAP rule
    // `\bvoid\b(?=\s*\))` -> "").  A `void` immediately inside a `( void )` is an
    // empty parameter list; native ./c4 rejects `void` as a param, so DROP the
    // `void` token, leaving `()`.  Guard: previous token is '(' and next is ')'
    // so this never touches a `void*` cast / `void` return type. ----
    if (matched == 0 && t_is_kw(i, "void")
        && prevtok >= 0 && t_is_p(prevtok, "(") && t_is_p(i + 1, ")")) {
      // emit NO gap and NO text: the '(' was already emitted, ')' comes next; the
      // `void` (and its surrounding spaces) vanish.  Advance prevtok to `void` so
      // the ')' 's leading gap is measured from AFTER `void` (drops inner spaces).
      prevtok = i; i = i + 1;
      matched = 1;
    }
    // ---- &FUNC (fn-ptr value) -> its FN_ID ----
    if (matched == 0 && t_is_p(i, "&") && t_is_id(i + 1)) {
      id = fn_id(dupspan(P_SRC, P_TS[i+1], P_TL[i+1]));
      if (id >= 0) {
        emit_gap(&buf, &len, &cap, prevtok, i);
        itoa10(id, NBUF); buf_puts(&buf, &len, &cap, NBUF);
        prevtok = i + 1; i = i + 2;
        matched = 1;
      }
    }
    // ---- &VALUE_STRUCT_VAR -> the block pointer itself ----
    // A value struct `T v;` lowered to `int *v; v = malloc(...)` — so `&v`
    // (address of the struct) IS just `v` (the block pointer).  Emitting `&v`
    // verbatim would pass a pointer-to-pointer (int**), breaking `v->f`/`v.f` in
    // the callee.  Drop the '&'; emit the variable.
    if (matched == 0 && t_is_p(i, "&") && t_is_id(i + 1)
        && var_isval(dupspan(P_SRC, P_TS[i+1], P_TL[i+1]))) {
      emit_gap(&buf, &len, &cap, prevtok, i);
      emit_span(&buf, &len, &cap, i + 1);
      prevtok = i + 1; i = i + 2;
      matched = 1;
    }
    // ---- bare FUNC used as a VALUE (assignment RHS `fp = inc;`) -> FN_ID ----
    // Recognise `= NAME ;` / `= NAME ,` where NAME is a registered fn target.
    if (matched == 0 && t_is_id(i)) {
      id = fn_id(dupspan(P_SRC, P_TS[i], P_TL[i]));
      chk = (prevtok >= 0 && t_is_p(prevtok, "="));
      if (id >= 0 && chk && !t_is_p(i + 1, "(")) {
        emit_gap(&buf, &len, &cap, prevtok, i);
        itoa10(id, NBUF); buf_puts(&buf, &len, &cap, NBUF);
        prevtok = i; i = i + 1;
        matched = 1;
      }
    }
    // ---- indirect call through a fn-pointer variable: fp ( args )  ----
    if (matched == 0 && t_is_id(i) && t_is_p(i + 1, "(")) {
      ar = fpv_arity(dupspan(P_SRC, P_TS[i], P_TL[i]));
      if (ar >= 0) {
        callend = t_match(i + 1);
        emit_gap(&buf, &len, &cap, prevtok, i);
        buf_puts(&buf, &len, &cap, "c4_call");
        itoa10(ar, NBUF); buf_puts(&buf, &len, &cap, NBUF);
        buf_puts(&buf, &len, &cap, "(");
        emit_span(&buf, &len, &cap, i);           // the id-holding variable
        if (ar == 0) { LW_USE_CALL0 = 1; }
        else if (ar == 1) { LW_USE_CALL1 = 1; }
        else if (ar == 2) { LW_USE_CALL2 = 1; }
        else if (ar == 3) { LW_USE_CALL3 = 1; }
        if (callend > i + 2) { buf_puts(&buf, &len, &cap, ", "); }
        // emit the argument tokens verbatim (between '(' and ')')
        j = i + 2;
        while (j < callend) { emit_gap(&buf, &len, &cap, j - 1, j);
          emit_span(&buf, &len, &cap, j); j = j + 1; }
        buf_puts(&buf, &len, &cap, ")");
        prevtok = callend; i = callend + 1;
        matched = 1;
      }
    }
    // ---- member / arrow field access:  HEAD ('.'|'->') FIELD  ----
    // (HEAD is a struct value/pointer VARIABLE; chained access folds left.)
    if (matched == 0 && (t_is_p(i, ".") || t_is_p(i, "->")) && t_is_id(i + 1) && prevtok >= 0) {
      // find the struct type of the head variable (the token just emitted)
      hd = prevtok;
      st = 0 - 1;
      if (t_is_id(hd)) { st = var_struct(dupspan(P_SRC, P_TS[hd], P_TL[hd])); }
      if (st >= 0) {
        off = st_field_off(st, dupspan(P_SRC, P_TS[i+1], P_TL[i+1]));
        if (off >= 0) {
          // A plain `char` member (esp. a union byte view) reads back as a byte;
          // model char storage by masking a READ with & 255.  Only mask when the
          // access is an RVALUE — i.e. NOT the target of an assignment `x.c = ...`
          // (masking an lvalue is illegal + would corrupt the store).
          chk = st_field_ischar(st, dupspan(P_SRC, P_TS[i+1], P_TL[i+1]));
          // lvalue context: next token is an assignment op (= += -= *= /= %= &= |= ^=
          // <<= >>=) or a ++/-- (address-taking) — then do NOT mask.
          j = (t_is_p(i + 2, "=") || t_is_p(i + 2, "+=") || t_is_p(i + 2, "-=")
            || t_is_p(i + 2, "*=") || t_is_p(i + 2, "/=") || t_is_p(i + 2, "%=")
            || t_is_p(i + 2, "&=") || t_is_p(i + 2, "|=") || t_is_p(i + 2, "^=")
            || t_is_p(i + 2, "<<=") || t_is_p(i + 2, ">>=")
            || t_is_p(i + 2, "++") || t_is_p(i + 2, "--"));
          if (chk && !j) {
            // wrap the WHOLE lowered access `HEAD[off] & 255` in parens so it binds
            // as one operand.  The head was already emitted at prevstart, so splice
            // a '(' in there (shift the tail right by one) then append the rest.
            buf_putc(&buf, &len, &cap, ' ');      // grow by 1 (value overwritten)
            m = len - 1;
            while (m > prevstart) { buf[m] = buf[m - 1]; m = m - 1; }
            buf[prevstart] = '(';
          }
          buf_puts(&buf, &len, &cap, "[");
          itoa10(off, NBUF); buf_puts(&buf, &len, &cap, NBUF);
          buf_puts(&buf, &len, &cap, "]");
          if (chk && !j) { buf_puts(&buf, &len, &cap, " & 255)"); }
          prevtok = i + 1; i = i + 2;
          matched = 1;
        }
      }
    }
    // ---- default: copy the token (with its leading gap) verbatim ----
    if (matched == 0) {
      emit_gap(&buf, &len, &cap, prevtok, i);
      prevstart = len;                 // buffer offset where THIS token's text begins
      emit_span(&buf, &len, &cap, i);
      if (t_is_p(i, "{")) { depth = depth + 1; }
      else if (t_is_p(i, "}")) { depth = depth - 1; }
      prevtok = i; i = i + 1;
    }
  }
  // no `main` in this unit (or a header-only fragment): dispatchers were never
  // spliced ahead of a caller — append them at the END (all callees precede).
  if (!disp_done) { emit_dispatchers(&buf, &len, &cap); }
  buf_putc(&buf, &len, &cap, '\n');
  *pn = len;
  return buf;
}

// emit the float f32_lit runtime-fold helper (needs sf_atof + __truncdfsf2 from
// the softfloat runtime, which the caller concatenates ahead per lowering.md 6).
int emit_float_prologue(char **pb, int *pl, int *pc) {
  if (!LW_USE_FLOAT) { return 0; }
  buf_puts(pb, pl, pc,
    "// float literals folded at runtime (softfloat runtime concatenated ahead)\n"
    "int f32_lit(char *s)\n{\n  int *t; int r;\n  t = malloc(16);\n"
    "  sf_atof(s, t);\n  r = __truncdfsf2(t[0], t[1]);\n  return r;\n}\n");
  return 0;
}

// ===========================================================================
// transpile_c90  --  the general-C90 driver (DESIGN M3).  Tokenizes the (comment
// /preproc-stripped) source, builds the struct/var/fnptr/float tables from the
// token stream + the parser's typedef-name set, then emits the lowered body
// plus the fn-ptr dispatchers + float prologue.  Returns a fresh buffer.
// ===========================================================================
char *transpile_c90(char *src, int n, int *pn) {
  char *body; int bl; char *out; int ol; int oc; int i; int j; int depth;
  // seed typedef-names + tokenize via the parser's pp_tokenize (drops comments/#)
  TYPEDEF_CAP = 4096; TYPEDEF_N = 0; TYPEDEF_NAMES = malloc(TYPEDEF_CAP * sizeof(int));
  P_STAT = malloc(64 * sizeof(int));
  P_ERR = 0; P_ERRTOK = 0 - 1;
  pp_tokenize(src, n);
  // register typedef-names FIRST (so field/var scans see `Range`, etc.) by a
  // quick pass over `typedef ... NAME ;` — struct typedefs + simple aliases.
  {
    i = 0;
    while (i < P_NT) {
      if (t_is_kw(i, "typedef")) {
        // find the declared name = the last identifier before the ';' at depth 0
        j = i + 1; depth = 0;
        while (j < P_NT && !(depth == 0 && t_is_p(j, ";"))) {
          if (t_is_p(j, "{") || t_is_p(j, "(") || t_is_p(j, "[")) { depth = depth + 1; }
          else if (t_is_p(j, "}") || t_is_p(j, ")") || t_is_p(j, "]")) { depth = depth - 1; }
          j = j + 1;
        }
        // the name token is the identifier immediately before ';'
        if (j - 1 > i && t_is_id(j - 1)) { add_typedef_name(j - 1); }
        i = j;
      } else { i = i + 1; }
    }
  }
  lw_setup();
  lw_collect_structs();
  lw_collect_vars();
  lw_collect_fnptrs();
  lw_collect_floats();
  body = lower_c90(&bl);
  // assemble: [float prologue] + body.  The fn-ptr dispatchers are spliced INSIDE
  // body by lower_c90 (ahead of `main`, after all callees) so native ./c4's
  // no-forward-decl rule is satisfied; if there was no `main`, lower_c90 appended
  // them at the end instead.
  oc = bl + 4096; out = malloc(oc); out[0] = 0; ol = 0;
  emit_float_prologue(&out, &ol, &oc);
  buf_append(&out, &ol, &oc, body, bl);
  *pn = ol;
  return out;
}

int main(int argc, char **argv) {
  char *src; int n;
  char *init_bodies; int ib_len; int ib_cap;
  char *driver; int dl; int dc;
  char *calls; int cal; int cac;
  int *fs; int *fe; int cnt; int first;
  char *prefix; int plen; char *bodytail; int btlen;
  char *combined; int cl; int cc;

  if (argc < 2) {
    printf("usage: transpile INPUT.c   |   transpile --parse-check INPUT.c\n");
    return 2;
  }
  setup_tables();

  // --parse-check MODE: run the recursive-descent C90 parser + print coverage.
  // Leaves the byte-identical transpile pipeline (below) completely untouched.
  if (tok_eq(argv[1], 0, slen(argv[1]), "--parse-check")) {
    if (argc < 3) { printf("usage: transpile --parse-check INPUT.c\n"); return 2; }
    src = read_file(argv[2], &n);
    if (n < 0) { printf("cannot open %s\n", argv[2]); return 1; }
    parse_report(src, n);
    return 0;
  }

  // --lower MODE (DESIGN M3): general/idiomatic C90 -> c4-subset via the parsed
  // AST/token stream (struct member/arrow, union, value-struct, fn-pointer, and
  // float lowering).  Separate from the M1 byte-identical Doom-leaf pipeline so
  // that path (and its gate) is untouched.
  if (tok_eq(argv[1], 0, slen(argv[1]), "--lower")) {
    if (argc < 3) { printf("usage: transpile --lower INPUT.c\n"); return 2; }
    src = read_file(argv[2], &n);
    if (n < 0) { printf("cannot open %s\n", argv[2]); return 1; }
    // run the M1 comment/preproc strips first (comment removal + #-line drop),
    // then the AST-driven general lowering.
    src = strip_comments(src, &n);
    src = inline_defines(src, &n);
    src = strip_if_zero_blocks(src, &n);
    src = drop_preprocessor(src, &n);
    // M2 control-flow / storage forms (textual, in-subset) -> c4-runnable shape
    src = lower_for_loops_c(src, &n);
    src = lower_do_while_c(src, &n);
    src = lower_switch_c(src, &n);
    src = lower_goto_c(src, &n);
    src = lower_local_arrays(src, &n);
    src = transpile_c90(src, n, &n);
    emit(src, n);
    return 0;
  }

  src = read_file(argv[1], &n);
  if (n < 0) {
    printf("cannot open %s\n", argv[1]);
    return 1;
  }

  src = strip_comments(src, &n);
  src = inline_defines(src, &n);
  src = strip_if_zero_blocks(src, &n);
  src = drop_preprocessor(src, &n);
  src = collapse_multiword_types(src, &n);
  src = lower_fixed_point(src, &n);
  src = struct_reassemble(src, &n);
  src = lower_types(src, &n);
  src = drop_externs(src, &n);

  // global lowering on the PREFIX only
  fs = malloc((n+16)*sizeof(int)); fe = malloc((n+16)*sizeof(int));
  cnt = split_functions(src, n, fs, fe);
  if (cnt > 0) { first = fs[0]; } else { first = n; }
  prefix = malloc(first + 1); scopy(prefix, src, first); prefix[first] = 0; plen = first;
  btlen = n - first;
  bodytail = malloc(btlen + 1); scopy(bodytail, src + first, btlen); bodytail[btlen] = 0;

  init_bodies = malloc(64); init_bodies[0] = 0; ib_len = 0; ib_cap = 64;
  driver = malloc(64); driver[0] = 0; dl = 0; dc = 64;
  calls = malloc(64); calls[0] = 0; cal = 0; cac = 64;

  prefix = lower_globals(prefix, &plen, &init_bodies, &ib_len, &ib_cap,
                         &driver, &dl, &dc, &calls, &cal, &cac);
  // driver: deferred scalar assigns THEN init calls
  buf_append(&driver, &dl, &dc, calls, cal);

  // reassemble prefix + bodytail, then emit_static_init
  cc = plen + btlen + 64; combined = malloc(cc); cl = 0; combined[0] = 0;
  buf_append(&combined, &cl, &cc, prefix, plen);
  buf_putc(&combined, &cl, &cc, '\n');
  buf_append(&combined, &cl, &cc, bodytail, btlen);
  buf_putc(&combined, &cl, &cc, '\n');
  if (ib_len > 0) {
    buf_puts(&combined, &cl, &cc, "\n\n// --- generated static initializers ---\n");
    buf_append(&combined, &cl, &cc, init_bodies, ib_len);
  }
  buf_puts(&combined, &cl, &cc, "\nint c4_static_init()\n{\n");
  if (dl > 0 && driver[dl-1] == '\n') { dl = dl - 1; driver[dl] = 0; }
  buf_append(&combined, &cl, &cc, driver, dl);
  buf_puts(&combined, &cl, &cc, "\n}\n");
  src = combined; n = cl;

  // hoist local decls to each function's prologue (native ./c4: locals-at-top)
  src = hoist_all_functions(src, &n);

  src = reorder_functions(src, &n);

  // LATE: strip every /* ... */ (native ./c4 has no block comments), THEN
  // collapse blank runs + strip + trailing '\n' (matches transpile.py order).
  src = strip_block_comments(src, &n);
  src = finalize(src, &n);

  emit(src, n);
  return 0;
}
