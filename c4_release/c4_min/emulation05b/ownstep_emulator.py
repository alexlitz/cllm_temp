"""Emulation kind A for llmvm-qwen2.5-0.5b, mechanism form ("own step function").

A c4 program that, given a token context of the 0.5B (prompt + emitted frames), computes the
0.5B's NEXT TOKENS the way the network's mechanisms do, over TOKENS -- not over VM state:

  * frame clock     : the next token's frame offset is (context length - seed start) mod 35, the
                      distance-35 structure the network reads with RoPE (previous frame = the 35
                      tokens before the current frame);
  * instruction fetch: a scan over the prompt's instruction rows [MIN, idx_lo, idx_hi, OP,
                      imm0..3] scoring exact index match against the previous frame's PC bytes and
                      taking the arg-max (the fetch CAM: one exact-match key per row);
  * memory read      : per byte address, a scan over every emitted frame whose marker token is MST,
                      exact address-range match (store width 1 for SC, 4 otherwise -- the width
                      comes from the opcode fetched through THAT frame's predecessor's PC, as the
                      network does), latest match wins (the recency term), no match -> 0 (the
                      zero sink);
  * datapath         : the opcode's next PC/AX/SP/BP, STK = word read at the new SP, the MEM row,
                      then serialisation into the 35 frame tokens; after a HALT frame, T_HALT.

The program's output is the continuation of its own context (it feeds its emitted tokens back),
so running it from the prompt alone reproduces the 0.5B's emitted stream.  Token storage: 3
tokens per word, base 512 (token id - VBASE < 512); that is a storage format only -- every read
goes through tok(i).

NOT the float forward: the literal Qwen2 forward on the sparse weights does not fit the machine
(see EMULATION_05B.md, kind A); this is the designed-mechanism form, the same level as the fp64
own-forward emulator (CAM score/arg-max + sink, one-hot commit), at the 0.5B's token interface.
"""
from __future__ import annotations

CTX_BASE = 0x00100000          # packed token context (word array)
VBASE = 100_000


def pack_tokens(toks):
    """token ids -> packed words (3 per word, base 512), as the program stores them."""
    words = []
    for i, t in enumerate(toks):
        o = t - VBASE
        assert 0 <= o < 512
        if i % 3 == 0:
            words.append(0)
        words[-1] += o * (1, 512, 262144)[i % 3]
    return words


def unpack_tokens(words, n):
    out = []
    for i in range(n):
        w = words[i // 3]
        out.append(VBASE + (w // (1, 512, 262144)[i % 3]) % 512)
    return out


# The c4 subset used: int locals, int* to fixed addresses, while/if, functions, + - * / %, cmp.
_C_BODY = r"""
int tok(int *c, int i) {
    int w; int d;
    w = c[i / 3]; d = i % 3;
    if (d == 1) { w = w / 512; }
    if (d == 2) { w = w / 262144; }
    return w % 512;
}
int put(int *c, int i, int t) {
    int d; int m;
    d = i % 3; m = 1;
    if (d == 1) { m = 512; }
    if (d == 2) { m = 262144; }
    c[i / 3] = c[i / 3] + t * m;
    return 0;
}
int word(int *c, int s) {
    return tok(c, s) + 256 * tok(c, s + 1) + 65536 * tok(c, s + 2) + 16777216 * tok(c, s + 3);
}
int putword(int *c, int s, int v) {
    int j;
    j = 0;
    while (j < 4) { put(c, s + j, v % 256); v = (v - v % 256) / 256; j = j + 1; }
    return 0;
}
int fetch_row(int *c, int nrows, int pc) {
    int r; int p; int best; int score;
    r = 0; best = 0 - 1;
    while (r < nrows) {
        p = 1 + 8 * r;
        score = 0;
        if (tok(c, p) == 265) { if (tok(c, p + 1) == pc % 256) {
            if (tok(c, p + 2) == (pc / 256) % 256) { score = 1; } } }
        if (score == 1) { best = p; }
        r = r + 1;
    }
    return best;
}
int rd_byte(int *c, int *ops, int fs, int nfr, int b) {
    int k; int f; int a; int w; int found; int v;
    k = nfr - 1; found = 0; v = 0;
    while (k >= 1) {
        if (found == 0) {
            f = fs + 35 * k;
            if (tok(c, f + 25) == 263) {
                a = word(c, f + 26);
                w = 4;
                if (ops[k] == 12) { w = 1; }
                if (b - a >= 0) { if (b - a < w) { found = 1; v = tok(c, f + 30 + (b - a)); } }
            }
        }
        k = k - 1;
    }
    return v;
}
int rd_word(int *c, int *ops, int fs, int nfr, int a) {
    return rd_byte(c, ops, fs, nfr, a) + 256 * rd_byte(c, ops, fs, nfr, a + 1)
         + 65536 * rd_byte(c, ops, fs, nfr, a + 2) + 16777216 * rd_byte(c, ops, fs, nfr, a + 3);
}
int stk_byte(int *c, int *ops, int fs, int nfr, int b, int st, int ma, int mv, int w) {
    int d;
    d = b - ma;
    if (st == 1) { if (d >= 0) { if (d < w) {
        if (d == 1) { mv = mv / 256; }
        if (d == 2) { mv = mv / 65536; }
        if (d == 3) { mv = mv / 16777216; }
        return mv % 256; } } }
    return rd_byte(c, ops, fs, nfr, b);
}
int step(int *c, int *ops, int nrows, int fs, int nfr, int n) {
    int f; int pc; int ax; int sp; int bp; int p; int op; int imm; int st; int ma; int mv; int t; int r; int j; int w; int sk;
    f = fs + 35 * (nfr - 1);
    if (ops[nfr - 1] == 38) { put(c, n, 307); return n + 1; }
    pc = word(c, f + 1); ax = word(c, f + 6); sp = word(c, f + 11); bp = word(c, f + 16);
    p = fetch_row(c, nrows, pc);
    op = tok(c, p + 3) - 266; imm = word(c, p + 4);
    pc = pc + 1; st = 0; ma = 0; mv = 0;
    if (op == 1) { ax = imm; }
    else { if (op == 0) { ax = bp + 4 * imm; }
    else { if (op == 13) { sp = sp - 4; st = 1; ma = sp; mv = ax; }
    else { if (op == 9) { ax = rd_word(c, ops, fs, nfr, ax); }
    else { if (op == 11) { ma = rd_word(c, ops, fs, nfr, sp); sp = sp + 4; st = 1; mv = ax; }
    else { if (op == 2) { pc = imm; }
    else { if (op == 4) { if (ax == 0) { pc = imm; } }
    else { if (op == 5) { if (ax != 0) { pc = imm; } }
    else { if (op == 3) { sp = sp - 4; st = 1; ma = sp; mv = pc; pc = imm; }
    else { if (op == 6) { sp = sp - 4; st = 1; ma = sp; mv = bp; bp = sp; sp = sp - 4 * imm; }
    else { if (op == 7) { sp = sp + 4 * imm; }
    else { if (op == 8) { sp = bp; bp = rd_word(c, ops, fs, nfr, sp);
                          pc = rd_word(c, ops, fs, nfr, sp + 4); sp = sp + 8; }
    else { if (op >= 14) { if (op <= 29) {
        t = rd_word(c, ops, fs, nfr, sp); sp = sp + 4;
        if (op == 14) { ax = t | ax; }
        if (op == 15) { ax = t ^ ax; }
        if (op == 16) { ax = t & ax; }
        if (op == 23) { ax = t << ax; }
        if (op == 24) { ax = t >> ax; }
        if (op == 25) { ax = t + ax; }
        if (op == 26) { ax = t - ax; }
        if (op == 27) { ax = t * ax; }
        if (op == 28) { if (ax == 0) { ax = 0; } else { ax = t / ax; } }
        if (op == 29) { if (ax == 0) { ax = 0; } else { ax = t % ax; } }
        if (op >= 17) { if (op <= 22) { r = 0;
            if (op == 17) { if (t == ax) { r = 1; } }
            if (op == 18) { if (t != ax) { r = 1; } }
            if (op == 19) { if (t < ax) { r = 1; } }
            if (op == 20) { if (t > ax) { r = 1; } }
            if (op == 21) { if (t <= ax) { r = 1; } }
            if (op == 22) { if (t >= ax) { r = 1; } }
            ax = r; } }
    } } } } } } } } } } } } } }
    put(c, n, 258); putword(c, n + 1, pc);
    put(c, n + 5, 259); putword(c, n + 6, ax);
    put(c, n + 10, 260); putword(c, n + 11, sp);
    put(c, n + 15, 261); putword(c, n + 16, bp);
    ops[nfr] = op;
    w = 4;
    if (op == 12) { w = 1; }
    sk = 0; j = 3;
    while (j >= 0) { sk = sk * 256 + stk_byte(c, ops, fs, nfr, sp + j, st, ma, mv, w); j = j - 1; }
    put(c, n + 20, 262); putword(c, n + 21, sk);
    if (st == 1) { put(c, n + 25, 263); } else { put(c, n + 25, 264); }
    putword(c, n + 26, ma); putword(c, n + 30, mv);
    put(c, n + 34, 257);
    return n + 35;
}
"""


OPS_BASE = 0x00180000          # op of each emitted frame (fetched through its predecessor's PC)


def emulator_source(prompt_ids, n_instructions, max_frames, ctx_base=CTX_BASE, ops_base=OPS_BASE):
    """C source: loads the prompt (packed), then emits frames until HALT or max_frames.
    Returns the number of tokens in its final context (exit code)."""
    words = pack_tokens(prompt_ids)
    load = '\n'.join(f'    c[{i}] = {w};' for i, w in enumerate(words) if w)
    fs = len(prompt_ids) - 35                     # seed frame start
    return _C_BODY + f"""
int main() {{
    int *c; int *ops; int n; int nfr; int k;
    c = {ctx_base}; ops = {ops_base}; ops[0] = 0 - 1;
{load}
    n = {len(prompt_ids)}; nfr = 1; k = 0;
    while (k < {max_frames}) {{
        n = step(c, ops, {n_instructions}, {fs}, nfr, n);
        if (tok(c, n - 1) == 307) {{ k = {max_frames}; }}
        nfr = nfr + 1; k = k + 1;
    }}
    return n;
}}
"""
