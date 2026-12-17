/* refvm.c -- streaming C port of validate_autonomous_corpus88.reference (the frame ABI's
 * reference VM: word memory at byte addresses, unsigned DIV/MOD, signed compares, arithmetic
 * SHR, SP = BP = 0x10000) + codec.frame_tokens.  *[draft -- AI-written, pending review]*
 * Gated against the Python reference (refvm_check in s3_run.py).
 *
 *   refvm CODE.bin MAXSTEPS MODE [args]
 *   CODE.bin: int32 n, then n x (int32 op, int32 imm)
 *   MODE count            -> prints "steps S status exit X"
 *   MODE tokens SKIP      -> writes the frame tokens (uint16 local ids) of steps >= SKIP to stdout
 *   MODE mem ADDR N       -> after the run prints the N words at ADDR, ADDR+4, ...
 *   MODE hash EVERY       -> prints fnv64 of the token stream every EVERY steps
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

enum { LEA = 0, IMM, JMP, JSR, BZ, BNZ, ENT, ADJ, LEV, LI, LC, SI, SC, PSH, OR, XOR, AND, EQ, NE, LT,
       GT, LE, GE, SHL, SHR, ADD, SUB, MUL, DIV, MOD, HALT = 38, NOP = 39 };

static uint32_t *hk, *hv; static uint8_t *hu; static uint64_t hmask, hn;
static void hinit(int bits) { uint64_t n = 1ull << bits; hk = calloc(n, 4); hv = calloc(n, 4); hu = calloc(n, 1); hmask = n - 1; hn = 0; }
static void hgrow(void);
static uint32_t rd(uint32_t a) {
    uint64_t i = (a * 2654435761u) & hmask;
    while (hu[i]) { if (hk[i] == a) return hv[i]; i = (i + 1) & hmask; }
    return 0;
}
static void wr(uint32_t a, uint32_t v) {
    uint64_t i = (a * 2654435761u) & hmask;
    while (hu[i]) { if (hk[i] == a) { hv[i] = v; return; } i = (i + 1) & hmask; }
    hu[i] = 1; hk[i] = a; hv[i] = v; hn++;
    if (hn * 2 > hmask) hgrow();
}
static void hgrow(void) {
    uint32_t *ok = hk, *ov = hv; uint8_t *ou = hu; uint64_t on = hmask + 1, i;
    int bits = 0; while ((1ull << bits) < on * 2) bits++;
    hinit(bits);
    for (i = 0; i < on; i++) if (ou[i]) wr(ok[i], ov[i]);
    free(ok); free(ov); free(ou);
}

int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "rb");
    int32_t n; if (fread(&n, 4, 1, f) != 1) return 2;
    int32_t *code = malloc(8 * (size_t)n);
    if (fread(code, 8, n, f) != (size_t)n) return 2;
    fclose(f);
    long long maxs = atoll(argv[2]);
    const char *mode = argv[3];
    long long skip = 0, every = 0;
    int tokens = !strcmp(mode, "tokens"), hashm = !strcmp(mode, "hash"), prof = !strcmp(mode, "prof");
    long long *pcount = prof ? calloc(n, 8) : 0;
    if (tokens) skip = atoll(argv[4]);
    if (hashm) every = atoll(argv[4]);
    hinit(20);
    uint32_t pc = 0, ax = 0, sp = 0x10000, bp = 0x10000;
    long long step;
    const char *status = "reference_timeout";
    uint16_t buf[35];
    uint64_t fnv = 1469598103934665603ull;
    for (step = 0; step < maxs; step++) {
        if (pc >= (uint32_t)n) { status = "pc_out_of_range"; break; }
        if (prof) pcount[pc]++;
        int op = code[2 * pc]; uint32_t imm = (uint32_t)code[2 * pc + 1];
        uint32_t old = pc; int mst = 0; uint32_t ma = 0, mv = 0;
        pc++;
        switch (op) {
        case IMM: ax = imm; break;
        case LEA: ax = bp + 4 * imm; break;
        case PSH: sp -= 4; wr(sp, ax); mst = 1; ma = sp; mv = ax; break;
        case LI: ax = rd(ax); break;
        case SI: { uint32_t a = rd(sp); sp += 4; wr(a, ax); mst = 1; ma = a; mv = ax; } break;
        case JMP: pc = imm; break;
        case BZ: if (ax == 0) pc = imm; break;
        case BNZ: if (ax != 0) pc = imm; break;
        case JSR: sp -= 4; wr(sp, old + 1); mst = 1; ma = sp; mv = old + 1; pc = imm; break;
        case ENT: sp -= 4; wr(sp, bp); mst = 1; ma = sp; mv = bp; bp = sp; sp -= 4 * imm; break;
        case ADJ: sp += 4 * imm; break;
        case LEV: sp = bp; bp = rd(sp); pc = rd(sp + 4); sp += 8; break;
        case NOP: case HALT: break;
        default: {
            uint32_t l = rd(sp), r = ax; sp += 4;
            int32_t sl = (int32_t)l, sr = (int32_t)r;
            switch (op) {
            case ADD: ax = l + r; break; case SUB: ax = l - r; break; case MUL: ax = l * r; break;
            case DIV: ax = r ? l / r : 0; break; case MOD: ax = r ? l % r : 0; break;
            case OR: ax = l | r; break; case AND: ax = l & r; break; case XOR: ax = l ^ r; break;
            case SHL: ax = r < 32 ? l << r : 0; break;
            case SHR: ax = (uint32_t)(sl >> (r < 32 ? r : 31)); break;
            case EQ: ax = l == r; break; case NE: ax = l != r; break;
            case LT: ax = sl < sr; break; case GT: ax = sl > sr; break;
            case LE: ax = sl <= sr; break; case GE: ax = sl >= sr; break;
            default: printf("unsupported op %d at %u\n", op, old); return 3;
            }
        }
        }
        if (tokens || hashm) {
            uint32_t vals[5] = {pc, ax, sp, bp, rd(sp)};
            int k = 0, r, j;
            for (r = 0; r < 5; r++) { buf[k++] = 258 + r; for (j = 0; j < 4; j++) buf[k++] = (vals[r] >> (8 * j)) & 255; }
            buf[k++] = mst ? 263 : 264;
            for (j = 0; j < 4; j++) buf[k++] = mst ? (ma >> (8 * j)) & 255 : 0;
            for (j = 0; j < 4; j++) buf[k++] = mst ? (mv >> (8 * j)) & 255 : 0;
            buf[k++] = 257;
            if (tokens && step >= skip) fwrite(buf, 2, 35, stdout);
            if (hashm) {
                for (j = 0; j < 35; j++) { fnv ^= buf[j]; fnv *= 1099511628211ull; }
                if ((step + 1) % every == 0) printf("H %lld %016llx\n", step + 1, (unsigned long long)fnv);
            }
        }
        if (op == HALT) { status = "halted"; step++; break; }
    }
    if (tokens) { if (!strcmp(status, "halted")) { buf[0] = 307; fwrite(buf, 2, 1, stdout); } fflush(stdout); return 0; }
    if (prof) { FILE *pf = fopen(argv[4], "wb"); fwrite(pcount, 8, n, pf); fclose(pf); }
    if (hashm) { printf("H %lld %016llx\n", step, (unsigned long long)fnv); }
    printf("steps %lld status %s exit %u\n", step, status, ax);
    if (!strcmp(mode, "mem")) {
        uint32_t a = (uint32_t)atoll(argv[4]); long long k, N = atoll(argv[5]);
        printf("M");
        for (k = 0; k < N; k++) printf(" %d", (int32_t)rd(a + 4 * k));
        printf("\n");
    }
    return 0;
}
