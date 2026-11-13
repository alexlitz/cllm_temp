/* oracle_vdp_driver.c -- W-D D2: the INDEPENDENT gcc oracle for the DRAWPATCH
 * render-macro equivalence proof.
 *
 * Runs the VERBATIM V_DrawPatch (extracted structurally from c4_doom@
 * 1c1dfd4:id_port/doom_run.c by extract_stack.py -- NOT hand-copied) compiled
 * natively with `gcc -m32 -fwrapv` over a streamed case battery, and reports
 * per-case region hashes of the memory image so the Python subject (the native
 * macro op) can be compared byte-for-byte without shipping 16 MB per case.
 *
 * The subject under test is c4_min/doom_drawpatch.py::draw_patch (pinned
 * e33d3023).  This driver shares NO code with it.
 *
 * Protocol (binary, little-endian, on stdin/stdout):
 *   u32 n_cases
 *   per case: i32 x, y, scrn; u8 sentinel; i32 box_init[4]; u32 blob_len;
 *             u8 blob[blob_len]
 *   per case out: i32 ret; u64 h_patch, h_meta, h_zone; i32 box_out[4]
 *
 * Memory layout (identical addressing on both sides; only the screens[]/
 * dirtybox[] *stride* follows each side's own ABI: gcc int* = 4-byte stride,
 * the VM macro = 8-byte stride with 4-byte values -- both point screens[s] at
 * the same FB_s, so the choice is invisible to the comparison):
 *   PATCH    = 0x100000   (patch blob, 64 KB region hashed)
 *   SCREENS  = 0x200000   (pointer array; screens[s] = FB_s, s = 0..7)
 *   DIRTYBOX = 0x210000   (4-int box; init from the case)
 *   FB_s     = 0x300000 + s*0x20000   (s = 0..4; 64,000 B each, 128 KB spacing)
 *   hashed zone = [0x220000, 0x400000)  (all screens + inter-screen gaps --
 *                  vertical post runoff is LEGAL unclipped C and must match)
 * Per case ONLY the case screen's framebuffer is re-poisoned (to `sentinel`);
 * every other byte persists across cases -- the Python mirror applies the
 * identical protocol, so the hashes must agree iff the implementations agree.
 *
 * Hashes (all over 8-byte little-endian lanes; mirrored exactly in Python):
 *   h = sum64(lane_i)          (mod 2^64)
 *   h^= xor64(lane_i)
 *   h* = sum64(lane_i * P[i mod 64])   (positional; P = fixed odd constants)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- VERBATIM extracted from doom_run.c@1c1dfd4 (see extract_stack.py) ---- */
/* the port's globals, declared first so the verbatim functions compile as-is */
int *screens;
int *dirtybox;
#include "__rd16s.c"
#include "__rd32.c"
#include "M_ClearBox.c"
#include "M_AddToBox.c"
#include "V_MarkRect.c"
#include "V_DrawPatch.c"
/* -------------------------------------------------------------------------- */

#define MEMSZ   (16u * 1024u * 1024u)
#define PATCH   0x100000u
#define SCREENS 0x200000u
#define DIRTYBOX 0x210000u
#define FB_BASE 0x300000u
#define FB_STRIDE 0x20000u
#define FB_SCREENS 5
#define FB_SIZE (320u * 200u)

static unsigned char MEM[MEMSZ];

/* positional table -- same FORMULA as the Python mirror (no transcription):
 * P[i] = 0x9E3779B97F4A7C15 * (2i+1) mod 2^64 */
static unsigned long long P[64];
static void init_P(void) {
    for (int i = 0; i < 64; i++)
        P[i] = 0x9E3779B97F4A7C15ull * (unsigned long long)(2 * i + 1);
}

static void hash3(const unsigned char *p, size_t n,
                  unsigned long long *h1, unsigned long long *h2,
                  unsigned long long *h3) {
    unsigned long long a = 0, b = 0, c = 0;
    size_t lanes = n / 8;
    const unsigned long long *v = (const unsigned long long *)p;
    for (size_t i = 0; i < lanes; i++) {
        a += v[i];
        b ^= v[i];
        c += v[i] * P[i & 63];
    }
    *h1 = a; *h2 = b; *h3 = c;
}

static void put_u64(unsigned long long v) { fwrite(&v, 8, 1, stdout); }
static void put_i32(int v) { fwrite(&v, 4, 1, stdout); }

int main(void) {
    unsigned int n_cases;
    if (fread(&n_cases, 4, 1, stdin) != 1) return 1;
    init_P();
    memset(MEM, 0xC3, MEMSZ);
    memset(MEM + 0x110000, 0xFF, 0x100);   /* adversarial-columnofs stop band */
    screens  = (int *)(MEM + SCREENS);
    dirtybox = (int *)(MEM + DIRTYBOX);
    /* screens[s] = native address of FB_s (the C dereferences it as a real
     * pointer; the Python mirror stores the VM-style offset 0x300000+s*0x20000
     * in ITS image -- same semantics per side, see file header). */
    for (int s = 0; s < 8; s++) {
        int k = (s < FB_SCREENS) ? s : (s % FB_SCREENS);
        screens[s] = (int)(MEM + FB_BASE + k * FB_STRIDE);
    }
    for (unsigned int cs = 0; cs < n_cases; cs++) {
        int x, y, scrn; unsigned char sentinel; int box[4]; unsigned int blob_len;
        unsigned char hdr[33];
        if (fread(hdr, 1, 33, stdin) != 33) return 2;
        memcpy(&x, hdr + 0, 4);
        memcpy(&y, hdr + 4, 4);
        memcpy(&scrn, hdr + 8, 4);
        sentinel = hdr[12];
        memcpy(box, hdr + 13, 16);
        memcpy(&blob_len, hdr + 29, 4);
        if (blob_len > 0x10000) return 3;
        if (blob_len && fread(MEM + PATCH, 1, blob_len, stdin) != blob_len) return 4;
        /* terminator-rich tail: bounds any post walk that runs off the blob
         * (mirrored exactly by the Python subject). */
        memset(MEM + PATCH + blob_len, 0xFF, 0x10000 - blob_len);

        /* per-case state: the case screen's framebuffer re-poisoned; dirtybox
         * re-initialised (both mirrored exactly by the Python subject). */
        int sc = scrn;
        if (sc >= 0 && sc < FB_SCREENS)
            memset(MEM + FB_BASE + sc * FB_STRIDE, sentinel, FB_SIZE);
        for (int k = 0; k < 4; k++) dirtybox[k] = box[k];

        int ret = V_DrawPatch(x, y, scrn, (char *)(MEM + PATCH));

        unsigned long long h1, h2, h3;
        hash3(MEM + PATCH, 0x10000, &h1, &h2, &h3);
        unsigned long long hp1 = h1, hp2 = h2, hp3 = h3;
        /* canary band after the dirtybox layout (the screens[]/dirtybox[]
         * BYTES are ABI-stride-specific per side and compared at VALUE level:
         * box_out[4] ints + the zone hash catching any wrong-screen blit). */
        hash3(MEM + 0x211000, 0x220000 - 0x211000, &h1, &h2, &h3);
        unsigned long long hm1 = h1, hm2 = h2, hm3 = h3;
        hash3(MEM + 0x220000, 0x400000 - 0x220000, &h1, &h2, &h3);
        put_i32(ret);
        put_u64(hp1); put_u64(hp2); put_u64(hp3);
        put_u64(hm1); put_u64(hm2); put_u64(hm3);
        put_u64(h1);  put_u64(h2);  put_u64(h3);
        for (int k = 0; k < 4; k++) put_i32(dirtybox[k]);
        fflush(stdout);
    }
    return 0;
}
