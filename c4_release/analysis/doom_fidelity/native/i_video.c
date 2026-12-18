// i_video.c -- headless replacement for linuxdoom-1.10's X11 driver, for the NATIVE (gcc)
// reference of the E1M1 port.  *[draft -- AI-written, pending review]*
//
// The engine-visible I_* contract is kept.  Two harness rules are copied from the c4 port so
// that the native build and the port see the same input at the same program points and emit the
// same bytes:
//   * output: I_FinishUpdate writes screens[0] (320x200 palette indices) as lowercase hex plus
//     '\n' on stdout -- the port's I_FinishUpdate format.
//   * input: I_StartTic performs the port's I_PumpInput on an emulated fd-0 read that follows the
//     keys-mode HOST RULE of doom_rt (src/io.rs Host; refvm KeyHost; refvm/c4vm32_keys.py):
//     batch 0 is pending at boot; each completed frame k (1-based count) owes batch k; a read takes
//     up to n (=512) pending bytes and only then appends the owed batches.  Batches missing from
//     the keys file are [0xff, 0x00].
// Environment: DOOM_KEYS=keys.bin (repeated u32 k, u32 len, bytes; little-endian), DOOM_FRAMES=N
// (exit(0) after N frames).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "doomdef.h"
#include "d_event.h"
#include "d_main.h"
#include "i_system.h"
#include "v_video.h"
#include "i_video.h"

int usemouse;
int usejoystick;
int grabMouse;

#define MAXB 1000000
static unsigned char *bdata[MAXB];
static int blen[MAXB];
static int nbatches;
static int keys_loaded;
static unsigned char pending[1 << 16];
static int npending;
static int owed[4096];
static int nowed;
static int framecount;
static int maxframes;

static void load_keys(void)
{
    const char *p = getenv("DOOM_KEYS");
    const char *mf = getenv("DOOM_FRAMES");
    keys_loaded = 1;
    maxframes = mf ? atoi(mf) : 26;
    if (p) {
        FILE *f = fopen(p, "rb");
        unsigned int hdr[2];
        if (!f) { fprintf(stderr, "cannot open DOOM_KEYS %s\n", p); exit(2); }
        while (fread(hdr, 4, 2, f) == 2) {
            if (hdr[0] >= MAXB) { fprintf(stderr, "batch index too large\n"); exit(2); }
            bdata[hdr[0]] = malloc(hdr[1] + 1);
            if (hdr[1] && fread(bdata[hdr[0]], 1, hdr[1], f) != hdr[1]) exit(2);
            blen[hdr[0]] = hdr[1];
            if ((int)hdr[0] + 1 > nbatches) nbatches = hdr[0] + 1;
        }
        fclose(f);
    }
}

static void append_batch(int k)
{
    static unsigned char dflt[2] = {0xff, 0x00};
    unsigned char *b = dflt;
    int l = 2;
    if (k < nbatches && bdata[k]) { b = bdata[k]; l = blen[k]; }
    if (npending + l > (int)sizeof(pending)) { fprintf(stderr, "pending overflow\n"); exit(2); }
    memcpy(pending + npending, b, l);
    npending += l;
}

// the emulated read(0, buf, n) of the host rule
static int host_read(unsigned char *buf, int n)
{
    int take, i;
    if (!keys_loaded) { load_keys(); append_batch(0); }
    take = n < npending ? n : npending;
    memcpy(buf, pending, take);
    memmove(pending, pending + take, npending - take);
    npending -= take;
    for (i = 0; i < nowed; i++) append_batch(owed[i]);
    nowed = 0;
    return take;
}

void I_ShutdownGraphics(void) {}
void I_StartFrame (void) {}
void I_GetEvent(void) {}
void I_UpdateNoBlit (void) {}

// the port's I_PumpInput (interactive_full INTERACTIVE_IO), on the emulated read
void I_StartTic (void)
{
    unsigned char b[512];
    int n, i, t, c;
    event_t ev;
    n = host_read(b, 512);
    if (n <= 0)
        return;
    i = 0;
    while (i + 1 < n) {
        t = b[i] & 255;
        c = b[i + 1] & 255;
        i = i + 2;
        if (t == 255)
            return;
        ev.type = (evtype_t) t;
        ev.data1 = c;
        ev.data2 = 0;
        ev.data3 = 0;
        D_PostEvent(&ev);
    }
}

void I_FinishUpdate (void)
{
    static const char hex[] = "0123456789abcdef";
    static char line[320 * 200 * 2 + 1];
    unsigned char *scr = (unsigned char *) screens[0];
    int i;
    if (!keys_loaded) { load_keys(); append_batch(0); }
    for (i = 0; i < 320 * 200; i++) {
        line[2 * i] = hex[scr[i] >> 4];
        line[2 * i + 1] = hex[scr[i] & 15];
    }
    line[320 * 200 * 2] = '\n';
    fwrite(line, 1, sizeof(line), stdout);
    framecount++;
    if (nowed >= 4096) { fprintf(stderr, "owed overflow\n"); exit(2); }
    owed[nowed++] = framecount;
    if (framecount >= maxframes) {
        fflush(stdout);
        exit(0);
    }
}

void I_ReadScreen (byte* scr)
{
    memcpy (scr, screens[0], SCREENWIDTH*SCREENHEIGHT);
}

void I_SetPalette (byte* palette) {}
void I_InitGraphics(void) {}
