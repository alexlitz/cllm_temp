// i_video.c -- native (gcc) linuxdoom-1.10 on the live session protocol of ../liveproto.py, so that the window, the keys and the
// clock are the ones the network-checked game uses.  *[draft -- AI-written, pending review]*
// Environment: LIVE_DIR (session directory), LIVE_SECONDS.  id's main loop, 35 Hz clock and tic queue are unchanged.
// A key event is credited to the first frame drawn after the tic whose command it went into has run (maketic / gametic).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include "doomdef.h"
#include "doomstat.h"
#include "d_event.h"
#include "d_main.h"
#include "d_net.h"
#include "i_video.h"
#include "v_video.h"

extern int maketic;
int usemouse, usejoystick, grabMouse;
static char *dir, held[32][12];
static unsigned char pal[768], rgb[320 * 200 * 3];
static int nheld, lastseq = -1, nframes, nev;
static double t0, seconds;
static struct { double t, sampled; int tic; } ev[4096];

static double now(void) { struct timeval v; gettimeofday(&v, 0); return v.tv_sec + v.tv_usec * 1e-6; }
static FILE *in_dir(const char *name, const char *mode) { char p[600]; sprintf(p, "%s/%s", dir, name); return fopen(p, mode); }
static void to_place(const char *tmp, const char *name)
{ char a[600], b[600]; sprintf(a, "%s/%s", dir, tmp); sprintf(b, "%s/%s", dir, name); rename(a, b); }
static int code(const char *n)
{
    static const struct { const char *n; int c; } m[] = {{"up",0xad},{"down",0xaf},{"left",0xac},{"right",0xae},{"ctrl",0x9d},
        {"alt",0xb8},{"shift",0xb6},{"space",32},{"enter",13},{"esc",27},{"tab",9},{"backspace",127},{0,0}};
    int i;
    for (i = 0; m[i].n; i++) if (!strcmp(n, m[i].n)) return m[i].c;
    return (unsigned char) n[0];
}
static void post(const char *n, int up)
{ event_t e; memset(&e, 0, sizeof e); e.type = up ? ev_keyup : ev_keydown; e.data1 = code(n); D_PostEvent(&e); }

void I_StartTic(void)
{
    char b[2048], cur[32][12], *p, *q;
    double t = 0;
    int n, i, j, seq, nc = 0;
    FILE *f = in_dir("keys.json", "rb");
    if (!f) return;
    n = fread(b, 1, sizeof b - 1, f); fclose(f); b[n] = 0;
    if (!(p = strstr(b, "\"seq\":"))) return;
    seq = atoi(p + 6);
    if (seq == lastseq) return;
    if ((p = strstr(b, "\"t\":"))) t = atof(p + 4);
    if ((p = strstr(b, "\"keys\":"))) for (p += 7; (p = strchr(p, '"')) && (q = strchr(p + 1, '"')) && nc < 32; p = q + 1)
    { n = q - p - 1; if (n > 11) n = 11; memcpy(cur[nc], p + 1, n); cur[nc++][n] = 0; }
    for (i = 0; i < nheld; i++) { for (j = 0; j < nc && strcmp(held[i], cur[j]); j++); if (j == nc) post(held[i], 1); }
    for (j = 0; j < nc; j++) { for (i = 0; i < nheld && strcmp(held[i], cur[j]); i++); if (i == nheld) post(cur[j], 0); }
    memcpy(held, cur, sizeof held); nheld = nc;
    if (lastseq >= 0 && nev < 4096) { ev[nev].t = t; ev[nev].sampled = now(); ev[nev++].tic = maketic; }
    lastseq = seq;
}

void I_FinishUpdate(void)
{
    char tmp[64], name[64];
    unsigned char *s = screens[0];
    double t, newest = 0, sampled = 0;
    int i, j;
    FILE *f;
    for (i = 0; i < 64000; i++) memcpy(rgb + 3 * i, pal + 3 * s[i], 3);
    sprintf(name, "frames/f%d.raw", nframes); sprintf(tmp, "frames/.f%d.tmp", nframes);
    if (!(f = in_dir(tmp, "wb"))) exit(3);
    fwrite(rgb, 1, sizeof rgb, f); fclose(f); to_place(tmp, name);
    if (nframes >= 256) { char p[600]; sprintf(p, "%s/frames/f%d.raw", dir, nframes - 256); remove(p); }
    for (i = j = 0; i < nev; i++)
        if (ev[i].tic < gametic) { newest = ev[i].t; sampled = ev[i].sampled; } else ev[j++] = ev[i];
    nev = j;
    if (newest > 0 && (f = in_dir("events.jsonl", "ab")))
    { fprintf(f, "{\"event\":\"key_commit\",\"k\":%d,\"t\":%.17g,\"event_t\":%.17g,\"keys\":[]}\n", nframes, sampled, newest); fclose(f); }
    t = now();
    if (!(f = in_dir("frames.tsv", "ab"))) exit(3);
    fprintf(f, "%d\t%.6f\t%.6f\n", nframes++, t, newest); fclose(f);
    if (!t0) t0 = t;
    if (t - t0 > seconds)
    {
        f = in_dir(".s.tmp", "wb");
        fprintf(f, "{\"native\":\"gcc linuxdoom-1.10, no network\",\"frames\":%d,\"gametic\":%d}\n", nframes, gametic);
        fclose(f); to_place(".s.tmp", "summary.json"); exit(0);
    }
}
void I_InitGraphics(void)
{
    FILE *f;
    if (dir) return;
    dir = getenv("LIVE_DIR"); seconds = atof(getenv("LIVE_SECONDS"));
    f = in_dir(".i.tmp", "wb"); fprintf(f, "{\"w\":320,\"h\":200,\"image\":\"native\",\"ev\":\"none\"}\n"); fclose(f); to_place(".i.tmp", "info.json");
}
void I_SetPalette(byte *p) { int i; for (i = 0; i < 768; i++) pal[i] = gammatable[usegamma][p[i]]; }
void I_ReadScreen(byte *s) { memcpy(s, screens[0], 64000); }
void I_ShutdownGraphics(void) {}
void I_StartFrame(void) {}
void I_UpdateNoBlit(void) {}
