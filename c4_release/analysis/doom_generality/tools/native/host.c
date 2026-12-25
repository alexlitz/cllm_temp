/* host.c -- native host services for a c4-subset program of analysis/doom_generality built with gcc -m32.
 * *[draft -- AI-written, pending review]*
 *
 * The frame images' syscall set: printf and putchar are libc's (the tool's printf formats the same
 * conversions: %d %x %c %s with flags / width / precision); read(0, buf, n) is the fd-0 READ of the Doom
 * images' host rule (doom_e1m1.E1M1Tool with no frame line pending owed... one frame line per read):
 * read r delivers batch r -- the record (u32 index, u32 len, bytes) with index r in the key file named by
 * the environment variable KEYS (the format of analysis/doom_fidelity/results/keys_*.bin), or ff 00 when
 * the file has no record for r -- truncated to n bytes.  malloc / free / memset / memcmp are libc's
 * (the image uses src/stdlib/memory.c4, whose addresses are the VM's).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *kb;
static long kbn;
static int rno = -1;

static void load_keys(void) {
    const char *path = getenv("KEYS");
    FILE *f;
    long n;
    kb = 0;
    kbn = 0;
    if (!path || !*path) {
        return;
    }
    f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "host.c: cannot open KEYS file %s\n", path);
        exit(2);
    }
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fseek(f, 0, SEEK_SET);
    kb = (unsigned char *)malloc(n + 8);
    kbn = fread(kb, 1, n, f);
    fclose(f);
}

int read(int fd, char *buf, int n) {
    unsigned char *p;
    long left;
    unsigned int idx, len;
    int r;
    if (fd != 0) {
        return -1;
    }
    if (rno < 0) {
        load_keys();
    }
    rno += 1;
    if (getenv("NREAD") && rno + 1 >= atoi(getenv("NREAD"))) {
        /* frames 0..NREAD-1 are printed (read k follows frame k): stop here, as the frame reference stops at
         * its frames target */
        fflush(stdout);
        exit(0);
    }
    p = kb;
    left = kbn;
    while (left >= 8) {
        idx = (unsigned)p[0] | ((unsigned)p[1] << 8) | ((unsigned)p[2] << 16) | ((unsigned)p[3] << 24);
        len = (unsigned)p[4] | ((unsigned)p[5] << 8) | ((unsigned)p[6] << 16) | ((unsigned)p[7] << 24);
        p += 8;
        left -= 8;
        if ((int)idx == rno) {
            r = (int)len < n ? (int)len : n;
            memcpy(buf, p, r);
            return r;
        }
        p += len;
        left -= len;
    }
    /* no record for this read: the idle batch ff 00 */
    r = n < 2 ? n : 2;
    buf[0] = 0xff;
    if (r > 1) {
        buf[1] = 0x00;
    }
    return r;
}
