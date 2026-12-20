/* The verify loop's frame decode, memory part (fast_verify3.host_frames_u16), in C.  *[draft -- AI-written, pending
 * review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.17
 * Frames k x 35 (uint16 local ids, already checked against the network's predictions).  For every frame whose
 * marker token (index 25) is MST: address a = word(26..29), value v = word(30..33), the opcode of the frame
 * before it (its pc word 1..4; the first frame: prev_pc) decides a byte store (SC: 1 byte) or a word store
 * (4 bytes, little endian); the bytes are written to the host memory IN STREAM ORDER (so the last write of an
 * address wins, as the python version's stable sort + last-of-run selection).  Pages: 64 KiB, page table given. */
#include <stdint.h>

static inline uint64_t wd(const uint16_t *f, int o) {
    return (uint64_t)f[o] | ((uint64_t)f[o + 1] << 8) | ((uint64_t)f[o + 2] << 16) | ((uint64_t)f[o + 3] << 24);
}

/* pass 1: pages touched (flags), -1 if an opcode index is out of range, else the number of store frames */
int64_t hd_pages(const uint16_t *fr, int64_t k, int64_t prev_pc, const int32_t *ops, int64_t nops,
                 int32_t L_MST, int32_t SC, uint8_t *touched) {
    int64_t n = 0;
    for (int64_t i = 0; i < k; i++) {
        const uint16_t *f = fr + i * 35;
        if (f[25] != L_MST) continue;
        int64_t pc = i ? (int64_t)wd(fr + (i - 1) * 35, 1) : prev_pc;
        if (pc < 0 || pc >= nops) return -1;
        uint32_t a = (uint32_t)wd(f, 26);
        int nb = ops[pc] == SC ? 1 : 4;
        for (int j = 0; j < nb; j++) touched[((a + (uint32_t)j) & 0xFFFFFFFFu) >> 16] = 1;
        n++;
    }
    return n;
}

/* pass 2: the writes, in stream order */
void hd_apply(const uint16_t *fr, int64_t k, int64_t prev_pc, const int32_t *ops, int32_t L_MST, int32_t SC,
              uint8_t **pages) {
    for (int64_t i = 0; i < k; i++) {
        const uint16_t *f = fr + i * 35;
        if (f[25] != L_MST) continue;
        int64_t pc = i ? (int64_t)wd(fr + (i - 1) * 35, 1) : prev_pc;
        uint32_t a = (uint32_t)wd(f, 26);
        uint64_t v = wd(f, 30);
        int nb = ops[pc] == SC ? 1 : 4;
        for (int j = 0; j < nb; j++) {
            uint32_t ad = (a + (uint32_t)j) & 0xFFFFFFFFu;
            pages[ad >> 16][ad & 0xFFFF] = (uint8_t)((v >> (8 * j)) & 255);
        }
    }
}
