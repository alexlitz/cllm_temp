"""Generated kernels of evaluator v12 (round 10, opt-in `--ev v12`).  *[draft -- AI-written, pending review]*
docs/FRAMES_DOOM_FAITHFUL.md §3.24

gen11's P / M / T kernels with ONE change: the memory heads' lookup reads the device-resident store (cuda/ht12.cu)
instead of the two-level sorted cache.  `ht12` below is gen10.lsm10 (k_lookup_lsm's lookup and certificate) with its
sources replaced:
  * committed group  = the table slot of the query's hash (lsm10: the group of D, else the live group of B);
  * chunk group      = the chunk-local slot of the hash, its entries ORD[Cst, Cen) in position order (lsm10: the group
                       of the chunk part C sorted by (hash, position));
and the same selection (latest entry <= ri over both, the entry before it for the certificate), the same key check
(collision flag), exact_dot, weight, value and certificate arithmetic, operation for operation.  The group flags:
lsm10's committed dmax is 0 by the table's invariant (one key per group, checked at every commit and build); the
chunk group's dmax is Cmx; kref of the chunk group is its first entry's key, of the committed group the slot's key.
The fetch head keeps lsm10 (its cache is static).
"""
from __future__ import annotations

from . import gen11

NHT = 30        # int64 per store descriptor (the LS block size of gen10.NLS)


def ht_helper(T):
    return [
        "// gen12: the memory store's lookup (htstore / cuda/ht12.cu sources; gen10.lsm10's arithmetic)",
        "__device__ __forceinline__ int64_t probe12(const int64_t* __restrict__ H, int64_t mask, int64_t h) {",
        "    if (mask < 0) return -1;",
        "    int64_t i = h & mask;",
        "    for (int64_t c = 0; c <= mask; c++) { int64_t v = H[i]; if (v == h) return i; if (v == (int64_t)-1) return -1; "
        "i = (i + 1) & mask; }",
        "    return -1;", "}",
        "template <typename T, int DK, int DV, int NC>",
        "__device__ __forceinline__ int ht12(const int64_t* __restrict__ S, const T* q, const T* qa, const int* camd, int64_t ri, T rho,",
        "                     int64_t cap, T U, T* o, int32_t* fail, int32_t* coll) {",
        "    const int64_t h = khash10<T>(qa, NC);",
        "    const int64_t* Hh = (const int64_t*)S[0]; const int8_t* Hn = (const int8_t*)S[1]; const int64_t* Hp = (const int64_t*)S[2];",
        "    const T* HK = (const T*)S[3]; const T* HV = (const T*)S[4]; const int64_t hmask = S[5];",
        "    const int64_t* Ch = (const int64_t*)S[6]; const int32_t* Cst = (const int32_t*)S[7]; const int32_t* Cen = (const int32_t*)S[8];",
        "    const uint8_t* Cmx = (const uint8_t*)S[9]; const int32_t* ORD = (const int32_t*)S[10]; const int64_t* OVP = (const int64_t*)S[11];",
        "    const T* OVK = (const T*)S[12]; const T* OVV = (const T*)S[13]; const int64_t cmask = S[14];",
        "    const int64_t gc = probe12(Ch, cmask, h);",
        "    if (S[16] > 0 && gc >= 0) {     // (merged chunk) gpu_frames6 / ns6.cu k_merge_vis on the chunk group's run",
        "        const int64_t* vt = (const int64_t*)S[15]; const int nreq = (int)S[16]; const int64_t A0 = S[17];",
        "        const int64_t qrow = ri >= A0 ? ri - A0 + S[18] : -1;",
        "        for (int64_t e = Cst[gc]; e < Cen[gc]; e++) {",
        "            const int64_t p = OVP[ORD[e]];",
        "            if (p >= A0 || p > ri) break;",
        "            for (int j = 0; j < nreq; j++)",
        "                if (p >= vt[j] && p < vt[nreq + j] && (qrow < 0 || qrow < vt[2 * nreq + j])) atomicOr((int32_t*)S[19], 1);",
        "        }",
        "    }",
        "    int64_t go = probe12(Hh, hmask, h);",
        "    const int no = go >= 0 ? (int)Hn[go] : 0;",
        "    if (no == 0) go = -1;",
        "    int64_t ca = 0, cb = 0, ec = -1;",
        "    if (gc >= 0) {",
        "        ca = Cst[gc]; cb = Cen[gc];",
        "        int64_t L = ca, R = cb;",
        "        while (L < R) { int64_t mid = L + (R - L) / 2; if (OVP[ORD[mid]] <= ri) L = mid + 1; else R = mid; }",
        "        ec = L - 1;",
        "    }",
        "    // the committed group's entries oldest first: k = 0 .. no-1 -> slot entry (no - 1 - k)",
        "    int eo = -1;",
        "    for (int k_ = 0; k_ < no; k_++) if (Hp[2 * go + (no - 1 - k_)] <= ri) eo = k_;",
        "    const bool hc = gc >= 0 && ec >= ca, ho = go >= 0 && eo >= 0;",
        "    if (!hc && !ho) return 0;",
        "    const int64_t pc = hc ? OVP[ORD[ec]] : 0;",
        "    const int64_t po = ho ? Hp[2 * go + (no - 1 - eo)] : 0;",
        "    const bool fromC = hc && (!ho || pc > po);",
        "    const T* ke; const T* ve; int64_t pe; int64_t p2 = -1; bool has2 = false;",
        "    if (fromC) {",
        "        const int64_t e = ORD[ec];",
        "        ke = OVK + e * DK; ve = OVV + e * DV; pe = pc;",
        "        if (ec - 1 >= ca) { p2 = OVP[ORD[ec - 1]]; has2 = true; }",
        "        if (ho && (!has2 || po > p2)) { p2 = po; has2 = true; }",
        "    } else {",
        "        ke = HK + go * DK; ve = HV + (2 * go + (no - 1 - eo)) * DV; pe = po;",
        "        if (eo - 1 >= 0) { p2 = Hp[2 * go + (no - eo)]; has2 = true; }",
        "        if (hc && (!has2 || pc > p2)) { p2 = pc; has2 = true; }",
        "    }",
        "    for (int j = 0; j < NC; j++)",
        "        if (ke[camd[j]] != qa[j]) { atomicOr(coll, 1); break; }",
        "    T s;",
        "    bool c = exact_dot10<T>(ke, q, DK, s);",
        "    int64_t d0 = ri - pe;",
        "    if (cap > 0 && d0 > cap) d0 = cap;",
        "    T l0 = s - rho * (T)d0;",
        "    T m = l0 > (T)0 ? l0 : (T)0;",
        "    T ee = exp(l0 - m);",
        "    T den = exp(-m) + ee;",
        "    T w = ee / den;",
        "    for (int j = 0; j < DV; j++) o[j] = w * ve[j];",
        "    if (c && has2) {",
        "        bool mixed = false; const T* kr = nullptr;",
        "        if (gc >= 0) { mixed = (Cmx[gc] & 1) != 0; kr = OVK + (int64_t)ORD[ca] * DK; }",
        "        if (go >= 0) { const T* ko = HK + go * DK;",
        "            for (int j = 0; j < DK; j++) mixed = mixed || (kr && kr[j] != ko[j]); }",
        "        if (!mixed) {",
        "            int64_t d1 = ri - p2;",
        "            if (cap > 0 && d1 > cap) d1 = cap;",
        "            T l1 = s - rho * (T)d1;",
        "            T tt = l1 - m;",
        "            c = tt <= -U;",
        "        } else c = false;",
        "    }",
        "    if (!c) atomicOr(fail, 1);",
        "    return 1;", "}", ""]


def build(P, record=False, ctl=None, msplit=0):
    """gen11.build with the memory heads on the store (mem12); msplit > 0: M's byte rows in their own kernel"""
    return gen11.build(P, record=record, ctl=ctl, mem12=True, msplit=msplit)
