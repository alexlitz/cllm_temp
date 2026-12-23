// Device-resident memory store for evaluator v12 (round 10; round 13: float64 builds as well -- every kernel is
// instantiated for float and double, the float instantiations are the operations of rounds 10-12).  *[draft -- AI-written, pending review]*
// docs/FRAMES_DOOM_FAITHFUL.md §3.24
//
// The memory cache's committed state (v2's Cache after (D) and (Z), the same entry set lsm.LSMCache holds) as an
// open-addressing hash table keyed by the cam-key hash (gpu_frames._hash_cols of the cam dims -- the same 64-bit value
// v2 groups by), one slot per hash group, at most two entries per group (the latest first), one key per group:
//   Hh[CAP]   int64  the group's hash, EMPTY (-1) for a free slot (linear probing; slots are never freed)
//   Hn[CAP]   int8   entries held (0, 1, 2); 0 = the group holds nothing (as if absent)
//   Hp[2CAP]  int64  positions: [2i] the latest, [2i+1] the one before (if Hn == 2)
//   HK[CAP*DK] T     the key every entry of the group carries (bit-identical, checked at every commit)
//   HV[2CAP*DV] T    values, as Hp
// A group whose state cannot be written this way (more than two surviving entries, entries with different keys, a hash
// equal to EMPTY) never reaches the table: the commit check flags the chunk (the run-time premise "fail") and the
// chunk runs again in safe mode, whose commit goes through v2's rules on the canonical arrays (htstore.py).
//
// The chunk overlay (this chunk's store entries, written by k11_pre into OVP / OVK / OVV / OVF, 4 slots per step in
// step order = position order) is indexed by a second, chunk-local table (Ch: hash -> slot) and a STABLE radix sort of
// the entries by their chunk slot: every group's entries are one contiguous run of ORD in position order
// (Cst[s], Cen[s]).  Cmx[s] = 1 iff some entry of the run has a key different from the run's first (lsm.Part dmax).
//
// Only bookkeeping: which stored entries exist and where.  No value of the network is computed here; values are
// copied bit for bit.  The lookup itself (ht12 in gen12's generated code) is k_lookup_lsm's arithmetic on these
// sources.
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/cub.h>
#include <c10/cuda/CUDAGuard.h>

#define HEMPTY ((long long)-1)

template <typename T>
__device__ __forceinline__ long long khash12(const T* __restrict__ k, const int32_t* __restrict__ camd, int nc) {
    long long hh = 0x2545F4914F6CDD1DLL;
    const unsigned long long M1 = (unsigned long long)(-7046029254386353131LL);
    for (int j = 0; j < nc; j++) {
        T v = k[camd[j]] + (T)0;
        long long b;
        if (sizeof(T) == 8) b = __double_as_longlong((double)v);
        else b = (long long)__float_as_int((float)v);
        hh = (long long)((unsigned long long)(hh ^ b) * M1);
        hh = hh ^ (hh >> 29);
    }
    return hh;
}

__device__ __forceinline__ int64_t probe12(const int64_t* __restrict__ H, int64_t mask, int64_t h) {
    int64_t i = h & mask;
    for (int64_t c = 0; c <= mask; c++) {
        int64_t v = H[i];
        if (v == h) return i;
        if (v == HEMPTY) return -1;
        i = (i + 1) & mask;
    }
    return -1;
}

// claim a slot for h (or find it): atomicCAS on the hash word; -1 if the table is full
__device__ __forceinline__ int64_t claim12(int64_t* __restrict__ H, int64_t mask, int64_t h, bool* fresh) {
    int64_t i = h & mask;
    *fresh = false;
    for (int64_t c = 0; c <= mask; c++) {
        unsigned long long prev = atomicCAS((unsigned long long*)(H + i), (unsigned long long)HEMPTY, (unsigned long long)h);
        if ((long long)prev == HEMPTY) { *fresh = true; return i; }
        if ((long long)prev == h) return i;
        i = (i + 1) & mask;
    }
    return -1;
}

template <typename T>
__device__ __forceinline__ bool same_bits(T a, T b) {
    if (sizeof(T) == 8) return __double_as_longlong((double)a) == __double_as_longlong((double)b) && a == b;
    return __float_as_int((float)a) == __float_as_int((float)b) && a == b;
}

// ---------------------------------------------------------------- overlay
template <typename T>
__global__ void k_ovins(const T* __restrict__ OVK, const uint8_t* __restrict__ OVF, int64_t NE, int dk,
                        const int32_t* __restrict__ camd, int nc, int64_t* __restrict__ Ch, int64_t cmask,
                        int32_t* __restrict__ sid, int32_t* __restrict__ idx, int32_t* __restrict__ fail) {
    const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i >= NE) return;
    idx[i] = (int32_t)i;
    if (!OVF[i]) { sid[i] = (int32_t)(cmask + 1); return; }
    const long long h = khash12<T>(OVK + i * dk, camd, nc);
    if (h == HEMPTY) { atomicOr(fail, 1); sid[i] = (int32_t)(cmask + 1); return; }
    bool fr;
    const int64_t s = claim12(Ch, cmask, h, &fr);
    if (s < 0) { atomicOr(fail, 1); sid[i] = (int32_t)(cmask + 1); return; }
    sid[i] = (int32_t)s;
}

__global__ void k_ovseg(const int32_t* __restrict__ sk, int64_t NE, int64_t cmask, int32_t* __restrict__ Cst,
                        int32_t* __restrict__ Cen) {
    const int64_t j = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (j >= NE) return;
    const int32_t s = sk[j];
    if (s > cmask) return;
    if (j == 0 || sk[j - 1] != s) Cst[s] = (int32_t)j;
    if (j == NE - 1 || sk[j + 1] != s) Cen[s] = (int32_t)(j + 1);
}

template <typename T>
__global__ void k_ovmix(const int32_t* __restrict__ sk, const int32_t* __restrict__ ord, int64_t NE, int64_t cmask,
                        const int32_t* __restrict__ Cst, const T* __restrict__ OVK, int dk, uint8_t* __restrict__ Cmx) {
    const int64_t j = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (j >= NE) return;
    const int32_t s = sk[j];
    if (s > cmask) return;
    const int64_t a = Cst[s];
    if (j == a) return;
    const T* k = OVK + (int64_t)ord[j] * dk;
    const T* k0 = OVK + (int64_t)ord[a] * dk;
    bool d = false, e = false;
    for (int q = 0; q < dk; q++) {
        d = d || (k[q] != k0[q]);                  // (lsm.mixed_flags: K != kref, a NaN counts as differing)
        e = e || !same_bits<T>(k[q], k0[q]);       // (the store: one key per group, bit for bit)
    }
    if (d || e) atomicOr((unsigned int*)(Cmx + (s & ~3LL)), (unsigned int)((d ? 1u : 0u) | (e ? 2u : 0u)) << (8 * (s & 3)));
}

// ---------------------------------------------------------------- commit
// One thread per touched group (the first index of its run in the sorted order).  v2's rules (gpu_frames.Cache.
// evict_merge (D) and (Z)) on the group's committed entries followed by its chunk entries (all committed positions
// precede the chunk's -- checked): with one key in the group (checked) the group is one full-key run; its latest entry
// is the chunk's last; (D) keeps the entries less than g positions older than it (g < 0: all); (Z): if exactly one is
// kept and its value is all zero, none.  check = 1: only the representability checks (-> fail); check = 0: write.
template <typename T>
__global__ void k_commit(int check, const int32_t* __restrict__ sk, const int32_t* __restrict__ ord, int64_t NE,
                         int64_t cmask, const int64_t* __restrict__ Ch, const int32_t* __restrict__ Cen,
                         const uint8_t* __restrict__ Cmx,
                         const int64_t* __restrict__ OVP, const T* __restrict__ OVK, const T* __restrict__ OVV, int dk,
                         int dv, int64_t* __restrict__ Hh, int8_t* __restrict__ Hn, int64_t* __restrict__ Hp,
                         T* __restrict__ HK, T* __restrict__ HV, int64_t hmask, int64_t g, int zero,
                         unsigned long long* __restrict__ occ, int32_t* __restrict__ fail, int32_t* __restrict__ ctl) {
    const int64_t j = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (j >= NE) return;
    const int32_t s = sk[j];
    if (s > cmask) return;
    if (j > 0 && sk[j - 1] == s) return;
    const int64_t a = j, b = Cen[s];
    const int64_t h = Ch[s];
    int64_t go = probe12(Hh, hmask, h);
    const int no = go >= 0 ? (int)Hn[go] : 0;
    const int64_t eL = ord[b - 1];
    const T* KL = OVK + eL * dk;
    const int64_t L = OVP[eL];
    // every chunk entry of the group carries KL bit for bit: k_ovmix compared each with the run's first (Cmx bit 1)
    bool bad = (Cmx[s] & 2) != 0;
    { const T* k0 = OVK + (int64_t)ord[a] * dk; for (int r = 0; r < dk; r++) bad = bad || !same_bits<T>(k0[r], KL[r]); }
    if (no > 0) {
        const T* k = HK + go * dk;
        for (int r = 0; r < dk; r++) bad = bad || !same_bits<T>(k[r], KL[r]);
        if (Hp[2 * go] >= OVP[ord[a]]) bad = true;
    }
    // the union, oldest first: committed (Hn == 2: [2go+1], [2go]; Hn == 1: [2go]) then chunk a .. b-1
    const int64_t m = (b - a) + no;
    int64_t kept = 0;
    for (int64_t u = m - 1; u >= 0; u--) {
        int64_t p;
        if (u >= no) p = OVP[ord[a + (u - no)]];
        else p = Hp[2 * go + (no - 1 - u)];
        if (g < 0 || L - p < g) kept++;
        else break;
        if (kept > 2) break;                       // positions ascend: every older entry is older still
    }
    if (zero && kept == 1) {
        bool z = true;
        const T* v = OVV + eL * dv;
        for (int r = 0; r < dv; r++) z = z && (v[r] == (T)0);
        if (z) kept = 0;
    }
    if (kept > 2) bad = true;
    if (check) {
        if (bad) atomicOr(fail, 1);
        return;
    }
    if (bad) { atomicOr(fail, 1); return; }        // (never reached after a passed check)
    if (ctl && ctl[0] == 1 && kept >= 1 && atomicAdd(ctl + 1, 1) == 0) return;   // (negative control: one group's commit dropped -> a stale slot)
    if (go < 0) {
        if (kept == 0) return;
        bool fr;
        go = claim12(Hh, hmask, h, &fr);
        if (go < 0) { atomicOr(fail, 2); return; }
        if (fr) atomicAdd(occ, 1ULL);
    }
    // the kept entries are the union's last `kept`: [m - 1] -> slot 0, [m - 2] -> slot 1
    int64_t p1 = 0; T v1[8];
    if (kept == 2) {
        const int64_t u = m - 2;
        if (u >= no) { const int64_t e = ord[a + (u - no)]; p1 = OVP[e]; for (int r = 0; r < dv; r++) v1[r] = OVV[e * dv + r]; }
        else { const int64_t sl = 2 * go + (no - 1 - u); p1 = Hp[sl]; for (int r = 0; r < dv; r++) v1[r] = HV[sl * dv + r]; }
    }
    if (kept >= 1) {
        Hp[2 * go] = L;
        for (int r = 0; r < dv; r++) HV[(2 * go) * dv + r] = OVV[eL * dv + r];
        for (int r = 0; r < dk; r++) HK[go * dk + r] = KL[r];
    }
    if (kept == 2) {
        Hp[2 * go + 1] = p1;
        for (int r = 0; r < dv; r++) HV[(2 * go + 1) * dv + r] = v1[r];
    }
    Hn[go] = (int8_t)kept;
}

// ---------------------------------------------------------------- build from canonical arrays
// groups: gst[G] first entry index of each hash group in the canonical (hash, pos) order, gn[G] its entry count (1 or
// 2, checked by the caller, one key per group checked by the caller)
template <typename T>
__global__ void k_build(const int64_t* __restrict__ pos, const T* __restrict__ K, const T* __restrict__ V,
                        const int64_t* __restrict__ hk, const int64_t* __restrict__ gst, const int64_t* __restrict__ gn,
                        int64_t G, int dk, int dv, int64_t* __restrict__ Hh, int8_t* __restrict__ Hn,
                        int64_t* __restrict__ Hp, T* __restrict__ HK, T* __restrict__ HV, int64_t hmask,
                        unsigned long long* __restrict__ occ, int32_t* __restrict__ fail) {
    const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i >= G) return;
    const int64_t a = gst[i], n = gn[i];
    const int64_t h = hk[a];
    if (h == HEMPTY || n < 1 || n > 2) { atomicOr(fail, 1); return; }
    bool fr;
    const int64_t s = claim12(Hh, hmask, h, &fr);
    if (s < 0 || !fr) { atomicOr(fail, 1); return; }
    atomicAdd(occ, 1ULL);
    const int64_t eL = a + n - 1;          // the latest (canonical order: ascending position within the group)
    Hp[2 * s] = pos[eL];
    for (int r = 0; r < dv; r++) HV[(2 * s) * dv + r] = V[eL * dv + r];
    for (int r = 0; r < dk; r++) HK[s * dk + r] = K[eL * dk + r];
    if (n == 2) {
        Hp[2 * s + 1] = pos[a];
        for (int r = 0; r < dv; r++) HV[(2 * s + 1) * dv + r] = V[a * dv + r];
    }
    Hn[s] = (int8_t)n;
}


// ---------------------------------------------------------------- lookups of the other evaluator paths
// ns5.cu k_lookup_lsm (gpu_frames5._lookup_lsm: the dense / safe rows of v7..v10) with the committed source O read from
// the table instead of the LSM parts; C (this chunk's entries, an lsm.Part) unchanged.  The same selection, value and
// certificate arithmetic operation for operation; the committed group's dmax is 0 by the table's invariant (one key).
template <typename T>
__device__ __forceinline__ int64_t gfind12(const int64_t* __restrict__ gh, int64_t G, int64_t h) {
    int64_t L = 0, R = G;
    while (L < R) { int64_t mid = L + (R - L) / 2; if (gh[mid] < h) L = mid + 1; else R = mid; }
    return (L < G && gh[L] == h) ? L : -1;
}
__device__ __forceinline__ int64_t latest_le12(const int64_t* __restrict__ pos, int64_t a, int64_t b, int64_t r) {
    int64_t L = a, R = b;
    while (L < R) { int64_t mid = L + (R - L) / 2; if (pos[mid] <= r) L = mid + 1; else R = mid; }
    return L - 1;
}
__device__ __forceinline__ int lsb12(float x) { int e; float m = frexpf(fabsf(x), &e);
    unsigned int mi = (unsigned int)ldexpf(m, 24); return e - 24 + (__ffs((int)mi) - 1); }
// (float64 builds: gen10's lsb10 / fma10 / MantBits10<double>, ns5.cu exact_dot at 53 bits)
__device__ __forceinline__ int lsb12(double x) { int e; double m = frexp(fabs(x), &e);
    unsigned long long mi = (unsigned long long)ldexp(m, 53); return e - 53 + (__ffsll((long long)mi) - 1); }
__device__ __forceinline__ float fma12(float a, float b, float c) { return __fmaf_rn(a, b, c); }
__device__ __forceinline__ double fma12(double a, double b, double c) { return __fma_rn(a, b, c); }
template <typename T> struct MantBits12;
template <> struct MantBits12<float> { static constexpr int v = 24; };
template <> struct MantBits12<double> { static constexpr int v = 53; };
template <typename T>
__device__ __forceinline__ bool exact_dot12(const T* k, const T* q, int dk, T& s) {
    bool ok = true; int emin = 1 << 20; double sabs = 0.0;
    s = k[0] * q[0];
    for (int j = 0; j < dk; j++) {
        T p = k[j] * q[j];
        if (j > 0) s = s + p;
        if (!isfinite((double)p)) ok = false;
        else if (p != (T)0) {
            if (fma12(k[j], q[j], -p) != (T)0) ok = false;
            int e = lsb12(p); emin = e < emin ? e : emin; sabs += fabs((double)p);
        }
    }
    if (!ok) return false;
    if (emin == (1 << 20)) return true;
    return sabs * (1.0 + 1e-9) < ldexp(1.0, emin + MantBits12<T>::v);
}

template <typename T>
__global__ void k_lookup_ht(const int64_t* __restrict__ Cpos, const T* __restrict__ CK, const T* __restrict__ CV,
                            const int64_t* __restrict__ Cgh, const int64_t* __restrict__ Cgst, const int64_t* __restrict__ Cgen,
                            const T* __restrict__ Ckr, const T* __restrict__ Cdm, int64_t CG,
                            const int64_t* __restrict__ Hh, const int8_t* __restrict__ Hn, const int64_t* __restrict__ Hp,
                            const T* __restrict__ HK, const T* __restrict__ HV, int64_t hmask,
                            const int64_t* __restrict__ qh, const T* __restrict__ q, const int64_t* __restrict__ r,
                            const T* __restrict__ qa, const int64_t* __restrict__ camd, int ncam, int dk, int dv,
                            T rho, int64_t cap, T U, int64_t nq, T* __restrict__ out, uint8_t* __restrict__ okv,
                            int32_t* __restrict__ fail, int32_t* __restrict__ coll) {
    int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i >= nq) return;
    int64_t h = qh[i], ri = r[i];
    T* o = out + i * dv;
    int64_t gc = CG ? gfind12<T>(Cgh, CG, h) : -1;
    int64_t go = probe12(Hh, hmask, h);
    const int no = go >= 0 ? (int)Hn[go] : 0;
    if (no == 0) go = -1;
    int64_t ca = 0, cb = 0;
    if (gc >= 0) { ca = Cgst[gc]; cb = Cgen[gc]; }
    int64_t ec = gc >= 0 ? latest_le12(Cpos, ca, cb, ri) : -1;
    int eo = -1;
    for (int k_ = 0; k_ < no; k_++) if (Hp[2 * go + (no - 1 - k_)] <= ri) eo = k_;
    bool hc = gc >= 0 && ec >= ca, ho = go >= 0 && eo >= 0;
    if (!hc && !ho) {
        okv[i] = 0;
        for (int j = 0; j < dv; j++) o[j] = (T)0;
        return;
    }
    okv[i] = 1;
    const int64_t po = ho ? Hp[2 * go + (no - 1 - eo)] : 0;
    bool fromC = hc && (!ho || Cpos[ec] > po);
    const T* ke; const T* ve; int64_t pe; int64_t p2 = -1; bool has2 = false;
    if (fromC) {
        ke = CK + ec * dk; ve = CV + ec * dv; pe = Cpos[ec];
        if (ec - 1 >= ca) { p2 = Cpos[ec - 1]; has2 = true; }
        if (ho && (!has2 || po > p2)) { p2 = po; has2 = true; }
    } else {
        ke = HK + go * dk; ve = HV + (2 * go + (no - 1 - eo)) * dv; pe = po;
        if (eo - 1 >= 0) { p2 = Hp[2 * go + (no - eo)]; has2 = true; }
        if (hc && (!has2 || Cpos[ec] > p2)) { p2 = Cpos[ec]; has2 = true; }
    }
    for (int j = 0; j < ncam; j++)
        if (ke[camd[j]] != qa[i * ncam + j]) { atomicOr(coll, 1); break; }
    const T* qi = q + i * dk;
    T s;
    bool c = exact_dot12<T>(ke, qi, dk, s);
    int64_t d0 = ri - pe;
    if (cap > 0 && d0 > cap) d0 = cap;
    T l0 = s - rho * (T)d0;
    T m = l0 > (T)0 ? l0 : (T)0;
    T ee = exp(l0 - m);
    T den = exp(-m) + ee;
    T w = ee / den;
    for (int j = 0; j < dv; j++) o[j] = w * ve[j];
    if (c && has2) {
        bool mixed = false;
        const T* kr = nullptr;
        if (gc >= 0) {
            const T* dm = Cdm + gc * dk;
            for (int j = 0; j < dk; j++) mixed = mixed || (dm[j] != (T)0);
            kr = Ckr + gc * dk;
        }
        if (go >= 0) {
            const T* ko = HK + go * dk;
            for (int j = 0; j < dk; j++) mixed = mixed || (kr && kr[j] != ko[j]);
        }
        if (!mixed) {
            int64_t d1 = ri - p2;
            if (cap > 0 && d1 > cap) d1 = cap;
            T l1 = s - rho * (T)d1;
            T tt = l1 - m;
            c = tt <= -U;
        } else {
            c = false;
        }
    }
    if (!c) atomicOr(fail, 1);
}

// ---------------------------------------------------------------- host entry points
#define G1(n) (unsigned)(((n) + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()

// overlay: Ch must hold EMPTY everywhere, Cmx zero.  Returns nothing; writes sid, ord (sorted entry indices), sk.
void overlay(torch::Tensor OVK, torch::Tensor OVF, int64_t NE, torch::Tensor camd, torch::Tensor Ch, torch::Tensor sid,
             torch::Tensor idx, torch::Tensor sk, torch::Tensor ord, torch::Tensor Cst, torch::Tensor Cen,
             torch::Tensor Cmx, torch::Tensor fail) {
    const c10::cuda::CUDAGuard guard(OVK.device());
    if (NE == 0) return;
    const int64_t cmask = Ch.size(0) - 1;
    const int dk = (int)(OVK.numel() / std::max<int64_t>(OVF.numel(), 1));
    int bits = 1;
    while ((1LL << bits) <= cmask + 1) bits++;
    const bool f64 = OVK.scalar_type() == torch::kFloat64;
    TORCH_CHECK(f64 || OVK.scalar_type() == torch::kFloat32, "float32 / float64 keys");
    if (f64)
        k_ovins<double><<<G1(NE)>>>(OVK.data_ptr<double>(), OVF.data_ptr<uint8_t>(), NE, dk, camd.data_ptr<int32_t>(),
                                    (int)camd.numel(), Ch.data_ptr<int64_t>(), cmask, sid.data_ptr<int32_t>(),
                                    idx.data_ptr<int32_t>(), fail.data_ptr<int32_t>());
    else
    k_ovins<float><<<G1(NE)>>>(OVK.data_ptr<float>(), OVF.data_ptr<uint8_t>(), NE, dk, camd.data_ptr<int32_t>(),
                               (int)camd.numel(), Ch.data_ptr<int64_t>(), cmask, sid.data_ptr<int32_t>(),
                               idx.data_ptr<int32_t>(), fail.data_ptr<int32_t>());
    at::cuda::cub::radix_sort_pairs<int32_t, int32_t>(sid.data_ptr<int32_t>(), sk.data_ptr<int32_t>(),
                                                      idx.data_ptr<int32_t>(), ord.data_ptr<int32_t>(), NE, false, 0, bits);
    k_ovseg<<<G1(NE)>>>(sk.data_ptr<int32_t>(), NE, cmask, Cst.data_ptr<int32_t>(), Cen.data_ptr<int32_t>());
    if (f64)
        k_ovmix<double><<<G1(NE)>>>(sk.data_ptr<int32_t>(), ord.data_ptr<int32_t>(), NE, cmask, Cst.data_ptr<int32_t>(),
                                    OVK.data_ptr<double>(), dk, Cmx.data_ptr<uint8_t>());
    else
    k_ovmix<float><<<G1(NE)>>>(sk.data_ptr<int32_t>(), ord.data_ptr<int32_t>(), NE, cmask, Cst.data_ptr<int32_t>(),
                               OVK.data_ptr<float>(), dk, Cmx.data_ptr<uint8_t>());
}

void commit(int64_t check, torch::Tensor sk, torch::Tensor ord, int64_t NE, torch::Tensor Ch, torch::Tensor Cen,
            torch::Tensor Cmx,
            torch::Tensor OVP, torch::Tensor OVK, torch::Tensor OVV, int64_t dk, int64_t dv, torch::Tensor Hh,
            torch::Tensor Hn, torch::Tensor Hp, torch::Tensor HK, torch::Tensor HV, int64_t g, int64_t zero,
            torch::Tensor occ, torch::Tensor fail, c10::optional<torch::Tensor> ctl) {
    const c10::cuda::CUDAGuard guard(OVK.device());
    if (NE == 0) return;
    TORCH_CHECK(dv <= 8, "dv <= 8");
    int32_t* cp = ctl.has_value() && ctl->numel() ? ctl->data_ptr<int32_t>() : nullptr;
    const bool f64 = OVK.scalar_type() == torch::kFloat64;
    TORCH_CHECK((f64 || OVK.scalar_type() == torch::kFloat32) && OVV.scalar_type() == OVK.scalar_type()
                && HK.scalar_type() == OVK.scalar_type() && HV.scalar_type() == OVK.scalar_type(), "one float type");
    if (f64)
        k_commit<double><<<G1(NE)>>>((int)check, sk.data_ptr<int32_t>(), ord.data_ptr<int32_t>(), NE, Ch.size(0) - 1,
                                Ch.data_ptr<int64_t>(), Cen.data_ptr<int32_t>(), Cmx.data_ptr<uint8_t>(), OVP.data_ptr<int64_t>(),
                                OVK.data_ptr<double>(), OVV.data_ptr<double>(), (int)dk, (int)dv, Hh.data_ptr<int64_t>(),
                                Hn.data_ptr<int8_t>(), Hp.data_ptr<int64_t>(), HK.data_ptr<double>(), HV.data_ptr<double>(),
                                Hh.size(0) - 1, g, (int)zero, (unsigned long long*)occ.data_ptr<int64_t>(),
                                fail.data_ptr<int32_t>(), cp);
    else
    k_commit<float><<<G1(NE)>>>((int)check, sk.data_ptr<int32_t>(), ord.data_ptr<int32_t>(), NE, Ch.size(0) - 1,
                                Ch.data_ptr<int64_t>(), Cen.data_ptr<int32_t>(), Cmx.data_ptr<uint8_t>(), OVP.data_ptr<int64_t>(),
                                OVK.data_ptr<float>(), OVV.data_ptr<float>(), (int)dk, (int)dv, Hh.data_ptr<int64_t>(),
                                Hn.data_ptr<int8_t>(), Hp.data_ptr<int64_t>(), HK.data_ptr<float>(), HV.data_ptr<float>(),
                                Hh.size(0) - 1, g, (int)zero, (unsigned long long*)occ.data_ptr<int64_t>(),
                                fail.data_ptr<int32_t>(), cp);
}

void build(torch::Tensor pos, torch::Tensor K, torch::Tensor V, torch::Tensor hk, torch::Tensor gst, torch::Tensor gn,
           torch::Tensor Hh, torch::Tensor Hn, torch::Tensor Hp, torch::Tensor HK, torch::Tensor HV, torch::Tensor occ,
           torch::Tensor fail) {
    const c10::cuda::CUDAGuard guard(Hh.device());
    const int64_t G = gst.size(0);
    if (G == 0) return;
    const bool f64 = K.scalar_type() == torch::kFloat64;
    TORCH_CHECK((f64 || K.scalar_type() == torch::kFloat32) && V.scalar_type() == K.scalar_type()
                && HK.scalar_type() == K.scalar_type() && HV.scalar_type() == K.scalar_type(), "one float type");
    if (f64)
        k_build<double><<<G1(G)>>>(pos.data_ptr<int64_t>(), K.data_ptr<double>(), V.data_ptr<double>(), hk.data_ptr<int64_t>(),
                              gst.data_ptr<int64_t>(), gn.data_ptr<int64_t>(), G, (int)K.size(1), (int)V.size(1),
                              Hh.data_ptr<int64_t>(), Hn.data_ptr<int8_t>(), Hp.data_ptr<int64_t>(), HK.data_ptr<double>(),
                              HV.data_ptr<double>(), Hh.size(0) - 1, (unsigned long long*)occ.data_ptr<int64_t>(),
                              fail.data_ptr<int32_t>());
    else
    k_build<float><<<G1(G)>>>(pos.data_ptr<int64_t>(), K.data_ptr<float>(), V.data_ptr<float>(), hk.data_ptr<int64_t>(),
                              gst.data_ptr<int64_t>(), gn.data_ptr<int64_t>(), G, (int)K.size(1), (int)V.size(1),
                              Hh.data_ptr<int64_t>(), Hn.data_ptr<int8_t>(), Hp.data_ptr<int64_t>(), HK.data_ptr<float>(),
                              HV.data_ptr<float>(), Hh.size(0) - 1, (unsigned long long*)occ.data_ptr<int64_t>(),
                              fail.data_ptr<int32_t>());
}

// C: [pos, K, V, ghash, gst, gen, kref, dmax, dead] (an lsm.Part's args)
std::vector<torch::Tensor> lookup_ht(std::vector<torch::Tensor> C, torch::Tensor Hh, torch::Tensor Hn, torch::Tensor Hp,
                                     torch::Tensor HK, torch::Tensor HV, torch::Tensor qh, torch::Tensor q, torch::Tensor r,
                                     torch::Tensor qa, torch::Tensor camd, double rho, int64_t cap, double U,
                                     torch::Tensor fail, torch::Tensor coll) {
    const c10::cuda::CUDAGuard guard(q.device());
    int64_t nq = q.size(0);
    int dk = (int)C[1].size(1), dv = (int)C[2].size(1);
    auto out = torch::empty({nq, dv}, q.options());
    auto okv = torch::empty({nq}, q.options().dtype(torch::kUInt8));
    if (nq == 0) return {out, okv};
    const bool f64 = q.scalar_type() == torch::kFloat64;
    TORCH_CHECK((f64 || q.scalar_type() == torch::kFloat32) && C.size() == 9);
    TORCH_CHECK(C[1].scalar_type() == q.scalar_type() && C[2].scalar_type() == q.scalar_type()
                && HK.scalar_type() == q.scalar_type() && HV.scalar_type() == q.scalar_type()
                && qa.scalar_type() == q.scalar_type(), "one float type");
    for (auto& t : C) TORCH_CHECK(t.is_contiguous());
    TORCH_CHECK(q.is_contiguous() && qa.is_contiguous() && q.size(1) == dk && qa.size(1) == camd.size(0));
    TORCH_CHECK(HK.numel() == Hh.numel() * dk && HV.numel() == 2 * Hh.numel() * dv);
    if (f64)
        k_lookup_ht<double><<<G1(nq)>>>(C[0].data_ptr<int64_t>(), C[1].data_ptr<double>(), C[2].data_ptr<double>(), C[3].data_ptr<int64_t>(),
        C[4].data_ptr<int64_t>(), C[5].data_ptr<int64_t>(), C[6].data_ptr<double>(), C[7].data_ptr<double>(), C[3].size(0),
        Hh.data_ptr<int64_t>(), Hn.data_ptr<int8_t>(), Hp.data_ptr<int64_t>(), HK.data_ptr<double>(), HV.data_ptr<double>(),
        Hh.size(0) - 1, qh.data_ptr<int64_t>(), q.data_ptr<double>(), r.data_ptr<int64_t>(), qa.data_ptr<double>(),
        camd.data_ptr<int64_t>(), (int)camd.size(0), dk, dv, rho, cap, U, nq, out.data_ptr<double>(),
        okv.data_ptr<uint8_t>(), fail.data_ptr<int32_t>(), coll.data_ptr<int32_t>());
    else
    k_lookup_ht<float><<<G1(nq)>>>(C[0].data_ptr<int64_t>(), C[1].data_ptr<float>(), C[2].data_ptr<float>(), C[3].data_ptr<int64_t>(),
        C[4].data_ptr<int64_t>(), C[5].data_ptr<int64_t>(), C[6].data_ptr<float>(), C[7].data_ptr<float>(), C[3].size(0),
        Hh.data_ptr<int64_t>(), Hn.data_ptr<int8_t>(), Hp.data_ptr<int64_t>(), HK.data_ptr<float>(), HV.data_ptr<float>(),
        Hh.size(0) - 1, qh.data_ptr<int64_t>(), q.data_ptr<float>(), r.data_ptr<int64_t>(), qa.data_ptr<float>(),
        camd.data_ptr<int64_t>(), (int)camd.size(0), dk, dv, (float)rho, cap, (float)U, nq, out.data_ptr<float>(),
        okv.data_ptr<uint8_t>(), fail.data_ptr<int32_t>(), coll.data_ptr<int32_t>());
    return {out, okv};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("overlay", &overlay);
    m.def("commit", &commit);
    m.def("build", &build);
    m.def("lookup_ht", &lookup_ht);
}
