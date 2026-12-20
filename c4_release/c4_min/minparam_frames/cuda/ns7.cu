// kernels for gpu_frames7 (evaluator v7).  *[draft -- AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.16
//
// entry_dot: the exact certificate's score of every cache entry of a constant-query head group, once per
// entry instead of once per (query row, head).  k_lookup_rows_add6 evaluates exact_dot(K[e], qc[g]) for the
// latest candidate e of every row; the value depends only on (e, g), so here it is evaluated by the SAME
// device function on the same operands for every entry e of group g (gid[e] == g) and stored (s, ok).
// k_lookup_rows_add7 is k_lookup_rows_add6 reading those instead of calling exact_dot: the same s and the
// same certificate bit, every other operation unchanged.  Compiled with --fmad=false.
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

template <typename T> struct MantBits;
template <> struct MantBits<float> { static constexpr int v = 24; };
template <> struct MantBits<double> { static constexpr int v = 53; };

__device__ __forceinline__ float fma_rn(float a, float b, float c) { return __fmaf_rn(a, b, c); }
__device__ __forceinline__ double fma_rn(double a, double b, double c) { return __fma_rn(a, b, c); }

// (verbatim from ns5.cu / ns6.cu)
__device__ __forceinline__ int lsb_exp(float x) {
    int e; float m = frexpf(fabsf(x), &e);
    unsigned int mi = (unsigned int)ldexpf(m, 24);
    return e - 24 + (__ffs((int)mi) - 1);
}
__device__ __forceinline__ int lsb_exp(double x) {
    int e; double m = frexp(fabs(x), &e);
    unsigned long long mi = (unsigned long long)ldexp(m, 53);
    return e - 53 + (__ffsll((long long)mi) - 1);
}

template <typename T>
__device__ bool exact_dot(const T* k, const T* q, int dk, T& s) {
    bool ok = true;
    int emin = 1 << 20;
    double sabs = 0.0;
    s = k[0] * q[0];
    for (int j = 0; j < dk; j++) {
        T p = k[j] * q[j];
        if (j > 0) s = s + p;
        if (!isfinite((double)p)) ok = false;
        else if (p != (T)0) {
            if (fma_rn(k[j], q[j], -p) != (T)0) ok = false;
            int e = lsb_exp(p);
            emin = e < emin ? e : emin;
            sabs += fabs((double)p);
        }
    }
    if (!ok) return false;
    if (emin == (1 << 20)) return true;
    return sabs * (1.0 + 1e-9) < ldexp(1.0, emin + MantBits<T>::v);
}

__device__ __forceinline__ int64_t latest_le(const int64_t* __restrict__ pos, int64_t a, int64_t b, int64_t r) {
    int64_t L = a, R = b;
    while (L < R) { int64_t mid = L + (R - L) / 2; if (pos[mid] <= r) L = mid + 1; else R = mid; }
    return L - 1;
}
template <typename T>
__device__ __forceinline__ T* xaddr(T* Xa, int64_t Na, T* Xs, int64_t Ns, int64_t enc, int64_t col, int64_t j) {
    int64_t idx = enc & ((1LL << 40) - 1);
    return (enc >> 40) ? (Xs + idx * Ns + j) : (Xa + idx * Na + col);
}

template <typename T>
__global__ void k_entry_dot(const T* __restrict__ K, const int64_t* __restrict__ gid, const T* __restrict__ qc,
                            int64_t n, int dk, T* __restrict__ es, uint8_t* __restrict__ ec) {
    int64_t e = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (e >= n) return;
    T s;
    bool c = exact_dot<T>(K + e * dk, qc + gid[e] * dk, dk, s);
    es[e] = s;
    ec[e] = c ? 1 : 0;
}

std::vector<torch::Tensor> entry_dot(torch::Tensor K, torch::Tensor gid, torch::Tensor qc) {
    const c10::cuda::CUDAGuard guard(K.device());
    int64_t n = K.size(0);
    int dk = (int)K.size(1);
    auto es = torch::empty({n}, K.options());
    auto ec = torch::empty({n}, K.options().dtype(torch::kUInt8));
    if (n == 0) return {es, ec};
    TORCH_CHECK(K.is_contiguous() && qc.is_contiguous() && gid.size(0) == n && qc.size(1) == dk);
    dim3 block(256), grid((unsigned)((n + 255) / 256));
    auto st = at::cuda::getCurrentCUDAStream();
    if (K.scalar_type() == torch::kFloat64)
        k_entry_dot<double><<<grid, block, 0, st>>>(K.data_ptr<double>(), gid.data_ptr<int64_t>(), qc.data_ptr<double>(), n, dk,
                                                   es.data_ptr<double>(), ec.data_ptr<uint8_t>());
    else
        k_entry_dot<float><<<grid, block, 0, st>>>(K.data_ptr<float>(), gid.data_ptr<int64_t>(), qc.data_ptr<float>(), n, dk,
                                                  es.data_ptr<float>(), ec.data_ptr<uint8_t>());
    return {es, ec};
}

#define NODESC 6
// k_lookup_rows_add6 (ns6.cu) with the latest candidate's (s, certificate) read from entry_dot's arrays
template <typename T>
__global__ void k_lookup_rows_add7(const int64_t* __restrict__ spos, const T* __restrict__ es, const uint8_t* __restrict__ ec,
                                   const T* __restrict__ V,
                                   const int64_t* __restrict__ gs, const int64_t* __restrict__ ge,
                                   const int64_t* __restrict__ pos, int64_t N, int G,
                                   const int64_t* __restrict__ rows, int64_t nr, const T* __restrict__ dmax,
                                   int dk, int dv, T rho, int64_t cap, T U,
                                   const int64_t* __restrict__ odesc, T* __restrict__ X, T* __restrict__ Xs, int64_t Ns,
                                   int32_t* __restrict__ fail, const uint8_t* __restrict__ sfl, int mo) {
    int64_t t = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    bool act = t < nr * (int64_t)G;
    int g = act ? (int)(t / nr) : -1;
    int64_t jj = act ? t - (int64_t)g * nr : 0;
    int64_t i = act ? (rows ? rows[jj] : jj) : 0;
    int64_t ri = act ? pos[i] : (int64_t)0x7fffffffffffffffLL;
    int g0 = __shfl_sync(0xffffffffu, g, 0);
    bool uni = __all_sync(0xffffffffu, !act || g == g0);
    int64_t e;
    if (uni && g0 >= 0) {
        int64_t rmin = ri;
        for (int o = 16; o > 0; o >>= 1) { int64_t v = __shfl_xor_sync(0xffffffffu, rmin, o); rmin = v < rmin ? v : rmin; }
        int64_t a0 = gs[g0], b0 = ge[g0];
        int64_t e0 = 0;
        if ((threadIdx.x & 31) == 0) e0 = latest_le(spos, a0, b0, rmin);
        e0 = __shfl_sync(0xffffffffu, e0, 0);
        e = e0;
        int steps = 0;
        while (act && e + 1 < b0 && spos[e + 1] <= ri && steps < 64) { e++; steps++; }
        if (act && steps == 64) e = latest_le(spos, e, b0, ri);
    } else {
        e = act ? latest_le(spos, gs[g], ge[g], ri) : 0;
    }
    if (!act) return;
    const int64_t* od = odesc + g * NODESC;
    T qx = *xaddr<T>(X, N, Xs, Ns, od[5], i, jj);
    if (!isfinite((double)qx)) { atomicOr(fail, 1); return; }
    int64_t a = gs[g];
    if (e < a) {
        // no candidate: v4 adds nothing; a store-first output lane (gen7.first_touch: not zero-filled) gets
        // the 0 the fill would have left
        if (sfl) {
            const int64_t* oaddr = (const int64_t*)od[4];
            for (int k = 0; k < (int)od[2]; k++)
                if (sfl[(int64_t)g * mo + k]) *xaddr<T>(X, N, Xs, Ns, oaddr[k], i, jj) = (T)0;
        }
        return;
    }
    T s = es[e];
    bool c = ec[e] != 0;
    int64_t d0 = ri - spos[e];
    if (cap > 0 && d0 > cap) d0 = cap;
    T l0 = s - rho * (T)d0;
    T m = l0 > (T)0 ? l0 : (T)0;
    if (c && e - 1 >= a) {
        int64_t d1 = ri - spos[e - 1];
        if (cap > 0 && d1 > cap) d1 = cap;
        const T* dm = dmax + (int64_t)g * dk;
        bool mixed = false;
        for (int j = 0; j < dk; j++) mixed = mixed || (dm[j] != (T)0);
        if (!mixed) {
            T l1 = s - rho * (T)d1;
            T tt = l1 - m;
            c = tt <= -U;
        } else {
            c = false;
        }
    }
    if (!c) { atomicOr(fail, 1); return; }
    T ee = exp(l0 - m);
    T den = exp(-m) + ee;
    T w = ee / den;
    const T* ve = V + e * dv;
    const int64_t* olane = (const int64_t*)od[0];
    const T* ow = (const T*)od[1];
    int OUT = (int)od[2], P = (int)od[3];
    const int64_t* oaddr = (const int64_t*)od[4];
    for (int k = 0; k < OUT; k++) {
        const int64_t* lk = olane + (int64_t)k * P;
        const T* wk = ow + (int64_t)k * P;
        T acc = wk[0] * (w * ve[lk[0]]);
        for (int p = 1; p < P; p++) acc = acc + wk[p] * (w * ve[lk[p]]);
        T* xp = xaddr<T>(X, N, Xs, Ns, oaddr[k], i, jj);
        if (sfl && sfl[(int64_t)g * mo + k]) *xp = (T)0 + acc;     // store-first: the add onto the 0 fill
        else *xp = *xp + acc;
    }
}

void lookup_rows_add7(torch::Tensor spos, torch::Tensor es, torch::Tensor ec, torch::Tensor V, torch::Tensor gs,
                      torch::Tensor ge, torch::Tensor pos, c10::optional<torch::Tensor> rows, torch::Tensor dmax,
                      int64_t dk, double rho, int64_t cap, double U, torch::Tensor odesc, torch::Tensor X,
                      torch::Tensor Xs, torch::Tensor fail, c10::optional<torch::Tensor> sfl) {
    const c10::cuda::CUDAGuard guard(X.device());
    const uint8_t* sp = sfl.has_value() ? sfl->data_ptr<uint8_t>() : nullptr;
    int mo = sfl.has_value() ? (int)sfl->size(1) : 0;
    TORCH_CHECK(!sfl.has_value() || (sfl->size(0) == gs.size(0) && sfl->is_contiguous()));
    int64_t N = X.size(1);
    int G = (int)gs.size(0);
    int dv = (int)V.size(1);
    int64_t nr = rows.has_value() ? rows->size(0) : N;
    if (nr == 0 || G == 0) return;
    int64_t Ns = Xs.numel() ? Xs.size(1) : 0;
    TORCH_CHECK(pos.size(0) == N && odesc.size(1) == NODESC && es.size(0) == spos.size(0) && ec.size(0) == spos.size(0));
    TORCH_CHECK(!rows.has_value() || Ns == 0 || Ns == nr);
    TORCH_CHECK(V.is_contiguous() && dmax.is_contiguous() && X.is_contiguous() && dmax.size(1) == dk);
    int64_t tot = nr * (int64_t)G;
    dim3 block(256), grid((unsigned)((tot + 255) / 256));
    auto st = at::cuda::getCurrentCUDAStream();
    const int64_t* rp = rows.has_value() ? rows->data_ptr<int64_t>() : nullptr;
    if (X.scalar_type() == torch::kFloat64)
        k_lookup_rows_add7<double><<<grid, block, 0, st>>>(spos.data_ptr<int64_t>(), es.data_ptr<double>(), ec.data_ptr<uint8_t>(),
            V.data_ptr<double>(), gs.data_ptr<int64_t>(), ge.data_ptr<int64_t>(), pos.data_ptr<int64_t>(), N, G, rp, nr,
            dmax.data_ptr<double>(), (int)dk, dv, rho, cap, U, odesc.data_ptr<int64_t>(),
            X.data_ptr<double>(), Xs.numel() ? Xs.data_ptr<double>() : nullptr, Ns, fail.data_ptr<int32_t>(), sp, mo);
    else
        k_lookup_rows_add7<float><<<grid, block, 0, st>>>(spos.data_ptr<int64_t>(), es.data_ptr<float>(), ec.data_ptr<uint8_t>(),
            V.data_ptr<float>(), gs.data_ptr<int64_t>(), ge.data_ptr<int64_t>(), pos.data_ptr<int64_t>(), N, G, rp, nr,
            dmax.data_ptr<float>(), (int)dk, dv, (float)rho, cap, (float)U, odesc.data_ptr<int64_t>(),
            X.data_ptr<float>(), Xs.numel() ? Xs.data_ptr<float>() : nullptr, Ns, fail.data_ptr<int32_t>(), sp, mo);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("entry_dot", &entry_dot);
    m.def("lookup_rows_add7", &lookup_rows_add7);
}
