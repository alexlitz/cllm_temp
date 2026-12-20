// kernels for gpu_frames6 (evaluator v6).  *[draft -- AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.15
//
// flag_mask: the stacked flag map of an attention sublayer and its support test in one pass.
// v4/v5: fl = splin(X) (H x N floats), m = fl != 0, cnt = m.sum(1).  Here each row's H flag values are
// computed with splin's arithmetic (acc = w0*x0; acc = acc + wp*xp for p = 1..P-1 including the zero
// padding terms; acc + b), compared with 0 (a NaN counts as non-zero, as `!=`), and only the boolean
// mask and the per-head counts are written.  Compiled with --fmad=false (no contraction).
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

template <typename T>
__global__ void k_flag_mask(const T* __restrict__ X, int64_t N, const int64_t* __restrict__ lane,
                            const T* __restrict__ w, const T* __restrict__ b, int P, int H,
                            bool* __restrict__ mask, unsigned long long* __restrict__ cnt) {
    int64_t c = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    bool act = c < N;
    for (int j = 0; j < H; j++) {
        bool m = false;
        if (act) {
            const int64_t* lj = lane + (int64_t)j * P;
            const T* wj = w + (int64_t)j * P;
            T acc = wj[0] * X[lj[0] * N + c];
            for (int p = 1; p < P; p++) acc = acc + wj[p] * X[lj[p] * N + c];
            if (b) acc = acc + b[j];
            m = acc != (T)0;
            mask[(int64_t)j * N + c] = m;
        }
        unsigned bal = __ballot_sync(0xffffffffu, m);
        if ((threadIdx.x & 31) == 0 && bal) atomicAdd(cnt + j, (unsigned long long)__popc(bal));
    }
}

std::vector<torch::Tensor> flag_mask(torch::Tensor X, torch::Tensor lane, torch::Tensor w, c10::optional<torch::Tensor> b) {
    const c10::cuda::CUDAGuard guard(X.device());
    int64_t N = X.size(1);
    int H = (int)lane.size(0), P = (int)lane.size(1);
    auto mask = torch::empty({H, N}, X.options().dtype(torch::kBool));
    auto cnt = torch::zeros({H}, X.options().dtype(torch::kInt64));
    if (N == 0 || H == 0) return {mask, cnt};
    TORCH_CHECK(X.is_contiguous() && lane.is_contiguous() && w.is_contiguous());
    dim3 block(256), grid((unsigned)((N + 255) / 256));
    auto st = at::cuda::getCurrentCUDAStream();
    auto cp = reinterpret_cast<unsigned long long*>(cnt.data_ptr<int64_t>());
    if (X.scalar_type() == torch::kFloat64)
        k_flag_mask<double><<<grid, block, 0, st>>>(X.data_ptr<double>(), N, lane.data_ptr<int64_t>(), w.data_ptr<double>(),
            b.has_value() ? b->data_ptr<double>() : nullptr, P, H, mask.data_ptr<bool>(), cp);
    else
        k_flag_mask<float><<<grid, block, 0, st>>>(X.data_ptr<float>(), N, lane.data_ptr<int64_t>(), w.data_ptr<float>(),
            b.has_value() ? b->data_ptr<float>() : nullptr, P, H, mask.data_ptr<bool>(), cp);
    return {mask, cnt};
}


// merge_vis: a merged chunk carries the input rows of tool requests that come LATER in the chunk (at their
// reserved positions, below every stream position).  A memory query of a row before such a request's
// boundary row b_j must not have any of that request's input rows among its candidates (in the serial
// loop they do not exist yet).  Input rows are the chunk part's entries with position < pstart (the
// first stream position); in a hash group (sorted by position) they come first.  viol = 1 if some query
// row (qrow = r - pstart + nskip) < b_j has a candidate (position <= r) in [plo_j, phi_j).
__global__ void k_merge_vis(const int64_t* __restrict__ cpos, const int64_t* __restrict__ cgh, const int64_t* __restrict__ cgst,
                            const int64_t* __restrict__ cgen, int64_t G, const int64_t* __restrict__ qh,
                            const int64_t* __restrict__ r, int64_t nq, const int64_t* __restrict__ plo,
                            const int64_t* __restrict__ phi, const int64_t* __restrict__ bq, int nreq,
                            int64_t pstart, int64_t nskip, int32_t* __restrict__ viol) {
    int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i >= nq || G == 0) return;
    int64_t h = qh[i], ri = r[i];
    int64_t L = 0, R = G;
    while (L < R) { int64_t mid = (L + R) >> 1; if (cgh[mid] < h) L = mid + 1; else R = mid; }
    if (L >= G || cgh[L] != h) return;
    int64_t qrow = ri >= pstart ? ri - pstart + nskip : -1;   // (-1: not a stream row -- checked conservatively)
    for (int64_t e = cgst[L]; e < cgen[L] && cpos[e] < pstart && cpos[e] <= ri; e++) {
        int64_t p = cpos[e];
        for (int j = 0; j < nreq; j++)
            if (p >= plo[j] && p < phi[j] && (qrow < 0 || qrow < bq[j])) { atomicOr(viol, 1); return; }
    }
}

void merge_vis(torch::Tensor cpos, torch::Tensor cgh, torch::Tensor cgst, torch::Tensor cgen, torch::Tensor qh,
               torch::Tensor r, torch::Tensor tab, int64_t pstart, int64_t nskip, torch::Tensor viol) {
    const c10::cuda::CUDAGuard guard(qh.device());
    int64_t nq = qh.size(0), G = cgh.size(0);
    int nreq = (int)tab.size(1);
    if (nq == 0 || G == 0 || nreq == 0) return;
    TORCH_CHECK(tab.size(0) == 3 && tab.is_contiguous());
    dim3 block(256), grid((unsigned)((nq + 255) / 256));
    auto st = at::cuda::getCurrentCUDAStream();
    const int64_t* t = tab.data_ptr<int64_t>();
    k_merge_vis<<<grid, block, 0, st>>>(cpos.data_ptr<int64_t>(), cgh.data_ptr<int64_t>(), cgst.data_ptr<int64_t>(),
        cgen.data_ptr<int64_t>(), G, qh.data_ptr<int64_t>(), r.data_ptr<int64_t>(), nq, t, t + nreq, t + 2 * nreq, nreq,
        pstart, nskip, viol.data_ptr<int32_t>());
}

// ---- k_lookup_rows_add6: ns5.cu's k_lookup_rows_add (helpers copied verbatim) without the local o[] array
__device__ __forceinline__ int64_t latest_le(const int64_t* __restrict__ pos, int64_t a, int64_t b, int64_t r) {
    int64_t L = a, R = b;
    while (L < R) { int64_t mid = L + (R - L) / 2; if (pos[mid] <= r) L = mid + 1; else R = mid; }
    return L - 1;                                      // < a: none
}
template <typename T>
__device__ __forceinline__ T* xaddr(T* Xa, int64_t Na, T* Xs, int64_t Ns, int64_t enc, int64_t col, int64_t j) {
    int64_t idx = enc & ((1LL << 40) - 1);
    return (enc >> 40) ? (Xs + idx * Ns + j) : (Xa + idx * Na + col);
}


template <typename T> struct MantBits;
template <> struct MantBits<float> { static constexpr int v = 24; };
template <> struct MantBits<double> { static constexpr int v = 53; };

__device__ __forceinline__ float fma_rn(float a, float b, float c) { return __fmaf_rn(a, b, c); }
__device__ __forceinline__ double fma_rn(double a, double b, double c) { return __fma_rn(a, b, c); }

// exponent of the lowest set bit of a finite non-zero x
__device__ __forceinline__ int lsb_exp(float x) {
    int e; float m = frexpf(fabsf(x), &e);               // x = m * 2^e, m in [0.5, 1)
    unsigned int mi = (unsigned int)ldexpf(m, 24);        // exact 24-bit integer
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
    if (emin == (1 << 20)) return true;                   // every product 0
    // sum |p| < 2^(emin + M), with a relative margin for the double accumulation of sabs
    return sabs * (1.0 + 1e-9) < ldexp(1.0, emin + MantBits<T>::v);
}

#define NODESC 6
#define MAXDV 64
template <typename T>
__global__ void k_lookup_rows_add6(const int64_t* __restrict__ spos, const T* __restrict__ K, const T* __restrict__ V,
                                  const int64_t* __restrict__ gs, const int64_t* __restrict__ ge,
                                  const T* __restrict__ qc, const int64_t* __restrict__ pos, int64_t N, int G,
                                  const int64_t* __restrict__ rows, int64_t nr,
                                  const T* __restrict__ kref, const T* __restrict__ dmax,
                                  int dk, int dv, T rho, int64_t cap, T U,
                                  const int64_t* __restrict__ odesc, T* __restrict__ X, T* __restrict__ Xs, int64_t Ns,
                                  int32_t* __restrict__ fail) {
    int64_t t = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    bool act = t < nr * (int64_t)G;
    int g = act ? (int)(t / nr) : -1;
    int64_t jj = act ? t - (int64_t)g * nr : 0;
    int64_t i = act ? (rows ? rows[jj] : jj) : 0;          // the query row (residual column)
    int64_t ri = act ? pos[i] : (int64_t)0x7fffffffffffffffLL;
    // the latest entry with position <= ri in [a, b): one binary search per warp at the warp's smallest
    // query position, then a forward scan per lane (the same index a per-lane binary search finds:
    // entries are position-sorted, so the answer for ri >= rmin is at or after the one for rmin)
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
    const T* qi = qc + (int64_t)g * dk;
    T qx = *xaddr<T>(X, N, Xs, Ns, od[5], i, jj);
    if (!isfinite((double)qx)) { atomicOr(fail, 1); return; }
    int64_t a = gs[g];
    if (e < a) return;                                    // no candidate: v4 adds nothing (mask)
    const T* ke = K + e * dk;
    T s;
    bool c = exact_dot<T>(ke, qi, dk, s);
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
            c = false;                                    // (mixed groups: the safe path decides)
        }
    }
    if (!c) { atomicOr(fail, 1); return; }
    T ee = exp(l0 - m);
    T den = exp(-m) + ee;
    T w = ee / den;
    const T* ve = V + e * dv;
    // v5 kept o[j] = w * ve[j] in a local array; here each o[j] is the same product, formed where it is used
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
        *xp = *xp + acc;
    }
}

// rows: optional query rows (step heads: the step rows st; column jj of Xs); addresses encoded home << 40 | idx
void lookup_rows_add6(torch::Tensor spos, torch::Tensor K, torch::Tensor V, torch::Tensor gs, torch::Tensor ge,
                     torch::Tensor qc, torch::Tensor pos, c10::optional<torch::Tensor> rows, torch::Tensor kref,
                     torch::Tensor dmax, double rho, int64_t cap, double U, torch::Tensor odesc, torch::Tensor X,
                     torch::Tensor Xs, torch::Tensor fail) {
    const c10::cuda::CUDAGuard guard(X.device());
    int64_t N = X.size(1);
    int G = (int)gs.size(0);
    int dk = (int)K.size(1), dv = (int)V.size(1);
    int64_t nr = rows.has_value() ? rows->size(0) : N;
    if (nr == 0 || G == 0) return;
    int64_t Ns = Xs.numel() ? Xs.size(1) : 0;
    TORCH_CHECK(dv <= MAXDV && pos.size(0) == N && qc.size(0) == G && qc.size(1) == dk && odesc.size(1) == NODESC);
    TORCH_CHECK(!rows.has_value() || Ns == 0 || Ns == nr);
    TORCH_CHECK(K.is_contiguous() && V.is_contiguous() && qc.is_contiguous() && dmax.is_contiguous() && X.is_contiguous());
    int64_t tot = nr * (int64_t)G;
    dim3 block(256), grid((unsigned)((tot + 255) / 256));
    auto st = at::cuda::getCurrentCUDAStream();
    const int64_t* rp = rows.has_value() ? rows->data_ptr<int64_t>() : nullptr;
    if (X.scalar_type() == torch::kFloat64)
        k_lookup_rows_add6<double><<<grid, block, 0, st>>>(spos.data_ptr<int64_t>(), K.data_ptr<double>(), V.data_ptr<double>(),
            gs.data_ptr<int64_t>(), ge.data_ptr<int64_t>(), qc.data_ptr<double>(), pos.data_ptr<int64_t>(), N, G, rp, nr,
            kref.data_ptr<double>(), dmax.data_ptr<double>(), dk, dv, rho, cap, U, odesc.data_ptr<int64_t>(),
            X.data_ptr<double>(), Xs.numel() ? Xs.data_ptr<double>() : nullptr, Ns, fail.data_ptr<int32_t>());
    else
        k_lookup_rows_add6<float><<<grid, block, 0, st>>>(spos.data_ptr<int64_t>(), K.data_ptr<float>(), V.data_ptr<float>(),
            gs.data_ptr<int64_t>(), ge.data_ptr<int64_t>(), qc.data_ptr<float>(), pos.data_ptr<int64_t>(), N, G, rp, nr,
            kref.data_ptr<float>(), dmax.data_ptr<float>(), dk, dv, (float)rho, cap, (float)U, odesc.data_ptr<int64_t>(),
            X.data_ptr<float>(), Xs.numel() ? Xs.data_ptr<float>() : nullptr, Ns, fail.data_ptr<int32_t>());
}


// hash_cols: gpu_frames._hash_cols in one kernel -- c = cols + 0 (the same add: -0 -> +0), the value's bits
// (float64: as int64; float32: as int32, sign-extended as torch's .to(int64)), then per column
// h = (h ^ b) * M1 (int64, wrapping), h = h ^ (h >> 29) (arithmetic shift), from h0 = 0x2545F4914F6CDD1D.
template <typename T>
__global__ void k_hash_cols(const T* __restrict__ c, int64_t n, int k, int64_t* __restrict__ h) {
    int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    long long hh = 0x2545F4914F6CDD1DLL;
    const unsigned long long M1 = (unsigned long long)(-7046029254386353131LL);
    for (int j = 0; j < k; j++) {
        T v = c[i * k + j] + (T)0;
        long long b;
        if (sizeof(T) == 8) b = __double_as_longlong((double)v);
        else b = (long long)__float_as_int((float)v);
        hh = (long long)((unsigned long long)(hh ^ b) * M1);
        hh = hh ^ (hh >> 29);
    }
    h[i] = hh;
}

torch::Tensor hash_cols(torch::Tensor cols) {
    const c10::cuda::CUDAGuard guard(cols.device());
    auto c = cols.contiguous();
    int64_t n = c.size(0);
    int k = (int)c.size(1);
    auto h = torch::empty({n}, c.options().dtype(torch::kInt64));
    if (n == 0) return h;
    dim3 block(256), grid((unsigned)((n + 255) / 256));
    auto st = at::cuda::getCurrentCUDAStream();
    if (c.scalar_type() == torch::kFloat64)
        k_hash_cols<double><<<grid, block, 0, st>>>(c.data_ptr<double>(), n, k, h.data_ptr<int64_t>());
    else {
        TORCH_CHECK(c.scalar_type() == torch::kFloat32);
        k_hash_cols<float><<<grid, block, 0, st>>>(c.data_ptr<float>(), n, k, h.data_ptr<int64_t>());
    }
    return h;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("hash_cols", &hash_cols);
    m.def("lookup_rows_add6", &lookup_rows_add6);
    m.def("flag_mask", &flag_mask);
    m.def("merge_vis", &merge_vis);
}
