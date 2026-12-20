// fused kernels for gpu_frames5 (evaluator v5) on the compact residual Xa[lane, row] of gpu_frames4.
// *[draft -- AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.13
//
// Every value is computed by the same floating-point operations, in the same order, as the
// gpu_frames2 / gpu_frames4 code it replaces (splin: acc = w0*x0, acc = acc + wp*xp for p = 1..P-1
// including the zero-weight padding terms, then acc + b if the map has a bias; ffn_act's activations;
// the residual add: one addition x + y).  Compiled with --fmad=false like splin.cu / ns3.cu, so no
// multiply-add contraction differs.  What changes is only which thread does it and that the
// intermediate values stay in registers / local memory instead of global arrays.
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#define MAXH 128

// one FFN sublayer's non-step part, as device pointers + sizes (int64 descriptor row)
// fields: 0 win_lane 1 win_w 2 win_b 3 H 4 Pin 5 wg_lane 6 wg_w 7 wg_b 8 Pg 9 kind 10 swrow
//         11 wo_lane 12 wo_w 13 OUT 14 Po 15 outl 16 masked 17 C (double bits)
#define NDESC 18

template <typename T>
__device__ __forceinline__ T splin_row(const T* __restrict__ X, int64_t N, int64_t c, const int64_t* lane,
                                       const T* w, const T* b, int P, int64_t j) {
    const int64_t* lj = lane + j * P;
    const T* wj = w + j * P;
    T acc = wj[0] * X[lj[0] * N + c];
    for (int p = 1; p < P; p++) acc = acc + wj[p] * X[lj[p] * N + c];
    if (b) acc = acc + b[j];
    return acc;
}

template <typename T>
__global__ void k_ffn_run(T* __restrict__ X, int64_t N, const int64_t* __restrict__ desc, int nsub,
                          int64_t step_lane, int32_t* __restrict__ viol) {
    int64_t c = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (c >= N) return;
    T h[MAXH];
    for (int s = 0; s < nsub; s++) {
        const int64_t* d = desc + s * NDESC;
        bool masked = d[16] != 0;
        T sv = X[step_lane * N + c];
        if (masked) {
            if (sv != (T)0) continue;                 // a step row: its sublayer runs in the step part
        } else if (sv != (T)0) {
            atomicOr(viol, 1);                        // v4's "step rows before the step lane is final"
        }
        const int64_t* wl = (const int64_t*)d[0];
        const T* ww = (const T*)d[1];
        const T* wb = (const T*)d[2];
        int H = (int)d[3], Pin = (int)d[4];
        const int64_t* gl = (const int64_t*)d[5];
        const T* gw = (const T*)d[6];
        const T* gb = (const T*)d[7];
        int Pg = (int)d[8];
        const int8_t* kind = (const int8_t*)d[9];
        const int64_t* swrow = (const int64_t*)d[10];
        const int64_t* ol = (const int64_t*)d[11];
        const T* ow = (const T*)d[12];
        int OUT = (int)d[13], Po = (int)d[14];
        const int64_t* outl = (const int64_t*)d[15];
        double Cd = __longlong_as_double((long long)d[17]);
        T C = (T)Cd;
        for (int u = 0; u < H; u++) {
            T p = splin_row<T>(X, N, c, wl, ww, wb, Pin, u);
            T r = (T)0;
            switch (kind[u]) {
                case 1: r = (p < (T)0) ? (T)0 : p; break;
                case 2: r = p; break;
                case 3: { T a = p + C; r = a - C; } break;
                case 4: { T g = splin_row<T>(X, N, c, gl, gw, gb, Pg, swrow[u]);
                          T t = (T)1 + exp(-g); T sg = g / t; r = sg * p; } break;
                default: break;
            }
            h[u] = r;
        }
        // every unit read the residual before any output of this sublayer is added (as v4)
        for (int j = 0; j < OUT; j++) {
            const int64_t* lj = ol + (int64_t)j * Po;
            const T* wj = ow + (int64_t)j * Po;
            T acc = wj[0] * h[lj[0]];
            for (int p = 1; p < Po; p++) acc = acc + wj[p] * h[lj[p]];
            T* xp = X + outl[j] * N + c;
            *xp = *xp + acc;
        }
    }
}

void ffn_run(torch::Tensor X, torch::Tensor desc, int64_t step_lane, torch::Tensor viol) {
    const c10::cuda::CUDAGuard guard(X.device());
    int64_t N = X.size(1);
    int nsub = (int)desc.size(0);
    if (N == 0 || nsub == 0) return;
    TORCH_CHECK(desc.size(1) == NDESC && desc.is_contiguous() && X.is_contiguous());
    dim3 block(128), grid((unsigned)((N + 127) / 128));
    auto st = at::cuda::getCurrentCUDAStream();
    if (X.scalar_type() == torch::kFloat64)
        k_ffn_run<double><<<grid, block, 0, st>>>(X.data_ptr<double>(), N, desc.data_ptr<int64_t>(), nsub, step_lane, viol.data_ptr<int32_t>());
    else
        k_ffn_run<float><<<grid, block, 0, st>>>(X.data_ptr<float>(), N, desc.data_ptr<int64_t>(), nsub, step_lane, viol.data_ptr<int32_t>());
}


// unembedding + argmax per row: logit_t = splin row t of U (same ops as splin), the first maximal
// index as torch.argmax (a NaN counts as maximal; the first NaN wins), mapped through out_ids
template <typename T>
__global__ void k_unembed_argmax(const T* __restrict__ X, int64_t N, const int64_t* __restrict__ lane,
                                 const T* __restrict__ w, const T* __restrict__ b, int P, int64_t out,
                                 const int64_t* __restrict__ out_ids, int16_t* __restrict__ pred) {
    int64_t c = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (c >= N) return;
    T best = splin_row<T>(X, N, c, lane, w, b, P, 0);
    int64_t bi = 0;
    bool bnan = best != best;
    for (int64_t t = 1; t < out && !bnan; t++) {
        T v = splin_row<T>(X, N, c, lane, w, b, P, t);
        if (v != v) { bi = t; bnan = true; }
        else if (v > best) { best = v; bi = t; }
    }
    pred[c] = (int16_t)out_ids[bi];
}

torch::Tensor unembed_argmax(torch::Tensor X, torch::Tensor lane, torch::Tensor w, c10::optional<torch::Tensor> b,
                             torch::Tensor out_ids) {
    const c10::cuda::CUDAGuard guard(X.device());
    int64_t N = X.size(1), out = lane.size(0);
    int P = (int)lane.size(1);
    auto pred = torch::empty({N}, X.options().dtype(torch::kInt16));
    if (N == 0) return pred;
    TORCH_CHECK(out > 0 && X.is_contiguous());
    dim3 block(128), grid((unsigned)((N + 127) / 128));
    auto st = at::cuda::getCurrentCUDAStream();
    if (X.scalar_type() == torch::kFloat64)
        k_unembed_argmax<double><<<grid, block, 0, st>>>(X.data_ptr<double>(), N, lane.data_ptr<int64_t>(), w.data_ptr<double>(),
            b.has_value() ? b->data_ptr<double>() : nullptr, P, out, out_ids.data_ptr<int64_t>(), pred.data_ptr<int16_t>());
    else
        k_unembed_argmax<float><<<grid, block, 0, st>>>(X.data_ptr<float>(), N, lane.data_ptr<int64_t>(), w.data_ptr<float>(),
            b.has_value() ? b->data_ptr<float>() : nullptr, P, out, out_ids.data_ptr<int64_t>(), pred.data_ptr<int16_t>());
    return pred;
}

// ---------------------------------------------------------------------------------------------
// Winner-first softmax1 + ALiBi lookup with an EXACT certificate for groups of bit-identical keys.
// As ns3.cu k_lookup_win (same output arithmetic), plus:
//  (1) the score s = K_e . q is certified to be computed exactly in ANY summation order: every
//      product k_j*q_j is exact (fma(k, q, -p) == 0) and all products are multiples of 2^e with
//      sum |p_j| < 2^(e + mantissa bits), so every partial sum of every order is representable.
//      Then v2's score (einsum, whatever its order) equals s bit for bit.  If this fails the query
//      is NOT certified (cert 0) -- v3 assumed it.
//  (2) when every key of the group is bit-identical (dmax == 0) every older candidate has the same
//      exact score s, so v2's logit for the second-newest one is exactly fl(s - fl(rho*d1)) and
//      v2's exponent argument fl(l1 - m); if that is <= -U (the device's exp underflow point) its
//      weight is exactly 0, and every older candidate's too (d >= d1, rounding is monotone).  No
//      rounding slack is needed because the same operations are evaluated.  Otherwise the v3
//      bound with its slack decides.
// fail: set to 1 if some query with a candidate is not certified (the caller re-evaluates).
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

template <typename T>
__global__ void k_lookup_win5(const int64_t* __restrict__ spos, const T* __restrict__ K, const T* __restrict__ V,
                              const int64_t* __restrict__ lo, const int64_t* __restrict__ hi,
                              const T* __restrict__ q, int64_t qstride, const int64_t* __restrict__ r,
                              const T* __restrict__ kref, const T* __restrict__ dmax, const int64_t* __restrict__ gq,
                              int dk, int dv, T rho, int64_t cap, T U, T eps, int64_t nq,
                              T* __restrict__ out, int64_t* __restrict__ last, uint8_t* __restrict__ cert,
                              int32_t* __restrict__ fail) {
    int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i >= nq) return;
    int64_t a = lo[i], b = hi[i], ri = r[i];
    int64_t L = a, R = b;
    while (L < R) {
        int64_t mid = L + (R - L) / 2;
        if (spos[mid] <= ri) L = mid + 1; else R = mid;
    }
    int64_t e = L - 1;
    T* o = out + i * dv;
    if (e < a) {
        last[i] = -1;
        cert[i] = 1;
        for (int j = 0; j < dv; j++) o[j] = (T)0;
        return;
    }
    last[i] = e;
    const T* qi = q + i * qstride;
    const T* ke = K + e * dk;
    T s;
    bool exact = exact_dot<T>(ke, qi, dk, s);
    int64_t d0 = ri - spos[e];
    if (cap > 0 && d0 > cap) d0 = cap;
    T l0 = s - rho * (T)d0;
    T m = l0 > (T)0 ? l0 : (T)0;
    T ee = exp(l0 - m);
    T den = exp(-m) + ee;
    T w = ee / den;
    const T* ve = V + e * dv;
    for (int j = 0; j < dv; j++) o[j] = w * ve[j];
    bool c = exact;
    if (c && e - 1 >= a) {
        int64_t d1 = ri - spos[e - 1];
        if (cap > 0 && d1 > cap) d1 = cap;
        const T* kr = kref + gq[i] * dk;
        const T* dm = dmax + gq[i] * dk;
        bool mixed = false;
        for (int j = 0; j < dk; j++) mixed = mixed || (dm[j] != (T)0);
        if (!mixed) {
            T l1 = s - rho * (T)d1;
            T t = l1 - m;
            c = t <= -U;
        } else {
            T bound = (T)0, terms = (T)0;
            for (int j = 0; j < dk; j++) {
                T aq = fabs(qi[j]);
                bound = bound + kr[j] * qi[j] + aq * dm[j];
                terms = terms + aq * (fabs(kr[j]) + dm[j]);
            }
            T dd = rho * (T)d1;
            T mag = fabs(bound) + fabs(dd) + fabs(m) + (T)1;
            T slack = (T)16 * eps * mag + (T)8 * (T)(2 * dk + 2) * eps * terms;
            c = (bound - dd - m) <= -(U + slack);
        }
    }
    cert[i] = c ? 1 : 0;
    if (!c) atomicOr(fail, 1);
}

std::vector<torch::Tensor> lookup_win5(torch::Tensor spos, torch::Tensor K, torch::Tensor V, torch::Tensor lo,
                                       torch::Tensor hi, torch::Tensor q, torch::Tensor r, torch::Tensor kref,
                                       torch::Tensor dmax, torch::Tensor gq, double rho, int64_t cap, double U,
                                       double eps, torch::Tensor fail) {
    const c10::cuda::CUDAGuard guard(q.device());
    int64_t nq = r.size(0);
    int dk = (int)K.size(1), dv = (int)V.size(1);
    // q: (nq, dk) contiguous, or (1, dk): one query vector for every query (stride 0)
    int64_t qstride = q.size(0) == 1 && nq != 1 ? 0 : dk;
    auto out = torch::empty({nq, dv}, K.options());
    auto last = torch::empty({nq}, lo.options());
    auto cert = torch::empty({nq}, K.options().dtype(torch::kUInt8));
    if (nq == 0) return {out, last, cert};
    TORCH_CHECK(q.size(1) == dk && kref.size(1) == dk && dmax.size(1) == dk && (qstride == 0 || q.size(0) == nq));
    TORCH_CHECK(K.is_contiguous() && V.is_contiguous() && q.is_contiguous() && kref.is_contiguous() && dmax.is_contiguous());
    dim3 block(256), grid((unsigned)((nq + 255) / 256));
    auto st = at::cuda::getCurrentCUDAStream();
    if (K.scalar_type() == torch::kFloat64)
        k_lookup_win5<double><<<grid, block, 0, st>>>(spos.data_ptr<int64_t>(), K.data_ptr<double>(), V.data_ptr<double>(),
            lo.data_ptr<int64_t>(), hi.data_ptr<int64_t>(), q.data_ptr<double>(), qstride, r.data_ptr<int64_t>(),
            kref.data_ptr<double>(), dmax.data_ptr<double>(), gq.data_ptr<int64_t>(), dk, dv, rho, cap, U, eps, nq,
            out.data_ptr<double>(), last.data_ptr<int64_t>(), cert.data_ptr<uint8_t>(), fail.data_ptr<int32_t>());
    else
        k_lookup_win5<float><<<grid, block, 0, st>>>(spos.data_ptr<int64_t>(), K.data_ptr<float>(), V.data_ptr<float>(),
            lo.data_ptr<int64_t>(), hi.data_ptr<int64_t>(), q.data_ptr<float>(), qstride, r.data_ptr<int64_t>(),
            kref.data_ptr<float>(), dmax.data_ptr<float>(), gq.data_ptr<int64_t>(), dk, dv, (float)rho, cap, (float)U,
            (float)eps, nq, out.data_ptr<float>(), last.data_ptr<int64_t>(), cert.data_ptr<uint8_t>(), fail.data_ptr<int32_t>());
    return {out, last, cert};
}

// ---------------------------------------------------------------------------------------------
// All-row flag heads with a constant query (gpu_frames5 fused path): one thread per (head g, row i).
// The query of head g is the constant qc[g] (v2: Q's only term is 0 * X[qlane] + b; equal to b when
// X[qlane, i] is finite and b is not -0 -- the finiteness is checked here per row, the bias at
// start-up); r = pos[i]; candidates = entries [gs[g], ge[g]).  The lookup and certificate are
// k_lookup_win5's; then the head's output map O (sparse rows, v4's splin order) and the residual add
// X[outl[o], i] += acc at the rows with a candidate (v4: addto_masked with mask = ok), straight from
// registers.  A query that is not certified (or a non-finite query lane) adds nothing and sets *fail
// (the chunk is then evaluated again in safe mode).
// odesc per head: 0 O.lane 1 O.w 2 OUT 3 P 4 outl 5 qlane
#define NODESC 6
#define MAXDV 64

template <typename T>
__global__ void k_lookup_rows_add(const int64_t* __restrict__ spos, const T* __restrict__ K, const T* __restrict__ V,
                                  const int64_t* __restrict__ gs, const int64_t* __restrict__ ge,
                                  const T* __restrict__ qc, const int64_t* __restrict__ pos, int64_t N, int G,
                                  const T* __restrict__ kref, const T* __restrict__ dmax,
                                  int dk, int dv, T rho, int64_t cap, T U,
                                  const int64_t* __restrict__ odesc, T* __restrict__ X, int32_t* __restrict__ fail) {
    int64_t t = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (t >= N * (int64_t)G) return;
    int g = (int)(t / N);
    int64_t i = t - (int64_t)g * N;
    const int64_t* od = odesc + g * NODESC;
    const T* qi = qc + (int64_t)g * dk;
    T qx = X[od[5] * N + i];
    if (!isfinite((double)qx)) { atomicOr(fail, 1); return; }
    int64_t a = gs[g], b = ge[g], ri = pos[i];
    int64_t L = a, R = b;
    while (L < R) {
        int64_t mid = L + (R - L) / 2;
        if (spos[mid] <= ri) L = mid + 1; else R = mid;
    }
    int64_t e = L - 1;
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
    T o[MAXDV];
    for (int j = 0; j < dv; j++) o[j] = w * ve[j];
    const int64_t* olane = (const int64_t*)od[0];
    const T* ow = (const T*)od[1];
    int OUT = (int)od[2], P = (int)od[3];
    const int64_t* outl = (const int64_t*)od[4];
    for (int k = 0; k < OUT; k++) {
        const int64_t* lk = olane + (int64_t)k * P;
        const T* wk = ow + (int64_t)k * P;
        T acc = wk[0] * o[lk[0]];
        for (int p = 1; p < P; p++) acc = acc + wk[p] * o[lk[p]];
        T* xp = X + outl[k] * N + i;
        *xp = *xp + acc;
    }
}

void lookup_rows_add(torch::Tensor spos, torch::Tensor K, torch::Tensor V, torch::Tensor gs, torch::Tensor ge,
                     torch::Tensor qc, torch::Tensor pos, torch::Tensor kref, torch::Tensor dmax, double rho,
                     int64_t cap, double U, torch::Tensor odesc, torch::Tensor X, torch::Tensor fail) {
    const c10::cuda::CUDAGuard guard(X.device());
    int64_t N = X.size(1);
    int G = (int)gs.size(0);
    int dk = (int)K.size(1), dv = (int)V.size(1);
    if (N == 0 || G == 0) return;
    TORCH_CHECK(dv <= MAXDV && pos.size(0) == N && qc.size(0) == G && qc.size(1) == dk && odesc.size(1) == NODESC);
    TORCH_CHECK(K.is_contiguous() && V.is_contiguous() && qc.is_contiguous() && dmax.is_contiguous() && X.is_contiguous());
    int64_t tot = N * (int64_t)G;
    dim3 block(256), grid((unsigned)((tot + 255) / 256));
    auto st = at::cuda::getCurrentCUDAStream();
    if (X.scalar_type() == torch::kFloat64)
        k_lookup_rows_add<double><<<grid, block, 0, st>>>(spos.data_ptr<int64_t>(), K.data_ptr<double>(), V.data_ptr<double>(),
            gs.data_ptr<int64_t>(), ge.data_ptr<int64_t>(), qc.data_ptr<double>(), pos.data_ptr<int64_t>(), N, G,
            kref.data_ptr<double>(), dmax.data_ptr<double>(), dk, dv, rho, cap, U, odesc.data_ptr<int64_t>(),
            X.data_ptr<double>(), fail.data_ptr<int32_t>());
    else
        k_lookup_rows_add<float><<<grid, block, 0, st>>>(spos.data_ptr<int64_t>(), K.data_ptr<float>(), V.data_ptr<float>(),
            gs.data_ptr<int64_t>(), ge.data_ptr<int64_t>(), qc.data_ptr<float>(), pos.data_ptr<int64_t>(), N, G,
            kref.data_ptr<float>(), dmax.data_ptr<float>(), dk, dv, (float)rho, cap, (float)U, odesc.data_ptr<int64_t>(),
            X.data_ptr<float>(), fail.data_ptr<int32_t>());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("lookup_win5", &lookup_win5);
    m.def("lookup_rows_add", &lookup_rows_add);
    m.def("ffn_run", &ffn_run);
    m.def("unembed_argmax", &unembed_argmax);
}
