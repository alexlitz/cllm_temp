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

__device__ __forceinline__ int64_t gfind(const int64_t* __restrict__ gh, int64_t G, int64_t h) {
    int64_t L = 0, R = G;
    while (L < R) { int64_t mid = (L + R) >> 1; if (gh[mid] < h) L = mid + 1; else R = mid; }
    return (L < G && gh[L] == h) ? L : -1;
}
__device__ __forceinline__ int64_t latest_le(const int64_t* __restrict__ pos, int64_t a, int64_t b, int64_t r) {
    int64_t L = a, R = b;
    while (L < R) { int64_t mid = L + (R - L) / 2; if (pos[mid] <= r) L = mid + 1; else R = mid; }
    return L - 1;                                      // < a: none
}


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


// the STEP-row parts of a run of FFN sublayers, one thread per step row j (row st[j]): v4 gathers the
// part's input lanes (gather2: Xs[idx, j] for a step-only lane, Xa[idx, st[j]] otherwise), applies the
// maps re-indexed onto that gather, and adds the outputs at their homes (addto_split).  Here every
// gathered lane is read in place through its encoded address (home << 40 | idx) -- the same values in
// the same order.  desc row: k_ffn_run's fields 0..17 (field 15: encoded output addresses, field 16
// unused) + 18: encoded input addresses of the gathered lanes.
#define NDESC2 19
#define MAXH2 256

template <typename T>
__device__ __forceinline__ T* xaddr(T* Xa, int64_t Na, T* Xs, int64_t Ns, int64_t enc, int64_t col, int64_t j) {
    int64_t idx = enc & ((1LL << 40) - 1);
    return (enc >> 40) ? (Xs + idx * Ns + j) : (Xa + idx * Na + col);
}

template <typename T>
__device__ __forceinline__ T splin_g(T* Xa, int64_t Na, T* Xs, int64_t Ns, int64_t col, int64_t jj,
                                     const int64_t* in, const int64_t* lane, const T* w, const T* b, int P, int64_t j) {
    const int64_t* lj = lane + j * P;
    const T* wj = w + j * P;
    T acc = wj[0] * *xaddr<T>(Xa, Na, Xs, Ns, in[lj[0]], col, jj);
    for (int p = 1; p < P; p++) acc = acc + wj[p] * *xaddr<T>(Xa, Na, Xs, Ns, in[lj[p]], col, jj);
    if (b) acc = acc + b[j];
    return acc;
}

template <typename T>
__global__ void k_ffn_run_step(T* __restrict__ Xa, int64_t Na, T* __restrict__ Xs, int64_t Ns,
                               const int64_t* __restrict__ st, const int64_t* __restrict__ desc, int nsub) {
    int64_t jj = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (jj >= Ns) return;
    int64_t col = st[jj];
    T h[MAXH2];
    for (int s = 0; s < nsub; s++) {
        const int64_t* d = desc + s * NDESC2;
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
        const int64_t* oaddr = (const int64_t*)d[15];
        T C = (T)__longlong_as_double((long long)d[17]);
        const int64_t* in = (const int64_t*)d[18];
        for (int u = 0; u < H; u++) {
            T p = splin_g<T>(Xa, Na, Xs, Ns, col, jj, in, wl, ww, wb, Pin, u);
            T r = (T)0;
            switch (kind[u]) {
                case 1: r = (p < (T)0) ? (T)0 : p; break;
                case 2: r = p; break;
                case 3: { T a = p + C; r = a - C; } break;
                case 4: { T g = splin_g<T>(Xa, Na, Xs, Ns, col, jj, in, gl, gw, gb, Pg, swrow[u]);
                          T t = (T)1 + exp(-g); T sg = g / t; r = sg * p; } break;
                default: break;
            }
            h[u] = r;
        }
        for (int k = 0; k < OUT; k++) {
            const int64_t* lk = ol + (int64_t)k * Po;
            const T* wk = ow + (int64_t)k * Po;
            T acc = wk[0] * h[lk[0]];
            for (int p = 1; p < Po; p++) acc = acc + wk[p] * h[lk[p]];
            T* xp = xaddr<T>(Xa, Na, Xs, Ns, oaddr[k], col, jj);
            *xp = *xp + acc;
        }
    }
}

void ffn_run_step(torch::Tensor Xa, torch::Tensor Xs, torch::Tensor st, torch::Tensor desc) {
    const c10::cuda::CUDAGuard guard(Xa.device());
    int64_t Na = Xa.size(1), Ns = st.size(0);
    int nsub = (int)desc.size(0);
    if (Ns == 0 || nsub == 0) return;
    TORCH_CHECK(desc.size(1) == NDESC2 && desc.is_contiguous() && Xs.size(1) == Ns && Xs.is_contiguous() && Xa.is_contiguous());
    dim3 block(64), grid((unsigned)((Ns + 63) / 64));
    auto stc = at::cuda::getCurrentCUDAStream();
    if (Xa.scalar_type() == torch::kFloat64)
        k_ffn_run_step<double><<<grid, block, 0, stc>>>(Xa.data_ptr<double>(), Na, Xs.data_ptr<double>(), Ns, st.data_ptr<int64_t>(), desc.data_ptr<int64_t>(), nsub);
    else
        k_ffn_run_step<float><<<grid, block, 0, stc>>>(Xa.data_ptr<float>(), Na, Xs.data_ptr<float>(), Ns, st.data_ptr<int64_t>(), desc.data_ptr<int64_t>(), nsub);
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
    T o[MAXDV];
    for (int j = 0; j < dv; j++) o[j] = w * ve[j];
    const int64_t* olane = (const int64_t*)od[0];
    const T* ow = (const T*)od[1];
    int OUT = (int)od[2], P = (int)od[3];
    const int64_t* oaddr = (const int64_t*)od[4];
    for (int k = 0; k < OUT; k++) {
        const int64_t* lk = olane + (int64_t)k * P;
        const T* wk = ow + (int64_t)k * P;
        T acc = wk[0] * o[lk[0]];
        for (int p = 1; p < P; p++) acc = acc + wk[p] * o[lk[p]];
        T* xp = xaddr<T>(X, N, Xs, Ns, oaddr[k], i, jj);
        *xp = *xp + acc;
    }
}

// rows: optional query rows (step heads: the step rows st; column jj of Xs); addresses encoded home << 40 | idx
void lookup_rows_add(torch::Tensor spos, torch::Tensor K, torch::Tensor V, torch::Tensor gs, torch::Tensor ge,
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
        k_lookup_rows_add<double><<<grid, block, 0, st>>>(spos.data_ptr<int64_t>(), K.data_ptr<double>(), V.data_ptr<double>(),
            gs.data_ptr<int64_t>(), ge.data_ptr<int64_t>(), qc.data_ptr<double>(), pos.data_ptr<int64_t>(), N, G, rp, nr,
            kref.data_ptr<double>(), dmax.data_ptr<double>(), dk, dv, rho, cap, U, odesc.data_ptr<int64_t>(),
            X.data_ptr<double>(), Xs.numel() ? Xs.data_ptr<double>() : nullptr, Ns, fail.data_ptr<int32_t>());
    else
        k_lookup_rows_add<float><<<grid, block, 0, st>>>(spos.data_ptr<int64_t>(), K.data_ptr<float>(), V.data_ptr<float>(),
            gs.data_ptr<int64_t>(), ge.data_ptr<int64_t>(), qc.data_ptr<float>(), pos.data_ptr<int64_t>(), N, G, rp, nr,
            kref.data_ptr<float>(), dmax.data_ptr<float>(), dk, dv, (float)rho, cap, (float)U, odesc.data_ptr<int64_t>(),
            X.data_ptr<float>(), Xs.numel() ? Xs.data_ptr<float>() : nullptr, Ns, fail.data_ptr<int32_t>());
}

// ---------------------------------------------------------------------------------------------
// residual reset + embedding in one pass (gpu_frames3._embed's reuse path): per row c
//   X[zl[k], c] = 0 for the lanes the previous chunk wrote on (nearly) every row,
//   X[el[k], c] = ETe[k, tok[c]]  (every embedding lane and the positional lane),
//   X[xpos, c] = X[xpos, c] + (T)(pos[c] mod pmod)     (pmod 0: pos[c])
template <typename T>
__global__ void k_embed(T* __restrict__ X, int64_t N, const int64_t* __restrict__ zl, int nz,
                        const int64_t* __restrict__ el, int ne, const T* __restrict__ ETe, int64_t V,
                        const int16_t* __restrict__ tok, const int64_t* __restrict__ pos, int64_t xpos, int64_t pmod) {
    int64_t c = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (c >= N) return;
    for (int k = 0; k < nz; k++) X[zl[k] * N + c] = (T)0;
    int64_t t = tok[c];
    for (int k = 0; k < ne; k++) X[el[k] * N + c] = ETe[k * V + t];
    if (xpos >= 0) {
        int64_t p = pos[c];
        if (pmod > 0) p = p % pmod;
        T* xp = X + xpos * N + c;
        *xp = *xp + (T)p;
    }
}

void embed(torch::Tensor X, torch::Tensor zl, torch::Tensor el, torch::Tensor ETe, torch::Tensor tok,
           torch::Tensor pos, int64_t xpos, int64_t pmod) {
    const c10::cuda::CUDAGuard guard(X.device());
    int64_t N = X.size(1);
    if (N == 0) return;
    TORCH_CHECK(tok.scalar_type() == torch::kInt16 && tok.size(0) == N && pos.size(0) == N && ETe.is_contiguous());
    dim3 block(256), grid((unsigned)((N + 255) / 256));
    auto st = at::cuda::getCurrentCUDAStream();
    if (X.scalar_type() == torch::kFloat64)
        k_embed<double><<<grid, block, 0, st>>>(X.data_ptr<double>(), N, zl.data_ptr<int64_t>(), (int)zl.size(0),
            el.data_ptr<int64_t>(), (int)el.size(0), ETe.data_ptr<double>(), ETe.size(1), tok.data_ptr<int16_t>(),
            pos.data_ptr<int64_t>(), xpos, pmod);
    else
        k_embed<float><<<grid, block, 0, st>>>(X.data_ptr<float>(), N, zl.data_ptr<int64_t>(), (int)zl.size(0),
            el.data_ptr<int64_t>(), (int)el.size(0), ETe.data_ptr<float>(), ETe.size(1), tok.data_ptr<int16_t>(),
            pos.data_ptr<int64_t>(), xpos, pmod);
}

// X[lanes[j], r] = 0 for every row r with mask[r]
template <typename T>
__global__ void k_zero_masked(T* __restrict__ X, int64_t N, const int64_t* __restrict__ lanes, int L,
                              const bool* __restrict__ mask) {
    int64_t c = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (c >= N || !mask[c]) return;
    for (int j = 0; j < L; j++) X[lanes[j] * N + c] = (T)0;
}

void zero_masked(torch::Tensor X, torch::Tensor lanes, torch::Tensor mask) {
    const c10::cuda::CUDAGuard guard(X.device());
    int64_t N = X.size(1);
    if (N == 0 || lanes.size(0) == 0) return;
    dim3 block(256), grid((unsigned)((N + 255) / 256));
    auto st = at::cuda::getCurrentCUDAStream();
    if (X.scalar_type() == torch::kFloat64)
        k_zero_masked<double><<<grid, block, 0, st>>>(X.data_ptr<double>(), N, lanes.data_ptr<int64_t>(), (int)lanes.size(0), mask.data_ptr<bool>());
    else
        k_zero_masked<float><<<grid, block, 0, st>>>(X.data_ptr<float>(), N, lanes.data_ptr<int64_t>(), (int)lanes.size(0), mask.data_ptr<bool>());
}

// ---------------------------------------------------------------------------------------------
// Content (cam) lookup over a two-level cache (gpu_frames5.CamLSM) plus the chunk's own entries.
// Sources: C = this chunk's support entries, O = the committed entries, held as B (base) and D
// (delta); a hash group's committed entries are all in D or all in a live (not dead) B group.
// Every source is sorted by (hash, position) with a group table (sorted unique hashes, start, end,
// first key kref, max |K - kref| per dim).  The candidates of a query are its hash group's entries in
// C and in O -- exactly the hash group of v4's combined (base + chunk) array.  The latest candidate
// with position <= r and the second latest are found by binary search in each source; the value and
// the certificate are k_lookup_win5's (identical keys across the union group: exact path; else the
// query fails and the chunk is evaluated again in safe mode).  ok = a candidate exists (v4: last >= 0).
// coll: the latest candidate's cam dims differ from the query's address (v4's deferred hash check).
template <typename T>
struct Src {
    const int64_t* pos; const T* K; const T* V; const int64_t* gh; const int64_t* gst; const int64_t* gen;
    const T* kref; const T* dmax; const uint8_t* dead; int64_t G;
};

template <typename T>
__global__ void k_lookup_lsm(Src<T> C, Src<T> D, Src<T> B, const int64_t* __restrict__ qh, const T* __restrict__ q,
                             const int64_t* __restrict__ r, const T* __restrict__ qa, const int64_t* __restrict__ camd,
                             int ncam, int dk, int dv, T rho, int64_t cap, T U, int64_t nq,
                             T* __restrict__ out, uint8_t* __restrict__ okv, int32_t* __restrict__ fail,
                             int32_t* __restrict__ coll) {
    int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i >= nq) return;
    int64_t h = qh[i], ri = r[i];
    T* o = out + i * dv;
    int64_t gc = C.G ? gfind(C.gh, C.G, h) : -1;
    int64_t gd = D.G ? gfind(D.gh, D.G, h) : -1;
    int64_t gb = -1;
    if (gd < 0 && B.G) { gb = gfind(B.gh, B.G, h); if (gb >= 0 && B.dead[gb]) gb = -1; }
    const Src<T>* Os = gd >= 0 ? &D : &B;
    int64_t go = gd >= 0 ? gd : gb;
    int64_t ca = 0, cb = 0, oa = 0, ob = 0;
    if (gc >= 0) { ca = C.gst[gc]; cb = C.gen[gc]; }
    if (go >= 0) { oa = Os->gst[go]; ob = Os->gen[go]; }
    int64_t ec = gc >= 0 ? latest_le(C.pos, ca, cb, ri) : -1;
    int64_t eo = go >= 0 ? latest_le(Os->pos, oa, ob, ri) : -1;
    bool hc = gc >= 0 && ec >= ca, ho = go >= 0 && eo >= oa;
    if (!hc && !ho) {
        okv[i] = 0;
        for (int j = 0; j < dv; j++) o[j] = (T)0;
        return;
    }
    okv[i] = 1;
    // latest and second latest over C and O (positions are distinct rows)
    bool fromC = hc && (!ho || C.pos[ec] > Os->pos[eo]);
    const T* ke; const T* ve; int64_t pe; int64_t p2 = -1; bool has2 = false;
    if (fromC) {
        ke = C.K + ec * dk; ve = C.V + ec * dv; pe = C.pos[ec];
        if (ec - 1 >= ca) { p2 = C.pos[ec - 1]; has2 = true; }
        if (ho && (!has2 || Os->pos[eo] > p2)) { p2 = Os->pos[eo]; has2 = true; }
    } else {
        ke = Os->K + eo * dk; ve = Os->V + eo * dv; pe = Os->pos[eo];
        if (eo - 1 >= oa) { p2 = Os->pos[eo - 1]; has2 = true; }
        if (hc && (!has2 || C.pos[ec] > p2)) { p2 = C.pos[ec]; has2 = true; }
    }
    for (int j = 0; j < ncam; j++)
        if (ke[camd[j]] != qa[i * ncam + j]) { atomicOr(coll, 1); break; }
    const T* qi = q + i * dk;
    T s;
    bool c = exact_dot<T>(ke, qi, dk, s);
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
            const T* dm = C.dmax + gc * dk;
            for (int j = 0; j < dk; j++) mixed = mixed || (dm[j] != (T)0);
            kr = C.kref + gc * dk;
        }
        if (go >= 0) {
            const T* dm = Os->dmax + go * dk;
            const T* ko = Os->kref + go * dk;
            for (int j = 0; j < dk; j++) mixed = mixed || (dm[j] != (T)0) || (kr && kr[j] != ko[j]);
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

static Src<float> srcf(const std::vector<torch::Tensor>& t) {
    Src<float> s;
    s.pos = t[0].data_ptr<int64_t>(); s.K = t[1].data_ptr<float>(); s.V = t[2].data_ptr<float>();
    s.gh = t[3].data_ptr<int64_t>(); s.gst = t[4].data_ptr<int64_t>(); s.gen = t[5].data_ptr<int64_t>();
    s.kref = t[6].data_ptr<float>(); s.dmax = t[7].data_ptr<float>(); s.dead = t[8].data_ptr<uint8_t>(); s.G = t[3].size(0);
    return s;
}
static Src<double> srcd(const std::vector<torch::Tensor>& t) {
    Src<double> s;
    s.pos = t[0].data_ptr<int64_t>(); s.K = t[1].data_ptr<double>(); s.V = t[2].data_ptr<double>();
    s.gh = t[3].data_ptr<int64_t>(); s.gst = t[4].data_ptr<int64_t>(); s.gen = t[5].data_ptr<int64_t>();
    s.kref = t[6].data_ptr<double>(); s.dmax = t[7].data_ptr<double>(); s.dead = t[8].data_ptr<uint8_t>(); s.G = t[3].size(0);
    return s;
}

// C, D, B: [pos, K, V, ghash, gst, gen, kref, dmax, dead] (contiguous; dead uint8 per group)
std::vector<torch::Tensor> lookup_lsm(std::vector<torch::Tensor> C, std::vector<torch::Tensor> D, std::vector<torch::Tensor> B,
                                      torch::Tensor qh, torch::Tensor q, torch::Tensor r, torch::Tensor qa,
                                      torch::Tensor camd, double rho, int64_t cap, double U, torch::Tensor fail,
                                      torch::Tensor coll) {
    const c10::cuda::CUDAGuard guard(q.device());
    int64_t nq = q.size(0);
    int dk = (int)C[1].size(1), dv = (int)C[2].size(1);
    auto out = torch::empty({nq, dv}, q.options());
    auto okv = torch::empty({nq}, q.options().dtype(torch::kUInt8));
    if (nq == 0) return {out, okv};
    for (auto* S : {&C, &D, &B}) {
        TORCH_CHECK(S->size() == 9);
        for (auto& t : *S) TORCH_CHECK(t.is_contiguous());
        TORCH_CHECK((*S)[1].size(1) == dk && (*S)[2].size(1) == dv);
    }
    TORCH_CHECK(q.is_contiguous() && qa.is_contiguous() && q.size(1) == dk && qa.size(1) == camd.size(0));
    dim3 block(256), grid((unsigned)((nq + 255) / 256));
    auto st = at::cuda::getCurrentCUDAStream();
    if (q.scalar_type() == torch::kFloat64)
        k_lookup_lsm<double><<<grid, block, 0, st>>>(srcd(C), srcd(D), srcd(B), qh.data_ptr<int64_t>(), q.data_ptr<double>(),
            r.data_ptr<int64_t>(), qa.data_ptr<double>(), camd.data_ptr<int64_t>(), (int)camd.size(0), dk, dv, rho, cap, U, nq,
            out.data_ptr<double>(), okv.data_ptr<uint8_t>(), fail.data_ptr<int32_t>(), coll.data_ptr<int32_t>());
    else
        k_lookup_lsm<float><<<grid, block, 0, st>>>(srcf(C), srcf(D), srcf(B), qh.data_ptr<int64_t>(), q.data_ptr<float>(),
            r.data_ptr<int64_t>(), qa.data_ptr<float>(), camd.data_ptr<int64_t>(), (int)camd.size(0), dk, dv, (float)rho, cap,
            (float)U, nq, out.data_ptr<float>(), okv.data_ptr<uint8_t>(), fail.data_ptr<int32_t>(), coll.data_ptr<int32_t>());
    return {out, okv};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("ffn_run_step", &ffn_run_step);
    m.def("lookup_lsm", &lookup_lsm);
    m.def("embed", &embed);
    m.def("zero_masked", &zero_masked);
    m.def("lookup_win5", &lookup_win5);
    m.def("lookup_rows_add", &lookup_rows_add);
    m.def("ffn_run", &ffn_run);
    m.def("unembed_argmax", &unembed_argmax);
}
