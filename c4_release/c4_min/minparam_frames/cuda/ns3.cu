// helper kernels for gpu_frames3 (lane-major residual X[lane, row]).  *[draft -- AI-written, pending review]*
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

// X[lanes[j], rows[i]] = 0
template <typename T>
__global__ void k_zero_at(T* __restrict__ X, int64_t N, const int64_t* __restrict__ lanes,
                          const int64_t* __restrict__ rows, int64_t n, int64_t L) {
    int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    int64_t j = blockIdx.y;
    if (i >= n || j >= L) return;
    X[lanes[j] * N + rows[i]] = (T)0;
}

void zero_at(torch::Tensor X, torch::Tensor lanes, torch::Tensor rows) {
    const c10::cuda::CUDAGuard guard(X.device());
    int64_t N = X.size(1), L = lanes.size(0), n = rows.size(0);
    if (n == 0 || L == 0) return;
    dim3 block(256), grid((unsigned)((n + 255) / 256), (unsigned)L);
    auto st = at::cuda::getCurrentCUDAStream();
    if (X.scalar_type() == torch::kFloat64)
        k_zero_at<double><<<grid, block, 0, st>>>(X.data_ptr<double>(), N, lanes.data_ptr<int64_t>(), rows.data_ptr<int64_t>(), n, L);
    else
        k_zero_at<float><<<grid, block, 0, st>>>(X.data_ptr<float>(), N, lanes.data_ptr<int64_t>(), rows.data_ptr<int64_t>(), n, L);
}


// Winner-first softmax1 + ALiBi lookup (gpu_frames3).  Per query i: the latest entry e in its
// group range [lo_i, hi_i) (entries sorted by position) with spos[e] <= r_i; l0 = K_e.q_i -
// rho*min(r_i - spos[e], cap); m = max(0, l0); out_i = exp(l0-m)/(exp(-m)+exp(l0-m)) * V_e;
// cert_i = no older entry in the range, or every older entry's logit is provably <= m - U.
template <typename T>
__global__ void k_lookup_win(const int64_t* __restrict__ spos, const T* __restrict__ K, const T* __restrict__ V,
                             const int64_t* __restrict__ lo, const int64_t* __restrict__ hi,
                             const T* __restrict__ q, const int64_t* __restrict__ r,
                             const T* __restrict__ kref, const T* __restrict__ dmax, const int64_t* __restrict__ gq,
                             int dk, int dv, T rho, int64_t cap, T U, T eps, int64_t nq,
                             T* __restrict__ out, int64_t* __restrict__ last, uint8_t* __restrict__ cert) {
    int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i >= nq) return;
    int64_t a = lo[i], b = hi[i], ri = r[i];
    // last index in [a, b) with spos <= ri
    int64_t L = a, R = b;            // invariant: answer in [L-1, R-1]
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
    const T* qi = q + i * dk;
    const T* ke = K + e * dk;
    T s = ke[0] * qi[0];
    for (int j = 1; j < dk; j++) s = s + ke[j] * qi[j];
    int64_t d0 = ri - spos[e];
    if (cap > 0 && d0 > cap) d0 = cap;
    T l0 = s - rho * (T)d0;
    T m = l0 > (T)0 ? l0 : (T)0;
    T ee = exp(l0 - m);
    T den = exp(-m) + ee;
    T w = ee / den;
    const T* ve = V + e * dv;
    for (int j = 0; j < dv; j++) o[j] = w * ve[j];
    if (e - 1 < a) { cert[i] = 1; return; }
    int64_t d1 = ri - spos[e - 1];
    if (cap > 0 && d1 > cap) d1 = cap;
    const T* kr = kref + gq[i] * dk;
    const T* dm = dmax + gq[i] * dk;
    T bound = (T)0, terms = (T)0;
    bool mixed = false;
    for (int j = 0; j < dk; j++) {
        T aq = fabs(qi[j]);
        bound = bound + kr[j] * qi[j] + aq * dm[j];
        terms = terms + aq * (fabs(kr[j]) + dm[j]);
        mixed = mixed || (dm[j] != (T)0);
    }
    T dd = rho * (T)d1;
    T mag = fabs(bound) + fabs(dd) + fabs(m) + (T)1;
    // bit-identical keys in the group (dmax == 0): the bound is the latest entry's own score s,
    // summed in the same order (the + 0 terms change no bit), and every older entry has that
    // score too -- the scores are exact dyadic values (the premise of every any-order sum in
    // gpu_frames2) -- so only the final subtractions round: a few ulps of the logits' size.
    // Otherwise every score may round at the size of its terms (gamma_n bound, generously).
    T slack = (T)16 * eps * mag + (mixed ? (T)8 * (T)(2 * dk + 2) * eps * terms : (T)0);
    cert[i] = (bound - dd - m) <= -(U + slack) ? 1 : 0;
}

std::vector<torch::Tensor> lookup_win(torch::Tensor spos, torch::Tensor K, torch::Tensor V, torch::Tensor lo,
                                      torch::Tensor hi, torch::Tensor q, torch::Tensor r, torch::Tensor kref,
                                      torch::Tensor dmax, torch::Tensor gq, double rho, int64_t cap, double U,
                                      double eps) {
    const c10::cuda::CUDAGuard guard(q.device());
    int64_t nq = q.size(0);
    int dk = (int)K.size(1), dv = (int)V.size(1);
    auto out = torch::empty({nq, dv}, q.options());
    auto last = torch::empty({nq}, lo.options());
    auto cert = torch::empty({nq}, q.options().dtype(torch::kUInt8));
    if (nq == 0) return {out, last, cert};
    TORCH_CHECK(q.size(1) == dk && kref.size(1) == dk && dmax.size(1) == dk);
    TORCH_CHECK(K.is_contiguous() && V.is_contiguous() && q.is_contiguous() && kref.is_contiguous() && dmax.is_contiguous());
    dim3 block(256), grid((unsigned)((nq + 255) / 256));
    auto st = at::cuda::getCurrentCUDAStream();
    if (q.scalar_type() == torch::kFloat64)
        k_lookup_win<double><<<grid, block, 0, st>>>(spos.data_ptr<int64_t>(), K.data_ptr<double>(), V.data_ptr<double>(),
            lo.data_ptr<int64_t>(), hi.data_ptr<int64_t>(), q.data_ptr<double>(), r.data_ptr<int64_t>(),
            kref.data_ptr<double>(), dmax.data_ptr<double>(), gq.data_ptr<int64_t>(), dk, dv, rho, cap, U, eps, nq,
            out.data_ptr<double>(), last.data_ptr<int64_t>(), cert.data_ptr<uint8_t>());
    else
        k_lookup_win<float><<<grid, block, 0, st>>>(spos.data_ptr<int64_t>(), K.data_ptr<float>(), V.data_ptr<float>(),
            lo.data_ptr<int64_t>(), hi.data_ptr<int64_t>(), q.data_ptr<float>(), r.data_ptr<int64_t>(),
            kref.data_ptr<float>(), dmax.data_ptr<float>(), gq.data_ptr<int64_t>(), dk, dv, (float)rho, cap, (float)U,
            (float)eps, nq, out.data_ptr<float>(), last.data_ptr<int64_t>(), cert.data_ptr<uint8_t>());
    return {out, last, cert};
}


// X[outl[j], r] += Y[j, r] for every row r with mask[r]  (Y over all rows; masked rows only)
template <typename T>
__global__ void k_addto_masked(T* __restrict__ X, int64_t N, const int64_t* __restrict__ outl,
                               const bool* __restrict__ mask, const T* __restrict__ Y, int64_t out) {
    int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    int64_t j = blockIdx.y;
    if (i >= N || j >= out || !mask[i]) return;
    T* p = X + outl[j] * N + i;
    *p = *p + Y[j * N + i];
}

void addto_masked(torch::Tensor X, torch::Tensor outl, torch::Tensor mask, torch::Tensor Y) {
    const c10::cuda::CUDAGuard guard(X.device());
    int64_t N = X.size(1), out = outl.size(0);
    if (N == 0 || out == 0) return;
    TORCH_CHECK(Y.size(1) == N && Y.is_contiguous() && mask.size(0) == N);
    dim3 block(256), grid((unsigned)((N + 255) / 256), (unsigned)out);
    auto st = at::cuda::getCurrentCUDAStream();
    if (X.scalar_type() == torch::kFloat64)
        k_addto_masked<double><<<grid, block, 0, st>>>(X.data_ptr<double>(), N, outl.data_ptr<int64_t>(), mask.data_ptr<bool>(), Y.data_ptr<double>(), out);
    else
        k_addto_masked<float><<<grid, block, 0, st>>>(X.data_ptr<float>(), N, outl.data_ptr<int64_t>(), mask.data_ptr<bool>(), Y.data_ptr<float>(), out);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("zero_at", &zero_at);
    m.def("lookup_win", &lookup_win);
    m.def("addto_masked", &addto_masked);
}
