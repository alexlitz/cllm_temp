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


// compact residual (gpu_frames4): Xa (lanes live on every row, all N rows) and Xs (step-only lanes,
// one column per step row).  gather2: Xin[i, j] = home[i] ? Xs[idx[i], j] : Xa[idx[i], st[j]]
template <typename T>
__global__ void k_gather2(const T* __restrict__ Xa, int64_t Na, const T* __restrict__ Xs, int64_t Ns,
                          const int64_t* __restrict__ idx, const uint8_t* __restrict__ home,
                          const int64_t* __restrict__ st, int64_t L, T* __restrict__ out) {
    int64_t j = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    int64_t i = blockIdx.y;
    if (j >= Ns || i >= L) return;
    out[i * Ns + j] = home[i] ? Xs[idx[i] * Ns + j] : Xa[idx[i] * Na + st[j]];
}

torch::Tensor gather2(torch::Tensor Xa, torch::Tensor Xs, torch::Tensor idx, torch::Tensor home, torch::Tensor st) {
    const c10::cuda::CUDAGuard guard(Xa.device());
    int64_t Na = Xa.size(1), Ns = st.size(0), L = idx.size(0);
    auto out = torch::empty({L, Ns}, Xa.options());
    if (Ns == 0 || L == 0) return out;
    TORCH_CHECK(Xs.size(1) == Ns || Xs.numel() == 0);
    dim3 block(256), grid((unsigned)((Ns + 255) / 256), (unsigned)L);
    auto stc = at::cuda::getCurrentCUDAStream();
    if (Xa.scalar_type() == torch::kFloat64)
        k_gather2<double><<<grid, block, 0, stc>>>(Xa.data_ptr<double>(), Na, Xs.data_ptr<double>(), Ns, idx.data_ptr<int64_t>(),
            home.data_ptr<uint8_t>(), st.data_ptr<int64_t>(), L, out.data_ptr<double>());
    else
        k_gather2<float><<<grid, block, 0, stc>>>(Xa.data_ptr<float>(), Na, Xs.data_ptr<float>(), Ns, idx.data_ptr<int64_t>(),
            home.data_ptr<uint8_t>(), st.data_ptr<int64_t>(), L, out.data_ptr<float>());
    return out;
}

// addto_split: for output j and column i: home[j] ? Xs[idx[j], ord[i]] += Y[j, i] : Xa[idx[j], rows[i]] += Y[j, i]
// (rows unique, ords unique: plain read-modify-write, the same single addition as k_addto)
template <typename T>
__global__ void k_addto_split(T* __restrict__ Xa, int64_t Na, T* __restrict__ Xs, int64_t Ns,
                              const int64_t* __restrict__ idx, const uint8_t* __restrict__ home,
                              const int64_t* __restrict__ rows, const int64_t* __restrict__ ord,
                              const T* __restrict__ Y, int64_t n, int64_t out, const bool* __restrict__ mask) {
    int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    int64_t j = blockIdx.y;
    if (i >= n || j >= out) return;
    if (mask && !mask[i]) return;
    T* p = home[j] ? (Xs + idx[j] * Ns + ord[i]) : (Xa + idx[j] * Na + rows[i]);
    *p = *p + Y[j * n + i];
}

void addto_split(torch::Tensor Xa, torch::Tensor Xs, torch::Tensor idx, torch::Tensor home, torch::Tensor rows,
                 torch::Tensor ord, torch::Tensor Y, c10::optional<torch::Tensor> mask) {
    const bool* mp = mask.has_value() ? mask->data_ptr<bool>() : nullptr;
    const c10::cuda::CUDAGuard guard(Xa.device());
    int64_t Na = Xa.size(1), Ns = Xs.numel() ? Xs.size(1) : 0, out = idx.size(0), n = Y.size(1);
    if (n == 0 || out == 0) return;
    TORCH_CHECK(Y.is_contiguous() && rows.size(0) == n && ord.size(0) == n);
    dim3 block(256), grid((unsigned)((n + 255) / 256), (unsigned)out);
    auto stc = at::cuda::getCurrentCUDAStream();
    if (Xa.scalar_type() == torch::kFloat64)
        k_addto_split<double><<<grid, block, 0, stc>>>(Xa.data_ptr<double>(), Na, Xs.numel() ? Xs.data_ptr<double>() : nullptr, Ns,
            idx.data_ptr<int64_t>(), home.data_ptr<uint8_t>(), rows.data_ptr<int64_t>(), ord.data_ptr<int64_t>(), Y.data_ptr<double>(), n, out, mp);
    else
        k_addto_split<float><<<grid, block, 0, stc>>>(Xa.data_ptr<float>(), Na, Xs.numel() ? Xs.data_ptr<float>() : nullptr, Ns,
            idx.data_ptr<int64_t>(), home.data_ptr<uint8_t>(), rows.data_ptr<int64_t>(), ord.data_ptr<int64_t>(), Y.data_ptr<float>(), n, out, mp);
}

// FFN unit activations in one pass (gpu_frames4): kind 0 = no unit (0), 1 relu clamp(p, min 0), 2 linear p,
// 3 round (p + C) - C, 4 SwiGLU (g / (1 + exp(-g))) * p with g = gg[swrow[u]] -- gpu_frames2._ffn's operations in
// its order, one thread per (unit, column)
template <typename T>
__global__ void k_ffn_act(const T* __restrict__ pre, const T* __restrict__ gg, const int8_t* __restrict__ kind,
                          const int64_t* __restrict__ swrow, T C, int64_t n, int64_t H, T* __restrict__ h) {
    int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    int64_t u = blockIdx.y;
    if (i >= n || u >= H) return;
    T p = pre[u * n + i];
    T r = (T)0;
    switch (kind[u]) {
        case 1: r = (p < (T)0) ? (T)0 : p; break;
        case 2: r = p; break;
        case 3: { T a = p + C; r = a - C; } break;
        case 4: { T g = gg[swrow[u] * n + i]; T t = (T)1 + exp(-g); T s = g / t; r = s * p; } break;
        default: break;
    }
    h[u * n + i] = r;
}

torch::Tensor ffn_act(torch::Tensor pre, c10::optional<torch::Tensor> gg, torch::Tensor kind, torch::Tensor swrow, double C) {
    const c10::cuda::CUDAGuard guard(pre.device());
    int64_t H = pre.size(0), n = pre.size(1);
    auto h = torch::empty_like(pre);
    if (n == 0 || H == 0) return h;
    TORCH_CHECK(pre.is_contiguous() && (!gg.has_value() || gg->is_contiguous()));
    dim3 block(256), grid((unsigned)((n + 255) / 256), (unsigned)H);
    auto st = at::cuda::getCurrentCUDAStream();
    if (pre.scalar_type() == torch::kFloat64)
        k_ffn_act<double><<<grid, block, 0, st>>>(pre.data_ptr<double>(), gg.has_value() ? gg->data_ptr<double>() : nullptr,
            kind.data_ptr<int8_t>(), swrow.data_ptr<int64_t>(), C, n, H, h.data_ptr<double>());
    else
        k_ffn_act<float><<<grid, block, 0, st>>>(pre.data_ptr<float>(), gg.has_value() ? gg->data_ptr<float>() : nullptr,
            kind.data_ptr<int8_t>(), swrow.data_ptr<int64_t>(), (float)C, n, H, h.data_ptr<float>());
    return h;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("zero_at", &zero_at);
    m.def("lookup_win", &lookup_win);
    m.def("addto_masked", &addto_masked);
    m.def("gather2", &gather2);
    m.def("addto_split", &addto_split);
    m.def("ffn_act", &ffn_act);
}
