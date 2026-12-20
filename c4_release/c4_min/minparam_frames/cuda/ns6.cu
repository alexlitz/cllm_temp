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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("flag_mask", &flag_mask);
    m.def("merge_vis", &merge_vis);
}
