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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("flag_mask", &flag_mask);
}
