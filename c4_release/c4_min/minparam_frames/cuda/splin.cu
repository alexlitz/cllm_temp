// fused sparse linear map for the lane-major residual (gpu_frames2.SpLin):
//   Y[j, i] = (sum_p w[j, p] * X[lane[j, p], col(i)]) + b[j]
// accumulated in p order starting from the p = 0 term, then + b -- the same operation order as
// the torch reference path (t0, acc + t1, ..., acc + b).  *[draft -- AI-written, pending review]*
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

template <typename T>
__global__ void k_splin(const T* __restrict__ X, int64_t N, const int64_t* __restrict__ lane,
                        const T* __restrict__ w, const T* __restrict__ b, int P, int64_t out,
                        const int64_t* __restrict__ cols, int64_t n, T* __restrict__ Y) {
    int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    int64_t j = blockIdx.y;
    if (i >= n || j >= out) return;
    int64_t c = cols ? cols[i] : i;
    const int64_t* lj = lane + j * P;
    const T* wj = w + j * P;
    T acc = wj[0] * X[lj[0] * N + c];
    for (int p = 1; p < P; p++) acc = acc + wj[p] * X[lj[p] * N + c];
    if (b) acc = acc + b[j];
    Y[j * n + i] = acc;
}

torch::Tensor splin(torch::Tensor X, torch::Tensor lane, torch::Tensor w, c10::optional<torch::Tensor> b,
                    c10::optional<torch::Tensor> cols) {
    const c10::cuda::CUDAGuard guard(X.device());
    int64_t N = X.size(1), out = lane.size(0);
    int P = (int)lane.size(1);
    int64_t n = cols.has_value() ? cols->size(0) : N;
    auto Y = torch::empty({out, n}, X.options());
    if (n == 0 || out == 0) return Y;
    dim3 block(256), grid((unsigned)((n + 255) / 256), (unsigned)out);
    auto st = at::cuda::getCurrentCUDAStream();
    if (X.scalar_type() == torch::kFloat64) {
        k_splin<double><<<grid, block, 0, st>>>(X.data_ptr<double>(), N, lane.data_ptr<int64_t>(), w.data_ptr<double>(),
            b.has_value() ? b->data_ptr<double>() : nullptr, P, out, cols.has_value() ? cols->data_ptr<int64_t>() : nullptr, n, Y.data_ptr<double>());
    } else {
        k_splin<float><<<grid, block, 0, st>>>(X.data_ptr<float>(), N, lane.data_ptr<int64_t>(), w.data_ptr<float>(),
            b.has_value() ? b->data_ptr<float>() : nullptr, P, out, cols.has_value() ? cols->data_ptr<int64_t>() : nullptr, n, Y.data_ptr<float>());
    }
    return Y;
}

// X[outl[j], rows[i]] += Y[j, i]  (rows and outl unique: plain read-modify-write, no atomics)
template <typename T>
__global__ void k_addto(T* __restrict__ X, int64_t N, const int64_t* __restrict__ outl, const int64_t* __restrict__ rows,
                        const T* __restrict__ Y, int64_t n, int64_t out) {
    int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    int64_t j = blockIdx.y;
    if (i >= n || j >= out) return;
    int64_t r = rows ? rows[i] : i;
    T* p = X + outl[j] * N + r;
    *p = *p + Y[j * n + i];
}

void addto(torch::Tensor X, torch::Tensor outl, c10::optional<torch::Tensor> rows, torch::Tensor Y) {
    const c10::cuda::CUDAGuard guard(X.device());
    int64_t N = X.size(1), out = outl.size(0), n = Y.size(1);
    if (n == 0 || out == 0) return;
    dim3 block(256), grid((unsigned)((n + 255) / 256), (unsigned)out);
    auto st = at::cuda::getCurrentCUDAStream();
    if (X.scalar_type() == torch::kFloat64)
        k_addto<double><<<grid, block, 0, st>>>(X.data_ptr<double>(), N, outl.data_ptr<int64_t>(), rows.has_value() ? rows->data_ptr<int64_t>() : nullptr, Y.data_ptr<double>(), n, out);
    else
        k_addto<float><<<grid, block, 0, st>>>(X.data_ptr<float>(), N, outl.data_ptr<int64_t>(), rows.has_value() ? rows->data_ptr<int64_t>() : nullptr, Y.data_ptr<float>(), n, out);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("splin", &splin);
    m.def("addto", &addto);
}
