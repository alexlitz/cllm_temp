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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("ffn_run", &ffn_run);
    m.def("unembed_argmax", &unembed_argmax);
}
