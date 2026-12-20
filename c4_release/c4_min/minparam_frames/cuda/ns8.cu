// helper kernels for gpu_frames8 (evaluator v8).  *[draft -- AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.17
//
// partition: a stable counting sort of the chunk's rows by class id (0..255): order[] lists the rows of class 0
// ascending, then class 1, ...; rank[r] = the row's index within its class; counts per class.  (Only index
// bookkeeping: which rows a kernel works on.  No value of the network passes through here.)
// gather_entries: the entries of the first boundary, written by the front kernel by row (EB: slot-major, row
// columns), copied into per-(class, head) row-major K and V arrays of the class's rows, in row order.
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#define PB 1024

__global__ void k_hist(const uint8_t* __restrict__ cls, int64_t N, int32_t* __restrict__ cnt) {
    __shared__ int32_t h[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) h[i] = 0;
    __syncthreads();
    int64_t r = blockIdx.x * (int64_t)PB + threadIdx.x;
    if (r < N) atomicAdd(&h[cls[r]], 1);
    __syncthreads();
    for (int i = threadIdx.x; i < 256; i += blockDim.x) cnt[(int64_t)blockIdx.x * 256 + i] = h[i];
}

// base[b * 256 + k]: the position in order[] of block b's first row of class k
__global__ void k_place(const uint8_t* __restrict__ cls, int64_t N, const int64_t* __restrict__ base,
                        int64_t* __restrict__ order, int32_t* __restrict__ rank, const int64_t* __restrict__ cstart) {
    __shared__ int32_t wc[PB / 32][256];
    int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < (PB / 32) * 256; i += blockDim.x) (&wc[0][0])[i] = 0;
    __syncthreads();
    int64_t r = blockIdx.x * (int64_t)PB + threadIdx.x;
    bool act = r < N;
    int k = act ? (int)cls[r] : 256 + lane;              // (inactive lanes: distinct dummy keys)
    unsigned peers = __match_any_sync(0xffffffffu, k);
    int within = __popc(peers & ((1u << lane) - 1u));
    int leader = __ffs(peers) - 1;
    if (act && lane == leader) wc[w][k] = __popc(peers);
    __syncthreads();
    if (!act) return;
    int64_t off = base[(int64_t)blockIdx.x * 256 + k];
    for (int v = 0; v < w; v++) off += wc[v][k];
    int64_t p = off + within;
    order[p] = r;
    rank[r] = (int32_t)(p - cstart[k]);
}

std::vector<torch::Tensor> partition(torch::Tensor cls) {
    const c10::cuda::CUDAGuard guard(cls.device());
    int64_t N = cls.size(0);
    int64_t nb = (N + PB - 1) / PB;
    auto st = at::cuda::getCurrentCUDAStream();
    auto opt = cls.options();
    auto cnt = torch::zeros({std::max<int64_t>(nb, 1), 256}, opt.dtype(torch::kInt32));
    auto order = torch::empty({N}, opt.dtype(torch::kInt64));
    auto rank = torch::empty({N}, opt.dtype(torch::kInt32));
    if (N == 0) return {order, rank, torch::zeros({256}, opt.dtype(torch::kInt64)), torch::zeros({257}, opt.dtype(torch::kInt64))};
    k_hist<<<(unsigned)nb, PB, 0, st>>>(cls.data_ptr<uint8_t>(), N, cnt.data_ptr<int32_t>());
    auto c64 = cnt.to(torch::kInt64);
    auto tot = c64.sum(0);                                                   // per class
    auto cstart = torch::cat({torch::zeros({1}, tot.options()), tot.cumsum(0)});   // 257
    // base[b][k] = cstart[k] + sum_{b' < b} cnt[b'][k]
    auto within = c64.t().contiguous().cumsum(1).t() - c64;           // (an inner-dim scan: the outer-dim one is slow)
    auto base = (within + cstart.slice(0, 0, 256).unsqueeze(0)).contiguous();
    k_place<<<(unsigned)nb, PB, 0, st>>>(cls.data_ptr<uint8_t>(), N, base.data_ptr<int64_t>(), order.data_ptr<int64_t>(),
                                         rank.data_ptr<int32_t>(), cstart.data_ptr<int64_t>());
    return {order, rank, tot, cstart};
}

// desc rows: [rows ptr, n, slot offset, dk, dv, K ptr, V ptr, P ptr] (P: the rows' positions)
template <typename T>
__global__ void k_gather_entries(const T* __restrict__ EB, int64_t N, const int64_t* __restrict__ desc, const int64_t* __restrict__ pos) {
    const int64_t* d = desc + blockIdx.y * 8;
    int64_t* Pp = (int64_t*)d[7];
    const int64_t* rows = (const int64_t*)d[0];
    int64_t n = d[1], o = d[2];
    int dk = (int)d[3], dv = (int)d[4];
    T* K = (T*)d[5];
    T* V = (T*)d[6];
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        int64_t r = rows[i];
        for (int j = 0; j < dk; j++) K[i * dk + j] = EB[(o + j) * N + r];
        for (int j = 0; j < dv; j++) V[i * dv + j] = EB[(o + dk + j) * N + r];
        Pp[i] = pos[r];
    }
}

void gather_entries(torch::Tensor EB, torch::Tensor desc, int64_t nmax, torch::Tensor pos) {
    const c10::cuda::CUDAGuard guard(EB.device());
    int64_t nd = desc.size(0);
    if (nd == 0 || nmax == 0) return;
    int64_t N = EB.size(1);
    dim3 grid((unsigned)std::min<int64_t>((nmax + 255) / 256, 4096), (unsigned)nd);
    auto st = at::cuda::getCurrentCUDAStream();
    if (EB.scalar_type() == torch::kFloat64)
        k_gather_entries<double><<<grid, 256, 0, st>>>(EB.data_ptr<double>(), N, desc.data_ptr<int64_t>(), pos.data_ptr<int64_t>());
    else
        k_gather_entries<float><<<grid, 256, 0, st>>>(EB.data_ptr<float>(), N, desc.data_ptr<int64_t>(), pos.data_ptr<int64_t>());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("partition", &partition);
    m.def("gather_entries", &gather_entries);
}
