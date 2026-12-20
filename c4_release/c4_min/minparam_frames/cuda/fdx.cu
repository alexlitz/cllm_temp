// round 8 (opt-in): the fast draft's device side.  *[draft -- AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.21
//
// expand:   32-byte per-step records (fastdraft.c `Rec`: pc ax sp bp stk maddr mval fl) -> the 35 frame tokens per step
//           (int16 local ids), the same function as fastdraft.c rec_tokens / frref.c frame():
//             [PC b0..b3][AX ..][SP ..][BP ..][STK ..] then MST maddr mval END (fl bit0) or MNP 0 x8 END;
//             fl bit1: THEND byte THSTART over 25..27 (byte = fl >> 8 & 255); fl bit2: TOOL_CALL in place of END.
//           Defined for every 32-byte value (fastdraft.c rec_tokens is the same function; fdx_check.py: random records).
//           out[off + 35 i + j] = token j of record i.  One thread per token.
// mismatch: the first index i < n with pred[i] != exp[i] (atomicMin; *out initialised to n by the caller) -- the
//           device-side comparison of every prediction with the draft token it was teacher-forced against.
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

struct Ids { int reg[5]; int mst, mnp, end, thend, thstart, tool, halt; };

__global__ void k_expand(const uint32_t* __restrict__ rec, int64_t n, int16_t* __restrict__ out, Ids L) {
    int64_t g = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n * 35) return;
    int64_t i = g / 35;
    int j = (int)(g - i * 35);
    const uint32_t* r = rec + 8 * i;
    uint32_t fl = r[7];
    int t;
    if (j < 25) {
        int f = j / 5, b = j % 5;
        t = b == 0 ? L.reg[f] : (int)((r[f] >> (8 * (b - 1))) & 255u);
    } else if (j == 34) {
        t = (fl & 4u) ? L.tool : L.end;
    } else if ((fl & 2u) && j <= 27) {
        t = j == 25 ? L.thend : (j == 26 ? (int)((fl >> 8) & 255u) : L.thstart);
    } else if (fl & 1u) {
        t = j == 25 ? L.mst : (int)((r[j < 30 ? 5 : 6] >> (8 * ((j - 26) & 3))) & 255u);
    } else {
        t = j == 25 ? L.mnp : 0;
    }
    out[g] = (int16_t)t;
}

void expand(torch::Tensor rec, torch::Tensor out, int64_t off, std::vector<int64_t> ids) {
    TORCH_CHECK(rec.is_cuda() && rec.dtype() == torch::kInt32 && rec.is_contiguous() && rec.dim() == 2 && rec.size(1) == 8);
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kInt16 && out.is_contiguous() && ids.size() == 12);
    int64_t n = rec.size(0);
    TORCH_CHECK(off >= 0 && off + 35 * n <= out.numel());
    if (!n) return;
    const at::cuda::OptionalCUDAGuard guard(rec.device());
    Ids L;
    for (int k = 0; k < 5; k++) L.reg[k] = (int)ids[k];
    L.mst = ids[5]; L.mnp = ids[6]; L.end = ids[7]; L.thend = ids[8]; L.thstart = ids[9]; L.tool = ids[10]; L.halt = ids[11];
    int64_t tot = 35 * n;
    int th = 256;
    k_expand<<<(unsigned)((tot + th - 1) / th), th, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const uint32_t*)rec.data_ptr<int32_t>(), n, out.data_ptr<int16_t>() + off, L);
}

template <typename P>
__global__ void k_mismatch(const P* __restrict__ pred, const int16_t* __restrict__ exp, int64_t n,
                           unsigned long long* __restrict__ out) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && (int64_t)pred[i] != (int64_t)exp[i]) atomicMin(out, (unsigned long long)i);
}

void mismatch(torch::Tensor pred, torch::Tensor exp, torch::Tensor out) {
    TORCH_CHECK(pred.is_cuda() && exp.is_cuda() && out.is_cuda() && exp.dtype() == torch::kInt16);
    TORCH_CHECK(out.dtype() == torch::kInt64 && out.numel() == 1 && pred.is_contiguous() && exp.is_contiguous());
    TORCH_CHECK(pred.numel() == exp.numel());
    int64_t n = exp.numel();
    if (!n) return;
    const at::cuda::OptionalCUDAGuard guard(pred.device());
    int th = 256;
    unsigned blocks = (unsigned)((n + th - 1) / th);
    auto st = at::cuda::getCurrentCUDAStream();
    unsigned long long* o = (unsigned long long*)out.data_ptr<int64_t>();
    if (pred.dtype() == torch::kInt64) k_mismatch<int64_t><<<blocks, th, 0, st>>>(pred.data_ptr<int64_t>(), exp.data_ptr<int16_t>(), n, o);
    else if (pred.dtype() == torch::kInt32) k_mismatch<int32_t><<<blocks, th, 0, st>>>(pred.data_ptr<int32_t>(), exp.data_ptr<int16_t>(), n, o);
    else if (pred.dtype() == torch::kInt16) k_mismatch<int16_t><<<blocks, th, 0, st>>>(pred.data_ptr<int16_t>(), exp.data_ptr<int16_t>(), n, o);
    else TORCH_CHECK(false, "mismatch: prediction dtype");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("expand", &expand);
    m.def("mismatch", &mismatch);
}
