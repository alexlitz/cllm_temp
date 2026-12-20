// helper kernels for gpu_frames9 (evaluator v9).  *[draft -- AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.19
//
// evict_rows: v2's eviction rules (gpu_frames.Cache.evict_merge (D), (Z) and the full-key collision check, as in
// lsm.evict_merge_v2 / v9) for the entries of the hash groups a chunk touches, one thread per ENTRY.  The caller passes
// the touched groups' committed entries and the chunk's entries in (group, position) order -- the order of the sort by
// (hash, position) -- with their group index.  A full-key run is the set of a group's entries whose key hash
// (gpu_frames._hash_cols of the whole key) is equal; per group a table of RMAX runs is filled with atomics:
//   pass 1: the entry's key hash; its run slot (claimed with atomicCAS; overflow flag if the group has more than RMAX
//           distinct keys -> the caller takes the generic path); the run's last position (atomicMax);
//   pass 2: the entry whose position is its run's last records its index;
//   pass 3: (D) keep iff last - position < g (g < 0: keep all); collision flag if the key differs from the run's last
//           entry's key (the generic path then raises, as before); kept entries counted per run;
//   pass 4: (Z) a run with exactly one kept entry (its last) whose value is all zero: that entry is not kept.
// Output: keep[i] in {0, 1}.  The caller keeps the entries with keep = 1 in their order.  Only decisions about which
// entries stay: no value of the network is computed here.
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#define RMAX 16
#define EMPTY ((long long)0x7fffffffffffffffLL)

template <typename T>
__device__ __forceinline__ long long khash(const T* __restrict__ k, int dk) {
    long long hh = 0x2545F4914F6CDD1DLL;
    const unsigned long long M1 = (unsigned long long)(-7046029254386353131LL);
    for (int j = 0; j < dk; j++) {
        T v = k[j] + (T)0;
        long long b;
        if (sizeof(T) == 8) b = __double_as_longlong((double)v);
        else b = (long long)__float_as_int((float)v);
        hh = (long long)((unsigned long long)(hh ^ b) * M1);
        hh = hh ^ (hh >> 29);
    }
    return hh;
}

template <typename T>
__global__ void k_ev1(const T* __restrict__ K, int dk, const int64_t* __restrict__ P, const int64_t* __restrict__ gid,
                      int64_t n, long long* __restrict__ tkey, long long* __restrict__ tlast, int8_t* __restrict__ slot,
                      int32_t* __restrict__ flags) {
    int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    long long h = khash(K + i * dk, dk);
    if (h == EMPTY) { atomicOr(flags, 1); slot[i] = -1; return; }
    long long* tk = tkey + gid[i] * RMAX;
    int s = -1;
    for (int r = 0; r < RMAX; r++) {
        long long old = atomicCAS((unsigned long long*)&tk[r], (unsigned long long)EMPTY, (unsigned long long)h);
        if (old == EMPTY || old == h) { s = r; break; }
    }
    if (s < 0) { atomicOr(flags, 1); slot[i] = -1; return; }
    slot[i] = (int8_t)s;
    atomicMax((long long*)&tlast[gid[i] * RMAX + s], (long long)P[i]);
}

__global__ void k_ev2(const int64_t* __restrict__ P, const int64_t* __restrict__ gid, int64_t n, const int8_t* __restrict__ slot,
                      const long long* __restrict__ tlast, int64_t* __restrict__ tidx) {
    int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i >= n || slot[i] < 0) return;
    int64_t t = gid[i] * RMAX + slot[i];
    if ((long long)P[i] == tlast[t]) tidx[t] = i;
}

template <typename T>
__global__ void k_ev3(const T* __restrict__ K, int dk, const int64_t* __restrict__ P, const int64_t* __restrict__ gid,
                      int64_t n, const int8_t* __restrict__ slot, const long long* __restrict__ tlast,
                      const int64_t* __restrict__ tidx, int64_t gwin, int32_t* __restrict__ tcnt, uint8_t* __restrict__ keep,
                      int32_t* __restrict__ flags) {
    int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i >= n || slot[i] < 0) return;
    int64_t t = gid[i] * RMAX + slot[i];
    const T* k = K + i * dk;
    const T* lk = K + tidx[t] * dk;
    for (int j = 0; j < dk; j++) if (!(k[j] == lk[j])) atomicOr(flags, 2);
    bool kp = gwin < 0 || ((int64_t)tlast[t] - P[i]) < gwin;
    keep[i] = kp ? 1 : 0;
    if (kp) atomicAdd(&tcnt[t], 1);
}

template <typename T>
__global__ void k_ev4(const T* __restrict__ V, int dv, const int64_t* __restrict__ gid, int64_t n,
                      const int8_t* __restrict__ slot, const int64_t* __restrict__ tidx, const int32_t* __restrict__ tcnt,
                      uint8_t* __restrict__ keep) {
    int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i >= n || slot[i] < 0) return;
    int64_t t = gid[i] * RMAX + slot[i];
    if (tidx[t] != i || tcnt[t] != 1 || !keep[i]) return;
    const T* v = V + i * dv;
    bool z = true;
    for (int j = 0; j < dv; j++) z = z && (v[j] == (T)0);
    if (z) keep[i] = 0;
}

// K, V, P, gid: the entries in (group, position) order; G groups.  keep (uint8, n) out; flags (int32, 1) out.
void evict_rows(torch::Tensor K, torch::Tensor V, torch::Tensor P, torch::Tensor gid, int64_t G, int64_t gwin,
                int64_t zero, torch::Tensor keep, torch::Tensor flags) {
    const c10::cuda::CUDAGuard guard(K.device());
    int64_t n = P.size(0);
    if (n == 0) return;
    auto st = at::cuda::getCurrentCUDAStream();
    auto o64 = P.options();
    auto tkey = torch::full({G * RMAX}, (int64_t)EMPTY, o64);
    auto tlast = torch::full({G * RMAX}, (int64_t)(-EMPTY - 1), o64);
    auto tidx = torch::zeros({G * RMAX}, o64);
    auto tcnt = torch::zeros({G * RMAX}, o64.dtype(torch::kInt32));
    auto slot = torch::empty({n}, o64.dtype(torch::kInt8));
    int dk = (int)K.size(1), dv = (int)V.size(1);
    dim3 b(256), g((unsigned)((n + 255) / 256));
    long long* tk = (long long*)tkey.data_ptr<int64_t>();
    long long* tl = (long long*)tlast.data_ptr<int64_t>();
#define EV(T) \
    k_ev1<T><<<g, b, 0, st>>>(K.data_ptr<T>(), dk, P.data_ptr<int64_t>(), gid.data_ptr<int64_t>(), n, tk, tl, \
                              slot.data_ptr<int8_t>(), flags.data_ptr<int32_t>()); \
    k_ev2<<<g, b, 0, st>>>(P.data_ptr<int64_t>(), gid.data_ptr<int64_t>(), n, slot.data_ptr<int8_t>(), tl, tidx.data_ptr<int64_t>()); \
    k_ev3<T><<<g, b, 0, st>>>(K.data_ptr<T>(), dk, P.data_ptr<int64_t>(), gid.data_ptr<int64_t>(), n, slot.data_ptr<int8_t>(), \
                              tl, tidx.data_ptr<int64_t>(), gwin, tcnt.data_ptr<int32_t>(), keep.data_ptr<uint8_t>(), \
                              flags.data_ptr<int32_t>()); \
    if (zero) k_ev4<T><<<g, b, 0, st>>>(V.data_ptr<T>(), dv, gid.data_ptr<int64_t>(), n, slot.data_ptr<int8_t>(), \
                                        tidx.data_ptr<int64_t>(), tcnt.data_ptr<int32_t>(), keep.data_ptr<uint8_t>());
    if (K.scalar_type() == torch::kFloat64) { EV(double) } else { EV(float) }
#undef EV
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("evict_rows", &evict_rows);
}
