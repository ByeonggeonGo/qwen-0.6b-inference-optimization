// ll_fanin.cu — the megakernel's handoff pattern in isolation: every round, each of the 84 blocks
// writes its ~12 rows of a 1024-word LL vector and then polls all 1024 words (224 threads).
// Measures time per round (= one all-to-all handoff), optionally while a warp per SM streams
// weights with TMA and/or a warp keeps LSU loads to DRAM in flight.
//
// Build: nvcc -O3 -std=c++17 -arch=sm_120 bench/ll_fanin.cu -o build/ll_fanin
// Run  : ./build/ll_fanin

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA %s: %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)

using u64 = unsigned long long;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ u64 gtime() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void st_ll(u64* p, u64 w) { asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(w) : "memory"); }
__device__ __forceinline__ u64 ld_ll(const u64* p) { u64 w; asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(w) : "l"(p) : "memory"); return w; }

constexpr int kWords = 1024, kCons = 224;

// block: warp 0 = TMA streamer (if tma), warp 1 = LSU DRAM loader (if lsu), warps 2..8 = 224 consumers
__global__ void k(u64* vec, int rounds, const uint8_t* buf, size_t total, int tma, int lsu, u64* out,
                  volatile int* stop, u64* bytes) {
    extern __shared__ __align__(128) uint8_t smem[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp == 0) {
        if (!tma || lane) return;
        uint64_t* bar = reinterpret_cast<uint64_t*>(smem);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(bar)));
        size_t off = (size_t)blockIdx.x * 98304;
        uint32_t ph = 0;
        uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
        u64 nb = 0;
        while (!*stop) {  // `tma` x 12 KB in flight
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(tma * 12288));
            nb += (u64)tma * 12288;
            for (int i = 0; i < tma; ++i) {
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                             :: "r"(smem_u32(smem + 128 + i * 12288)), "l"(buf + off), "r"(12288), "r"(smem_u32(bar)), "l"(pol) : "memory");
                off = (off + 12288 * gridDim.x) % (total - 12288);
            }
            asm volatile("{\n .reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}"
                         :: "r"(smem_u32(bar)), "r"(ph) : "memory");
            ph ^= 1;
        }
        atomicAdd(bytes, nb);
        return;
    }
    if (warp == 1) {
        if (!lsu) return;
        size_t off = ((size_t)blockIdx.x * 1048576 + lane * 32) % total;
        unsigned acc = 0;
        while (!*stop) {  // 24 x 1 KB per warp in flight
            unsigned v[24];
#pragma unroll
            for (int u = 0; u < 24; ++u) { v[u] = __ldcg(reinterpret_cast<const unsigned*>(buf + off)); off = (off + 1024 * 97) % (total - 64); }
#pragma unroll
            for (int u = 0; u < 24; ++u) acc ^= v[u];
            if (acc == 0x1234567u) out[2] = acc;
        }
        return;
    }
    const int t = threadIdx.x - 64;
    const int r0 = blockIdx.x * kWords / gridDim.x, r1 = (blockIdx.x + 1) * kWords / gridDim.x;
    u64 t0 = gtime();
    for (int r = 1; r <= rounds; ++r) {
        if (t < r1 - r0) st_ll(vec + r0 + t, ((u64)r << 32) | (unsigned)t);
        constexpr int NW = (kWords + kCons - 1) / kCons;
        u64 w[NW];
#pragma unroll
        for (int j = 0; j < NW; ++j) { int i = t + j * kCons; if (i < kWords) w[j] = ld_ll(vec + i); }
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            int i = t + j * kCons;
            if (i < kWords) while ((unsigned)(w[j] >> 32) < (unsigned)r) w[j] = ld_ll(vec + i);
        }
        asm volatile("bar.sync 1, %0;" :: "n"(kCons) : "memory");
    }
    if (t == 0) atomicMax(out, gtime() - t0);
    if (blockIdx.x == 0 && t == 0) *stop = 1;
}

int main() {
    int sms; CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    const size_t total = 1192ull << 20;
    uint8_t* buf; u64 *vec, *out; int* stop;
    CUDA_CHECK(cudaMalloc(&buf, total));
    CUDA_CHECK(cudaMalloc(&vec, kWords * 8));
    CUDA_CHECK(cudaMalloc(&out, 32));
    CUDA_CHECK(cudaMalloc(&stop, 4));
    const int rounds = 2000, smem = 128 + 7 * 12288;
    CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    u64* bytes; CUDA_CHECK(cudaMalloc(&bytes, 8));
    for (int tma : {0, 1, 2, 3, 4, 7})
        for (int lsu = 0; lsu < 1; ++lsu) {
            CUDA_CHECK(cudaMemset(bytes, 0, 8));
            CUDA_CHECK(cudaMemset(vec, 0, kWords * 8));
            CUDA_CHECK(cudaMemset(out, 0, 32));
            CUDA_CHECK(cudaMemset(stop, 0, 4));
            void* args[] = {&vec, (void*)&rounds, &buf, (void*)&total, &tma, &lsu, &out, &stop, &bytes};
            CUDA_CHECK(cudaLaunchCooperativeKernel((void*)k, dim3(sms), dim3(64 + kCons), args, smem, 0));
            CUDA_CHECK(cudaDeviceSynchronize());
            u64 ns; CUDA_CHECK(cudaMemcpy(&ns, out, 8, cudaMemcpyDeviceToHost));
            printf("TMA loads in flight per SM: %d x 12 KB -> all-to-all handoff %.2f us/round\n",
                   tma, ns / 1e3 / rounds);
        }
    return 0;
}
