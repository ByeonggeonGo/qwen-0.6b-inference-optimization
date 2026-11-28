// stream_bw.cu — how fast can one persistent kernel stream "the weights" from DRAM, and does
// pinning part of them in L2 actually produce hits?
//
// Simulates one decode step's weight traffic: a 1192 MB buffer read once per pass, split into
// 84 contiguous per-SM partitions. Variants:
//   ldg     : plain 16B __ldg loads by every warp (what the 01 GEMVs do)
//   tma     : 1 producer warp streams 12 KB chunks via cp.async.bulk into an smem ring,
//             consumer warps wait on mbarriers and reduce the chunk (megakernel memory pipeline)
//   tma+L2  : same, but the first --pin MB of every pass are loaded with an L2 evict_last
//             policy (and a persisting L2 carve-out), the rest with evict_first
//
// Build: nvcc -O3 -std=c++17 -arch=sm_120 bench/stream_bw.cu -o build/stream_bw
// Run  : ./build/stream_bw [--pin MB] [--slots N] [--chunk KB]

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e)); exit(1);} } while (0)

// ---------------------------------------------------------------- PTX helpers
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    asm volatile(
        "{\n .reg .pred p;\n"
        "W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        " @!p bra W;\n}" :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
        :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
__device__ __forceinline__ uint64_t policy_evict_first() {
    uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t policy_evict_last() {
    uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}

// ---------------------------------------------------------------- ldg variant
__global__ void __launch_bounds__(256) ldg_kernel(const uint4* __restrict__ buf, size_t n16, unsigned* out) {
    uint32_t acc = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + 3 * stride < n16; i += 4 * stride) {
        uint4 a = __ldg(buf + i), b = __ldg(buf + i + stride), c = __ldg(buf + i + 2 * stride), d = __ldg(buf + i + 3 * stride);
        acc ^= a.x ^ a.w ^ b.x ^ b.w ^ c.x ^ c.w ^ d.x ^ d.w;
    }
    for (; i < n16; i += stride) { uint4 a = __ldg(buf + i); acc ^= a.x ^ a.w; }
    if (acc == 0x12345678u) out[0] = acc;  // keep loads alive
}

// ---------------------------------------------------------------- tma variant
// Pass layout: global byte range [0, total) where [0, pin) is the pinned prefix.
// SM b streams chunks c = b, b + G, b + 2G, ... (interleaved so the pinned prefix is spread over all SMs).
__global__ void tma_kernel(const uint8_t* __restrict__ buf, size_t total, size_t pin, int chunk,
                           int slots, int passes, unsigned* out) {
    extern __shared__ __align__(128) uint8_t smem[];
    uint64_t* full  = reinterpret_cast<uint64_t*>(smem);
    uint64_t* empty = full + slots;
    uint8_t* ring = smem + 1024;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n_cons = blockDim.x / 32 - 1;
    if (threadIdx.x == 0) {
        for (int s = 0; s < slots; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], n_cons); }
        asm volatile("fence.mbarrier_init.release.cluster;");
    }
    __syncthreads();

    const size_t n_chunks = (total + chunk - 1) / chunk;
    if (warp == 0) {
        if (lane == 0) {
            const uint64_t pf = policy_evict_first(), pl = policy_evict_last();
            int k = 0;  // local chunk counter
            for (int p = 0; p < passes; ++p)
                for (size_t c = blockIdx.x; c < n_chunks; c += gridDim.x, ++k) {
                    int s = k % slots;
                    if (k >= slots) mbar_wait(&empty[s], ((k / slots) - 1) & 1);
                    size_t off = c * chunk;
                    uint32_t n = (uint32_t)(total - off < (size_t)chunk ? total - off : (size_t)chunk);
                    mbar_expect_tx(&full[s], n);
                    tma_load(ring + (size_t)s * chunk, buf + off, n, &full[s], off < pin ? pl : pf);
                }
        }
    } else {
        // consumer warps take turns: local chunk k belongs to consumer (k % n_cons)
        const int me = warp - 1;
        uint32_t acc = 0;
        int k = 0;
        for (int p = 0; p < passes; ++p)
            for (size_t c = blockIdx.x; c < n_chunks; c += gridDim.x, ++k) {
                int s = k % slots;
                mbar_wait(&full[s], (k / slots) & 1);
                if (k % n_cons == me) {
                    size_t off = c * chunk;
                    int n = (int)(total - off < (size_t)chunk ? total - off : (size_t)chunk);
                    const uint4* q = reinterpret_cast<const uint4*>(ring + (size_t)s * chunk);
                    for (int i = lane; i < n / 16; i += 32) { uint4 v = q[i]; acc ^= v.x ^ v.w; }
                }
                __syncwarp();
                if (lane == 0) mbar_arrive(&empty[s]);
            }
        if (acc == 0x12345678u) out[0] = acc;
    }
}

int main(int argc, char** argv) {
    size_t total_mb = 1192, pin_mb = 0;
    int slots = 7, chunk_kb = 12, passes = 20, cons = 7;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&] { return std::atoi(argv[++i]); };
        if (a == "--pin") pin_mb = nx();
        else if (a == "--slots") slots = nx();
        else if (a == "--chunk") chunk_kb = nx();
        else if (a == "--cons") cons = nx();
        else if (a == "--total") total_mb = nx();
    }
    int sms; CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    const size_t total = total_mb << 20, pin = pin_mb << 20;
    const int chunk = chunk_kb << 10;
    uint8_t* buf; unsigned* out;
    CUDA_CHECK(cudaMalloc(&buf, total));
    CUDA_CHECK(cudaMemset(buf, 1, total));
    CUDA_CHECK(cudaMalloc(&out, 4));
    int max_persist = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, 0));
    if (pin && !getenv("NO_CARVEOUT"))
        CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, std::min<size_t>(pin, max_persist)));

    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    auto report = [&](const char* name, auto launch) {
        launch(1);  // warmup
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaEventRecord(e0);
        launch(passes);
        cudaEventRecord(e1);
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms; cudaEventElapsedTime(&ms, e0, e1);
        double us = ms * 1e3 / passes;
        printf("%-34s %8.1f us/pass  %6.1f GB/s (effective, %zu MB/pass)\n", name, us, total / us / 1e3, total_mb);
    };

    report("ldg (grid 3*SM x 256)", [&](int p) {
        for (int i = 0; i < p; ++i) ldg_kernel<<<sms * 3, 256>>>((const uint4*)buf, total / 16, out);
    });
    size_t smem = 1024 + (size_t)slots * chunk;
    CUDA_CHECK(cudaFuncSetAttribute(tma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    char name[96];
    snprintf(name, sizeof name, "tma ring %dx%dKB, %d cons, pin %zuMB", slots, chunk_kb, cons, pin_mb);
    report(name, [&](int p) {
        tma_kernel<<<sms, 32 * (cons + 1), smem>>>(buf, total, pin, chunk, slots, p, out);
    });
    CUDA_CHECK(cudaGetLastError());
    return 0;
}
