// l2_prefetch.cu — does an L2 prefetch actually land in L2? Every SM prefetches its slice of a
// region (LSU prefetch.global.L2 per 128 B line, or one TMA cp.async.bulk.prefetch.L2), waits,
// then times TMA loads of the same slice. If the prefetch worked, the loads run at L2 speed.
//
// Build: nvcc -O3 -std=c++17 -arch=sm_120 bench/l2_prefetch.cu -o build/l2_prefetch
// Run  : ./build/l2_prefetch

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA %s: %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)

using u64 = unsigned long long;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ u64 gtime() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

// mode 0: no prefetch, 1: LSU prefetch.global.L2, 2: TMA bulk prefetch, 3: LSU ld (real loads)
__global__ void k(const uint8_t* buf, size_t slice, int mode, u64 wait_ns, u64* out, int hint,
                  const uint8_t* other = nullptr, size_t inter = 0) {
    extern __shared__ __align__(128) uint8_t smem[];
    uint64_t* bar = reinterpret_cast<uint64_t*>(smem);
    uint8_t* ring = smem + 256;
    const uint8_t* my = buf + (size_t)blockIdx.x * slice;
    if (threadIdx.x == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(bar)));
    __syncthreads();
    if (mode == 1) {
        for (size_t o = threadIdx.x * 128; o < slice; o += blockDim.x * 128)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(my + o));
    } else if (mode == 2) {
        if (threadIdx.x == 0)
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(my), "r"((uint32_t)slice) : "memory");
    } else if (mode == 4) {  // cp.async (LDGSTS) 16 B per 32 B sector into a 128 B scratch area
        uint32_t scr = smem_u32(smem + 64) + (threadIdx.x & 3) * 16;
        for (size_t o = threadIdx.x * 32; o < slice; o += blockDim.x * 32)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(scr), "l"(my + o) : "memory");
        asm volatile("cp.async.wait_all;" ::: "memory");
    } else if (mode == 5) {  // ld.cg 4 B per 32 B sector
        unsigned acc = 0;
        for (size_t o = threadIdx.x * 32; o < slice; o += blockDim.x * 32) acc ^= __ldcg((const unsigned*)(my + o));
        if (acc == 0x1234567u) out[1] = acc;
    } else if (mode == 3) {
        unsigned acc = 0;
        for (size_t o = threadIdx.x * 16; o < slice; o += blockDim.x * 16) acc ^= __ldcg((const unsigned*)(my + o));
        if (acc == 0x1234567u) out[1] = acc;
    }
    u64 t0 = gtime();
    while (gtime() - t0 < wait_ns) {}
    __syncthreads();
    if (threadIdx.x == 0 && inter) {  // stream other data through L2 (evict_first), like the weight stream
        uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
        const uint8_t* o2 = other + (size_t)blockIdx.x * inter;
        uint32_t ph2 = 0;
        for (size_t o = 0; o < inter; o += 12288) {
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(12288));
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                         :: "r"(smem_u32(ring)), "l"(o2 + o), "r"(12288), "r"(smem_u32(bar)), "l"(pol) : "memory");
            asm volatile("{\n .reg .pred p;\nW2: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W2;\n}"
                         :: "r"(smem_u32(bar)), "r"(ph2) : "memory");
            ph2 ^= 1;
        }
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(bar)));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        u64 s = gtime();
        uint32_t ph = 0;
        for (size_t o = 0; o < slice; o += 12288) {
            uint32_t n = (uint32_t)(slice - o < 12288 ? slice - o : 12288);
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(n));
            if (hint) {
                uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                             :: "r"(smem_u32(ring)), "l"(my + o), "r"(n), "r"(smem_u32(bar)), "l"(pol) : "memory");
            } else {
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                             :: "r"(smem_u32(ring)), "l"(my + o), "r"(n), "r"(smem_u32(bar)) : "memory");
            }
            asm volatile("{\n .reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}"
                         :: "r"(smem_u32(bar)), "r"(ph) : "memory");
            ph ^= 1;
        }
        atomicAdd(out, gtime() - s);
    }
}

int main() {
    int sms; CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    const size_t slice = 192 << 10;  // 192 KB per SM -> 16 MB total
    uint8_t* buf; u64* out;
    CUDA_CHECK(cudaMalloc(&buf, 1ull << 30));
    CUDA_CHECK(cudaMalloc(&out, 16));
    CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 256 + 12288));
    const char* names[] = {"no prefetch", "LSU prefetch.global.L2", "TMA cp.async.bulk.prefetch.L2",
                           "LSU ld.cg 16B/16B (real load)", "cp.async.cg 16B per 32B sector", "ld.cg 4B per 32B sector"};
    size_t off = 0;
    for (int hint = 0; hint < 2; ++hint)
    for (int mode = 0; mode < 6; ++mode) {
        if (mode == 1 || mode == 2 || mode == 4) continue;
        double tot = 0; const int reps = 5;
        for (int r = 0; r < reps; ++r) {
            off = (off + (64ull << 20)) % ((1ull << 30) - slice * sms);  // fresh (uncached) region
            CUDA_CHECK(cudaMemset(out, 0, 16));
            k<<<sms, 256, 256 + 12288>>>(buf + off, slice, mode, 40000, out, hint);
            CUDA_CHECK(cudaDeviceSynchronize());
            u64 ns; CUDA_CHECK(cudaMemcpy(&ns, out, 8, cudaMemcpyDeviceToHost));
            tot += ns / 1e3 / sms;
        }
        printf("%-32s : TMA read%s of 192 KB/SM after 40 us wait: %6.1f us/SM (serial 12 KB chunks)\n",
               names[mode], hint ? " (evict_first hint)" : "", tot / reps);
    }
    printf("--- touch (ld.cg 4B/sector) 16 MB, then every SM streams N KB of other data (evict_first TMA), then re-read\n");
    uint8_t* other; CUDA_CHECK(cudaMalloc(&other, 512ull << 20));
    for (size_t inter_kb : {0, 96, 192, 384, 768, 1536}) {
        for (int mode : {0, 5}) {
            double tot = 0; const int reps = 5;
            for (int r = 0; r < reps; ++r) {
                off = (off + (64ull << 20)) % ((1ull << 30) - slice * sms);
                CUDA_CHECK(cudaMemset(out, 0, 16));
                k<<<sms, 256, 256 + 12288>>>(buf + off, slice, mode, 1000, out, 1, other, inter_kb << 10);
                CUDA_CHECK(cudaDeviceSynchronize());
                u64 ns; CUDA_CHECK(cudaMemcpy(&ns, out, 8, cudaMemcpyDeviceToHost));
                tot += ns / 1e3 / sms;
            }
            printf("  other traffic %5zu KB/SM (%5.1f MB total), %-12s: re-read %5.1f us/SM\n", inter_kb,
                   inter_kb * sms / 1024.0, mode ? "touched" : "not touched", tot / reps);
        }
    }
    return 0;
}
