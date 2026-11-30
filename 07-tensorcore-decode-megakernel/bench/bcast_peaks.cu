// What bounds the activation broadcast of a tensor-core decode step on sm_120 (RTX 5080)?
//   A) L2 -> SM broadcast read bandwidth with TMA (cp.async.bulk) instead of ld.global: every SM reads
//      the same B-byte buffer in C-byte bulk copies (the 06 tc_peaks ld.global.cg figure was 2.4 TB/s)
//   B) thread block clusters on sm_120: max co-resident clusters (1 block / SM, ~99 KB smem), DSMEM,
//      TMA multicast (.multicast::cluster) -- and the broadcast bandwidth when one L2 read feeds 2 / 4 SMs
//   C) cost of a release fence (fence.acq_rel.gpu) while the SM's TMA weight stream is in flight
//   nvcc -O3 -std=c++17 -arch=sm_120a bench/bcast_peaks.cu -o build/bcast_peaks && ./build/bcast_peaks
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
namespace cg = cooperative_groups;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(c)); }
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t par) {
    asm volatile("{\n .reg .pred p;\nW_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}" :: "r"(smem_u32(b)), "r"(par) : "memory");
}
__device__ __forceinline__ void mbar_wait_cl(uint64_t* b, uint32_t par) {  // cluster-scope acquire
    asm volatile("{\n .reg .pred p;\nW_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}" :: "r"(smem_u32(b)), "r"(par) : "memory");
}
__device__ __forceinline__ void tma_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void tma_load_mc(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint16_t mask) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "h"(mask) : "memory");
}
__device__ __forceinline__ uint64_t gclock() { uint64_t t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)); return t; }

constexpr int kSmem = 96 * 1024, kRing = 4;

// A / B: each block streams `bytes` of src (same buffer for all blocks unless distinct) in `chunk`-byte
// bulk copies through a kRing-deep smem ring, `reps` times. With cluster size n > 1 and mc = 1, CTA r of
// a cluster loads chunks with index % n == r and multicasts them to all n CTAs (each CTA then receives
// every chunk once, but L2 serves each chunk once per cluster).
__global__ void bcast(const uint8_t* src, size_t bytes, int chunk, int reps, int distinct, int mc, uint32_t* out) {
    extern __shared__ __align__(128) uint8_t sm[];
    uint64_t* full = reinterpret_cast<uint64_t*>(sm);
    uint8_t* ring = sm + 128;
    unsigned n = 1, r = 0;
    if (mc) { n = cg::this_cluster().num_blocks(); r = cg::this_cluster().block_rank(); }
    if (threadIdx.x == 0) { for (int s = 0; s < kRing; ++s) mbar_init(&full[s], 1); asm volatile("fence.mbarrier_init.release.cluster;"); }
    __syncthreads();
    if (mc) cg::this_cluster().sync();
    const uint8_t* base = src + (distinct ? (size_t)blockIdx.x * bytes : 0);
    const size_t nch = bytes / chunk;
    const size_t total = nch * reps;
    uint32_t acc = 0;
    if (mc) {
        // multicast: batches of kRing chunks. Every CTA arms all kRing slots, cluster barrier, each CTA
        // issues its chunks (k % n == r) to all n CTAs, everyone waits for the whole batch.
        for (size_t k0 = 0; k0 < total; k0 += kRing) {
            const int nb = (int)(total - k0 < (size_t)kRing ? total - k0 : (size_t)kRing);
            if (threadIdx.x == 0) for (int s = 0; s < nb; ++s) mbar_expect_tx(&full[s], chunk);
            cg::this_cluster().sync();
            if (threadIdx.x == 0)
                for (int s = 0; s < nb; ++s)
                    if ((k0 + s) % n == r)
                        tma_load_mc(ring + (size_t)s * chunk, base + ((k0 + s) % nch) * chunk, chunk, &full[s], (uint16_t)((1u << n) - 1));
            const uint32_t par = (k0 / kRing) & 1;
            for (int s = 0; s < nb; ++s) {
                mbar_wait_cl(&full[s], par);
                acc ^= reinterpret_cast<const uint32_t*>(ring + (size_t)s * chunk)[threadIdx.x];
            }
            __syncthreads();
        }
    } else {
        for (size_t k = 0; k < total; ++k) {
            const int s = k % kRing;
            if (threadIdx.x == 0) {
                mbar_expect_tx(&full[s], chunk);
                tma_load(ring + (size_t)s * chunk, base + (k % nch) * chunk, chunk, &full[s]);
            }
            if (k + 1 >= kRing) {  // consume chunk k - (kRing - 1)
                const size_t kk = k + 1 - kRing;
                mbar_wait(&full[kk % kRing], (kk / kRing) & 1);
                acc ^= reinterpret_cast<const uint32_t*>(ring + (kk % kRing) * chunk)[threadIdx.x];
                __syncthreads();
            }
        }
        for (size_t kk = total >= kRing - 1 ? total + 1 - kRing : 0; kk < total; ++kk) mbar_wait(&full[kk % kRing], (kk / kRing) & 1);
    }
    if (mc) cg::this_cluster().sync();
    if (acc == 0x12345u) out[blockIdx.x] = acc;
}

// DSMEM check: rank 0 writes, rank 1.. read through the cluster window
__global__ void dsmem_check(int* out) {
    __shared__ int buf[256];
    auto cl = cg::this_cluster();
    buf[threadIdx.x] = (int)(cl.block_rank() * 1000 + threadIdx.x);
    cl.sync();
    int* remote = cl.map_shared_rank(buf, (cl.block_rank() + 1) % cl.num_blocks());
    out[blockIdx.x * 256 + threadIdx.x] = remote[threadIdx.x];
    cl.sync();
}

// C: fence cost. Warp 0 lane 0 streams DRAM through TMA with `inflight` loads outstanding (as the
// megakernel's producer); warp 1 lane 0 does 8 stores + a fence every ~2 us and records the clocks.
__global__ void fence_cost(const uint8_t* big, size_t big_bytes, int inflight, int mode, uint32_t* scratch, unsigned long long* res) {
    extern __shared__ __align__(128) uint8_t sm[];
    uint64_t* full = reinterpret_cast<uint64_t*>(sm);
    uint8_t* ring = sm + 128;
    volatile int* stop = reinterpret_cast<volatile int*>(sm + 120);
    const int chunk = 12288, slots = 7;
    if (threadIdx.x == 0) { for (int s = 0; s < slots; ++s) mbar_init(&full[s], 1); *stop = 0; }
    __syncthreads();
    if (threadIdx.x == 0) {
        if (inflight > 0) {
            const size_t per = big_bytes / gridDim.x / chunk;
            const uint8_t* b = big + (size_t)blockIdx.x * per * chunk;
            for (size_t k = 0; !*stop; ++k) {
                const int s = k % slots;
                if (k >= (size_t)inflight) { const size_t kk = k - inflight; mbar_wait(&full[kk % slots], (kk / slots) & 1); }
                mbar_expect_tx(&full[s], chunk);
                tma_load(ring + s * chunk, b + (k % per) * chunk, chunk, &full[s]);
            }
        }
    } else if (threadIdx.x == 32) {
        unsigned long long tot = 0, mx = 0;
        const int n = 200;
        for (int i = 0; i < n; ++i) {
            const uint64_t t0 = gclock();
            while (gclock() - t0 < 4000) {}
            for (int j = 0; j < 8; ++j) scratch[(blockIdx.x * 8 + j) * 32] = i;
            const uint64_t a = gclock();
            if (mode == 0) asm volatile("fence.acq_rel.gpu;" ::: "memory");
            else if (mode == 1) asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(scratch + blockIdx.x * 8 * 32 + 1), "r"(i) : "memory");
            else asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(scratch + blockIdx.x * 8 * 32 + 2) : "memory");
            // the next load cannot pass the fence: a dependent read makes the cost visible
            const unsigned v = *reinterpret_cast<volatile unsigned*>(scratch + blockIdx.x * 8 * 32 + 3);
            const uint64_t b = gclock() + (v & 0);
            tot += b - a; mx = b - a > mx ? b - a : mx;
        }
        res[blockIdx.x * 2] = tot / n; res[blockIdx.x * 2 + 1] = mx;
        *stop = 1;
    }
}

int main() {
    int sms;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    int clk;
    CK(cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0));
    CK(cudaFuncSetAttribute(bcast, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    CK(cudaFuncSetAttribute(fence_cost, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    CK(cudaFuncSetAttribute(bcast, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    uint8_t* src;
    uint32_t* out;
    const size_t big = 1ull << 30;
    CK(cudaMalloc(&src, big));
    CK(cudaMemset(src, 1, big));
    CK(cudaMalloc(&out, 1 << 20));
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);

    // ---- B0: cluster occupancy ----
    for (int cs : {1, 2, 4, 8, 16}) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(sms / cs * cs); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = kSmem;
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
        cfg.attrs = at; cfg.numAttrs = 1;
        int ncl = -1;
        cudaError_t e = cudaOccupancyMaxActiveClusters(&ncl, bcast, &cfg);
        printf("cluster size %2d: max active clusters %3d (%s) -> %d SMs usable\n", cs, ncl, cudaGetErrorString(e), ncl * cs);
        cudaGetLastError();
    }
    {  // DSMEM
        int* d;
        CK(cudaMalloc(&d, 84 * 256 * 4));
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(84); cfg.blockDim = dim3(256);
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim = {2, 1, 1};
        cfg.attrs = at; cfg.numAttrs = 1;
        cudaError_t e = cudaLaunchKernelEx(&cfg, dsmem_check, d);
        cudaError_t e2 = cudaDeviceSynchronize();
        int h[512];
        cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
        printf("DSMEM (cluster 2): launch %s / %s, block 0 thread 5 read %d (want 1005), block 1 thread 5 read %d (want 5)\n",
               cudaGetErrorString(e), cudaGetErrorString(e2), h[5], h[256 + 5]);
        cudaFree(d);
    }
    // ---- A / B: broadcast bandwidth ----
    auto run = [&](size_t bytes, int chunk, int distinct, int cs, int mc) {
        const int grid = sms / cs * cs;
        const int reps = (int)std::max<size_t>(1, (256ull << 20) / bytes / (distinct ? 4 : 1));
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(grid); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = kSmem;
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
        cfg.attrs = at; cfg.numAttrs = 1;
        CK(cudaLaunchKernelEx(&cfg, bcast, (const uint8_t*)src, bytes, chunk, 1, distinct, mc, out));
        CK(cudaDeviceSynchronize());
        cudaEventRecord(a);
        CK(cudaLaunchKernelEx(&cfg, bcast, (const uint8_t*)src, bytes, chunk, reps, distinct, mc, out));
        cudaEventRecord(b);
        CK(cudaEventSynchronize(b));
        float ms;
        cudaEventElapsedTime(&ms, a, b);
        // bytes delivered into SMs' smem (each CTA receives every chunk once)
        const double gbs = (double)(bytes / chunk * chunk) * reps * grid / ms / 1e6;
        printf("  %-28s buf %5zu KB chunk %5d B, %2d SMs: %6.0f GB/s into smem (%.1f GB/s per SM)\n",
               distinct ? "distinct buffers (L2/DRAM)" : (mc ? (cs == 2 ? "same buffer, multicast x2" : cs == 4 ? "same buffer, multicast x4" : "same buffer, multicast") : "same buffer, plain TMA"),
               bytes >> 10, chunk, grid, gbs, gbs / grid);
    };
    printf("A) TMA broadcast read (every SM reads the same buffer; 4-deep ring)\n");
    for (int chunk : {4096, 8192, 16384})
        for (size_t kb : {64, 256})
            run(kb << 10, chunk, 0, 1, 0);
    run(256 << 10, 16384, 1, 1, 0);  // distinct 256 KB per SM: 21 MB, L2 resident
    printf("B) TMA multicast within a cluster (one L2 read per cluster)\n");
    for (int cs : {2, 4})
        for (int chunk : {8192, 16384}) run(256 << 10, chunk, 0, cs, 1);

    // ---- C: fence cost ----
    printf("C) release cost on one thread (8 stores, then the release, then a dependent load), clocks @ %d MHz\n", clk / 1000);
    unsigned long long* res;
    CK(cudaMalloc(&res, sms * 16));
    uint32_t* scratch;
    CK(cudaMalloc(&scratch, sms * 8 * 32 * 4 + 64));
    const char* mn[3] = {"fence.acq_rel.gpu", "st.release.gpu", "red.release.gpu"};
    for (int mode = 0; mode < 3; ++mode)
        for (int inf : {0, 1, 2, 7}) {
            fence_cost<<<sms, 64, kSmem>>>(src, big, inf, mode, scratch, res);
            CK(cudaDeviceSynchronize());
            unsigned long long h[2 * 128];
            cudaMemcpy(h, res, sms * 16, cudaMemcpyDeviceToHost);
            double avg = 0; unsigned long long mx = 0;
            for (int i = 0; i < sms; ++i) { avg += h[2 * i]; mx = std::max(mx, h[2 * i + 1]); }
            avg /= sms;
            printf("  %-18s TMA in flight %d: avg %6.0f clk (%.2f us), max %6llu clk\n", mn[mode], inf, avg, avg / (clk / 1000.0), mx);
        }
    return 0;
}
