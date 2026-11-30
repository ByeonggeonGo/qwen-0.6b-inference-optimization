// sm_120: (1) TMA broadcast read with more bytes in flight, (2) DSMEM bulk push bandwidth
// (cp.async.bulk.shared::cluster.shared::cta: one SM copies its smem into a peer's smem, completion on the
// peer's mbarrier) -- can SMs of a cluster share an activation that only one of them read from L2?
//   nvcc -O3 -std=c++17 -arch=sm_120a bench/dsmem_bw.cu -o build/dsmem_bw && ./build/dsmem_bw
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
namespace cg = cooperative_groups;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(c)); }
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t par) {
    asm volatile("{\n .reg .pred p;\nW_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}" :: "r"(smem_u32(b)), "r"(par) : "memory");
}
__device__ __forceinline__ void tma_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
// local smem -> peer smem (dst / bar are shared::cluster addresses of the peer)
__device__ __forceinline__ void dsmem_push(uint32_t dst_cl, const void* src, uint32_t bytes, uint32_t bar_cl) {
    asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dst_cl), "r"(smem_u32(src)), "r"(bytes), "r"(bar_cl) : "memory");
}
__device__ __forceinline__ uint32_t mapa(const void* p, unsigned rank) {
    uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(smem_u32(p)), "r"(rank)); return r;
}
constexpr int kSmem = 99 * 1024;

__global__ void tma_bcast(const uint8_t* src, size_t bytes, int chunk, int ring, int reps, uint32_t* out) {
    extern __shared__ __align__(128) uint8_t sm[];
    uint64_t* full = reinterpret_cast<uint64_t*>(sm);
    uint8_t* buf = sm + 1024;
    if (threadIdx.x == 0) { for (int s = 0; s < ring; ++s) mbar_init(&full[s], 1); asm volatile("fence.mbarrier_init.release.cluster;"); }
    __syncthreads();
    const size_t nch = bytes / chunk, total = nch * reps;
    uint32_t acc = 0;
    for (size_t k = 0; k < total + ring - 1; ++k) {
        if (k < total && threadIdx.x == 0) {
            mbar_expect_tx(&full[k % ring], chunk);
            tma_load(buf + (k % ring) * chunk, src + (k % nch) * chunk, chunk, &full[k % ring]);
        }
        if (k + 1 >= (size_t)ring) {
            const size_t kk = k + 1 - ring;
            mbar_wait(&full[kk % ring], (kk / ring) & 1);
            acc ^= reinterpret_cast<const uint32_t*>(buf + (kk % ring) * chunk)[threadIdx.x];
            __syncthreads();
        }
    }
    if (acc == 0x12345u) out[blockIdx.x] = acc;
}

// every CTA pushes `chunk`-byte pieces of its smem to each peer (all-to-all inside the cluster), `reps`
// rounds. Round r: CTA i writes into slot i of every peer; peers wait on their round barrier.
__global__ void dsmem_push_bw(int chunk, int reps, uint32_t* out) {
    extern __shared__ __align__(128) uint8_t sm[];
    uint64_t* bar = reinterpret_cast<uint64_t*>(sm);  // [2] round parity barriers
    uint8_t* src = sm + 1024;                         // chunk bytes
    uint8_t* slots = src + chunk;                     // [n][chunk]
    auto cl = cg::this_cluster();
    const unsigned n = cl.num_blocks(), r = cl.block_rank();
    if (threadIdx.x == 0) { mbar_init(&bar[0], 1); mbar_init(&bar[1], 1); asm volatile("fence.mbarrier_init.release.cluster;"); }
    for (int i = threadIdx.x; i < chunk / 4; i += blockDim.x) reinterpret_cast<uint32_t*>(src)[i] = i * 7 + r;
    __syncthreads();
    cl.sync();
    uint32_t acc = 0;
    for (int it = 0; it < reps; ++it) {
        const int b = it & 1;
        if (threadIdx.x == 0) mbar_expect_tx(&bar[b], (n - 1) * chunk);
        cl.sync();  // all armed (and the previous round consumed)
        if (threadIdx.x == 0)
            for (unsigned p = 1; p < n; ++p) {
                const unsigned peer = (r + p) % n;
                dsmem_push(mapa(slots + r * chunk, peer), src, chunk, mapa(&bar[b], peer));
            }
        mbar_wait(&bar[b], (it >> 1) & 1);
        acc ^= reinterpret_cast<const uint32_t*>(slots + ((r + 1) % n) * chunk)[threadIdx.x];
    }
    cl.sync();
    if (acc == 0x12345u) out[blockIdx.x] = acc;
}

// every thread reads a peer's smem with 16 B ld.shared::cluster loads (8 in flight), `reps` passes over 64 KB
__global__ void dsmem_read_bw(int reps, uint32_t* out) {
    extern __shared__ __align__(128) uint8_t sm[];
    auto cl = cg::this_cluster();
    const unsigned n = cl.num_blocks(), r = cl.block_rank();
    for (int i = threadIdx.x; i < 65536 / 4; i += blockDim.x) reinterpret_cast<uint32_t*>(sm)[i] = i + r;
    cl.sync();
    const uint32_t peer = mapa(sm, (r + 1) % n);
    uint32_t acc = 0;
    for (int it = 0; it < reps; ++it)
        for (int o = threadIdx.x * 16; o < 65536; o += blockDim.x * 16 * 8) {
            uint32_t v[8][4];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const uint32_t a = peer + ((o + u * blockDim.x * 16) & 65535);
                asm volatile("ld.shared::cluster.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[u][0]), "=r"(v[u][1]), "=r"(v[u][2]), "=r"(v[u][3]) : "r"(a));
            }
#pragma unroll
            for (int u = 0; u < 8; ++u) acc ^= v[u][0] ^ v[u][3];
        }
    cl.sync();
    if (acc == 0x12345u) out[blockIdx.x] = acc;
}

int main() {
    int sms;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    CK(cudaFuncSetAttribute(tma_bcast, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    CK(cudaFuncSetAttribute(dsmem_push_bw, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    CK(cudaFuncSetAttribute(dsmem_read_bw, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    uint8_t* src; uint32_t* out;
    CK(cudaMalloc(&src, 64 << 20)); CK(cudaMemset(src, 1, 64 << 20)); CK(cudaMalloc(&out, 4096));
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    float ms;
    printf("TMA broadcast read (all SMs, same 256 KB):\n");
    for (auto cr : {std::pair<int, int>{16384, 4}, {16384, 5}, {32768, 2}, {32768, 3}, {8192, 8}, {8192, 11}, {4096, 16}, {4096, 22}}) {
        const int chunk = cr.first, ring = cr.second, reps = 200;
        tma_bcast<<<sms, 256, kSmem>>>(src, 256 << 10, chunk, ring, 2, out);
        CK(cudaDeviceSynchronize());
        cudaEventRecord(a);
        tma_bcast<<<sms, 256, kSmem>>>(src, 256 << 10, chunk, ring, reps, out);
        cudaEventRecord(b); CK(cudaEventSynchronize(b)); cudaEventElapsedTime(&ms, a, b);
        const double gbs = (256.0 * 1024) * reps * sms / ms / 1e6;
        printf("  chunk %5d x %2d in flight (%3d KB): %6.0f GB/s (%5.1f GB/s per SM)\n", chunk, ring, chunk * ring / 1024, gbs, gbs / sms);
    }
    printf("TMA broadcast read, 16 KB x 4, by grid size:\n");
    for (int g : {10, 21, 42, 63, 84}) {
        const int reps = 200;
        tma_bcast<<<g, 256, kSmem>>>(src, 256 << 10, 16384, 4, 2, out);
        CK(cudaDeviceSynchronize());
        cudaEventRecord(a);
        tma_bcast<<<g, 256, kSmem>>>(src, 256 << 10, 16384, 4, reps, out);
        cudaEventRecord(b); CK(cudaEventSynchronize(b)); cudaEventElapsedTime(&ms, a, b);
        const double gbs = (256.0 * 1024) * reps * g / ms / 1e6;
        printf("  %2d SMs: %6.0f GB/s (%5.1f GB/s per SM)\n", g, gbs, gbs / g);
    }
    printf("DSMEM ld.shared::cluster reads (each SM reads a peer's 64 KB):\n");
    for (int cs : {2, 4}) for (int thr : {256, 512}) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(sms / cs * cs); cfg.blockDim = dim3(thr); cfg.dynamicSmemBytes = kSmem;
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
        cfg.attrs = at; cfg.numAttrs = 1;
        const int reps = 500;
        CK(cudaLaunchKernelEx(&cfg, dsmem_read_bw, 5, out));
        CK(cudaDeviceSynchronize());
        cudaEventRecord(a);
        CK(cudaLaunchKernelEx(&cfg, dsmem_read_bw, reps, out));
        cudaEventRecord(b); CK(cudaEventSynchronize(b)); cudaEventElapsedTime(&ms, a, b);
        printf("  cluster %d, %d threads: %.1f GB/s per SM\n", cs, thr, 65536.0 * reps / ms / 1e6);
    }
    printf("DSMEM bulk push, all-to-all inside a cluster:\n");
    for (int cs : {2, 4})
        for (int chunk : {4096, 8192, 16384}) {
            if (chunk * (cs + 1) + 1024 > kSmem) continue;
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = dim3(sms / cs * cs); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = kSmem;
            cudaLaunchAttribute at[1];
            at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
            cfg.attrs = at; cfg.numAttrs = 1;
            const int reps = 2000;
            CK(cudaLaunchKernelEx(&cfg, dsmem_push_bw, chunk, 10, out));
            CK(cudaDeviceSynchronize());
            cudaEventRecord(a);
            CK(cudaLaunchKernelEx(&cfg, dsmem_push_bw, chunk, reps, out));
            cudaEventRecord(b); CK(cudaEventSynchronize(b)); cudaEventElapsedTime(&ms, a, b);
            const double per_sm = (double)chunk * (cs - 1) * reps / ms / 1e6;  // bytes received per SM
            printf("  cluster %d, chunk %5d: %.1f GB/s received per SM (%.2f us per round)\n", cs, chunk, per_sm, ms * 1e3 / reps);
        }
    return 0;
}
