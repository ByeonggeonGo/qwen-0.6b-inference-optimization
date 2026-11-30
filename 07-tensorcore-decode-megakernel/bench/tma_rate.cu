// TMA op rate per SM: N bulk copies of B bytes issued back to back (distinct smem slots, one mbarrier),
// then one wait. Time per op and GB/s per SM, all SMs reading the same L2-resident 256 KB.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint64_t gtime() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__global__ void rate(const uint8_t* src, int bytes, int n, int iters, int issuers, unsigned long long* res) {
    extern __shared__ __align__(128) uint8_t sm[];
    uint64_t* bar = reinterpret_cast<uint64_t*>(sm);
    if (threadIdx.x == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(bar)));
    __syncthreads();
    unsigned long long tot = 0;
    for (int it = 0; it < iters; ++it) {
        __syncthreads();
        const uint64_t t0 = gtime();
        if (threadIdx.x == 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes * n) : "memory");
        __syncthreads();
        if ((threadIdx.x & 31) == 0 && threadIdx.x / 32 < issuers)
            for (int i = threadIdx.x / 32; i < n; i += issuers) {
                const int off = (i * bytes) % (64 * 1024);
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                             :: "r"(smem_u32(sm + 128 + off)), "l"(src + ((size_t)i * bytes) % (256 * 1024)), "r"(bytes), "r"(smem_u32(bar)) : "memory");
            }
        asm volatile("{\n .reg .pred p;\nW_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}" :: "r"(smem_u32(bar)), "r"(it & 1) : "memory");
        tot += gtime() - t0;
    }
    if (threadIdx.x == 0) res[blockIdx.x] = tot / iters;
}
int main() {
    int sms; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    uint8_t* src; unsigned long long* res;
    CK(cudaMalloc(&src, 1 << 20)); CK(cudaMalloc(&res, 8 * 128)); cudaMemset(src, 1, 1 << 20);
    CK(cudaFuncSetAttribute(rate, cudaFuncAttributeMaxDynamicSharedMemorySize, 66 * 1024));
    for (int grid : {1, 84})
        for (int issuers : {1, 4})
            for (int bytes : {512, 2048, 4096, 16384}) {
                const int n = 64 * 1024 / bytes * 4;  // 256 KB per batch
                rate<<<grid, 128, 66 * 1024>>>(src, bytes, n, 3, issuers, res);
                rate<<<grid, 128, 66 * 1024>>>(src, bytes, n, 20, issuers, res);
                CK(cudaDeviceSynchronize());
                unsigned long long h[128]; cudaMemcpy(h, res, 8 * grid, cudaMemcpyDeviceToHost);
                double avg = 0; for (int i = 0; i < grid; ++i) avg += h[i]; avg /= grid;
                printf("grid %2d, %d issuing warps, %5d B x %4d ops: %7.1f us per batch, %5.1f ns per op, %5.1f GB/s per SM\n",
                       grid, issuers, bytes, n, avg / 1e3, avg / n, (double)bytes * n / avg);
            }
    return 0;
}
