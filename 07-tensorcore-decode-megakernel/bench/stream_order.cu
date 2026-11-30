// DRAM streaming rate of the per-SM weight schedule by chunk shape (all 84 SMs, each its row range of a
// [rows][1024] bf16 matrix, 1 GB total, 1-2 chunks in flight per SM):
//   rows : 1-D TMA of whole rows (06: 6 rows = 12 KB contiguous)
//   tile : tensor-map tile "R rows x 64*nK k" (07 k-major chunks: R separate 128*nK-byte pieces)
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t par) {
    asm volatile("{\n .reg .pred p;\nW_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}" :: "r"(smem_u32(b)), "r"(par) : "memory");
}
constexpr int K = 1024, ROWS = 512 * 1024;  // 1 GB
__global__ void stream(const __grid_constant__ CUtensorMap tm, const uint8_t* w, int mode, int R, int nK, int inflight) {
    extern __shared__ __align__(1024) uint8_t sm[];
    uint64_t* bar = reinterpret_cast<uint64_t*>(sm);
    if (threadIdx.x == 0) { for (int i = 0; i < 8; ++i) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(bar + i))); }
    __syncthreads();
    if (threadIdx.x != 0) return;
    const int r0 = (int)((long long)blockIdx.x * ROWS / gridDim.x), r1 = (int)((long long)(blockIdx.x + 1) * ROWS / gridDim.x);
    int k = 0;
    auto issue = [&](auto&& f, uint32_t bytes) {
        const int s = k % 4;
        if (k >= inflight) mbar_wait(&bar[(k - inflight) % 4], ((k - inflight) / 4) & 1);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(&bar[s])), "r"(bytes) : "memory");
        f(smem_u32(sm + 1024 + s * 16384), &bar[s]);
        ++k;
    };
    if (mode == 0) {  // whole rows, R rows per chunk
        for (int r = r0; r < r1; r += R) {
            const int n = min(R, r1 - r);
            issue([&](uint32_t dst, uint64_t* b) {
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                             :: "r"(dst), "l"(w + (size_t)r * K * 2), "r"(n * K * 2), "r"(smem_u32(b)) : "memory");
            }, n * K * 2);
        }
    } else {  // groups of R rows, k-major tiles of nK segments
        for (int r = r0; r + R <= r1; r += R)
            for (int s = 0; s < K / 64; s += nK)
                issue([&](uint32_t dst, uint64_t* b) {
                    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                                 :: "r"(dst), "l"(&tm), "r"(0), "r"(r), "r"(s), "r"(smem_u32(b)) : "memory");
                }, R * nK * 128);
    }
    for (int kk = k - inflight < 0 ? 0 : k - inflight; kk < k; ++kk) mbar_wait(&bar[kk % 4], (kk / 4) & 1);
}
typedef CUresult (*EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                             const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                             CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
int main() {
    EncodeFn enc; cudaDriverEntryPointQueryResult q;
    CK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&enc, 12000, cudaEnableDefault, &q));
    uint8_t* w; CK(cudaMalloc(&w, (size_t)ROWS * K * 2)); CK(cudaMemset(w, 1, (size_t)ROWS * K * 2));
    CK(cudaFuncSetAttribute(stream, cudaFuncAttributeMaxDynamicSharedMemorySize, 1024 + 4 * 16384));
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    struct Cfg { int mode, R, nK, inflight; };
    Cfg cfgs[] = {{0, 6, 0, 1}, {0, 6, 0, 2}, {1, 49, 1, 1}, {1, 49, 1, 2}, {1, 49, 2, 1}, {1, 49, 2, 2}, {1, 12, 8, 1},
                  {1, 12, 8, 2}, {1, 96, 1, 2}, {1, 37, 2, 2}, {1, 49, 1, 3}, {1, 49, 1, 4}};
    for (auto c : cfgs) {
        CUtensorMap tm;
        cuuint64_t dims[3] = {64, (cuuint64_t)ROWS, K / 64};
        cuuint64_t str[2] = {K * 2, 128};
        cuuint32_t box[3] = {64, (cuuint32_t)(c.mode ? c.R : 8), (cuuint32_t)(c.mode ? c.nK : 1)}, es[3] = {1, 1, 1};
        if (enc(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, w, dims, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) { printf("enc fail\n"); return 1; }
        stream<<<84, 32, 1024 + 4 * 16384>>>(tm, w, c.mode, c.R, c.nK, c.inflight);
        CK(cudaDeviceSynchronize());
        cudaEventRecord(a);
        stream<<<84, 32, 1024 + 4 * 16384>>>(tm, w, c.mode, c.R, c.nK, c.inflight);
        cudaEventRecord(b); CK(cudaEventSynchronize(b));
        float ms; cudaEventElapsedTime(&ms, a, b);
        const int bytes = c.mode ? c.R * c.nK * 128 : c.R * K * 2;
        printf("%-5s R=%3d nK=%d (%5d B per chunk), %d in flight: %6.1f GB/s\n", c.mode ? "tile" : "rows", c.R, c.nK, bytes, c.inflight,
               (double)ROWS * K * 2 / ms / 1e6);
    }
    return 0;
}
