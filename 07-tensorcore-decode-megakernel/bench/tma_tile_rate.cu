// TMA tensor-tile throughput per SM by box shape (data L2-resident, 4 tiles in flight per SM):
// is a k-major weight tile limited by the number of box lines (rows x segments) rather than bytes?
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint64_t gtime() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t par) {
    asm volatile("{\n .reg .pred p;\nW_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}" :: "r"(smem_u32(b)), "r"(par) : "memory");
}
constexpr int K = 1024, ROWS = 4096;  // 8 MB (L2-resident)
__global__ void tiles(const __grid_constant__ CUtensorMap tm, int nd, int R, int segstep, int bytes, int n, unsigned long long* res) {
    extern __shared__ __align__(1024) uint8_t sm[];
    uint64_t* bar = reinterpret_cast<uint64_t*>(sm);
    if (threadIdx.x == 0) for (int i = 0; i < 4; ++i) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(bar + i)));
    __syncthreads();
    if (threadIdx.x) return;
    const int r0 = (blockIdx.x * 48) % (ROWS - R);
    uint64_t t0 = 0;
    for (int k = 0; k < n + 8; ++k) {
        if (k == 8) t0 = gtime();
        const int s = k % 4;
        if (k >= 4) mbar_wait(&bar[s], ((k - 4) / 4) & 1);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(&bar[s])), "r"(bytes) : "memory");
        const int seg = (k * segstep) % (K / 64);
        const uint32_t dst = smem_u32(sm + 1024 + s * 16384);
        if (nd == 3)
            asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                         :: "r"(dst), "l"(&tm), "r"(0), "r"(r0), "r"(seg), "r"(smem_u32(&bar[s])) : "memory");
        else
            asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                         :: "r"(dst), "l"(&tm), "r"((seg * 64) % K), "r"(r0), "r"(smem_u32(&bar[s])) : "memory");
    }
    for (int k = n + 4; k < n + 8; ++k) mbar_wait(&bar[k % 4], (k / 4) & 1);
    res[blockIdx.x] = gtime() - t0;
}
typedef CUresult (*EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                             const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                             CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
int main() {
    EncodeFn enc; cudaDriverEntryPointQueryResult q;
    CK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&enc, 12000, cudaEnableDefault, &q));
    uint8_t* w; CK(cudaMalloc(&w, (size_t)ROWS * K * 2)); CK(cudaMemset(w, 1, (size_t)ROWS * K * 2));
    unsigned long long* res; CK(cudaMalloc(&res, 84 * 8));
    CK(cudaFuncSetAttribute(tiles, cudaFuncAttributeMaxDynamicSharedMemorySize, 1024 + 4 * 16384));
    struct C { const char* name; int nd; int inner; int R; int nK; CUtensorMapSwizzle sw; };
    C cs[] = {{"3d {64,R,nK} swz128", 3, 64, 49, 1, CU_TENSOR_MAP_SWIZZLE_128B}, {"3d {64,R,nK} swz128", 3, 64, 12, 8, CU_TENSOR_MAP_SWIZZLE_128B},
              {"3d {64,R,nK} swz128", 3, 64, 96, 1, CU_TENSOR_MAP_SWIZZLE_128B}, {"3d {64,R,nK} swz128", 3, 64, 24, 4, CU_TENSOR_MAP_SWIZZLE_128B},
              {"2d {128,R} none", 2, 128, 49, 0, CU_TENSOR_MAP_SWIZZLE_NONE}, {"2d {256,R} none", 2, 256, 24, 0, CU_TENSOR_MAP_SWIZZLE_NONE},
              {"2d {256,R} none", 2, 256, 12, 0, CU_TENSOR_MAP_SWIZZLE_NONE}, {"2d {64,R} none", 2, 64, 96, 0, CU_TENSOR_MAP_SWIZZLE_NONE},
              {"2d {64,R} swz128", 2, 64, 96, 0, CU_TENSOR_MAP_SWIZZLE_128B}, {"2d {32,R} swz64", 2, 32, 192, 0, CU_TENSOR_MAP_SWIZZLE_64B}};
    for (auto c : cs) {
        CUtensorMap tm;
        cuuint32_t es[3] = {1, 1, 1};
        CUresult r;
        int bytes;
        if (c.nd == 3) {
            cuuint64_t dims[3] = {64, ROWS, K / 64}, str[2] = {K * 2, 128};
            cuuint32_t box[3] = {64, (cuuint32_t)c.R, (cuuint32_t)c.nK};
            r = enc(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, w, dims, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, c.sw,
                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
            bytes = c.R * c.nK * 128;
        } else {
            cuuint64_t dims[2] = {K, ROWS}, str[1] = {K * 2};
            cuuint32_t box[2] = {(cuuint32_t)c.inner, (cuuint32_t)c.R};
            r = enc(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, w, dims, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, c.sw,
                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
            bytes = c.R * c.inner * 2;
        }
        if (r != CUDA_SUCCESS) { printf("%s R=%d: encode error %d\n", c.name, c.R, (int)r); continue; }
        for (int grid : {1, 84}) {
            const int n = 400;
            tiles<<<grid, 32, 1024 + 4 * 16384>>>(tm, c.nd, c.R, c.nd == 3 ? c.nK : 1, bytes, 20, res);
            tiles<<<grid, 32, 1024 + 4 * 16384>>>(tm, c.nd, c.R, c.nd == 3 ? c.nK : 1, bytes, n, res);
            CK(cudaDeviceSynchronize());
            unsigned long long h[84]; cudaMemcpy(h, res, grid * 8, cudaMemcpyDeviceToHost);
            double avg = 0; for (int i = 0; i < grid; ++i) avg += h[i]; avg /= grid;
            const int lines = c.nd == 3 ? c.R * c.nK : c.R;
            printf("%-20s R=%3d nK=%d inner %3d B: %5d B/tile %3d lines, grid %2d: %6.0f ns/tile %5.1f ns/line %5.1f GB/s per SM\n",
                   c.name, c.R, c.nK, c.inner * 2, bytes, lines, grid, avg / n, avg / n / lines, (double)bytes * n / avg);
        }
    }
    return 0;
}
