// (1) tensor-map TMA of a weight chunk "R rows x 64*nK k" in k-major order: 3-D view of W[rows][K] as
//     {64 (k inner), rows, K/64} with strides {2K B, 128 B} (non-monotonic), box {64, R, nK}, 128B swizzle.
//     Check that the smem image is [seg][row][128 B] with 16-B unit u of line L stored at u ^ (L % 8).
// (2) mma column independence: C[:, n] must not depend on B[:, n' != n] (bit identity across M).
// (3) TMA issue rate when 32 lanes of one warp issue at once.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
using bf16 = __nv_bfloat16;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint64_t gtime() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

__global__ void tmap_load(const __grid_constant__ CUtensorMap tm, int row0, int seg0, uint16_t* out, int bytes) {
    extern __shared__ __align__(1024) uint8_t sm[];
    uint64_t* bar = reinterpret_cast<uint64_t*>(sm);
    uint8_t* dst = sm + 1024;
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(bar)));
        asm volatile("fence.mbarrier_init.release.cluster;");
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
        asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                     :: "r"(smem_u32(dst)), "l"(&tm), "r"(0), "r"(row0), "r"(seg0), "r"(smem_u32(bar)) : "memory");
        asm volatile("{\n .reg .pred p;\nW_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra W_%=;\n}" :: "r"(smem_u32(bar)) : "memory");
    }
    __syncthreads();
    for (int i = threadIdx.x; i < bytes / 2; i += blockDim.x) out[i] = reinterpret_cast<uint16_t*>(dst)[i];
}

__global__ void mma_cols(const uint32_t* a, const uint32_t* b, float* c) {  // one m16n8k16, A/B fragments given per lane
    const int l = threadIdx.x;
    float d[4] = {0, 0, 0, 0};
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[l * 4]), "r"(a[l * 4 + 1]), "r"(a[l * 4 + 2]), "r"(a[l * 4 + 3]), "r"(b[l * 2]), "r"(b[l * 2 + 1]));
    for (int j = 0; j < 4; ++j) c[l * 4 + j] = d[j];
}

__global__ void issue_rate(const uint8_t* src, int bytes, int lanes, int n, unsigned long long* res) {
    extern __shared__ __align__(1024) uint8_t sm[];
    uint64_t* bar = reinterpret_cast<uint64_t*>(sm);
    if (threadIdx.x == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(bar)));
    __syncthreads();
    unsigned long long tot = 0;
    for (int it = 0; it < 10; ++it) {
        __syncwarp();
        const uint64_t t0 = gtime();
        if (threadIdx.x == 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes * n) : "memory");
        __syncwarp();
        for (int i = threadIdx.x; i < n; i += lanes)
            if (threadIdx.x < lanes)
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                             :: "r"(smem_u32(sm + 1024 + (i * bytes) % 65536)), "l"(src + (size_t)i * bytes % (1 << 20)), "r"(bytes), "r"(smem_u32(bar)) : "memory");
        asm volatile("{\n .reg .pred p;\nW_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}" :: "r"(smem_u32(bar)), "r"(it & 1) : "memory");
        if (it >= 2) tot += gtime() - t0;
    }
    if (threadIdx.x == 0) res[blockIdx.x] = tot / 8;
}

typedef CUresult (*EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                             const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                             CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
int main() {
    EncodeFn enc = nullptr;
    cudaDriverEntryPointQueryResult q;
    CK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&enc, 12000, cudaEnableDefault, &q));
    // (1) W [rows=4096][K=1024] bf16 with W[r][k] = r * 1024 + k (mod 65536, as raw u16)
    const int R = 4096, K = 1024;
    std::vector<uint16_t> h((size_t)R * K);
    for (size_t i = 0; i < h.size(); ++i) h[i] = (uint16_t)(i * 2654435761u >> 7);
    uint16_t *dw, *dout;
    CK(cudaMalloc(&dw, h.size() * 2)); CK(cudaMemcpy(dw, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dout, 1 << 20));
    for (int box_r : {49, 13}) for (int nK : {1, 4}) {
        CUtensorMap tm;
        cuuint64_t dims[3] = {64, (cuuint64_t)R, (cuuint64_t)(K / 64)};
        cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128};  // bytes, dims 1..2
        cuuint32_t box[3] = {64, (cuuint32_t)box_r, (cuuint32_t)nK};
        cuuint32_t es[3] = {1, 1, 1};
        CUresult r = enc(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, dw, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                         CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (r != CUDA_SUCCESS) { printf("encode box {64,%d,%d}: error %d\n", box_r, nK, (int)r); continue; }
        const int bytes = 128 * box_r * nK, row0 = 100, seg0 = 3;
        CK(cudaFuncSetAttribute(tmap_load, cudaFuncAttributeMaxDynamicSharedMemorySize, 1024 + bytes));
        tmap_load<<<1, 256, 1024 + bytes>>>(tm, row0, seg0, dout, bytes);
        CK(cudaDeviceSynchronize());
        std::vector<uint16_t> o(bytes / 2);
        CK(cudaMemcpy(o.data(), dout, bytes, cudaMemcpyDeviceToHost));
        int bad = 0;
        for (int s = 0; s < nK; ++s)
            for (int rr = 0; rr < box_r; ++rr)
                for (int k = 0; k < 64; ++k) {
                    const int L = s * box_r + rr, u = k / 8, pu = u ^ (L % 8);
                    const uint16_t got = o[(size_t)L * 64 + pu * 8 + k % 8];
                    const uint16_t want = h[(size_t)(row0 + rr) * K + (seg0 + s) * 64 + k];
                    bad += got != want;
                }
        printf("tensor map box {64, %2d rows, %d segs} (%5d B): %s (%d mismatches)\n", box_r, nK, bytes, bad ? "MISMATCH" : "ok", bad);
    }
    // (2) mma column independence: same A, B column 0 fixed, other columns random; C[:,0] must be identical
    {
        std::vector<uint32_t> a(128), b(64);
        srand(1);
        auto rb = [] { float f = (rand() / (float)RAND_MAX - 0.5f) * 4; bf16 x = __float2bfloat16(f); uint16_t u; memcpy(&u, &x, 2); return (uint32_t)u; };
        for (auto& v : a) v = rb() | rb() << 16;
        uint32_t *da, *db; float* dc;
        CK(cudaMalloc(&da, 512)); CK(cudaMalloc(&db, 256)); CK(cudaMalloc(&dc, 512));
        CK(cudaMemcpy(da, a.data(), 512, cudaMemcpyHostToDevice));
        std::vector<float> ref;
        int diff = 0;
        for (int trial = 0; trial < 200; ++trial) {
            for (int l = 0; l < 32; ++l)  // column n = l / 4: lanes with group 0 hold column 0
                for (int j = 0; j < 2; ++j) b[l * 2 + j] = (l / 4 == 0) ? (uint32_t)(0x3f80 + l * 3 + j) | (0x3e00u + l) << 16 : (trial == 0 ? 0u : (rb() | rb() << 16));
            CK(cudaMemcpy(db, b.data(), 256, cudaMemcpyHostToDevice));
            mma_cols<<<1, 32>>>(da, db, dc);
            std::vector<float> c(128);
            CK(cudaMemcpy(c.data(), dc, 512, cudaMemcpyDeviceToHost));
            std::vector<float> col0;  // C[row][0]: lanes with t = 0 (lane % 4 == 0), c0 (row g) and c2 (row g + 8)
            for (int l = 0; l < 32; l += 4) { col0.push_back(c[l * 4 + 0]); col0.push_back(c[l * 4 + 2]); }
            if (trial == 0) ref = col0;
            else for (size_t i = 0; i < col0.size(); ++i) diff += memcmp(&col0[i], &ref[i], 4) != 0;
        }
        printf("mma column independence: %s (%d differing values over 199 trials)\n", diff ? "FAILS" : "ok", diff);
    }
    // (3) issue rate
    {
        uint8_t* src; unsigned long long* res;
        CK(cudaMalloc(&src, 1 << 20)); CK(cudaMalloc(&res, 1024));
        CK(cudaFuncSetAttribute(issue_rate, cudaFuncAttributeMaxDynamicSharedMemorySize, 1024 + 65536));
        for (int bytes : {512, 2048, 4096})
            for (int lanes : {1, 8, 32}) {
                const int n = 65536 / bytes;
                issue_rate<<<84, 32, 1024 + 65536>>>(src, bytes, lanes, n, res);
                CK(cudaDeviceSynchronize());
                unsigned long long hr[84]; cudaMemcpy(hr, res, 84 * 8, cudaMemcpyDeviceToHost);
                double avg = 0; for (int i = 0; i < 84; ++i) avg += hr[i]; avg /= 84;
                printf("issue: %4d B x %3d ops from %2d lanes of one warp (84 SMs): %6.2f us, %5.1f ns/op, %5.1f GB/s per SM\n",
                       bytes, n, lanes, avg / 1e3, avg / n, 65536.0 / avg);
            }
    }
    return 0;
}
