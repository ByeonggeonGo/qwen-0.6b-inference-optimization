// Tensor-core decode cost vs. tokens per step (M): can a bs=1 decode step verify M ~ 16-64 tokens
// for about the cost of one?
//
// One "step" streams every weight of Qwen3-0.6B once from DRAM (28 x {QKV 4096x1024, O 1024x2048,
// gate/up 6144x1024, down 1024x3072} + lm_head 151936x1024 = 1.19 GB, bf16) and multiplies it with
// M activation vectors on tensor cores (mma.m16n8k16 bf16, fp32 accumulate):
//   hilo = 1 : activation = bf16 hi + bf16 lo (two mma per tile; ~fp32 activations, as 04's prefill)
//   hilo = 0 : bf16 activations (one mma)
//   compute = 0 : stream the same bytes, no math (memory floor)
// Persistent kernel, one block per SM (8 warps). Each block owns a contiguous row range of every
// matrix (as the megakernel), processed in groups of <= 128 rows: K in slices of 32 through a 4-stage
// cp.async pipeline (weights [rows][32] + activations [M][32] in smem), ldmatrix + mma, accumulators
// (rows x M) in registers. Warps split the m-tiles, and the k16 steps when a group has < 8 m-tiles.
// No dependencies between stages (the megakernel's LL handoffs are an M-independent latency term that
// the 1.37 ms M = 1 step already contains); lm_head keeps a max per (row group) instead of storing.
//
//   nvcc -O3 -std=c++17 -arch=sm_120 bench/tc_decode_bench.cu -o build/tc_decode_bench && ./build/tc_decode_bench
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
using bf16 = __nv_bfloat16;

constexpr int kThreads = 256, kWarps = 8;
constexpr int KS = 32;              // k per pipeline stage
constexpr int LD = KS + 8;          // padded smem row (bf16): conflict-free ldmatrix
constexpr int RG = 128;             // rows per group (8 m-tiles)
constexpr int MT = 64;              // max tokens (8 n-tiles)
constexpr int NST = 4;              // pipeline stages
constexpr int kSW = RG * LD, kSX = MT * LD;
constexpr int kStageElems = kSW + 2 * kSX;
constexpr int kSmem = NST * kStageElems * 2;  // 81920 B
constexpr int kXK = 3072;           // activation row stride (largest K)

struct Mat { const bf16* w; int N, K, store; };
constexpr int kMaxMats = 128;
__constant__ Mat c_mats[kMaxMats];

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(void* dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem_u32(dst)), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x2(uint32_t (&r)[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <bool HILO, bool COMPUTE>
__global__ void __launch_bounds__(kThreads, 1) tc_step(int nmats, const bf16* xhi, const bf16* xlo, int M, float* y,
                                                       float* sink) {
    extern __shared__ __align__(128) bf16 sm[];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int nt = (M + 7) / 8, mrows = nt * 8;
    float chk = 0.f;
    for (int mi = 0; mi < nmats; ++mi) {
        const Mat mat = c_mats[mi];
        const int r0 = (int)((long long)blockIdx.x * mat.N / gridDim.x);
        const int r1 = (int)((long long)(blockIdx.x + 1) * mat.N / gridDim.x);
        const int nk = mat.K / KS;
        for (int g0 = r0; g0 < r1; g0 += RG) {
            const int rows = min(RG, r1 - g0), mt = (rows + 15) / 16;
            const int kph = kWarps / mt;  // k16 phases per m-tile
            const bool active = w < mt * kph;
            const int mtile = w % mt, phase = w / mt;
            auto load = [&](int kk, int st) {
                bf16* sw = sm + st * kStageElems;
                bf16* sxh = sw + kSW;
                bf16* sxl = sxh + kSX;
                for (int i = t; i < mt * 16 * 4; i += kThreads) {
                    const int r = i >> 2, c = i & 3;
                    const bool ok = r < rows;
                    cp_async16(sw + r * LD + c * 8, mat.w + (size_t)(g0 + (ok ? r : 0)) * mat.K + kk * KS + c * 8, ok ? 16 : 0);
                }
                for (int i = t; i < mrows * 4; i += kThreads) {
                    const int r = i >> 2, c = i & 3;
                    const bool ok = r < M;
                    const size_t o = (size_t)(ok ? r : 0) * kXK + kk * KS + c * 8;
                    cp_async16(sxh + r * LD + c * 8, xhi + o, ok ? 16 : 0);
                    if (HILO) cp_async16(sxl + r * LD + c * 8, xlo + o, ok ? 16 : 0);
                }
            };
            float acc[8][4];
#pragma unroll
            for (int n = 0; n < 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
            for (int s = 0; s < NST - 1; ++s) { if (s < nk) load(s, s); cp_async_commit(); }
            for (int kk = 0; kk < nk; ++kk) {
                cp_async_wait<NST - 2>();
                __syncthreads();
                if (kk + NST - 1 < nk) load(kk + NST - 1, (kk + NST - 1) % NST);
                cp_async_commit();
                if (COMPUTE && active) {
                    const bf16* sw = sm + (kk % NST) * kStageElems;
                    const bf16* sxh = sw + kSW;
                    const bf16* sxl = sxh + kSX;
#pragma unroll
                    for (int k16 = 0; k16 < KS / 16; ++k16) {
                        if ((kk * (KS / 16) + k16) % kph != phase) continue;
                        uint32_t a[4];
                        ldsm_x4(a, sw + (mtile * 16 + (lane & 15)) * LD + k16 * 16 + (lane >> 4) * 8);
#pragma unroll
                        for (int n = 0; n < 8; ++n) {
                            if (n < nt) {
                                uint32_t b[2];
                                const int off = (n * 8 + (lane & 7)) * LD + k16 * 16 + ((lane >> 3) & 1) * 8;
                                ldsm_x2(b, sxh + off);
                                mma16816(acc[n], a, b);
                                if (HILO) { ldsm_x2(b, sxl + off); mma16816(acc[n], a, b); }
                            }
                        }
                    }
                }
            }
            cp_async_wait<0>();
            __syncthreads();
            if (!COMPUTE) continue;
            // reduce the k16 phases through smem (fixed order), then phase-0 warps hold the tiles
            float* red = reinterpret_cast<float*>(sm);
            if (kph > 1 && active && phase > 0)
#pragma unroll
                for (int n = 0; n < 8; ++n)
                    if (n < nt)
#pragma unroll
                        for (int j = 0; j < 4; ++j) red[((w * 8 + n) * 32 + lane) * 4 + j] = acc[n][j];
            __syncthreads();
            if (active && phase == 0) {
                for (int ph = 1; ph < kph; ++ph) {
                    const int w2 = ph * mt + mtile;
#pragma unroll
                    for (int n = 0; n < 8; ++n)
                        if (n < nt)
#pragma unroll
                            for (int j = 0; j < 4; ++j) acc[n][j] += red[((w2 * 8 + n) * 32 + lane) * 4 + j];
                }
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    if (n >= nt) continue;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int row = g0 + mtile * 16 + (lane >> 2) + (j >> 1) * 8;
                        const int tok = n * 8 + (lane & 3) * 2 + (j & 1);
                        if (row < g0 + rows && tok < M) {
                            if (mat.store) y[(size_t)tok * 6144 + row] = acc[n][j];
                            else chk = fmaxf(chk, acc[n][j]);
                        }
                    }
                }
            }
            __syncthreads();  // red / pipeline smem reused by the next group
        }
    }
    if (chk == 12345.f) sink[blockIdx.x] = chk;  // keep the lm_head math alive
}

__global__ void init_bf16(bf16* p, size_t n, uint32_t seed, float scale) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint32_t h = (uint32_t)i * 2654435761u ^ seed;
        h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
        p[i] = __float2bfloat16(((h & 0xFFFF) / 65535.f - 0.5f) * scale);
    }
}

int main(int argc, char** argv) {
    int sms;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    const int L = 28, V = 151936;
    std::vector<Mat> mats;
    size_t total = 0;
    struct Sh { int N, K; };
    const Sh layer[4] = {{4096, 1024}, {1024, 2048}, {6144, 1024}, {1024, 3072}};
    for (int l = 0; l < L; ++l) for (auto& s : layer) { mats.push_back({nullptr, s.N, s.K, 1}); total += (size_t)s.N * s.K; }
    mats.push_back({nullptr, V, 1024, 0});
    total += (size_t)V * 1024;
    bf16* W;
    CK(cudaMalloc(&W, total * 2));
    init_bf16<<<1024, 256>>>(W, total, 1u, 0.1f);
    size_t off = 0;
    for (auto& m : mats) { m.w = W + off; off += (size_t)m.N * m.K; }
    CK(cudaMemcpyToSymbol(c_mats, mats.data(), mats.size() * sizeof(Mat)));
    bf16 *xhi, *xlo;
    float *y, *sink;
    CK(cudaMalloc(&xhi, (size_t)MT * kXK * 2));
    CK(cudaMalloc(&xlo, (size_t)MT * kXK * 2));
    CK(cudaMalloc(&y, (size_t)MT * 6144 * 4));
    CK(cudaMalloc(&sink, 1024 * 4));
    init_bf16<<<64, 256>>>(xhi, (size_t)MT * kXK, 7u, 2.f);
    init_bf16<<<64, 256>>>(xlo, (size_t)MT * kXK, 9u, 0.01f);
    CK(cudaDeviceSynchronize());
    printf("weights %.1f MB, %d matrices, %d SMs, smem %d B\n", total * 2 / 1e6, (int)mats.size(), sms, kSmem);

    // correctness spot check: first matrix (QKV of layer 0), M = 11, hilo, against a CPU reference
    {
        auto k = tc_step<true, true>;
        CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
        const int M = 11;
        k<<<sms, kThreads, kSmem>>>(1, xhi, xlo, M, y, sink);
        CK(cudaDeviceSynchronize());
        std::vector<bf16> hw((size_t)4096 * 1024), hh((size_t)MT * kXK), hl((size_t)MT * kXK);
        std::vector<float> hy((size_t)MT * 6144);
        CK(cudaMemcpy(hw.data(), W, hw.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hh.data(), xhi, hh.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hl.data(), xlo, hl.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hy.data(), y, hy.size() * 4, cudaMemcpyDeviceToHost));
        double maxerr = 0, maxref = 0;
        for (int tok = 0; tok < M; ++tok)
            for (int r = 0; r < 4096; r += 7) {
                double s = 0;
                for (int kk = 0; kk < 1024; ++kk)
                    s += (double)__bfloat162float(hw[(size_t)r * 1024 + kk]) *
                         ((double)__bfloat162float(hh[(size_t)tok * kXK + kk]) + __bfloat162float(hl[(size_t)tok * kXK + kk]));
                maxerr = fmax(maxerr, fabs(s - hy[(size_t)tok * 6144 + r]));
                maxref = fmax(maxref, fabs(s));
            }
        printf("check (QKV layer 0, M=11, hi+lo): max |err| %.2e of max |y| %.2e\n", maxerr, maxref);
    }

    auto run = [&](auto kern, int M, int iters) {
        CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
        for (int i = 0; i < 2; ++i) kern<<<sms, kThreads, kSmem>>>((int)mats.size(), xhi, xlo, M, y, sink);
        cudaEvent_t a, b;
        cudaEventCreate(&a); cudaEventCreate(&b);
        cudaEventRecord(a);
        for (int i = 0; i < iters; ++i) kern<<<sms, kThreads, kSmem>>>((int)mats.size(), xhi, xlo, M, y, sink);
        cudaEventRecord(b);
        CK(cudaEventSynchronize(b));
        float ms;
        cudaEventElapsedTime(&ms, a, b);
        return ms / iters;
    };
    const int Ms[] = {1, 8, 16, 24, 32, 40, 48, 64};
    const float floor_ms = run(tc_step<false, false>, 64, 20);
    printf("stream only (no math): %.3f ms/step = %.0f GB/s\n", floor_ms, total * 2 / floor_ms / 1e6);
    printf("%4s %22s %22s\n", "M", "bf16 hi+lo (2 mma)", "bf16 (1 mma)");
    float base_hl = 0, base_h = 0;
    for (int M : Ms) {
        const float hl = run(tc_step<true, true>, M, 20), h = run(tc_step<false, true>, M, 20);
        if (M == 1) { base_hl = hl; base_h = h; }
        printf("%4d   %7.3f ms (%5.2fx)    %7.3f ms (%5.2fx)\n", M, hl, hl / base_hl, h, h / base_h);
    }
    return 0;
}
