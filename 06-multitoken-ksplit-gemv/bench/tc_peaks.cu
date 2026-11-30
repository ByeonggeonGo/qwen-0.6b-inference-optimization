// Peaks that bound a tensor-core decode step at M tokens: (1) mma.m16n8k16 bf16 -> fp32 throughput,
// (2) L2 read bandwidth when every SM reads the same small (L2-resident) buffer -- the activation
// broadcast of a row-split GEMM, where each of the 84 SMs needs all M activation vectors.
//   nvcc -O3 -std=c++17 -arch=sm_120 bench/tc_peaks.cu -o build/tc_peaks && ./build/tc_peaks
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); return 1; } } while (0)

__global__ void mma_peak(float* out, int iters) {
    uint32_t a[4] = {threadIdx.x, threadIdx.x * 3u, threadIdx.x * 5u, threadIdx.x * 7u}, b[2] = {threadIdx.x * 11u, 13u};
    float c[8][4] = {};
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j)  // 8 independent accumulators
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3])
                         : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
    float s = 0;
    for (int j = 0; j < 8; ++j) s += c[j][0] + c[j][1] + c[j][2] + c[j][3];
    if (s == 1.2345f) out[threadIdx.x] = s;
}

// every block reads the same `bytes` buffer `reps` times (16 B per thread per load, 8 in flight)
__global__ void l2_bcast(const uint4* p, size_t n16, int reps, uint32_t* out) {
    uint32_t acc = 0;
    for (int r = 0; r < reps; ++r)
        for (size_t i = threadIdx.x + (size_t)blockIdx.x * 0; i < n16; i += (size_t)blockDim.x * 8) {
            uint4 v[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) { size_t j = i + (size_t)u * blockDim.x; v[u] = j < n16 ? __ldcg(p + j) : make_uint4(0, 0, 0, 0); }
#pragma unroll
            for (int u = 0; u < 8; ++u) acc ^= v[u].x ^ v[u].w;
        }
    if (acc == 0x12345678u) out[blockIdx.x] = acc;
}

int main() {
    int sms;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    float* o;
    CK(cudaMalloc(&o, 4096));
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    float ms;
    for (int warps : {4, 8, 16}) {
        const int iters = 20000;
        mma_peak<<<sms, warps * 32>>>(o, 100);
        cudaEventRecord(a);
        mma_peak<<<sms, warps * 32>>>(o, iters);
        cudaEventRecord(b);
        CK(cudaEventSynchronize(b));
        cudaEventElapsedTime(&ms, a, b);
        const double flop = 2.0 * 16 * 8 * 16 * 8 * (double)iters * warps * sms;
        printf("mma bf16->fp32, %2d warps/SM: %.1f TFLOPS\n", warps, flop / ms / 1e9);
    }
    for (size_t kb : {32, 128, 512, 2048}) {
        const size_t bytes = kb * 1024, n16 = bytes / 16;
        uint4* p;
        uint32_t* out;
        CK(cudaMalloc(&p, bytes));
        CK(cudaMalloc(&out, 4096));
        cudaMemset(p, 1, bytes);
        const int reps = (int)(64 * 1024 * 1024 / bytes);  // 64 MB per block
        l2_bcast<<<sms, 512>>>(p, n16, 2, out);
        cudaEventRecord(a);
        l2_bcast<<<sms, 512>>>(p, n16, reps, out);
        cudaEventRecord(b);
        CK(cudaEventSynchronize(b));
        cudaEventElapsedTime(&ms, a, b);
        printf("L2 broadcast read, %5zu KB buffer read by all %d SMs: %.0f GB/s aggregate\n", kb, sms,
               (double)bytes * reps * sms / ms / 1e6);
        cudaFree(p); cudaFree(out);
    }
    return 0;
}
