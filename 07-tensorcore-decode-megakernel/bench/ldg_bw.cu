// per-SM L2 -> SM read bandwidth with plain loads (ld.global.cg 16 B), by threads and loads in flight,
// alone and together with a TMA stream on the same SM (is the 48 GB/s TMA figure a TMA or an SM limit?)
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(c)); }
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t par) {
    asm volatile("{\n .reg .pred p;\nW_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}" :: "r"(smem_u32(b)), "r"(par) : "memory");
}
__device__ __forceinline__ void tma_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
template <int U>
__global__ void ldg(const uint4* p, int n16, int reps, int tma, const uint8_t* tsrc, unsigned long long* tbytes, uint32_t* out) {
    extern __shared__ __align__(128) uint8_t sm[];
    uint64_t* full = reinterpret_cast<uint64_t*>(sm);
    volatile int* stop = reinterpret_cast<volatile int*>(sm + 64);
    if (threadIdx.x == 0) { for (int s = 0; s < 4; ++s) mbar_init(&full[s], 1); *stop = 0; }
    __syncthreads();
    if (tma && threadIdx.x < 32) {  // warp 0: TMA stream of 16 KB chunks, 4 deep, until the others finish
        if (threadIdx.x == 0) {
            unsigned long long k = 0;
            for (; !*stop; ++k) {
                if (k >= 4) mbar_wait(&full[k % 4], ((k - 4) / 4) & 1);
                mbar_expect_tx(&full[k % 4], 16384);
                tma_load(sm + 1024 + (k % 4) * 16384, tsrc + (k % 16) * 16384, 16384, &full[k % 4]);
            }
            for (unsigned long long kk = k >= 4 ? k - 4 : 0; kk < k; ++kk) mbar_wait(&full[kk % 4], (kk / 4) & 1);
            atomicAdd(tbytes, k * 16384);
        }
        return;
    }
    const int t = threadIdx.x - (tma ? 32 : 0), nt = blockDim.x - (tma ? 32 : 0);
    uint32_t acc = 0;
    for (int r = 0; r < reps; ++r)
        for (int i = t; i < n16; i += nt * U) {
            uint4 v[U];
#pragma unroll
            for (int u = 0; u < U; ++u) { int j = i + u * nt; v[u] = j < n16 ? __ldcg(p + j) : make_uint4(0, 0, 0, 0); }
#pragma unroll
            for (int u = 0; u < U; ++u) acc ^= v[u].x ^ v[u].w;
        }
    if (acc == 0x12345u) out[blockIdx.x] = acc;
    __syncthreads();  // (tma: warp 0 returned; bar over the rest is fine since it exited)
    if (t == 0) *stop = 1;
}
int main() {
    int sms; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    const size_t bytes = 256 << 10;
    uint4* p; uint8_t* ts; uint32_t* out; unsigned long long* tb;
    CK(cudaMalloc(&p, bytes)); CK(cudaMalloc(&ts, 1 << 20)); CK(cudaMalloc(&out, 4096)); CK(cudaMalloc(&tb, 8));
    cudaMemset(p, 1, bytes);
    CK(cudaFuncSetAttribute(ldg<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, 80 * 1024));
    CK(cudaFuncSetAttribute(ldg<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, 80 * 1024));
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); float ms;
    setvbuf(stdout, NULL, _IONBF, 0);
    for (int tma : {0, 1})
        for (int thr : {256, 512, 1024})
            for (int u : {8, 16}) {
                const int reps = 300, n16 = bytes / 16;
                auto k = u == 8 ? ldg<8> : ldg<16>;
                k<<<sms, thr + (tma ? 32 : 0), 80 * 1024>>>(p, n16, 2, tma, ts, tb, out);
                CK(cudaDeviceSynchronize());
                cudaMemset(tb, 0, 8);
                cudaEventRecord(a);
                k<<<sms, thr + (tma ? 32 : 0), 80 * 1024>>>(p, n16, reps, tma, ts, tb, out);
                cudaEventRecord(b); CK(cudaEventSynchronize(b)); cudaEventElapsedTime(&ms, a, b);
                unsigned long long h = 0; cudaMemcpy(&h, tb, 8, cudaMemcpyDeviceToHost);
                const double g1 = (double)bytes * reps / ms / 1e6, g2 = (double)h / sms / ms / 1e6;
                fflush(stdout); printf("ldg %4d thr x %2d x 16 B in flight (%4d KB)%s: ldg %5.1f GB/s per SM  tma %5.1f  sum %5.1f\n", thr, u,
                       thr * u * 16 / 1024, tma ? " + TMA stream" : "             ", g1, g2, g1 + g2);
            }
    return 0;
}
