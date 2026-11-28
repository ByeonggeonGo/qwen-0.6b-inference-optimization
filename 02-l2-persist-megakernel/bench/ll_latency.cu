// ll_latency.cu — SM-to-SM handoff latency through L2 (LL ping-pong), idle vs while other SMs
// stream weights with TMA (the megakernel's situation).
//
// Build: nvcc -O3 -std=c++17 -arch=sm_120 bench/ll_latency.cu -o build/ll_latency
// Run  : ./build/ll_latency

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA %s: %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)

using u64 = unsigned long long;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void st_relaxed(u64* p, u64 v) {
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ u64 ld_relaxed(const u64* p) {
    u64 v; asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ u64 ld_volatile(const u64* p) {
    u64 v; asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ u64 gtime() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

// blocks 0/1 ping-pong `iters` times; blocks >= 2 stream `buf` with TMA (if stream != 0)
template <int LD>
__global__ void pingpong(u64* flag, int iters, const uint8_t* buf, size_t total, int stream, u64* out,
                         volatile int* stop) {
    extern __shared__ __align__(128) uint8_t smem[];
    const bool streamer = (stream == 1 && blockIdx.x >= 2 && threadIdx.x < 32) || (stream == 2 && threadIdx.x >= 32);
    if (streamer) {
        if (!stream) return;
        uint64_t* bar = reinterpret_cast<uint64_t*>(smem);
        uint8_t* ring = smem + 128;
        if ((threadIdx.x & 31) != 0) return;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(bar)));
        size_t off = (size_t)blockIdx.x * 65536;
        uint32_t ph = 0;
        while (!*stop) {
            for (int i = 0; i < 6; ++i) {  // 6 x 12 KB in flight
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(12288));
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                             :: "r"(smem_u32(ring + i * 12288)), "l"(buf + off), "r"(12288), "r"(smem_u32(bar)) : "memory");
                off = (off + 12288 * gridDim.x) % (total - 12288);
                asm volatile("{\n .reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}"
                             :: "r"(smem_u32(bar)), "r"(ph) : "memory");
                ph ^= 1;
            }
        }
        return;
    }
    if (blockIdx.x >= 2 || threadIdx.x != 0) return;
    const int me = blockIdx.x;
    u64 t0 = gtime();
    for (int i = 0; i < iters; ++i) {
        if (me == 0) {
            st_relaxed(flag, 2 * i + 1);
            while ((LD ? ld_volatile(flag + 16) : ld_relaxed(flag + 16)) != (u64)(2 * i + 2)) {}
        } else {
            while ((LD ? ld_volatile(flag) : ld_relaxed(flag)) != (u64)(2 * i + 1)) {}
            st_relaxed(flag + 16, 2 * i + 2);
        }
    }
    if (me == 0) { out[0] = gtime() - t0; *stop = 1; }
}

int main() {
    int sms; CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    const size_t total = 1192ull << 20;
    uint8_t* buf; u64 *flag, *out; int* stop;
    CUDA_CHECK(cudaMalloc(&buf, total));
    CUDA_CHECK(cudaMalloc(&flag, 4096));
    CUDA_CHECK(cudaMalloc(&out, 8));
    CUDA_CHECK(cudaMalloc(&stop, 4));
    const int iters = 2000, smem = 128 + 6 * 12288;
    CUDA_CHECK(cudaFuncSetAttribute(pingpong<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    CUDA_CHECK(cudaFuncSetAttribute(pingpong<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    for (int stream = 0; stream < 3; ++stream)
        for (int ld = 0; ld < 2; ++ld) {
            CUDA_CHECK(cudaMemset(flag, 0, 4096));
            CUDA_CHECK(cudaMemset(stop, 0, 4));
            void* args[] = {&flag, (void*)&iters, &buf, (void*)&total, &stream, &out, &stop};
            CUDA_CHECK(cudaLaunchCooperativeKernel(ld ? (void*)pingpong<1> : (void*)pingpong<0>, dim3(sms), dim3(64),
                                                   args, smem, 0));
            CUDA_CHECK(cudaDeviceSynchronize());
            u64 ns; CUDA_CHECK(cudaMemcpy(&ns, out, 8, cudaMemcpyDeviceToHost));
            const char* nm[] = {"idle GPU", "other SMs streaming (TMA)", "all SMs incl. own streaming"};
            printf("%-28s load=%-8s one-way handoff: %.2f us\n", nm[stream],
                   ld ? "volatile" : "relaxed", ns / 1e3 / (2.0 * iters));
        }
    return 0;
}
