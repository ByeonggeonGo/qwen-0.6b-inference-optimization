#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#define CUDA_CHECK(expr)                                                        \
    do {                                                                        \
        cudaError_t _e = (expr);                                                \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error %s at line %d: %s\n", #expr, __LINE__,  \
                    cudaGetErrorString(_e));                                    \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

std::vector<uint16_t> read_tensor_bf16(const std::string& path, const std::string& name){
    std::ifstream f(path, std::ios::binary);
    if (!f) {fprintf(stderr, "Failed to open file: %s\n", path.c_str()); std::exit(1);}
    
    uint64_t n = 0;
    f.read(reinterpret_cast<char*>(&n), sizeof(n));
    std::string header(n, '\0');
    f.read(header.data(), n);

    size_t p = header.find("\"" + name + "\"");
    if (p == std::string::npos) {fprintf(stderr, "no tensor %s\n", name.c_str()); std::exit(1);}
    p = header.find("data_offsets", p);
    p = header.find("[", p) + 1;
    uint64_t begin = std::stoull(header.substr(p));
    p = header.find(',', p)+1;
    uint64_t end = std::stoull(header.substr(p));

    std::vector<uint16_t> data((end-begin)/2);
    f.seekg(8+n+begin);
    f.read(reinterpret_cast<char*>(data.data()), end-begin);
    return data;
}

// 
void save_bin(const char* path, const float* d_ptr, int n) {
    std::vector<float> h(n);
    CUDA_CHECK(cudaMemcpy(h.data(), d_ptr, n * sizeof(float), cudaMemcpyDeviceToHost));
    FILE* f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path); std::exit(1); }
    fwrite(h.data(), sizeof(float), n, f);
    fclose(f);
}

__nv_bfloat16* upload(const std::string& file, const std::string& name){
    std::vector<uint16_t> h = read_tensor_bf16(file, name);
    __nv_bfloat16* d;
    CUDA_CHECK(cudaMalloc(&d, h.size()*sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d, h.data(), h.size()*sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    return d;
}


__global__ void rmsnorm(const float* x, const __nv_bfloat16* w, float* out, int n, float eps) {
    __shared__ float buf[1024];          
    int i = threadIdx.x;

    buf[i] = x[i] * x[i];                
    __syncthreads();                     

    for (int s = n / 2; s > 0; s /= 2) {
        if (i < s) buf[i] += buf[i+s];       
        __syncthreads();
    }
 

    float r = 1.0f / sqrtf(buf[0] / n + eps);                      
    out[i] = x[i]*r * __bfloat162float(w[i]);  
}

__global__ void embed(const __nv_bfloat16* E, int tok, float* x) {
    int i = threadIdx.x;
    x[i] = __bfloat162float(E[tok*1024+i]);
}

__global__ void gemv(const __nv_bfloat16* W, const float* u, float* y, int rows, int cols) {
  
    //int warp_i = threadIdx.x / 32;
    int r = blockIdx.x + threadIdx.x * gridDim.x;
    int k = threadIdx.x / 32;
    //int r = (warp_i + blockIdx.x * (blockDim.x / 32))*32/1024;

    if (r >= rows) return;
    float acc = 0.f;

    int lane = threadIdx.x % 32;
    if (lane < 32){
        for (int k = 0; k < cols/32; ++k)
            acc += __bfloat162float(W[lane + 32*k]) * u[lane + 32*k];
    }

    // for (int k = 0; k < cols; ++k)
    //     acc += __bfloat162float(W[r * cols + k]) * u[k];
    y[r] = acc;
}

int main() {
    const std::string file = "/home/kh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/"
        "c1899de289a04d12100db370d81485cdf75e47ca/model.safetensors";

    float* d_out;
    CUDA_CHECK(cudaMalloc(&d_out, 1024*sizeof(float)));

    __nv_bfloat16* d_w = upload(file, "model.layers.0.input_layernorm.weight");
    __nv_bfloat16* d_embed_w = upload(file, "model.embed_tokens.weight");
    
    float* d_x;
    CUDA_CHECK(cudaMalloc(&d_x, 1024*sizeof(float)));
    embed<<<1, 1024>>>(d_embed_w, 9707, d_x);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    const int threads = 1024, blocks = 1;
    rmsnorm<<<blocks, threads>>>(d_x, d_w, d_out, 1024, 1e-6f);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_out(1024);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, 1024*sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 4; ++i) printf("out[%d] = %f\n", i, h_out[i]);

    __nv_bfloat16* d_wq = upload(file, "model.layers.0.self_attn.q_proj.weight");
    __nv_bfloat16* d_wk = upload(file, "model.layers.0.self_attn.k_proj.weight");
    __nv_bfloat16* d_wv = upload(file, "model.layers.0.self_attn.v_proj.weight");

    float* l0_q;
    CUDA_CHECK(cudaMalloc(&l0_q, 2048*sizeof(float)));
    float* l0_k;
    CUDA_CHECK(cudaMalloc(&l0_k, 1024*sizeof(float)));
    float* l0_v;
    CUDA_CHECK(cudaMalloc(&l0_v, 1024*sizeof(float)));

    
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    gemv<<<1, 1024>>>(d_wq, d_out, l0_q, 2048, 1024);   // 한 번 미리 실행 (워밍업)
    cudaEventRecord(t0);
    for (int it = 0; it < 100; ++it)
        gemv<<<1, 1024>>>(d_wq, d_out, l0_q, 2048, 1024);
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);

    float ms;
    cudaEventElapsedTime(&ms, t0, t1);
    float us = ms * 1000 / 100;                        // 1회당 마이크로초
    float gbs = 2048.0 * 1024 * 2 / (us * 1e-6) / 1e9; // 가중치 4 MB를 초당 몇 GB로 읽었나
    printf("gemv q: %.1f us, %.0f GB/s\n", us, gbs);

    gemv<<<1, 1024>>>(d_wq, d_out, l0_q, 2048, 1024);
    gemv<<<1, 1024>>>(d_wk, d_out, l0_k, 1024, 1024);
    gemv<<<1, 1024>>>(d_wv, d_out, l0_v, 1024, 1024);
    CUDA_CHECK(cudaGetLastError());



    save_bin("build/l0_q.bin", l0_q, 2048);
    save_bin("build/l0_k.bin", l0_k, 1024);
    save_bin("build/l0_v.bin", l0_v, 1024);
    save_bin("build/embed.bin", d_x, 1024);
    save_bin("build/l0_ln1.bin", d_out, 1024);

    cudaFree(d_w);
    cudaFree(d_out);
    cudaFree(d_x);
    cudaFree(d_embed_w);
    cudaFree(l0_q);
    cudaFree(l0_k);
    cudaFree(l0_v);
    cudaFree(d_wq);
    cudaFree(d_wk);
    cudaFree(d_wv);
    return 0;
}