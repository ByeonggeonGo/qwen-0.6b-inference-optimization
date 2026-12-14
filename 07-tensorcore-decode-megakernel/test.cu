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
  
    int warp_i = threadIdx.x / 32;
    int r = warp_i + blockIdx.x * (blockDim.x / 32);
    // int k = threadIdx.x / 32;
    // int r = (warp_i + blockIdx.x * (blockDim.x / 32))*32/1024;

    if (r >= rows) return;
    float acc = 0.f;

    int lane = threadIdx.x % 32;
    
    for (int s = lane; s < cols; s+=32)
        acc += __bfloat162float(W[r*cols+s]) * u[s];

    // warpReduceSum(acc);
    // warpsync(0xffffffff);

    for (int offset = 16; offset > 0; offset /= 2)
        acc += __shfl_down_sync(0xffffffff, acc, offset);

    // for (int k = 0; k < cols; ++k)
    //     acc += __bfloat162float(W[r * cols + k]) * u[k];
    if (lane == 0)
        y[r] = acc;
}

__global__ void qk_header_rmsnorm(const float* x, const __nv_bfloat16* w, float* out, float eps) {
    __shared__ float buf[128];          
    int i = threadIdx.x;
    int header_i = blockIdx.x;
    int idx = 128 * header_i + i;

    buf[i] = x[idx] * x[idx];                
    __syncthreads();                     

    for (int s = 64; s > 0; s /= 2) {
        if (i < s) buf[i] += buf[i+s];       // reduce within the header --> 128개로 끊어야함.
        __syncthreads();
    }
 
    float r = 1.0f / sqrtf(buf[0] / 128 + eps);                      
    out[idx] = x[idx]*r * __bfloat162float(w[i]);  
}


__global__ void qk_rope(float* x, int pos) {
    int head_dim = 128;
    //__shared__ float a_buf[128];
    //__shared__ float b_buf[128];

    int j = threadIdx.x;
    if (j >= 64) return;
    int row = blockIdx.x;
    int idx = row*head_dim + j;

    float freq = powf(1000000.f,-2.f*j/ head_dim);
    float theta = pos * freq;

    float cos_theta = cosf(theta);
    float sin_theta = sinf(theta);
    float a = x[idx];
    float b = x[idx + 64];

    //a_buf[i] = x_val * cos_theta;
    //b_buf[i] = x_val * sin_theta;

    //__syncthreads();
   
    x[idx] = a*cos_theta - b*sin_theta;
    x[idx+64] = a*sin_theta + b*cos_theta;
    
}

__global__ void attention(const float* q, const float* k, const float* v, float* out) {
    
    __shared__ float q_buf[128];
    int row = blockIdx.x;
    int kv_row = blockIdx.x / 2;
    int col = threadIdx.x;
    int idx = row * 128 + col;
    int kv_idx = kv_row*128 + col;

    float q_val = q[idx];
    float k_val = k[kv_idx];
    float v_val = v[kv_idx];

    float score = q_val * k_val;
    q_buf[col] = score;
    __syncthreads();

    for (int s = 128 / 2; s > 0; s /= 2) {
        if (col < s) q_buf[col] += q_buf[col+s];       
        __syncthreads();
    }

    float exp_val = expf(q_buf[0]/sqrtf(128.f));
    out[idx] = exp_val/exp_val * v_val; 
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

    gemv<<<64, 1024>>>(d_wq, d_out, l0_q, 2048, 1024);
    gemv<<<32, 1024>>>(d_wk, d_out, l0_k, 1024, 1024);
    gemv<<<32, 1024>>>(d_wv, d_out, l0_v, 1024, 1024);
    CUDA_CHECK(cudaGetLastError());


    __nv_bfloat16* d_qnorm = upload(
    file, "model.layers.0.self_attn.q_norm.weight"
    );
    __nv_bfloat16* d_knorm = upload(
        file, "model.layers.0.self_attn.k_norm.weight"
    );


    qk_header_rmsnorm<<<16, 128>>>(l0_q, d_qnorm, l0_q, 1e-6f);
    qk_header_rmsnorm<<<8, 128>>>(l0_k, d_knorm, l0_k, 1e-6f);
    CUDA_CHECK(cudaGetLastError());

    int pos = 0;

    qk_rope<<<16, 128>>>(l0_q, pos);
    qk_rope<<<8, 128>>>(l0_k, pos);
    CUDA_CHECK(cudaGetLastError());


    float* d_wqk;
    int token_num = 1;
    CUDA_CHECK(cudaMalloc(&d_wqk, token_num*16*128 * sizeof(float)));
    attention<<<16,128>>>(l0_q, l0_k, l0_v, d_wqk);
    CUDA_CHECK(cudaGetLastError());


    save_bin("build/l0_q.bin", l0_q, 2048);
    save_bin("build/l0_k.bin", l0_k, 1024);
    save_bin("build/l0_v.bin", l0_v, 1024);
    save_bin("build/embed.bin", d_x, 1024);
    save_bin("build/l0_ln1.bin", d_out, 1024);
    save_bin("build/l0_att.bin", d_wqk, 2048);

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
    cudaFree(d_qnorm);
    cudaFree(d_knorm);
    cudaFree(d_wqk);
    return 0;
}