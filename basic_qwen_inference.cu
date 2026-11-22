// basic_qwen_inference.cu
// Qwen3-0.6B baseline inference in plain CUDA C++ (no torch / vLLM at runtime).
// bs=1, greedy decoding. Deliberately simple kernels: this is the reference point
// that later optimized kernels are measured against.
//
// 1) loading : config.json + mmap'd model.safetensors -> one device arena (bf16),
//              lm_head aliases embed_tokens (tied)
// 2) forward : per token: embed -> 28 x [RMSNorm, q/k/v GEMV, q/k-norm + RoPE,
//              KV-cache attention (GQA), o_proj(+res), RMSNorm, gate/up GEMV,
//              SiLU*up, down_proj(+res)] -> RMSNorm -> lm_head -> argmax
//              activations fp32, weights + KV cache bf16
// 3) prefill : prompt tokens fed one at a time through the decode path
//
// Build:
//   nvcc -O3 -std=c++17 -arch=sm_120 basic_qwen_inference.cu -o build/basic_qwen_inference
// Run (token ids in, token ids out; use compare_hf.py for text + HF check):
//   ./build/basic_qwen_inference [--max-new N] [--ignore-eos] TOKEN_ID...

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
#include <vector>

namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// Error helpers
// ---------------------------------------------------------------------------
#define CUDA_CHECK(expr)                                                        \
    do {                                                                        \
        cudaError_t _e = (expr);                                                \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__,    \
                    __LINE__, cudaGetErrorString(_e));                          \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

[[noreturn]] static void die(const std::string& msg) {
    fprintf(stderr, "error: %s\n", msg.c_str());
    std::exit(1);
}

// ---------------------------------------------------------------------------
// Minimal JSON parser (enough for config.json and the safetensors header)
// ---------------------------------------------------------------------------
struct Json {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<Json> arr;
    std::map<std::string, Json> obj;

    bool has(const std::string& k) const { return type == Object && obj.count(k); }
    const Json& operator[](const std::string& k) const {
        auto it = obj.find(k);
        if (type != Object || it == obj.end()) die("json: missing key '" + k + "'");
        return it->second;
    }
    int64_t as_int() const {
        if (type != Number) die("json: expected number");
        return (int64_t)num;
    }
    double as_double() const {
        if (type != Number) die("json: expected number");
        return num;
    }
};

class JsonParser {
public:
    JsonParser(const char* s, size_t n) : p_(s), end_(s + n) {}
    Json parse() {
        Json v = value();
        ws();
        return v;
    }

private:
    const char* p_;
    const char* end_;

    void ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\n' || *p_ == '\r' || *p_ == '\t')) ++p_;
    }
    char peek() {
        ws();
        if (p_ >= end_) die("json: unexpected end");
        return *p_;
    }
    void expect(char c) {
        if (peek() != c) die(std::string("json: expected '") + c + "'");
        ++p_;
    }
    bool lit(const char* s) {
        size_t n = strlen(s);
        if ((size_t)(end_ - p_) >= n && memcmp(p_, s, n) == 0) { p_ += n; return true; }
        return false;
    }
    Json value() {
        Json v;
        char c = peek();
        if (c == '{') {
            v.type = Json::Object;
            ++p_;
            if (peek() == '}') { ++p_; return v; }
            while (true) {
                std::string k = string_raw();
                expect(':');
                v.obj.emplace(std::move(k), value());
                if (peek() == ',') { ++p_; continue; }
                expect('}');
                break;
            }
        } else if (c == '[') {
            v.type = Json::Array;
            ++p_;
            if (peek() == ']') { ++p_; return v; }
            while (true) {
                v.arr.push_back(value());
                if (peek() == ',') { ++p_; continue; }
                expect(']');
                break;
            }
        } else if (c == '"') {
            v.type = Json::String;
            v.str = string_raw();
        } else if (lit("true")) {
            v.type = Json::Bool; v.b = true;
        } else if (lit("false")) {
            v.type = Json::Bool; v.b = false;
        } else if (lit("null")) {
            v.type = Json::Null;
        } else {
            v.type = Json::Number;
            char* e = nullptr;
            v.num = strtod(p_, &e);
            if (e == p_) die("json: bad value");
            p_ = e;
        }
        return v;
    }
    std::string string_raw() {
        expect('"');
        std::string s;
        while (p_ < end_ && *p_ != '"') {
            if (*p_ == '\\') {
                ++p_;
                if (p_ >= end_) die("json: bad escape");
                switch (*p_) {
                    case 'n': s += '\n'; break;
                    case 't': s += '\t'; break;
                    case 'r': s += '\r'; break;
                    case 'b': s += '\b'; break;
                    case 'f': s += '\f'; break;
                    case 'u': s += '?'; p_ += 4; break;  // not needed for our files
                    default:  s += *p_; break;
                }
                ++p_;
            } else {
                s += *p_++;
            }
        }
        expect('"');
        return s;
    }
};

static Json parse_json_file(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) die("cannot open " + path.string());
    std::stringstream ss;
    ss << f.rdbuf();
    std::string s = ss.str();
    return JsonParser(s.data(), s.size()).parse();
}

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------
struct QwenConfig {
    int vocab_size;
    int hidden_size;         // 1024
    int intermediate_size;   // 3072
    int num_layers;          // 28
    int num_heads;           // 16
    int num_kv_heads;        // 8
    int head_dim;            // 128
    int max_position;        // 40960
    float rms_norm_eps;      // 1e-6
    float rope_theta;        // 1e6
    bool tie_word_embeddings;
    int bos_token_id;
    int eos_token_id;

    int q_dim() const { return num_heads * head_dim; }      // 2048
    int kv_dim() const { return num_kv_heads * head_dim; }  // 1024
};

static QwenConfig load_config(const fs::path& path) {
    Json j = parse_json_file(path);
    QwenConfig c{};
    c.vocab_size          = (int)j["vocab_size"].as_int();
    c.hidden_size         = (int)j["hidden_size"].as_int();
    c.intermediate_size   = (int)j["intermediate_size"].as_int();
    c.num_layers          = (int)j["num_hidden_layers"].as_int();
    c.num_heads           = (int)j["num_attention_heads"].as_int();
    c.num_kv_heads        = (int)j["num_key_value_heads"].as_int();
    c.head_dim            = j.has("head_dim") ? (int)j["head_dim"].as_int()
                                              : c.hidden_size / c.num_heads;
    c.max_position        = (int)j["max_position_embeddings"].as_int();
    c.rms_norm_eps        = (float)j["rms_norm_eps"].as_double();
    c.rope_theta          = (float)j["rope_theta"].as_double();
    c.tie_word_embeddings = j.has("tie_word_embeddings") && j["tie_word_embeddings"].b;
    c.bos_token_id        = (int)j["bos_token_id"].as_int();
    c.eos_token_id        = (int)j["eos_token_id"].as_int();

    if (j.has("hidden_act") && j["hidden_act"].str != "silu") die("only silu supported");
    if (j.has("attention_bias") && j["attention_bias"].b) die("attention_bias not supported");
    if (j.has("rope_scaling") && j["rope_scaling"].type != Json::Null)
        die("rope_scaling not supported");
    return c;
}

// ---------------------------------------------------------------------------
// Safetensors (mmap)
// ---------------------------------------------------------------------------
struct TensorInfo {
    std::string dtype;
    std::vector<int64_t> shape;
    size_t begin = 0, end = 0;  // byte offsets relative to data section
    size_t nbytes() const { return end - begin; }
    int64_t numel() const {
        int64_t n = 1;
        for (auto d : shape) n *= d;
        return n;
    }
};

class SafetensorsFile {
public:
    explicit SafetensorsFile(const fs::path& path) {
        fd_ = open(path.c_str(), O_RDONLY);
        if (fd_ < 0) die("cannot open " + path.string());
        struct stat st{};
        fstat(fd_, &st);
        size_ = (size_t)st.st_size;
        base_ = (const uint8_t*)mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (base_ == MAP_FAILED) die("mmap failed: " + path.string());
        madvise((void*)base_, size_, MADV_SEQUENTIAL);

        if (size_ < 8) die("safetensors file too small");
        uint64_t header_len;
        memcpy(&header_len, base_, 8);
        if (8 + header_len > size_) die("bad safetensors header length");
        data_ = base_ + 8 + header_len;
        data_size_ = size_ - 8 - header_len;

        Json h = JsonParser((const char*)base_ + 8, header_len).parse();
        for (auto& [name, v] : h.obj) {
            if (name == "__metadata__") continue;
            TensorInfo t;
            t.dtype = v["dtype"].str;
            for (auto& d : v["shape"].arr) t.shape.push_back(d.as_int());
            t.begin = (size_t)v["data_offsets"].arr.at(0).as_int();
            t.end   = (size_t)v["data_offsets"].arr.at(1).as_int();
            if (t.end > data_size_ || t.begin > t.end) die("bad offsets for " + name);
            tensors_.emplace(name, std::move(t));
        }
    }
    ~SafetensorsFile() {
        if (base_ && base_ != MAP_FAILED) munmap((void*)base_, size_);
        if (fd_ >= 0) close(fd_);
    }
    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;

    bool has(const std::string& n) const { return tensors_.count(n) > 0; }
    const TensorInfo& info(const std::string& n) const {
        auto it = tensors_.find(n);
        if (it == tensors_.end()) die("tensor not found: " + n);
        return it->second;
    }
    const uint8_t* data(const TensorInfo& t) const { return data_ + t.begin; }
    const std::map<std::string, TensorInfo>& tensors() const { return tensors_; }

private:
    int fd_ = -1;
    size_t size_ = 0;
    const uint8_t* base_ = nullptr;
    const uint8_t* data_ = nullptr;
    size_t data_size_ = 0;
    std::map<std::string, TensorInfo> tensors_;
};

// ---------------------------------------------------------------------------
// Device weights
// ---------------------------------------------------------------------------
using bf16 = __nv_bfloat16;

// All matrices are row-major [out_features, in_features] (PyTorch nn.Linear layout).
struct LayerWeights {
    bf16* input_layernorm;           // [hidden]
    bf16* q_proj;                    // [q_dim, hidden]
    bf16* k_proj;                    // [kv_dim, hidden]
    bf16* v_proj;                    // [kv_dim, hidden]
    bf16* o_proj;                    // [hidden, q_dim]
    bf16* q_norm;                    // [head_dim]
    bf16* k_norm;                    // [head_dim]
    bf16* post_attention_layernorm;  // [hidden]
    bf16* gate_proj;                 // [inter, hidden]
    bf16* up_proj;                   // [inter, hidden]
    bf16* down_proj;                 // [hidden, inter]
};

struct QwenWeights {
    bf16* embed_tokens = nullptr;    // [vocab, hidden]
    bf16* final_norm = nullptr;      // [hidden]
    bf16* lm_head = nullptr;         // [vocab, hidden] (== embed_tokens when tied)
    std::vector<LayerWeights> layers;

    void* arena = nullptr;           // single cudaMalloc holding everything
    size_t arena_bytes = 0;
};

class QwenModel {
public:
    QwenConfig cfg;
    QwenWeights w;

    QwenModel(const fs::path& model_dir) {
        cfg = load_config(model_dir / "config.json");
        st_ = std::make_unique<SafetensorsFile>(model_dir / "model.safetensors");
        upload_weights();
    }
    ~QwenModel() {
        if (w.arena) cudaFree(w.arena);
    }
    QwenModel(const QwenModel&) = delete;
    QwenModel& operator=(const QwenModel&) = delete;

    const SafetensorsFile& file() const { return *st_; }

private:
    std::unique_ptr<SafetensorsFile> st_;

    struct Pending {
        std::string name;
        bf16** dst;
        std::vector<int64_t> shape;
        size_t offset;
    };
    std::vector<Pending> pending_;
    size_t cursor_ = 0;

    static constexpr size_t kAlign = 256;

    void request(const std::string& name, bf16** dst, std::vector<int64_t> shape) {
        const TensorInfo& t = st_->info(name);
        if (t.dtype != "BF16") die(name + ": expected BF16, got " + t.dtype);
        if (t.shape != shape) {
            std::string got, want;
            for (auto d : t.shape) got += std::to_string(d) + ",";
            for (auto d : shape) want += std::to_string(d) + ",";
            die(name + ": shape mismatch, got [" + got + "] want [" + want + "]");
        }
        if (t.nbytes() != (size_t)t.numel() * sizeof(bf16)) die(name + ": size mismatch");
        cursor_ = (cursor_ + kAlign - 1) / kAlign * kAlign;
        pending_.push_back({name, dst, std::move(shape), cursor_});
        cursor_ += t.nbytes();
    }

    void upload_weights() {
        const int64_t H = cfg.hidden_size, I = cfg.intermediate_size, V = cfg.vocab_size;
        const int64_t Q = cfg.q_dim(), KV = cfg.kv_dim(), D = cfg.head_dim;

        // 1) plan the arena layout + validate every tensor
        request("model.embed_tokens.weight", &w.embed_tokens, {V, H});
        request("model.norm.weight", &w.final_norm, {H});
        if (!cfg.tie_word_embeddings) request("lm_head.weight", &w.lm_head, {V, H});

        w.layers.resize(cfg.num_layers);
        for (int l = 0; l < cfg.num_layers; ++l) {
            LayerWeights& L = w.layers[l];
            const std::string p = "model.layers." + std::to_string(l) + ".";
            request(p + "input_layernorm.weight",          &L.input_layernorm, {H});
            request(p + "self_attn.q_proj.weight",         &L.q_proj, {Q, H});
            request(p + "self_attn.k_proj.weight",         &L.k_proj, {KV, H});
            request(p + "self_attn.v_proj.weight",         &L.v_proj, {KV, H});
            request(p + "self_attn.o_proj.weight",         &L.o_proj, {H, Q});
            request(p + "self_attn.q_norm.weight",         &L.q_norm, {D});
            request(p + "self_attn.k_norm.weight",         &L.k_norm, {D});
            request(p + "post_attention_layernorm.weight", &L.post_attention_layernorm, {H});
            request(p + "mlp.gate_proj.weight",            &L.gate_proj, {I, H});
            request(p + "mlp.up_proj.weight",              &L.up_proj, {I, H});
            request(p + "mlp.down_proj.weight",            &L.down_proj, {H, I});
        }

        // warn about tensors in the file we don't use (lm_head when tied is expected)
        for (auto& [name, t] : st_->tensors()) {
            bool used = false;
            for (auto& p : pending_) if (p.name == name) { used = true; break; }
            if (!used && !(cfg.tie_word_embeddings && name == "lm_head.weight")) {
                fprintf(stderr, "warning: unused tensor %s\n", name.c_str());
            }
        }

        // 2) allocate one arena
        w.arena_bytes = cursor_;
        CUDA_CHECK(cudaMalloc(&w.arena, w.arena_bytes));

        // 3) copy host(mmap) -> pinned staging -> device, double-buffered
        constexpr size_t kChunk = 64ull << 20;  // 64 MB
        uint8_t* staging[2];
        cudaEvent_t done[2];
        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));
        for (int i = 0; i < 2; ++i) {
            CUDA_CHECK(cudaMallocHost(&staging[i], kChunk));
            CUDA_CHECK(cudaEventCreate(&done[i]));
            CUDA_CHECK(cudaEventRecord(done[i], stream));
        }
        int buf = 0;
        uint8_t* arena = (uint8_t*)w.arena;
        for (auto& p : pending_) {
            const TensorInfo& t = st_->info(p.name);
            const uint8_t* src = st_->data(t);
            for (size_t off = 0; off < t.nbytes(); off += kChunk) {
                size_t n = std::min(kChunk, t.nbytes() - off);
                CUDA_CHECK(cudaEventSynchronize(done[buf]));  // staging[buf] free again
                memcpy(staging[buf], src + off, n);
                CUDA_CHECK(cudaMemcpyAsync(arena + p.offset + off, staging[buf], n,
                                           cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaEventRecord(done[buf], stream));
                buf ^= 1;
            }
            *p.dst = (bf16*)(arena + p.offset);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int i = 0; i < 2; ++i) {
            CUDA_CHECK(cudaFreeHost(staging[i]));
            CUDA_CHECK(cudaEventDestroy(done[i]));
        }
        CUDA_CHECK(cudaStreamDestroy(stream));

        if (cfg.tie_word_embeddings) w.lm_head = w.embed_tokens;
    }
};


// ---------------------------------------------------------------------------
// Kernels (baseline: simple + correct, fp32 activations, bf16 weights/KV cache)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
// Every thread of the block must call these; result is broadcast to all threads.
__device__ float block_sum(float v) {
    __shared__ float sh[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    v = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.f;
    if (wid == 0) v = warp_sum(v);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    float r = sh[0];
    __syncthreads();
    return r;
}
__device__ float block_max(float v) {
    __shared__ float sh[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    v = warp_max(v);
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    v = (threadIdx.x < nw) ? sh[threadIdx.x] : -INFINITY;
    if (wid == 0) v = warp_max(v);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    float r = sh[0];
    __syncthreads();
    return r;
}

// x[i] = embed[token, i]
__global__ void embed_kernel(const bf16* __restrict__ emb, int token, float* __restrict__ x, int H) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < H) x[i] = __bfloat162float(emb[(size_t)token * H + i]);
}

// out = x * rsqrt(mean(x^2) + eps) * w        (one block)
__global__ void rmsnorm_kernel(const float* __restrict__ x, const bf16* __restrict__ w,
                               float* __restrict__ out, int n, float eps) {
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += x[i] * x[i];
    float r = rsqrtf(block_sum(ss) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = x[i] * r * __bfloat162float(w[i]);
}

// y[m] (+)= sum_k W[m,k] * x[k]     W: bf16 [M,K] row-major, one warp per row.
// Requires K % 256 == 0 (each lane loads 8 bf16 = 16B per iteration).
__global__ void gemv_kernel(const bf16* __restrict__ W, const float* __restrict__ x,
                            float* __restrict__ y, int M, int K, int accumulate) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= M) return;  // warp-uniform
    const bf16* wr = W + (size_t)row * K;
    float acc = 0.f;
    for (int k = lane * 8; k < K; k += 256) {
        uint4 raw = *reinterpret_cast<const uint4*>(wr + k);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float4 x0 = *reinterpret_cast<const float4*>(x + k);
        float4 x1 = *reinterpret_cast<const float4*>(x + k + 4);
        float2 a = __bfloat1622float2(w2[0]), b = __bfloat1622float2(w2[1]);
        float2 c = __bfloat1622float2(w2[2]), d = __bfloat1622float2(w2[3]);
        acc += a.x * x0.x + a.y * x0.y + b.x * x0.z + b.y * x0.w +
               c.x * x1.x + c.y * x1.y + d.x * x1.z + d.y * x1.w;
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = accumulate ? y[row] + acc : acc;
}

// Per-head RMSNorm on q/k (Qwen3 q_norm/k_norm), then RoPE (rotate_half form),
// k/v written to the KV cache at the current position.
// grid = NH + NKV + NKV blocks, block = D threads.
__global__ void qk_norm_rope_kernel(float* __restrict__ q, const float* __restrict__ k,
                                    const float* __restrict__ v,
                                    const bf16* __restrict__ q_norm, const bf16* __restrict__ k_norm,
                                    bf16* __restrict__ k_cache_pos, bf16* __restrict__ v_cache_pos,
                                    int pos, int NH, int NKV, int D, float eps, float theta) {
    __shared__ float s[256];
    int b = blockIdx.x, d = threadIdx.x;
    if (b >= NH + NKV) {  // v: plain copy into cache
        int h = b - NH - NKV;
        v_cache_pos[h * D + d] = __float2bfloat16(v[h * D + d]);
        return;
    }
    bool is_q = b < NH;
    int h = is_q ? b : b - NH;
    float val = is_q ? q[h * D + d] : k[h * D + d];
    float r = rsqrtf(block_sum(val * val) / D + eps);
    val = val * r * __bfloat162float(is_q ? q_norm[d] : k_norm[d]);
    s[d] = val;
    __syncthreads();

    int half = D / 2, i = d % half;
    float inv_freq = 1.f / powf(theta, (2.f * i) / D);
    float sn, cs;
    sincosf((float)pos * inv_freq, &sn, &cs);
    float out = d < half ? val * cs - s[d + half] * sn : val * cs + s[d - half] * sn;
    if (is_q) q[h * D + d] = out;
    else      k_cache_pos[h * D + d] = __float2bfloat16(out);
}

// Decode attention for one query token over T cached positions (GQA).
// grid = NH blocks, dynamic smem = T floats (scores).
__global__ void attention_kernel(const float* __restrict__ q, const bf16* __restrict__ k_cache,
                                 const bf16* __restrict__ v_cache, float* __restrict__ out,
                                 int T, int NH, int NKV, int D, float scale) {
    extern __shared__ float scores[];
    __shared__ float qs[256];
    int h = blockIdx.x, kvh = h / (NH / NKV), KVD = NKV * D;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int i = threadIdx.x; i < D; i += blockDim.x) qs[i] = q[h * D + i];
    __syncthreads();

    for (int t = warp; t < T; t += nw) {
        const bf16* kp = k_cache + (size_t)t * KVD + kvh * D;
        float dot = 0.f;
        for (int d = lane; d < D; d += 32) dot += qs[d] * __bfloat162float(kp[d]);
        dot = warp_sum(dot);
        if (lane == 0) scores[t] = dot * scale;
    }
    __syncthreads();

    float m = -INFINITY;
    for (int t = threadIdx.x; t < T; t += blockDim.x) m = fmaxf(m, scores[t]);
    m = block_max(m);
    float sum = 0.f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        float e = expf(scores[t] - m);
        scores[t] = e;
        sum += e;
    }
    float inv = 1.f / block_sum(sum);  // block_sum syncs -> scores visible

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.f;
        for (int t = 0; t < T; ++t)
            acc += scores[t] * __bfloat162float(v_cache[(size_t)t * KVD + kvh * D + d]);
        out[h * D + d] = acc * inv;
    }
}

// out = silu(gate) * up
__global__ void silu_mul_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = g[i] / (1.f + expf(-g[i])) * u[i];
}

// out[0] = argmax(x) (first index on ties, like torch.argmax). One block of 1024.
__global__ void argmax_kernel(const float* __restrict__ x, int n, int* __restrict__ out) {
    __shared__ float sv[1024];
    __shared__ int si[1024];
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (x[i] > bv) { bv = x[i]; bi = i; }
    sv[threadIdx.x] = bv;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            float ov = sv[threadIdx.x + s];
            int oi = si[threadIdx.x + s];
            if (ov > sv[threadIdx.x] || (ov == sv[threadIdx.x] && oi < si[threadIdx.x])) {
                sv[threadIdx.x] = ov;
                si[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = si[0];
}

// ---------------------------------------------------------------------------
// Inference engine: activations + KV cache + single-token forward
// ---------------------------------------------------------------------------
class QwenEngine {
public:
    QwenEngine(const QwenModel& model, int max_seq) : m_(model), c_(model.cfg), max_seq_(max_seq) {
        const int H = c_.hidden_size, I = c_.intermediate_size, Q = c_.q_dim(), KV = c_.kv_dim();
        if (c_.head_dim > 256 || c_.head_dim % 32) die("head_dim must be <= 256 and % 32 == 0");
        if (c_.num_heads % c_.num_kv_heads) die("num_heads must be divisible by num_kv_heads");
        if (H % 256 || Q % 256 || I % 256) die("gemv needs K % 256 == 0");
        if (max_seq_ > c_.max_position) die("max_seq > max_position_embeddings");

        size_t smem = (size_t)max_seq_ * sizeof(float);
        int smem_optin = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
        if (smem + 2048 > (size_t)smem_optin) die("max_seq too large for smem score buffer");
        CUDA_CHECK(cudaFuncSetAttribute(attention_kernel,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));

        auto alloc = [](float** p, size_t n) { CUDA_CHECK(cudaMalloc(p, n * sizeof(float))); };
        alloc(&x_, H); alloc(&xn_, H);
        alloc(&q_, Q); alloc(&k_, KV); alloc(&v_, KV); alloc(&att_, Q);
        alloc(&gate_, I); alloc(&up_, I); alloc(&act_, I);
        alloc(&logits_, c_.vocab_size);
        CUDA_CHECK(cudaMalloc(&next_, sizeof(int)));

        kv_layer_stride_ = (size_t)max_seq_ * KV;
        kv_bytes_ = (size_t)c_.num_layers * kv_layer_stride_ * sizeof(bf16);
        CUDA_CHECK(cudaMalloc(&k_cache_, kv_bytes_));
        CUDA_CHECK(cudaMalloc(&v_cache_, kv_bytes_));
    }
    ~QwenEngine() {
        for (float* p : {x_, xn_, q_, k_, v_, att_, gate_, up_, act_, logits_}) cudaFree(p);
        cudaFree(next_);
        cudaFree(k_cache_);
        cudaFree(v_cache_);
    }
    QwenEngine(const QwenEngine&) = delete;
    QwenEngine& operator=(const QwenEngine&) = delete;

    size_t kv_cache_bytes() const { return 2 * kv_bytes_; }
    int max_seq() const { return max_seq_; }
    const float* logits() const { return logits_; }

    // Run one token at position `pos`. If want_logits, computes logits + greedy argmax
    // into device `next_` (read with next_token()).
    void forward(int token, int pos, bool want_logits) {
        if (pos >= max_seq_) die("sequence exceeds max_seq");
        const int H = c_.hidden_size, I = c_.intermediate_size, Q = c_.q_dim(), KV = c_.kv_dim();
        const int NH = c_.num_heads, NKV = c_.num_kv_heads, D = c_.head_dim;
        const float eps = c_.rms_norm_eps, scale = 1.f / sqrtf((float)D);
        const int T = pos + 1;

        embed_kernel<<<(H + 255) / 256, 256>>>(m_.w.embed_tokens, token, x_, H);
        for (int l = 0; l < c_.num_layers; ++l) {
            const LayerWeights& L = m_.w.layers[l];
            bf16* kc = k_cache_ + l * kv_layer_stride_;
            bf16* vc = v_cache_ + l * kv_layer_stride_;

            // --- attention block ---
            rmsnorm_kernel<<<1, 256>>>(x_, L.input_layernorm, xn_, H, eps);
            gemv(L.q_proj, xn_, q_, Q, H, false);
            gemv(L.k_proj, xn_, k_, KV, H, false);
            gemv(L.v_proj, xn_, v_, KV, H, false);
            qk_norm_rope_kernel<<<NH + 2 * NKV, D>>>(q_, k_, v_, L.q_norm, L.k_norm,
                                                     kc + (size_t)pos * KV, vc + (size_t)pos * KV,
                                                     pos, NH, NKV, D, eps, c_.rope_theta);
            attention_kernel<<<NH, 256, T * sizeof(float)>>>(q_, kc, vc, att_, T, NH, NKV, D, scale);
            gemv(L.o_proj, att_, x_, H, Q, true);  // x += o_proj(att)

            // --- MLP block ---
            rmsnorm_kernel<<<1, 256>>>(x_, L.post_attention_layernorm, xn_, H, eps);
            gemv(L.gate_proj, xn_, gate_, I, H, false);
            gemv(L.up_proj, xn_, up_, I, H, false);
            silu_mul_kernel<<<(I + 255) / 256, 256>>>(gate_, up_, act_, I);
            gemv(L.down_proj, act_, x_, H, I, true);  // x += down_proj(act)
        }
        if (want_logits) {
            rmsnorm_kernel<<<1, 256>>>(x_, m_.w.final_norm, xn_, H, eps);
            gemv(m_.w.lm_head, xn_, logits_, c_.vocab_size, H, false);
            argmax_kernel<<<1, 1024>>>(logits_, c_.vocab_size, next_);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    int next_token() const {
        int t;
        CUDA_CHECK(cudaMemcpy(&t, next_, sizeof(int), cudaMemcpyDeviceToHost));  // syncs
        return t;
    }

private:
    const QwenModel& m_;
    const QwenConfig& c_;
    int max_seq_;
    float *x_, *xn_, *q_, *k_, *v_, *att_, *gate_, *up_, *act_, *logits_;
    int* next_;
    bf16 *k_cache_, *v_cache_;  // [layers][max_seq][kv_dim]
    size_t kv_layer_stride_, kv_bytes_;

    static void gemv(const bf16* W, const float* x, float* y, int M, int K, bool acc) {
        constexpr int kThreads = 256;  // 8 rows per block
        int blocks = (int)(((size_t)M * 32 + kThreads - 1) / kThreads);
        gemv_kernel<<<blocks, kThreads>>>(W, x, y, M, K, acc ? 1 : 0);
    }
};

// ---------------------------------------------------------------------------
// Sanity check: sum a device bf16 tensor vs. host mmap sum (--check-load)
// ---------------------------------------------------------------------------
__global__ void sum_bf16_kernel(const bf16* __restrict__ x, int64_t n, double* out) {
    double acc = 0.0;
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * blockDim.x)
        acc += (double)__bfloat162float(x[i]);
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffff, acc, o);
    __shared__ double warp_sums[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        acc = (lane < (int)(blockDim.x >> 5)) ? warp_sums[lane] : 0.0;
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffff, acc, o);
        if (lane == 0) atomicAdd(out, acc);
    }
}

static double device_sum(const bf16* x, int64_t n) {
    double* d_out;
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(double)));
    CUDA_CHECK(cudaMemset(d_out, 0, sizeof(double)));
    sum_bf16_kernel<<<256, 256>>>(x, n, d_out);
    CUDA_CHECK(cudaGetLastError());
    double h;
    CUDA_CHECK(cudaMemcpy(&h, d_out, sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_out));
    return h;
}

static double host_sum(const SafetensorsFile& f, const std::string& name) {
    const TensorInfo& t = f.info(name);
    const uint16_t* p = (const uint16_t*)f.data(t);
    double acc = 0.0;
    for (int64_t i = 0; i < t.numel(); ++i) {
        uint32_t bits = (uint32_t)p[i] << 16;
        float v;
        memcpy(&v, &bits, 4);
        acc += v;
    }
    return acc;
}

static bool check_load(const QwenModel& model) {
    const QwenConfig& c = model.cfg;
    std::string last = "model.layers." + std::to_string(c.num_layers - 1) + ".";
    std::vector<std::pair<std::string, const bf16*>> checks = {
        {"model.embed_tokens.weight", model.w.embed_tokens},
        {"model.norm.weight", model.w.final_norm},
        {"model.layers.0.self_attn.q_proj.weight", model.w.layers.front().q_proj},
        {"model.layers.0.self_attn.k_norm.weight", model.w.layers.front().k_norm},
        {last + "mlp.down_proj.weight", model.w.layers.back().down_proj},
    };
    bool ok = true;
    for (auto& [name, ptr] : checks) {
        int64_t n = model.file().info(name).numel();
        double hs = host_sum(model.file(), name);
        double ds = device_sum(ptr, n);
        bool match = std::fabs(hs - ds) <= 1e-6 * std::max(1.0, std::fabs(hs));
        ok &= match;
        fprintf(stderr, "  %-45s host=%+.6f dev=%+.6f %s\n", name.c_str(), hs, ds,
                match ? "OK" : "MISMATCH");
    }
    fprintf(stderr, ok ? "load check passed\n" : "load check FAILED\n");
    return ok;
}

// ---------------------------------------------------------------------------
// Model dir / generation config
// ---------------------------------------------------------------------------
static fs::path default_model_dir() {
    const char* hf_home = getenv("HF_HOME");
    const char* home = getenv("HOME");
    fs::path hub = hf_home ? fs::path(hf_home) / "hub"
                           : fs::path(home ? home : ".") / ".cache/huggingface/hub";
    fs::path snaps = hub / "models--Qwen--Qwen3-0.6B" / "snapshots";
    if (!fs::exists(snaps)) die("model not found in " + snaps.string() + " (pass --model)");
    fs::path best;
    fs::file_time_type best_t{};
    for (auto& e : fs::directory_iterator(snaps)) {
        if (!fs::exists(e.path() / "model.safetensors")) continue;
        auto t = fs::last_write_time(e.path());
        if (best.empty() || t > best_t) { best = e.path(); best_t = t; }
    }
    if (best.empty()) die("no snapshot with model.safetensors in " + snaps.string());
    return best;
}

// eos ids from generation_config.json (int or list), falling back to config.json
static std::vector<int> load_eos_ids(const fs::path& model_dir, const QwenConfig& c) {
    std::vector<int> ids;
    fs::path p = model_dir / "generation_config.json";
    if (fs::exists(p)) {
        Json j = parse_json_file(p);
        if (j.has("eos_token_id")) {
            const Json& e = j["eos_token_id"];
            if (e.type == Json::Array) for (auto& v : e.arr) ids.push_back((int)v.as_int());
            else ids.push_back((int)e.as_int());
        }
    }
    if (ids.empty()) ids.push_back(c.eos_token_id);
    return ids;
}

static void usage(const char* argv0) {
    fprintf(stderr,
            "usage: %s [options] TOKEN_ID...   (token ids also accepted on stdin)\n"
            "  --model DIR          model directory (default: HF cache Qwen3-0.6B)\n"
            "  --max-new N          max new tokens (default 128)\n"
            "  --max-seq N          KV cache capacity (default 4096)\n"
            "  --ignore-eos         don't stop at eos (benchmarking)\n"
            "  --dump-logits FILE   write fp32 logits of the first generated step\n"
            "  --check-load         verify uploaded weights against the file\n",
            argv0);
    std::exit(2);
}

// ---------------------------------------------------------------------------
// main: greedy generation, bs=1.
// stdout: "generated: <ids>" ; stats on stderr
// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    fs::path model_dir;
    int max_new = 128, max_seq = 4096;
    bool ignore_eos = false, do_check = false;
    std::string dump_logits;
    std::vector<int> prompt;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) usage(argv[0]); return argv[++i]; };
        if (a == "--model") model_dir = next();
        else if (a == "--max-new") max_new = std::stoi(next());
        else if (a == "--max-seq") max_seq = std::stoi(next());
        else if (a == "--ignore-eos") ignore_eos = true;
        else if (a == "--dump-logits") dump_logits = next();
        else if (a == "--check-load") do_check = true;
        else if (a == "-h" || a == "--help") usage(argv[0]);
        else if (!a.empty() && a[0] == '-') usage(argv[0]);
        else prompt.push_back(std::stoi(a));
    }
    if (prompt.empty()) {
        int t;
        while (scanf("%d", &t) == 1) prompt.push_back(t);
    }
    if (prompt.empty()) usage(argv[0]);
    if (model_dir.empty()) model_dir = default_model_dir();

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    fprintf(stderr, "device   : %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    fprintf(stderr, "model dir: %s\n", model_dir.c_str());

    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms_since = [&](auto t) { return std::chrono::duration<double, std::milli>(now() - t).count(); };

    auto t0 = now();
    QwenModel model(model_dir);
    CUDA_CHECK(cudaDeviceSynchronize());
    fprintf(stderr, "weights  : %.1f MB, loaded in %.0f ms\n", model.w.arena_bytes / 1e6, ms_since(t0));
    if (do_check && !check_load(model)) return 1;

    QwenEngine engine(model, max_seq);
    fprintf(stderr, "kv cache : %.1f MB (max_seq=%d)\n", engine.kv_cache_bytes() / 1e6, max_seq);
    if ((int)prompt.size() + max_new > max_seq) die("prompt + max_new exceeds --max-seq");
    std::vector<int> eos = load_eos_ids(model_dir, model.cfg);
    auto is_eos = [&](int t) { return std::find(eos.begin(), eos.end(), t) != eos.end(); };

    // warmup (also exercises every kernel once); KV at pos 0 is overwritten later
    engine.forward(prompt[0], 0, true);
    CUDA_CHECK(cudaDeviceSynchronize());

    // prefill: token by token through the decode path (baseline)
    t0 = now();
    for (size_t i = 0; i < prompt.size(); ++i)
        engine.forward(prompt[i], (int)i, i + 1 == prompt.size());
    int tok = engine.next_token();
    double prefill_ms = ms_since(t0);

    if (!dump_logits.empty()) {
        std::vector<float> h(model.cfg.vocab_size);
        CUDA_CHECK(cudaMemcpy(h.data(), engine.logits(), h.size() * sizeof(float),
                              cudaMemcpyDeviceToHost));
        FILE* f = fopen(dump_logits.c_str(), "wb");
        if (!f) die("cannot write " + dump_logits);
        fwrite(h.data(), sizeof(float), h.size(), f);
        fclose(f);
    }

    // decode
    std::vector<int> out{tok};
    t0 = now();
    int pos = (int)prompt.size();
    while ((int)out.size() < max_new && !(is_eos(tok) && !ignore_eos)) {
        engine.forward(tok, pos++, true);
        tok = engine.next_token();
        out.push_back(tok);
    }
    double decode_ms = ms_since(t0);
    int decode_steps = (int)out.size() - 1;

    printf("generated:");
    for (int t : out) printf(" %d", t);
    printf("\n");
    fprintf(stderr, "prefill  : %zu tokens in %.1f ms (%.1f tok/s)\n", prompt.size(), prefill_ms,
            prompt.size() / prefill_ms * 1e3);
    if (decode_steps > 0)
        fprintf(stderr, "decode   : %d tokens in %.1f ms (%.1f tok/s)\n", decode_steps, decode_ms,
                decode_steps / decode_ms * 1e3);
    return 0;
}
