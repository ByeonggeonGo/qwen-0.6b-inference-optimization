// optimized_qwen_inference.cu
// Qwen3-0.6B bs=1 greedy decoding, optimized version of basic_qwen_inference.cu.
// Same loader / same numerics (fp32 activations, bf16 weights + KV cache).
//
// Optimizations vs basic:
//  1) CUDA Graph   : the whole per-token step (~200 kernels) is captured once and replayed.
//                    pos / token / prompt live on the device (StepState), so one graph serves
//                    every step; host only syncs every kSyncEvery tokens to check EOS.
//  2) Fusion       : RMSNorm -> QKV GEMV (one fused [Q+2KV, H] matrix),
//                    RMSNorm -> gate/up GEMV -> SiLU*up,  RMSNorm -> lm_head -> argmax,
//                    residual add inside o_proj / down_proj.  12 -> 7 kernels per layer.
//  3) GEMV         : K is a template constant (fully unrolled), x staged in shared memory,
//                    all 16B weight loads issued before the FMAs, grid-stride over rows.
//  4) Attention    : flash-decoding. Sequence split into <= 32 chunks (more blocks),
//                    one block serves both q heads of a GQA group (K/V read once),
//                    each warp runs an online softmax in registers (no mid-kernel syncs),
//                    partial (max, sum, acc) merged by a small combine kernel.
//  5) PDL          : Programmatic Dependent Launch. Each kernel starts while the previous one
//                    drains and prefetches its weights before waiting on its inputs.
//
// Specialized for Qwen3-0.6B shapes (hidden 1024, q_dim 2048, inter 3072, head_dim 128, GQA 2).
//
// Build:
//   nvcc -O3 -std=c++17 -arch=sm_120 optimized_qwen_inference.cu -o build/optimized_qwen_inference
// Run:
//   ./build/optimized_qwen_inference [--max-new N] [--ignore-eos] TOKEN_ID...
//   uv run python ../compare_hf.py "prompt" --bin build/optimized_qwen_inference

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
// Compile-time shapes (Qwen3-0.6B) and launch constants
// ---------------------------------------------------------------------------
constexpr int kH = 1024;        // hidden_size
constexpr int kQ = 2048;        // num_heads * head_dim
constexpr int kI = 3072;        // intermediate_size
constexpr int kD = 128;         // head_dim
constexpr int kG = 2;           // q heads per kv head (GQA group)
constexpr int kThreads = 256;   // block size for GEMV / attention
constexpr int kWarps = kThreads / 32;
constexpr int kMaxSplits = 32;  // flash-decoding: max sequence splits per kv head
constexpr int kMinChunk = 32;   // flash-decoding: min positions per split
constexpr int kSyncEvery = 16;  // decode steps between host EOS checks

// Device-resident decode state: lets one captured graph serve every step.
struct StepState {
    int pos;                          // position being processed this step
    int token;                        // last generated token (input once prompt is consumed)
    int prompt_len;
    int _pad;
    unsigned long long argmax_key;    // packed (ordered logit, ~index) for atomicMax
};

// ---------------------------------------------------------------------------
// Reductions
// ---------------------------------------------------------------------------
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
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

// float -> uint32 whose unsigned order matches the float order
__device__ __forceinline__ uint32_t float_to_ordered(float f) {
    uint32_t b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Programmatic Dependent Launch (sm_90+). Every kernel is launched with the PDL attribute:
//  - pdl_trigger(): lets the next kernel in the stream start launching its blocks now
//  - pdl_wait()   : blocks until the previous kernel has fully completed (memory visible)
// Work that doesn't depend on the previous kernel (e.g. loading weights) goes before
// pdl_wait(), overlapping with the previous kernel's tail. Every block of every kernel must
// execute pdl_wait() so completion stays transitively ordered.
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

// Positions per attention split for sequence length T: spread T over <= kMaxSplits blocks,
// at least kMinChunk positions each (multiple of 32).
__device__ __forceinline__ int attn_chunk(int T) {
    int c = (T + kMaxSplits - 1) / kMaxSplits;
    return max(kMinChunk, (c + 31) / 32 * 32);
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------
// x = embed[token]; token comes from the prompt while pos < prompt_len, else last output.
__global__ void embed_kernel(const bf16* __restrict__ emb, const int* __restrict__ prompt,
                             StepState* st, float* __restrict__ x) {
    pdl_trigger();
    pdl_wait();
    int pos = st->pos;
    int tok = pos < st->prompt_len ? prompt[pos] : st->token;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kH) x[i] = __bfloat162float(emb[(size_t)tok * kH + i]);
    if (i == 0) st->argmax_key = 0ull;  // reset for this step's lm_head argmax
}

enum GemvMode { kStore = 0, kAccum = 1, kSiluGateUp = 2, kArgmax = 3 };

// A warp holds one bf16 row of length K in registers: lane owns 8 elements per 256.
template <int K>
__device__ __forceinline__ void load_row(const bf16* __restrict__ wr, uint4 (&w)[K / 256], int lane) {
#pragma unroll
    for (int i = 0; i < K / 256; ++i)
        w[i] = __ldg(reinterpret_cast<const uint4*>(wr + i * 256 + lane * 8));
}
// dot(row in registers, xs in shared), reduced across the warp.
template <int K>
__device__ __forceinline__ float dot_row(const uint4 (&w)[K / 256], const float* xs, int lane) {
    constexpr int N = K / 256;
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const float* xp = xs + i * 256 + lane * 8;
        float4 x0 = *reinterpret_cast<const float4*>(xp);
        float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w[i]);
        float2 a = __bfloat1622float2(w2[0]), b = __bfloat1622float2(w2[1]);
        float2 c = __bfloat1622float2(w2[2]), d = __bfloat1622float2(w2[3]);
        acc += a.x * x0.x + a.y * x0.y + b.x * x0.z + b.y * x0.w +
               c.x * x1.x + c.y * x1.y + d.x * x1.z + d.y * x1.w;
    }
    return warp_sum(acc);
}

// y = W @ f(x),  f(x) = NORM ? rmsnorm(x) * norm_w : x.   W: bf16 [rows, K] row-major.
//   kStore      : y[r]  = dot(W[r])
//   kAccum      : y[r] += dot(W[r])                   (residual add)
//   kSiluGateUp : y[r]  = silu(dot(W[r])) * dot(W[r+M])   (W = [gate; up], 2M rows)
//   kArgmax     : y[r]  = dot(W[r]) and atomicMax of (logit, -r) into st->argmax_key
template <int K, bool NORM, int MODE>
__global__ void __launch_bounds__(kThreads)
gemv_kernel(const bf16* __restrict__ W, const float* __restrict__ x,
            const bf16* __restrict__ norm_w, float eps, float* __restrict__ y, int M,
            StepState* st) {
    __shared__ __align__(16) float xs[K];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int stride = gridDim.x * kWarps;
    int row = blockIdx.x * kWarps + warp;

    // prefetch this warp's first row(s) of W before waiting on the previous kernel
    uint4 w[K / 256], u[K / 256];
    if (row < M) {
        load_row<K>(W + (size_t)row * K, w, lane);
        if constexpr (MODE == kSiluGateUp) load_row<K>(W + (size_t)(row + M) * K, u, lane);
    }
    pdl_trigger();
    pdl_wait();

    for (int i = threadIdx.x * 4; i < K; i += kThreads * 4)
        *reinterpret_cast<float4*>(xs + i) = *reinterpret_cast<const float4*>(x + i);
    if constexpr (NORM) {
        __syncthreads();
        float ss = 0.f;
        for (int i = threadIdx.x; i < K; i += kThreads) ss += xs[i] * xs[i];
        float r = rsqrtf(block_sum(ss) / K + eps);
        for (int i = threadIdx.x; i < K; i += kThreads) xs[i] *= r * __bfloat162float(norm_w[i]);
    }
    __syncthreads();

    float best = -INFINITY;
    int best_i = 0;
    for (bool first = true; row < M; row += stride, first = false) {
        if (!first) {
            load_row<K>(W + (size_t)row * K, w, lane);
            if constexpr (MODE == kSiluGateUp) load_row<K>(W + (size_t)(row + M) * K, u, lane);
        }
        float a = dot_row<K>(w, xs, lane);
        if constexpr (MODE == kSiluGateUp) {
            float b = dot_row<K>(u, xs, lane);
            if (lane == 0) y[row] = a / (1.f + expf(-a)) * b;
        } else if constexpr (MODE == kAccum) {
            if (lane == 0) y[row] += a;
        } else {
            if (lane == 0) y[row] = a;
        }
        if constexpr (MODE == kArgmax) {
            if (a > best) { best = a; best_i = row; }  // rows ascend -> first index on ties
        }
    }
    if constexpr (MODE == kArgmax) {
        if (lane == 0 && best > -INFINITY) {
            unsigned long long key = ((unsigned long long)float_to_ordered(best) << 32) |
                                     (0xFFFFFFFFu - (uint32_t)best_i);
            atomicMax(&st->argmax_key, key);
        }
    }
}

// Per-head RMSNorm (q_norm / k_norm) + RoPE; k, v written into the KV cache at pos.
// grid = NH + 2*NKV, block = kD.
__global__ void qk_norm_rope_kernel(float* __restrict__ q, const float* __restrict__ k,
                                    const float* __restrict__ v,
                                    const bf16* __restrict__ q_norm, const bf16* __restrict__ k_norm,
                                    bf16* __restrict__ k_cache, bf16* __restrict__ v_cache,
                                    const StepState* st, int NH, int NKV, float eps, float theta) {
    __shared__ float s[kD];
    pdl_trigger();
    pdl_wait();
    const int pos = st->pos, KVD = NKV * kD;
    const int b = blockIdx.x, d = threadIdx.x;
    if (b >= NH + NKV) {
        int h = b - NH - NKV;
        v_cache[(size_t)pos * KVD + h * kD + d] = __float2bfloat16(v[h * kD + d]);
        return;
    }
    const bool is_q = b < NH;
    const int h = is_q ? b : b - NH;
    float val = is_q ? q[h * kD + d] : k[h * kD + d];
    float r = rsqrtf(block_sum(val * val) / kD + eps);
    val = val * r * __bfloat162float(is_q ? q_norm[d] : k_norm[d]);
    s[d] = val;
    __syncthreads();

    constexpr int half = kD / 2;
    const int i = d % half;
    float inv_freq = 1.f / powf(theta, (2.f * i) / kD);
    float sn, cs;
    sincosf((float)pos * inv_freq, &sn, &cs);
    float out = d < half ? val * cs - s[d + half] * sn : val * cs + s[d - half] * sn;
    if (is_q) q[h * kD + d] = out;
    else      k_cache[(size_t)pos * KVD + h * kD + d] = __float2bfloat16(out);
}

// Flash-decoding, pass 1. grid = (NKV, n_splits), block = kThreads (8 warps).
// Block (kvh, s) handles positions [s*chunk, (s+1)*chunk) for the kG q heads sharing kv head kvh.
// Each warp walks its own positions with an online softmax kept in registers
// (lane owns 4 of the 128 dims, for both q heads); the 8 warps are merged once at the end.
// Output: unnormalized partials acc[h][s][d] and (max, sum)[h][s].
__global__ void __launch_bounds__(kThreads)
attn_split_kernel(const float* __restrict__ q, const bf16* __restrict__ k_cache,
                  const bf16* __restrict__ v_cache, const StepState* st,
                  float* __restrict__ part_acc, float* __restrict__ part_ml,
                  int NKV, int n_splits, float scale) {
    static_assert(kD == 128 && kThreads == kG * kD, "layout assumes head_dim 128, GQA 2, 256 threads");
    __shared__ __align__(16) float w_acc[kWarps][kG][kD];
    __shared__ float w_m[kWarps][kG], w_l[kWarps][kG];

    pdl_trigger();
    pdl_wait();
    const int kvh = blockIdx.x, split = blockIdx.y, KVD = NKV * kD;
    const int T = st->pos + 1, chunk = attn_chunk(T), t0 = split * chunk;
    if (t0 >= T) return;  // inactive split (combine kernel ignores it)
    const int t1 = min(t0 + chunk, T);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;

    // this lane's 4 dims of both q heads, pre-scaled by 1/sqrt(D)
    float4 qv[kG];
#pragma unroll
    for (int g = 0; g < kG; ++g) {
        qv[g] = *reinterpret_cast<const float4*>(q + (kvh * kG + g) * kD + lane * 4);
        qv[g].x *= scale; qv[g].y *= scale; qv[g].z *= scale; qv[g].w *= scale;
    }

    float m[kG], l[kG];
    float4 acc[kG];
#pragma unroll
    for (int g = 0; g < kG; ++g) { m[g] = -INFINITY; l[g] = 0.f; acc[g] = make_float4(0, 0, 0, 0); }

    const size_t off = (size_t)kvh * kD + lane * 4;
#pragma unroll 4
    for (int t = t0 + warp; t < t1; t += kWarps) {
        uint2 kr = *reinterpret_cast<const uint2*>(k_cache + (size_t)t * KVD + off);
        uint2 vr = *reinterpret_cast<const uint2*>(v_cache + (size_t)t * KVD + off);
        float2 k0 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&kr)[0]);
        float2 k1 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&kr)[1]);
        float2 v0 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&vr)[0]);
        float2 v1 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&vr)[1]);
#pragma unroll
        for (int g = 0; g < kG; ++g) {
            float s = warp_sum(qv[g].x * k0.x + qv[g].y * k0.y + qv[g].z * k1.x + qv[g].w * k1.y);
            float m_new = fmaxf(m[g], s);
            float corr = expf(m[g] - m_new), p = expf(s - m_new);
            l[g] = l[g] * corr + p;
            acc[g].x = acc[g].x * corr + p * v0.x;
            acc[g].y = acc[g].y * corr + p * v0.y;
            acc[g].z = acc[g].z * corr + p * v1.x;
            acc[g].w = acc[g].w * corr + p * v1.y;
            m[g] = m_new;
        }
    }

    // merge the 8 warps: thread -> (g, d)
#pragma unroll
    for (int g = 0; g < kG; ++g) {
        *reinterpret_cast<float4*>(&w_acc[warp][g][lane * 4]) = acc[g];
        if (lane == 0) { w_m[warp][g] = m[g]; w_l[warp][g] = l[g]; }
    }
    __syncthreads();
    const int g = threadIdx.x / kD, d = threadIdx.x % kD;
    float M = -INFINITY;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) M = fmaxf(M, w_m[w][g]);
    float a = 0.f, L = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        float c = expf(w_m[w][g] - M);  // warps without positions: exp(-inf) = 0
        a += c * w_acc[w][g][d];
        L += c * w_l[w][g];
    }
    const int idx = (kvh * kG + g) * n_splits + split;
    part_acc[(size_t)idx * kD + d] = a;
    if (d == 0) { part_ml[idx * 2] = M; part_ml[idx * 2 + 1] = L; }
}

// Flash-decoding, pass 2: merge splits. grid = NH, block = kD.
__global__ void attn_combine_kernel(const float* __restrict__ part_acc,
                                    const float* __restrict__ part_ml, const StepState* st,
                                    float* __restrict__ out, int n_splits) {
    pdl_trigger();
    pdl_wait();
    const int h = blockIdx.x, d = threadIdx.x;
    const int T = st->pos + 1, chunk = attn_chunk(T);
    const int n_act = (T + chunk - 1) / chunk;
    const float* ml = part_ml + (size_t)h * n_splits * 2;
    float M = -INFINITY;
#pragma unroll 8
    for (int s = 0; s < n_act; ++s) M = fmaxf(M, ml[s * 2]);
    float num = 0.f, den = 0.f;
#pragma unroll 8
    for (int s = 0; s < n_act; ++s) {
        float w = expf(ml[s * 2] - M);
        num += w * part_acc[((size_t)h * n_splits + s) * kD + d];
        den += w * ml[s * 2 + 1];
    }
    out[h * kD + d] = num / den;
}

// End of step: decode argmax -> next token, append to output, advance pos.
__global__ void finalize_kernel(StepState* st, int* __restrict__ out_tokens, int has_logits) {
    pdl_wait();
    if (has_logits) {
        int tok = (int)(0xFFFFFFFFu - (uint32_t)(st->argmax_key & 0xFFFFFFFFull));
        st->token = tok;
        int o = st->pos + 1 - st->prompt_len;
        if (o >= 0) out_tokens[o] = tok;
    }
    st->pos += 1;
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------
class QwenEngine {
public:
    QwenEngine(const QwenModel& model, int max_seq) : m_(model), c_(model.cfg), max_seq_(max_seq) {
        const int H = c_.hidden_size, Q = c_.q_dim(), KV = c_.kv_dim(), I = c_.intermediate_size;
        if (H != kH || Q != kQ || I != kI || c_.head_dim != kD || c_.num_heads / c_.num_kv_heads != kG ||
            c_.num_heads % c_.num_kv_heads)
            die("optimized kernels are specialized for Qwen3-0.6B shapes");
        if (max_seq_ > c_.max_position) die("max_seq > max_position_embeddings");
        // fused matrices rely on the loader placing q|k|v and gate|up back-to-back
        for (auto& L : m_.w.layers) {
            if (L.k_proj != L.q_proj + (size_t)Q * H || L.v_proj != L.k_proj + (size_t)KV * H)
                die("q/k/v weights are not contiguous");
            if (L.up_proj != L.gate_proj + (size_t)I * H) die("gate/up weights are not contiguous");
        }

        int sms = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
        max_gemv_blocks_ = sms * 3;  // leaves room for the next kernel's blocks to start early (PDL)
        n_splits_ = kMaxSplits;

        auto falloc = [](float** p, size_t n) { CUDA_CHECK(cudaMalloc(p, n * sizeof(float))); };
        falloc(&x_, H);
        falloc(&qkv_, Q + 2 * KV);
        falloc(&att_, Q);
        falloc(&act_, I);
        falloc(&logits_, c_.vocab_size);
        falloc(&part_acc_, (size_t)c_.num_heads * n_splits_ * kD);
        falloc(&part_ml_, (size_t)c_.num_heads * n_splits_ * 2);
        CUDA_CHECK(cudaMalloc(&prompt_, max_seq_ * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&out_, max_seq_ * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&st_, sizeof(StepState)));
        CUDA_CHECK(cudaMallocHost(&h_out_, max_seq_ * sizeof(int)));

        kv_layer_stride_ = (size_t)max_seq_ * KV;
        kv_bytes_ = (size_t)c_.num_layers * kv_layer_stride_ * sizeof(bf16);
        CUDA_CHECK(cudaMalloc(&k_cache_, kv_bytes_));
        CUDA_CHECK(cudaMalloc(&v_cache_, kv_bytes_));

        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
        prefill_graph_ = capture(false);
        decode_graph_ = capture(true);
    }
    ~QwenEngine() {
        cudaGraphExecDestroy(prefill_graph_);
        cudaGraphExecDestroy(decode_graph_);
        cudaStreamDestroy(stream_);
        for (float* p : {x_, qkv_, att_, act_, logits_, part_acc_, part_ml_}) cudaFree(p);
        cudaFree(prompt_);
        cudaFree(out_);
        cudaFree(st_);
        cudaFreeHost(h_out_);
        cudaFree(k_cache_);
        cudaFree(v_cache_);
    }
    QwenEngine(const QwenEngine&) = delete;
    QwenEngine& operator=(const QwenEngine&) = delete;

    size_t kv_cache_bytes() const { return 2 * kv_bytes_; }
    const float* logits() const { return logits_; }
    cudaStream_t stream() const { return stream_; }

    // Start a new sequence: upload prompt, pos = 0.
    void reset(const std::vector<int>& prompt) {
        if ((int)prompt.size() > max_seq_) die("prompt exceeds max_seq");
        prompt_len_ = (int)prompt.size();
        CUDA_CHECK(cudaMemcpyAsync(prompt_, prompt.data(), prompt.size() * sizeof(int),
                                   cudaMemcpyHostToDevice, stream_));
        StepState s{0, 0, prompt_len_, 0, 0ull};
        CUDA_CHECK(cudaMemcpyAsync(st_, &s, sizeof(s), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        steps_ = 0;
    }

    // Process prompt[0 .. len-2] (no logits needed), then the last prompt token -> first output.
    int prefill() {
        for (int i = 0; i + 1 < prompt_len_; ++i) launch(prefill_graph_);
        launch(decode_graph_);
        return fetch(0, 1)[0];
    }
    // Enqueue `n` decode steps (no host sync).
    void decode_async(int n) { for (int i = 0; i < n; ++i) launch(decode_graph_); }
    // Copy generated tokens [first, first+n) to host (syncs the stream).
    const int* fetch(int first, int n) {
        CUDA_CHECK(cudaMemcpyAsync(h_out_ + first, out_ + first, n * sizeof(int),
                                   cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        return h_out_ + first;
    }

private:
    const QwenModel& m_;
    const QwenConfig& c_;
    int max_seq_, n_splits_, max_gemv_blocks_;
    int prompt_len_ = 0, steps_ = 0;
    float *x_, *qkv_, *att_, *act_, *logits_, *part_acc_, *part_ml_;
    int *prompt_, *out_, *h_out_;
    StepState* st_;
    bf16 *k_cache_, *v_cache_;
    size_t kv_layer_stride_, kv_bytes_;
    cudaStream_t stream_;
    cudaGraphExec_t prefill_graph_, decode_graph_;
    bool use_pdl_ = getenv("QWEN_NO_PDL") == nullptr;  // QWEN_NO_PDL=1 for clean profiles

    void launch(cudaGraphExec_t g) {
        if (++steps_ > max_seq_) die("sequence exceeds max_seq");
        CUDA_CHECK(cudaGraphLaunch(g, stream_));
    }

    // Launch with the Programmatic Dependent Launch attribute (see pdl_wait()).
    template <typename... KArgs, typename... Args>
    void launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, Args... args) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = use_pdl_ ? 1 : 0;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.stream = stream_;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...));
    }

    template <int K, bool NORM, int MODE>
    void gemv(const bf16* W, const float* x, const bf16* norm_w, float* y, int M) {
        int blocks = std::min((M + kWarps - 1) / kWarps, max_gemv_blocks_);
        launch_pdl(gemv_kernel<K, NORM, MODE>, blocks, kThreads, W, x, norm_w, c_.rms_norm_eps, y,
                   M, st_);
    }

    // One full token step, enqueued on stream_ (only called during graph capture).
    void record_step(bool want_logits) {
        const int Q = c_.q_dim(), KV = c_.kv_dim(), I = c_.intermediate_size;
        const int NH = c_.num_heads, NKV = c_.num_kv_heads;
        const float scale = 1.f / sqrtf((float)kD);

        launch_pdl(embed_kernel, (kH + 255) / 256, 256, m_.w.embed_tokens, prompt_, st_, x_);
        for (int l = 0; l < c_.num_layers; ++l) {
            const LayerWeights& L = m_.w.layers[l];
            bf16* kc = k_cache_ + l * kv_layer_stride_;
            bf16* vc = v_cache_ + l * kv_layer_stride_;

            gemv<kH, true, kStore>(L.q_proj, x_, L.input_layernorm, qkv_, Q + 2 * KV);
            launch_pdl(qk_norm_rope_kernel, NH + 2 * NKV, kD, qkv_, qkv_ + Q, qkv_ + Q + KV,
                       L.q_norm, L.k_norm, kc, vc, st_, NH, NKV, c_.rms_norm_eps, c_.rope_theta);
            launch_pdl(attn_split_kernel, dim3(NKV, n_splits_), kThreads, qkv_, kc, vc, st_,
                       part_acc_, part_ml_, NKV, n_splits_, scale);
            launch_pdl(attn_combine_kernel, NH, kD, part_acc_, part_ml_, st_, att_, n_splits_);
            gemv<kQ, false, kAccum>(L.o_proj, att_, nullptr, x_, kH);
            gemv<kH, true, kSiluGateUp>(L.gate_proj, x_, L.post_attention_layernorm, act_, I);
            gemv<kI, false, kAccum>(L.down_proj, act_, nullptr, x_, kH);
        }
        if (want_logits)
            gemv<kH, true, kArgmax>(m_.w.lm_head, x_, m_.w.final_norm, logits_, c_.vocab_size);
        launch_pdl(finalize_kernel, 1, 1, st_, out_, want_logits ? 1 : 0);
    }

    cudaGraphExec_t capture(bool want_logits) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
        record_step(want_logits);
        CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
        CUDA_CHECK(cudaGraphDestroy(graph));
        return exec;
    }
};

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
            "  --dump-logits FILE   write fp32 logits of the first generated step\n",
            argv0);
    std::exit(2);
}

// ---------------------------------------------------------------------------
// main: greedy generation, bs=1.  stdout: "generated: <ids>" ; stats on stderr
// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    fs::path model_dir;
    int max_new = 128, max_seq = 4096;
    bool ignore_eos = false;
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
        else if (a == "-h" || a == "--help") usage(argv[0]);
        else if (!a.empty() && a[0] == '-') usage(argv[0]);
        else prompt.push_back(std::stoi(a));
    }
    if (prompt.empty()) {
        int t;
        while (scanf("%d", &t) == 1) prompt.push_back(t);
    }
    if (prompt.empty() || max_new < 1) usage(argv[0]);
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

    if ((int)prompt.size() + max_new > max_seq) die("prompt + max_new exceeds --max-seq");
    t0 = now();
    QwenEngine engine(model, max_seq);
    fprintf(stderr, "kv cache : %.1f MB (max_seq=%d), graphs captured in %.0f ms\n",
            engine.kv_cache_bytes() / 1e6, max_seq, ms_since(t0));
    std::vector<int> eos = load_eos_ids(model_dir, model.cfg);
    auto is_eos = [&](int t) { return std::find(eos.begin(), eos.end(), t) != eos.end(); };

    // warmup: run both graphs once, then start over
    engine.reset({prompt[0], prompt[0]});
    engine.prefill();
    engine.reset(prompt);

    // prefill (time to first token)
    t0 = now();
    int tok = engine.prefill();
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

    // decode: enqueue kSyncEvery graph launches, then sync once and check EOS.
    // Steps run after an EOS inside a chunk are discarded.
    std::vector<int> out{tok};
    bool done = is_eos(tok) && !ignore_eos;
    t0 = now();
    while (!done && (int)out.size() < max_new) {
        int first = (int)out.size();
        int n = std::min(kSyncEvery, max_new - first);
        engine.decode_async(n);
        const int* got = engine.fetch(first, n);
        for (int j = 0; j < n && !done; ++j) {
            out.push_back(got[j]);
            done = is_eos(got[j]) && !ignore_eos;
        }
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
