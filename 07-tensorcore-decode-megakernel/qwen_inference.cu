// qwen_inference.cu  (07: tensor-core decode megakernel, bs=1, M tokens per step)
//
// 07 changes (decode; the batched prefill is 06's):
//   every GEMM stage runs on tensor cores (mma.sync m16n8k16 bf16 -> fp32): weight rows are the m
//     dimension, the step's tokens the n dimension (n8 tiles), so one weight stream serves M tokens.
//   numerics: bf16 activations into the GEMMs (as HF). RMSNorm is split: the owner of a residual slice
//     publishes u = bf16(x * w) and a per-token partial sum of squares; the GEMM epilogue scales by
//     r = rsqrt(mean(x^2) + eps). The residual stream x stays fp32 in the smem of the SM that owns it.
//     A token's arithmetic does not depend on M (mma columns are independent), so the output is the
//     same for every drafting setting.
//   weights: TMA tensor maps (128B swizzle) load k-major tiles "this SM's rows x 64 k" -- the weights keep
//     their layout; any M fits the same smem.
//   activations: dense bf16 with a 0xFFFF "not yet written" sentinel instead of 8-byte LL words (4x less
//     data per element); one buffer per layer and step parity, reset by the writer one step later (the
//     step barrier orders the reset before the next use). A loader warp copies each GEMM input with TMA
//     bulk copies and re-polls only the stale 16-B units.
//   attention: tensor cores (keys = m, queries = n), one warp per 8 query rows over its whole window, so a
//     token's result does not depend on M; K/V tiles by TMA, the step's new keys built in smem.
//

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
// Compile-time shapes (Qwen3-0.6B) and megakernel constants
// ---------------------------------------------------------------------------
constexpr int kH = 1024;                  // hidden_size
constexpr int kQ = 2048;                  // num_heads * head_dim
constexpr int kKV = 1024;                 // num_kv_heads * head_dim
constexpr int kI = 3072;                  // intermediate_size
constexpr int kD = 128;                   // head_dim
constexpr int kNH = 16, kNKV = 8, kG = 2; // heads, kv heads, q heads per kv head
constexpr int kL = 28;                    // layers
constexpr int kQKV = kQ + 2 * kKV;        // fused q|k|v rows (4096)

// block = 12 warps: warp 0 producer (weights -> ring, TMA tensor maps), warps 1..8 consumers
// (tensor-core GEMMs, attention), warp 9 loader (activations -> B slots), warps 10..11 L2 toucher.
// 3 warps per SM sub-partition -> ptxas caps the kernel at 168 registers per thread.
constexpr int kCons = 8;
constexpr int kConsThreads = kCons * 32;          // 256
constexpr int kLoaderWarp = 1 + kCons;            // 9
constexpr int kTouchWarp0 = kLoaderWarp + 1;      // 10
constexpr int kTouchWarps = 2;
constexpr int kThreads = (kTouchWarp0 + kTouchWarps) * 32;  // 384

// 07: a step carries M <= kMaxM tokens (the tensor-core path handles any M; tokens are the n
// dimension of mma.m16n8k16, in n8 tiles).
constexpr int kMaxM = 32, kMaxNT = kMaxM / 8;
constexpr int kNSplit = 10;                  // attention: sequence splits per kv head (80 blocks)
constexpr int kSyncEvery = 16;               // decode steps per kernel launch / host EOS check
constexpr int kAttTile = 8;                  // tokens per warp iteration in decode attention
constexpr int kDescW = 4 + kMaxM;            // ints per step descriptor: pos, M, tok[kMaxM], n-gram, pad
constexpr int kSpecPad = kMaxM * kSyncEvery + 8;
constexpr int kMaxRowsX = 13;                // x rows owned per SM (1024 / #SMs, rounded up)
constexpr int kSSW = 96;                     // RMS partial sums: floats per token (>= #SMs)
constexpr int kNGramCap = 8;

// smem: [scratch 4 KB | reduction 6 KB | weight ring 4 x 13 KB | activation slots 3 x 12 KB]
constexpr int kSlots = 5, kSlotB = 13312;    // weight chunks (k-major tiles, <= 13 KB, 1024-aligned)
constexpr int kBSlots = 2, kBSlotB = 12288;  // B operand (activation) slots
constexpr int kSmemScr = 4096, kSmemRed = 6144;
constexpr int kOffRing = kSmemScr + kSmemRed;              // 10240
constexpr int kOffB = kOffRing + kSlots * kSlotB;          // 63488
constexpr int kSmemTotal = kOffB + kBSlots * kBSlotB;      // 100352 (<= 101376 opt-in on sm_120)
static_assert(kOffRing % 1024 == 0 && kSlotB % 1024 == 0, "128B-swizzled TMA tiles need 1024-B alignment");
// scratch map
constexpr int kOffBar = 0;       // mbarriers: full[kSlots] empty[kSlots] bfull, bempty, bland [kBSlots], attention tiles[3]
constexpr int kOffSt = 256;      // int[64]   step: pos, M, tok[kMaxM], n-gram, stop
constexpr int kOffRn = 512;      // float[2][kMaxM]   per-token RMSNorm scale (double-buffered)
constexpr int kOffMisc = 768;    // int[64]: phase, stop, loader step, attention count, sink, trace, dscr[8]
constexpr int kOffX = 1024;      // float[kMaxM][kMaxRowsX]  residual stream rows owned by this SM
constexpr int kOffZero = 3840;   // 128 B of zeros: fragment loads of padding rows / tokens read here
constexpr int kStNg = 2 + kMaxM, kStStop = 3 + kMaxM;
static_assert(kOffX + kMaxM * kMaxRowsX * 4 <= kSmemScr, "scratch map");
static_assert(kStStop < 64, "st[]");
enum { kMiscPhase = 0, kMiscStop = 1, kMiscLdStep = 2, kMiscLdAtt = 3, kMiscSink = 4, kMiscTrace = 5, kMiscProdK = 6, kMiscDscr = 8 };

// LL tags (06): attention partials stay LL words (tag << 32 | fp32)
enum { kTagQKV = 0, kTagPart = 1, kTagAtt = 2, kTagO = 3, kTagGU = 4, kTagDown = 5 };
__host__ __device__ __forceinline__ unsigned ll_tag(int pos, int l, int what) {
    return 1u + ((unsigned)pos * kL + (unsigned)l) * 8u + (unsigned)what;  // 0 = never written
}

struct LayerDev {
    const bf16 *qkv, *o, *gate, *up, *down;
    const bf16 *ln1, *ln2, *qn, *kn;
};
__constant__ LayerDev c_layers[kL];

using u64 = unsigned long long;
// TMA tensor maps of the weights, k-major tiles (see the producer)
struct alignas(64) TMaps {
    CUtensorMap qkv[2], o[2], gu[2], down[2], lm[3];  // [0] = floor rows per SM, [1] = ceil; lm: full, tail lo, tail hi
    CUtensorMap kc, vc;                               // KV cache: 16-position x 128-dim tiles
};
constexpr int kLmG = 96;  // lm_head rows per group (one chunk = 96 rows x 64 k = 12 KB)

// Activation buffers (07): dense bf16, "not yet written" = 0xFFFF (fp32 partial sums: 0xFFFFFFFF).
// One copy per layer and step parity; the producer of an element resets it one step later.
struct ActBufs {
    bf16 *u_qkv, *qkv, *att, *u_gu, *act, *u_lm;  // [kL][2][...] (u_lm: [2][...])
    float *ss_qkv, *ss_gu, *ss_lm;                // [kL][2][kMaxM * kSSW] (ss_lm: [2][...])
};
constexpr size_t kUW = (size_t)kH * kMaxM, kQKVW = (size_t)kQKV * kMaxM, kAttW = (size_t)kQ * kMaxM,
                 kActW = (size_t)kI * kMaxM, kSSWords = (size_t)kMaxM * kSSW;

struct Params {
    TMaps tm;
    const bf16* embed;
    const bf16* lm_head;
    const bf16* final_norm;
    ActBufs ab;
    u64* part;                        // attention partials (LL words): [token][kNH][kNSplit][kD + 2]
    float* logits;
    bf16 *kc, *vc;                    // [L][kvh][pos][D] (head-major)
    const float2* rope;               // [max_seq][kD/2] (cos, sin)
    const int* prompt;
    u64* keys;                        // [cap][kMaxM] packed argmax per (step, token slot)
    int* out;
    unsigned* step_cnt;               // per-step grid barrier counter
    int pin_rows;                     // lm_head rows [0, pin_rows) loaded with L2 evict_last
    size_t kv_layer_stride, kv_tok, kv_head;
    int prompt_len, pos0, n_steps, vocab;
    float eps, scale;
    int l2_tail, inflight_b, kv_touch;
    int touch_lead;                   // weight toucher: chunks ahead of the producer's issue pointer
    int b_direct;                     // activation slots up to this many bytes are polled with LDG only (no TMA)
    u64* trace;
    int trace_pos;
    int* seq;
    int* desc;
    int* last_pos;
    int spec_k, spec_nmin, spec_nmax, spec_policy, spec_nbig;
    int cap, stop_pos;
    int eos[4], n_eos;
    int* steps_done;
};
constexpr int kPartW = kD + 2;
constexpr int kPartStride = kNH * kNSplit * kPartW;

// ---------------------------------------------------------------------------
// PTX helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    asm volatile(
        "{\n .reg .pred p;\n"
        "MBW_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        " @!p bra MBW_%=;\n}" :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ bool mbar_try(uint64_t* b, uint32_t parity) {
    uint32_t ok;
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
                 : "=r"(ok) : "r"(smem_u32(b)), "r"(parity) : "memory");
    return ok != 0;
}
__device__ __forceinline__ void tma_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void tma_tile3(uint32_t dst, const CUtensorMap* tm, int c0, int c1, int c2, uint64_t* bar, uint64_t pol) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
                 " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                 :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(c2), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma_tile4(uint32_t dst, const CUtensorMap* tm, int c0, int c1, int c2, int c3, uint64_t* bar, uint64_t pol) {
    asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
                 " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                 :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma_tile5(uint32_t dst, const CUtensorMap* tm, int c0, int c1, int c2, int c3, int c4,
                                          uint64_t* bar, uint64_t pol) {
    asm volatile("cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
                 " [%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                 :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
__device__ __forceinline__ uint64_t policy_evict_first() {
    uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t policy_evict_last() {
    uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint2 ld_stream_u2(const void* p, uint64_t pol) {  // L2-only, evict_first
    uint2 v;
    asm volatile("ld.global.cg.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;" : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
    return v;
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
    return v;
}
// plain (schedulable) 16-B smem load; generic pointer from a smem byte offset base
__device__ __forceinline__ uint4 lds128p(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ void sts128(uint32_t a, uint4 v) {
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint4 ldg_cg128(const void* p) {  // L2 (coherence point), no L1
    uint4 v;
    asm volatile("ld.relaxed.gpu.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ unsigned short ldg_u16(const void* p) {
    unsigned short v; asm volatile("ld.relaxed.gpu.global.u16 %0, [%1];" : "=h"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ uint32_t ldg_u32(const void* p) {
    uint32_t v; asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void stg_u16(void* p, unsigned short v) {
    asm volatile("st.relaxed.gpu.global.u16 [%0], %1;" :: "l"(p), "h"(v) : "memory");
}
__device__ __forceinline__ void stg_u32(void* p, uint32_t v) {
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void stg_bf16(bf16* p, float v) { stg_u16(p, __bfloat16_as_ushort(__float2bfloat16_rn(v))); }
constexpr unsigned short kSent16 = 0xFFFFu;  // bf16 "not written" (a NaN payload __float2bfloat16_rn never produces)
constexpr uint32_t kSent32 = 0xFFFFFFFFu;
__device__ __forceinline__ bool has_sent(uint32_t w) { return (w & 0xFFFFu) == 0xFFFFu || (w >> 16) == 0xFFFFu; }
__device__ __forceinline__ bool has_sent4(uint4 v) { return has_sent(v.x) | has_sent(v.y) | has_sent(v.z) | has_sent(v.w); }
// k-major activation layout of a GEMM input (M tokens): 64-k segments, each [M][64] bf16, the 16-B
// unit u of token m stored at u ^ (m & 7) (conflict-free B-fragment loads from the smem copy)
__device__ __forceinline__ size_t kmaj(int k, int m, int M) {
    return (size_t)(k >> 6) * (M * 64) + m * 64 + ((((k >> 3) & 7) ^ (m & 7)) << 3) + (k & 7);
}
__device__ __forceinline__ void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// LL protocol (06), kept for the attention partials
__device__ __forceinline__ void st_ll(u64* p, float v, unsigned tag) {
    u64 w = ((u64)tag << 32) | __float_as_uint(v);
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(w) : "memory");
}
__device__ __forceinline__ u64 ld_ll_raw(const u64* p) {
    u64 w; asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(w) : "l"(p) : "memory"); return w;
}
template <int N, typename Addr>
__device__ __forceinline__ void ll_wait_all(u64 (&w)[N], Addr&& addr, unsigned tag) {
    for (;;) {
        bool stale = false;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const u64* a = addr(j);
            if (a && (unsigned)(w[j] >> 32) != tag) { stale = true; w[j] = ld_ll_raw(a); }
        }
        if (!stale) break;
    }
}
__device__ __forceinline__ float ll_val(u64 w) { return __uint_as_float((unsigned)w); }
// bf16 words (sentinel protocol): wait until none of the N 32-bit words (2 bf16 each) holds 0xFFFF;
// every round re-issues all stale loads at once (as ll_wait_all)
template <int N, typename Addr>
__device__ __forceinline__ void bf_wait_all(uint32_t (&w)[N], Addr&& addr) {
    for (;;) {
        bool stale = false;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const void* a = addr(j);
            if (a && has_sent(w[j])) { stale = true; w[j] = ldg_u32(a); }
        }
        if (!stale) break;
    }
}
__device__ __forceinline__ float2 bf2_to_f2(uint32_t w) {
    return __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&w));
}

__device__ __forceinline__ void red_release_add(unsigned* p, unsigned v) {
    asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {
    unsigned v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void cons_sync() { asm volatile("bar.sync 1, %0;" :: "n"(kConsThreads) : "memory"); }
__device__ __forceinline__ void cons_wait(const unsigned* c, unsigned target) {
    if (threadIdx.x == 32)
        while ((int)(ld_acquire(c) - target) < 0) __nanosleep(20);
    cons_sync();
}
__device__ __forceinline__ void cons_arrive(unsigned* c) {
    cons_sync();
    if (threadIdx.x == 32) red_release_add(c, 1u);
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ void warp_sum8(float (&v)[8]) {  // 05: 8 warp sums, each bit-identical to warp_sum
    const int lane = threadIdx.x & 31;
    const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
    float a[4], b[2], c;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float keep = b4 ? v[i + 4] : v[i], send = b4 ? v[i] : v[i + 4];
        a[i] = keep + __shfl_xor_sync(0xffffffff, send, 16);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float keep = b3 ? a[i + 2] : a[i], send = b3 ? a[i] : a[i + 2];
        b[i] = keep + __shfl_xor_sync(0xffffffff, send, 8);
    }
    {
        const float keep = b2 ? b[1] : b[0], send = b2 ? b[0] : b[1];
        c = keep + __shfl_xor_sync(0xffffffff, send, 4);
    }
    c += __shfl_xor_sync(0xffffffff, c, 2);
    c += __shfl_xor_sync(0xffffffff, c, 1);
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = __shfl_sync(0xffffffff, c, ((j & 4) << 2) | ((j & 2) << 2) | ((j & 1) << 2));
}
__device__ __forceinline__ uint32_t float_to_ordered(float f) {
    uint32_t b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ int key_to_token(u64 k) { return (int)(0xFFFFFFFFu - (uint32_t)(k & 0xFFFFFFFFull)); }
__device__ __forceinline__ u64 make_key(float v, int row) {
    return ((u64)float_to_ordered(v) << 32) | (0xFFFFFFFFu - (uint32_t)row);
}
// 8 products of one 16 B weight load (prefill lm_head)
__device__ __forceinline__ float dot8(uint4 wv, float4 x0, float4 x1) {
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float2 a = __bfloat1622float2(w2[0]), b = __bfloat1622float2(w2[1]);
    float2 c = __bfloat1622float2(w2[2]), d = __bfloat1622float2(w2[3]);
    return a.x * x0.x + a.y * x0.y + b.x * x0.z + b.y * x0.w +
           c.x * x1.x + c.y * x1.y + d.x * x1.z + d.y * x1.w;
}

// ---- timeline tracing (QWEN_TRACE=<step>) ----
constexpr int kTraceN = 1024;
__device__ __forceinline__ u64 gtime_sync() {
    extern __shared__ __align__(1024) uint8_t smem[];
    unsigned v = *reinterpret_cast<volatile unsigned*>(smem + kOffMisc + 4 * kMiscTrace);
    u64 t;
    asm volatile("{ .reg .u32 d; mov.u32 d, %1; mov.u64 %0, %%globaltimer; }" : "=l"(t) : "r"(v));
    return t;
}
// consumer events (thread 32): l*10 + {0 QKV in, 1 QKV done, 2 attn in, 3 attn done, 4 O in, 5 O done,
//   6 GU in, 7 GU done, 8 down in, 9 down done}, 280 LM in, 281 LM done. "in" = first B slot ready.
// 07 chunk timeline of layer kTraceLayer: 300 + {QKV 0..15 | O 16..19 | GU 20..35 | down 36..41} = A chunk
// ready (warp 0 of the consumers), 342 + {QKV, O, GU, down} first B slot ready, 346 + stage loop done;
// 400 + i = producer issue time of the layer's i-th chunk (same order).
constexpr int kTraceLayer = 10;
#define TR(e) do { if (trs && threadIdx.x == 32) trs[(e)] = gtime_sync(); } while (0)

// ---------------------------------------------------------------------------
// Work partition: each stage's rows are split into one contiguous range per SM (06). 07: o_proj and
// down_proj use the same ranges in every layer (rot 0), so each SM owns a fixed slice of the
// residual stream x for the whole step and keeps it in smem.
// ---------------------------------------------------------------------------
enum { kStQKV = 0, kStO = 1, kStGU = 2, kStDown = 3 };
// attention split length for T positions: ceil(T / 10) rounded up to whole 16-key tiles (07)
__device__ __forceinline__ int att_cl(int T) { return (((T + kNSplit - 1) / kNSplit) + 15) & ~15; }
__device__ __forceinline__ void unit_range(int units, int rot, int& r0, int& r1) {
    const unsigned G = gridDim.x, u = (blockIdx.x + rot) % G;
    r0 = (int)(u * (unsigned)units / G);
    r1 = (int)((u + 1) * (unsigned)units / G);
}
__device__ __forceinline__ int stage_rot(int stage, int l) {
    return (stage == kStO || stage == kStDown) ? 0 : (stage * 23 + l * 11) % gridDim.x;
}
__device__ __forceinline__ int rows_lo(int units) { return units / (int)gridDim.x; }

// ---------------------------------------------------------------------------
// Weight schedule (07): every GEMM streams k-major tiles "this SM's rows x 64 k" (one 128-byte line
// per row and 64-k segment), loaded by TMA tensor maps with the 128B swizzle (16-B unit u of smem
// line L at u ^ (L % 8): conflict-free fragment loads). The weights stay in their row-major layout;
// the tensor maps view W[rows][K] as {64, rows, K/64(, layer)}.
//   QKV  : 16 chunks of R x 64 k          (R = 48..49 rows, 6.1 KB)
//   o    : 4 chunks of 8 segments x R      (R = 12..13, 13 KB)       smem [seg][row]
//   gate/up: 16 chunks of 2 x R x 64 k     (R = 36..37, 9.3 KB)     smem [gate|up][row]
//   down : 6 chunks of 8 segments x R      (13 KB)
//   lm_head: groups of kLmG rows, 16 chunks of 96 x 64 k (12 KB) per group
// visit(map, nd, c0..c4, bytes, pinned)
// ---------------------------------------------------------------------------
constexpr int kNSegQKV = kH / 64, kNSegO = kQ / 64, kNSegGU = kH / 64, kNSegDown = kI / 64, kNSegLM = kH / 64;
constexpr int kNKO = 8, kNKDown = 8, kNKQKV = 2;  // segments per o / down / QKV chunk
template <typename Visit, typename OnLayer>
__device__ __forceinline__ void walk_schedule(const Params& p, Visit&& visit, OnLayer&& on_layer) {
    for (int step = 0; step < p.n_steps; ++step) {
        const int pos = p.pos0 + step;
        for (int l = 0; l < kL; ++l) {
            on_layer(l, pos);
            int r0, r1;
            unit_range(kQKV, stage_rot(kStQKV, l), r0, r1);
            {
                const CUtensorMap* tm = &p.tm.qkv[r1 - r0 == rows_lo(kQKV) ? 0 : 1];
                for (int s = 0; s < kNSegQKV; s += kNKQKV) visit(tm, 4, 0, r0, s, l, 0, (uint32_t)(r1 - r0) * 128 * kNKQKV, false);
            }
            unit_range(kH, stage_rot(kStO, l), r0, r1);
            {
                const CUtensorMap* tm = &p.tm.o[r1 - r0 == rows_lo(kH) ? 0 : 1];
                for (int c = 0; c < kNSegO / kNKO; ++c) visit(tm, 4, 0, r0, c * kNKO, l, 0, (uint32_t)(r1 - r0) * 128 * kNKO, false);
            }
            unit_range(kI, stage_rot(kStGU, l), r0, r1);
            {
                const CUtensorMap* tm = &p.tm.gu[r1 - r0 == rows_lo(kI) ? 0 : 1];
                for (int s = 0; s < kNSegGU; ++s) visit(tm, 5, 0, r0, s, 0, l, (uint32_t)(r1 - r0) * 256, false);
            }
            unit_range(kH, stage_rot(kStDown, l), r0, r1);
            {
                const CUtensorMap* tm = &p.tm.down[r1 - r0 == rows_lo(kH) ? 0 : 1];
                for (int c = 0; c < kNSegDown / kNKDown; ++c)
                    visit(tm, 4, 0, r0, c * kNKDown, l, 0, (uint32_t)(r1 - r0) * 128 * kNKDown, false);
            }
        }
        on_layer(kL, pos);
        if (pos >= p.prompt_len - 1) {
            int r0, r1;
            unit_range(p.vocab, 0, r0, r1);
            const int R = r1 - r0;
            for (int q0 = 0; q0 < R; q0 += kLmG) {
                const int G = min(kLmG, R - q0);
                const CUtensorMap* tm = G == kLmG ? &p.tm.lm[0] : &p.tm.lm[R == rows_lo(p.vocab) ? 1 : 2];
                for (int s = 0; s < kNSegLM; ++s) visit(tm, 3, 0, r0 + q0, s, 0, 0, (uint32_t)G * 128, r0 + q0 < p.pin_rows);
            }
        }
    }
}

// Producer (warp 0, lane 0): TMA every weight chunk into the ring. Waits only for free slots and the
// in-flight cap (07: in bytes, p.inflight_b; chunks are 6-13 KB), never for activations.
__device__ void producer(const Params& p, uint8_t* smem) {
    uint64_t* full = reinterpret_cast<uint64_t*>(smem + kOffBar);
    uint64_t* empty = full + kSlots;
    const volatile int* stop = reinterpret_cast<volatile int*>(smem + kOffMisc + 4 * kMiscStop);
    volatile int* prod_k = reinterpret_cast<volatile int*>(smem + kOffMisc + 4 * kMiscProdK);
    const uint64_t pf = policy_evict_first(), pl = policy_evict_last();
    const uint32_t ring = smem_u32(smem + kOffRing);
    int k = 0, oldest = 0, trn = 0;
    uint32_t inflight = 0, sz[kSlots];
    u64* trp = nullptr;
    walk_schedule(p, [&](const CUtensorMap* tm, int nd, int c0, int c1, int c2, int c3, int c4, uint32_t bytes, bool pin) {
        if (*stop) return;
        const int s = k % kSlots;
        if (k >= kSlots) {
            while (!mbar_try(&empty[s], ((k / kSlots) - 1) & 1))
                if (*stop) return;
            while (oldest <= k - kSlots) { inflight -= sz[oldest % kSlots]; ++oldest; }  // landed (consumed)
        }
        // in-flight cap: a deep DRAM queue delays the L2 hits on the critical path (02)
        while (oldest < k && inflight + bytes > (uint32_t)p.inflight_b) {
            mbar_wait(&full[oldest % kSlots], (oldest / kSlots) & 1);
            if (trp && oldest >= k - trn && oldest - (k - trn) < 56) trp[56 + oldest - (k - trn)] = gtime_sync();  // landing
            inflight -= sz[oldest % kSlots];
            ++oldest;
        }
        mbar_expect_tx(&full[s], bytes);
        const uint32_t dst = ring + s * kSlotB;
        const uint64_t pol = pin ? pl : pf;
        if (nd == 3) tma_tile3(dst, tm, c0, c1, c2, &full[s], pol);
        else if (nd == 4) tma_tile4(dst, tm, c0, c1, c2, c3, &full[s], pol);
        else tma_tile5(dst, tm, c0, c1, c2, c3, c4, &full[s], pol);
        sz[s] = bytes;
        inflight += bytes;
        *prod_k = k + 1;  // -> weight toucher (runs a fixed number of chunks ahead of this pointer)
        if (trp && trn < 56) trp[trn++] = gtime_sync();  // 07 trace: issue time of the traced layer's chunks
        ++k;
    }, [&](int l, int pos) {
        trp = (p.trace && pos == p.trace_pos && l == kTraceLayer) ? p.trace + (size_t)blockIdx.x * kTraceN + 400 : nullptr;
        trn = 0;
    });
    for (int kk = max(0, oldest); kk < k; ++kk) mbar_wait(&full[kk % kSlots], (kk / kSlots) & 1);
}

// ---------------------------------------------------------------------------
// L2 toucher (warps 10-11, 02/06): while the consumers wait on a dependency, read the parts of the
// next stages that do not fit in the ring into L2 (k-major chunks: the tail is the later 64-k
// segments of every row), and the next layer's KV rows. Real loads, consumed right away (02).
// ---------------------------------------------------------------------------
constexpr int kTouchB = 32;
// rows [r0, r1) of W (row stride rs bytes), byte range [lo, hi) of every row; one 4 B load per 32 B sector
__device__ __forceinline__ void touch_rows(unsigned& acc, const bf16* W, size_t rs, int r0, int r1, int lo, int hi,
                                           int tw, int lane) {
    // lane walks (row, sector) with counters (no division: the toucher shares issue slots with consumers)
    const char* c = reinterpret_cast<const char*>(W) + lo;
    const int spr = (hi - lo) / 32;  // sectors per row
    if (spr <= 0) return;
    int row = r0 + tw, sec = lane;
    while (sec >= spr) { sec -= spr; row += kTouchWarps; }
    while (row < r1) {
        unsigned v[kTouchB];
#pragma unroll
        for (int u = 0; u < kTouchB; ++u) {
            v[u] = row < r1 ? __ldcg(reinterpret_cast<const unsigned*>(c + (size_t)row * rs + sec * 32)) : 0u;
            sec += 32;
            while (sec >= spr) { sec -= spr; row += kTouchWarps; }
        }
#pragma unroll
        for (int u = 0; u < kTouchB; ++u) acc ^= v[u];
    }
}
// 07 weight toucher (warp 10): walks the producer's chunk schedule p.touch_lead chunks ahead of the
// producer's issue pointer and reads every chunk into L2 (one 4-B load with a 256-B L2 fetch per 256 B
// of each row segment), so the producer's TMA loads -- one chunk in flight -- hit L2. The ring alone
// (5 chunks) cannot run far enough ahead to keep DRAM busy across the stages' dependency waits.
__device__ __forceinline__ unsigned ld_l2_256(const void* p) {
    unsigned v; asm volatile("ld.global.cg.L2::256B.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
}
__device__ void weight_toucher(const Params& p, uint8_t* smem) {
    const volatile int* stop = reinterpret_cast<volatile int*>(smem + kOffMisc + 4 * kMiscStop);
    const volatile int* prod_k = reinterpret_cast<volatile int*>(smem + kOffMisc + 4 * kMiscProdK);
    volatile unsigned* sink = reinterpret_cast<volatile unsigned*>(smem + kOffMisc + 4 * kMiscSink);
    const int lane = threadIdx.x & 31;
    unsigned acc = 0;
    int k = 0;
    bool quit = false;
    constexpr int kTPipe = 1;
    unsigned pv[kTPipe][4] = {};
    // map a chunk's tensor-map coordinates back to rows x byte ranges of the weight matrices
    walk_schedule(p, [&](const CUtensorMap* tm, int nd, int c0, int c1, int c2, int c3, int c4, uint32_t bytes, bool) {
        if (quit) return;
        if (k >= p.touch_lead) {
            int pk;
            while ((pk = *prod_k) + p.touch_lead <= k) {
                if (*stop) { quit = true; return; }
                __nanosleep(100);
            }
        }
        ++k;
        // (base, row stride, rows, bytes per row segment, segment byte offset) of the chunk
        const bf16* base;
        size_t rs;
        int rows = (int)(bytes / 128), segb, sego = c2 * 128;
        const CUtensorMap* t = tm;
        int nmat = 1;
        if (t == &p.tm.qkv[0] || t == &p.tm.qkv[1]) { base = c_layers[c3].qkv; rs = kH * 2; segb = 128 * kNKQKV; rows /= kNKQKV; }
        else if (t == &p.tm.o[0] || t == &p.tm.o[1]) { base = c_layers[c3].o; rs = kQ * 2; segb = 128 * kNKO; rows /= kNKO; }
        else if (t == &p.tm.gu[0] || t == &p.tm.gu[1]) { base = c_layers[c4].gate; rs = kH * 2; segb = 128; rows /= 2; nmat = 2; }
        else if (t == &p.tm.down[0] || t == &p.tm.down[1]) { base = c_layers[c3].down; rs = kI * 2; segb = 128 * kNKDown; rows /= kNKDown; }
        else { base = p.lm_head; rs = kH * 2; segb = 128; }
        (void)t;
        const int per = (segb + 255) / 256;  // loads per row segment
        const int n = rows * per * nmat;
        // loads of the last kTPipe chunks stay in flight; the oldest chunk's are consumed (02: a touch
        // only lands in L2 if its value is used)
        const int slot = k % kTPipe;
        acc ^= pv[slot][0] ^ pv[slot][1] ^ pv[slot][2] ^ pv[slot][3];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = lane + 32 * u;
            unsigned v = 0u;
            if (i < n) {
                const int mt = i / (rows * per), rr = (i / per) % rows, sg = i % per;
                const bf16* b = mt ? base + (size_t)kI * kH : base;  // up = gate + kI rows
                v = ld_l2_256(reinterpret_cast<const char*>(b) + (size_t)(c1 + rr) * rs + sego + sg * 256);
            }
            pv[slot][u] = v;
        }
        if (kTPipe == 1) { acc ^= pv[0][0] ^ pv[0][1] ^ pv[0][2] ^ pv[0][3]; pv[0][0] = pv[0][1] = pv[0][2] = pv[0][3] = 0u; }
        *sink = acc;  // consume (kTPipe == 1: right away -- a deeper toucher queue delays the critical path)
    }, [](int, int) {});
#pragma unroll
    for (int i = 0; i < kTPipe; ++i) acc ^= pv[i][0] ^ pv[i][1] ^ pv[i][2] ^ pv[i][3];
    *sink = acc;
}
// KV rows of the next layer's attention (warp 11, as 02/06): after this block's gate/up stage
__device__ void kv_toucher(const Params& p, uint8_t* smem) {
    const volatile int* cons_phase = reinterpret_cast<volatile int*>(smem + kOffMisc + 4 * kMiscPhase);
    const volatile int* stop = reinterpret_cast<volatile int*>(smem + kOffMisc + 4 * kMiscStop);
    volatile unsigned* sink = reinterpret_cast<volatile unsigned*>(smem + kOffMisc + 4 * kMiscSink);
    const volatile int* st = reinterpret_cast<volatile int*>(smem + kOffSt);
    const int lane = threadIdx.x & 31;
    unsigned acc = 0;
    int ph = 0;
    for (int step = 0; step < p.n_steps; ++step) {
        for (int l = 0; l < kL; ++l) {
            ph += 2;  // phases: QKV done (2l+1), gate/up done (2l+2)
            int cur = 0;
            if (lane == 0)
                while ((cur = *cons_phase) < ph) {
                    if (*stop) { cur = -1; break; }
                    __nanosleep(64);
                }
            cur = __shfl_sync(0xffffffff, cur, 0);
            if (cur < 0) return;
            if (cur != ph) continue;  // too late
            const int nl = l + 1 < kL ? l + 1 : (step + 1 < p.n_steps ? 0 : -1);
            if (nl < 0 || !p.kv_touch || blockIdx.x >= kNKV * kNSplit) continue;
            const int npos = st[0] + (nl == 0 ? 1 : 0);
            const int kvh = blockIdx.x % kNKV, split = blockIdx.x / kNKV;
            const int T = npos + 1, cl = att_cl(T), t0 = split * cl;
            const int t1 = min(t0 + cl, npos);
            const char* kc = reinterpret_cast<const char*>(p.kc + nl * p.kv_layer_stride + kvh * p.kv_head);
            const char* vc = reinterpret_cast<const char*>(p.vc + nl * p.kv_layer_stride + kvh * p.kv_head);
            // one 256-B row = one load with a 256-B L2 fetch; lane -> row t0 + lane (+32)
            for (int tb = t0; tb < t1; tb += 64) {
                unsigned v[4];
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int tt = tb + lane + 32 * u;
                    const bool ok = tt < t1;
                    v[2 * u] = ok ? ld_l2_256(kc + (size_t)tt * p.kv_tok * 2) : 0u;
                    v[2 * u + 1] = ok ? ld_l2_256(vc + (size_t)tt * p.kv_tok * 2) : 0u;
                }
                acc ^= v[0] ^ v[1] ^ v[2] ^ v[3];
            }
            *sink = acc;
        }
    }
}

// ---------------------------------------------------------------------------
// Activation buffers: per (layer, step parity) addresses
// ---------------------------------------------------------------------------
struct LayerBufs {
    bf16 *u_qkv, *qkv, *att, *u_gu, *act;
    float *ss_qkv, *ss_gu;
};
__device__ __forceinline__ LayerBufs layer_bufs(const ActBufs& a, int l, int par) {
    const size_t i = (size_t)l * 2 + par;
    return {a.u_qkv + i * kUW, a.qkv + i * kQKVW, a.att + i * kAttW, a.u_gu + i * kUW, a.act + i * kActW,
            a.ss_qkv + i * kSSWords, a.ss_gu + i * kSSWords};
}
// B segments per activation slot for M tokens (the stage's input is loaded in ceil(nseg / q) slots)
__host__ __device__ __forceinline__ int bslot_q(int M, int nseg) {
    const int q = kBSlotB / (M * 128);
    return q < 1 ? 1 : (q > nseg ? nseg : q);
}

// ---------------------------------------------------------------------------
// Loader (warp 9): the B operand of every GEMM stage. For each slot: one TMA bulk copy of
// q segments x M tokens x 128 B (the k-major buffer is contiguous for M tokens), then the warp scans
// the copy for the 0xFFFF sentinel and re-polls the stale 16-B units from L2 until they are written
// (data that arrived early is never fetched twice). For the normed stages (QKV, gate/up, lm_head) it
// also computes the per-token RMS scale r[m] = rsqrt(sum of the #SMs partial sums / 1024 + eps)
// (fixed order) into rn[] before releasing the stage's last slot.
// ---------------------------------------------------------------------------
__device__ void load_rnorm(const float* ss, int M, float eps, float* rn) {
    // lane i holds the partial sums i, i + 32, i + 64 of a token (G <= 96); all loads of 4 tokens are in
    // flight before any check; the sum is (a + b) + c per lane, then the fixed warp butterfly
    const int lane = threadIdx.x & 31, G = gridDim.x;
    constexpr int TB = 4;
    for (int m0 = 0; m0 < M; m0 += TB) {
        uint32_t w[TB * 3];
        auto addr = [&](int j) -> const void* {
            const int m = m0 + j / 3, i = lane + 32 * (j % 3);
            return (m < M && i < G) ? (const void*)(ss + (size_t)m * kSSW + i) : nullptr;
        };
#pragma unroll
        for (int j = 0; j < TB * 3; ++j) w[j] = addr(j) ? ldg_u32(addr(j)) : 0u;
        for (;;) {
            bool stale = false;
#pragma unroll
            for (int j = 0; j < TB * 3; ++j)
                if (addr(j) && w[j] == kSent32) { stale = true; w[j] = ldg_u32(addr(j)); }
            if (!__any_sync(0xffffffff, stale)) break;
        }
#pragma unroll
        for (int jm = 0; jm < TB; ++jm) {
            float a = __uint_as_float(w[jm * 3]) + __uint_as_float(w[jm * 3 + 1]);
            a += __uint_as_float(w[jm * 3 + 2]);
            a = warp_sum(a);
            if (lane == 0 && m0 + jm < M) rn[m0 + jm] = rsqrtf(a / kH + eps);
        }
    }
    __syncwarp();
}
// ss != nullptr (last slot of a normed stage): the M x #SMs partial sums are polled in the same rounds
// (one L2 round trip after the producers' epilogues instead of two), then r[m] is formed in a fixed order.
__device__ __noinline__ void scan_repair(uint32_t slot, const uint8_t* src, int bytes, const float* ss, int M, float eps,
                                         float* rn, bool direct) {
    // every stale 16-B unit of the slot (<= 24 per lane) is re-polled in the same rounds
    const int lane = threadIdx.x & 31, n = bytes / 16, G = gridDim.x;
    constexpr int UPL = kBSlotB / 16 / 32;  // units per lane
    uint4 v[UPL];
    uint32_t st = 0;  // stale mask
#pragma unroll
    for (int i = 0; i < UPL; ++i) {
        const int u = i * 32 + lane;
        if (u < n) {
            if (direct) st |= 1u << i;  // no TMA copy: poll every unit from L2 right away
            else { v[i] = lds128(slot + u * 16); if (has_sent4(v[i])) st |= 1u << i; }
        }
    }
    while (__any_sync(0xffffffff, st != 0)) {
#pragma unroll
        for (int i = 0; i < UPL; ++i)
            if (st & (1u << i)) v[i] = ldg_cg128(src + (size_t)(i * 32 + lane) * 16);
#pragma unroll
        for (int i = 0; i < UPL; ++i)
            if (st & (1u << i)) {
                if (!has_sent4(v[i])) { sts128(slot + (i * 32 + lane) * 16, v[i]); st &= ~(1u << i); }
            }
    }
    if (ss) {
        // lane holds partials lane, lane + 32, lane + 64 of each token; sum (a + b) + c, then the warp butterfly
        constexpr int TB = 32;
        for (int m0 = 0; m0 < M; m0 += TB) {
            uint32_t w[TB * 3];
            auto addr = [&](int j) -> const void* {
                const int m = m0 + j / 3, i = lane + 32 * (j % 3);
                return (m < M && i < G) ? (const void*)(ss + (size_t)m * kSSW + i) : nullptr;
            };
#pragma unroll
            for (int j = 0; j < TB * 3; ++j) w[j] = addr(j) ? ldg_u32(addr(j)) : 0u;
            for (;;) {
                bool stale = false;
#pragma unroll
                for (int j = 0; j < TB * 3; ++j)
                    if (addr(j) && w[j] == kSent32) { stale = true; w[j] = ldg_u32(addr(j)); }
                if (!__any_sync(0xffffffff, stale)) break;
            }
#pragma unroll
            for (int jm = 0; jm < TB; ++jm) {
                float a = __uint_as_float(w[jm * 3]) + __uint_as_float(w[jm * 3 + 1]);
                a += __uint_as_float(w[jm * 3 + 2]);
                a = warp_sum(a);
                if (lane == 0 && m0 + jm < M) rn[m0 + jm] = rsqrtf(a / kH + eps);
            }
        }
    }
    __syncwarp();
}
// all B slots of one stage input: buf (k-major, M tokens), nseg 64-k segments; bc = slot counter
__device__ void load_stage_b(uint8_t* smem, const bf16* buf, int nseg, int M, int& bc, const float* ss, float eps,
                             float* rn, int p_direct, u64* ltr = nullptr) {
    auto lstamp = [&](int e) { if (ltr && (threadIdx.x & 31) == 0) ltr[e] = gtime_sync(); };
    lstamp(0);
    uint64_t* bfull = reinterpret_cast<uint64_t*>(smem + kOffBar) + 2 * kSlots;
    uint64_t* bempty = bfull + kBSlots;
    uint64_t* bland = bempty + kBSlots;
    const int lane = threadIdx.x & 31;
    const int q = bslot_q(M, nseg), n = (nseg + q - 1) / q;
    const uint8_t* src = reinterpret_cast<const uint8_t*>(buf);
    int issued = 0;
    auto bytes_of = [&](int i) { return min(q, nseg - i * q) * M * 128; };
    const bool direct = q * M * 128 <= p_direct;  // small slots: LDG polling only (one L2 round trip less)
    auto issue = [&](int i, bool block) -> bool {
        const int b = bc + i, s = b % kBSlots, use = b / kBSlots;
        if (use > 0) {
            if (block) mbar_wait(&bempty[s], (use - 1) & 1);
            else if (!mbar_try(&bempty[s], (use - 1) & 1)) return false;
        }
        if (direct) {  // keep the landing barrier's phase in step with the slot uses
            if (lane == 0) mbar_arrive(&bland[s]);
            __syncwarp();
            return true;
        }
        if (lane == 0) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // earlier generic repairs vs. this TMA
            mbar_expect_tx(&bland[s], bytes_of(i));
            tma_load(smem + kOffB + s * kBSlotB, src + (size_t)i * q * M * 128, bytes_of(i), &bland[s]);
        }
        __syncwarp();
        return true;
    };
    for (int i = 0; i < n; ++i) {
        if (issued == i) { issue(i, true); ++issued; }
        while (issued < n && issued < i + kBSlots && issue(issued, false)) ++issued;
        const int b = bc + i, s = b % kBSlots, use = b / kBSlots;
        mbar_wait(&bland[s], use & 1);
        if (i == 0) lstamp(1);
        scan_repair(smem_u32(smem + kOffB + s * kBSlotB), src + (size_t)i * q * M * 128, bytes_of(i),
                    i == n - 1 ? ss : nullptr, M, eps, rn, direct);  // r[] before the stage's last slot is released
        if (i == 0) lstamp(2);
        if (lane == 0) mbar_arrive(&bfull[s]);
    }
    bc += n;
}

// ---------------------------------------------------------------------------
// Consumer GEMM block (07): this SM's rows x M tokens of one weight matrix, on tensor cores.
// mma.m16n8k16 with A = weight rows (16 per m-tile, from the ring) and B = tokens (8 per n-tile,
// from the activation slots). Lane (g, t) loads 16 B = 8 consecutive k of its A rows (g, g+8) and of
// its token g per 32-k block and splits them over two mma (k pairs 0,1 | 2,3): A and B use the same
// k permutation, so the products are exact and only the hardware summation order is ours -- the same
// for every M (a token's column of C does not depend on the other columns).
// Work items (k-group h, m-tile, n-tile) are spread over the 8 warps; S (k-groups, fixed per kind)
// splits K for the narrow o / down blocks, the partial sums are added in a fixed order.
// ---------------------------------------------------------------------------
enum { kKQKV = 0, kKO = 1, kKGU = 2, kKDown = 3, kKLM = 4 };
template <int KIND> struct KindCfg;
template <> struct KindCfg<kKQKV> { static constexpr int S = 1, MTMAX = 4, NK = kNKQKV, NSEG = kNSegQKV; };
template <> struct KindCfg<kKO>   { static constexpr int S = 4, MTMAX = 1, NK = kNKO, NSEG = kNSegO; };
template <> struct KindCfg<kKGU>  { static constexpr int S = 1, MTMAX = 5, NK = 1, NSEG = kNSegGU; };
template <> struct KindCfg<kKDown>{ static constexpr int S = 4, MTMAX = 1, NK = kNKDown, NSEG = kNSegDown; };
template <> struct KindCfg<kKLM>  { static constexpr int S = 1, MTMAX = kLmG / 16, NK = 1, NSEG = kNSegLM; };

struct GemmIO {
    int M, Mp;           // tokens of this step / of the previous step (sentinel reset)
    int R, r0;           // rows of this block, first global row
    const float* rn;     // per-token RMS scale (normed inputs) or nullptr
    bf16* out;           // QKV: [M][kQKV]; gate/up: act (k-major); o / down: next normed input u (or nullptr)
    bf16* out_prev;      // same buffer of the previous step (reset to the sentinel)
    float* x;            // o / down: residual rows (smem)
    const bf16* w;       // o / down: RMSNorm weight of the next normed GEMM
    float *ss, *ss_prev; // o / down: per-token partial sums of squares (this step / previous step)
    float* logits;       // lm_head (token 0)
    u64* wbest;          // lm_head: per-warp best key per token (smem)
    u64* tr;             // trace: chunk-ready stamps (A: tr[c], first B: tr[42 + kind], loop end: tr[46 + kind])
    int tr_c0;           // index of this stage's first chunk in the layer timeline
};

template <int KIND, int NT>
__device__ __noinline__ void gemm_block(const GemmIO& io, int* pk, int* pb, uint8_t* smem) {
    using C = KindCfg<KIND>;
    constexpr int S = C::S, NK = C::NK, NSEG = C::NSEG, NCH = NSEG / NK;
    constexpr int NIMAX = S == 1 ? (C::MTMAX * NT + kCons - 1) / kCons : (NT + kCons / S - 1) / (kCons / S);
    uint64_t* full = reinterpret_cast<uint64_t*>(smem + kOffBar);
    uint64_t* empty = full + kSlots;
    uint64_t* bfull = empty + kSlots;
    uint64_t* bempty = bfull + kBSlots;
    const int lane = threadIdx.x & 31, cw = (threadIdx.x >> 5) - 1, g = lane >> 2, t = lane & 3;
    // copies in registers (the barrier waits are memory clobbers: io fields would be reloaded)
    const int M = io.M, R = io.R;
    u64* const tr = io.tr;
    const int tr_c0 = io.tr_c0;
    const int MT = KIND == kKGU ? (R + 7) / 8 : (KIND == kKO || KIND == kKDown) ? 1 : (R + 15) / 16;
    // work items. S == 1: (m-tile, n-tile), n fastest; warp cw gets base + (cw < rem) consecutive items,
    // so the first warps (one per SM sub-partition) get work first and a warp's items share their A tile.
    // S > 1 (one m-tile): warp cw takes k-group h = cw % S and the n-tiles n with n % (8/S) == cw / S;
    // it only visits the k-blocks of its group (k-block kb of the stage belongs to group kb % S).
    constexpr int WPG = kCons / S;  // warps per k-group
    int hw, ni, i0;
    if constexpr (S == 1) {
        const int I = MT * NT, base = I / kCons, rem = I % kCons;
        hw = 0; i0 = cw * base + min(cw, rem); ni = base + (cw < rem ? 1 : 0);
    } else {
        hw = cw % S; i0 = cw / S; ni = (NT - i0 + WPG - 1) / WPG;
    }
    int im[NIMAX], in[NIMAX];
    // 4 independent accumulator chains per item: (k-block parity of this warp, k pairs 0,1 | 2,3);
    // the HMMA latency would otherwise serialize a warp's whole k loop (M = 1: one item per warp).
    // Summed in a fixed order at the end -> the same bits for every M.
    float ac[NIMAX][4][4];
#pragma unroll
    for (int j = 0; j < NIMAX; ++j) {
        if constexpr (S == 1) { const int i = i0 + j; im[j] = i / NT; in[j] = i % NT; }
        else { im[j] = 0; in[j] = i0 + j * WPG; }
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) ac[j][q4][0] = ac[j][q4][1] = ac[j][q4][2] = ac[j][q4][3] = 0.f;
    }
    const int q = bslot_q(M, NSEG);
    // per item: smem byte offsets (from the dynamic smem base) of this lane's 16-B fragment loads for
    // k-block parity 0 (parity 1 = offset ^ 64: unit bit 2). Padding rows / tokens -> zero page.
    // A (QKV / gate-up / lm_head, one segment per chunk): offset within the ring slot; o / down: row part
    // only (the line also depends on the segment). B: offset within the activation segment.
    uint32_t oa[NIMAX], ob[NIMAX], ta[NIMAX];   // ta: A line base of rows g / g+8 (o / down)
    bool vA[NIMAX], vB[NIMAX], vT[NIMAX];
#pragma unroll
    for (int j = 0; j < NIMAX; ++j) {
        int la = 0, lb = 0;
        bool va = false, vb = false;
        if constexpr (KIND == kKGU) { const int r = 8 * im[j] + g; va = vb = r < R; la = r; lb = R + r; }
        else if constexpr (KIND == kKO || KIND == kKDown) { va = g < R; vb = g + 8 < R; la = g; lb = g + 8; }
        else { const int r = 16 * im[j] + g; va = r < R; vb = r + 8 < R; la = r; lb = r + 8; }
        vA[j] = va; vB[j] = vb;
        oa[j] = la * 128 + ((t ^ (la & 7)) << 4);
        ta[j] = lb * 128 + ((t ^ (lb & 7)) << 4);
        const int tok = 8 * in[j] + g;
        vT[j] = tok < M;
        ob[j] = tok * 128 + ((t ^ (tok & 7)) << 4);
    }
    const uint32_t zero = kOffZero + (t << 4);
    const int k0 = *pk, b0 = *pb;
    int bb = b0, bend = q;  // current activation slot and its first segment past the end
    mbar_wait(&bfull[bb % kBSlots], (bb / kBSlots) & 1);
    if (tr && threadIdx.x == 32) tr[42 + KIND] = gtime_sync();
    for (int c = 0; c < NCH; ++c) {
        const int kk = k0 + c;
        if (tr && threadIdx.x == 32) tr[212 + tr_c0 + c] = gtime_sync();
        long long ck0 = clock64();
        mbar_wait(&full[kk % kSlots], (kk / kSlots) & 1);
        long long ck1 = clock64();
        const uint32_t abase = kOffRing + (kk % kSlots) * kSlotB;
#pragma unroll
        for (int kl = 0; kl < 2 * NK; kl += S) {   // k-blocks (32 k) of this chunk in this warp's group
            const int kbl = kl + hw, sc = kbl >> 1, s = c * NK + sc;
            const uint32_t kx = (kbl & 1) << 6;
            while (s >= bend) {  // next activation slot (every warp releases every slot, in order)
                __syncwarp();
                if (lane == 0) mbar_arrive(&bempty[bb % kBSlots]);
                ++bb; bend += q;
                mbar_wait(&bfull[bb % kBSlots], (bb / kBSlots) & 1);
            }
            const uint32_t bbase = kOffB + (bb % kBSlots) * kBSlotB + (s - (bend - q)) * M * 128;
            const int ch = ((kl / S) & 1) * 2;
#pragma unroll
            for (int j = 0; j < NIMAX; ++j) {
                if (j < ni) {
                    uint32_t xa, xb;
                    if constexpr (KIND == kKO || KIND == kKDown || KIND == kKQKV) {
                        // line (segment in chunk) * R + row: the swizzle term depends on the line -> recompute
                        const int r = (KIND == kKQKV ? 16 * im[j] : 0) + g;
                        const int la = (NK > 1 ? (sc % NK) : 0) * R + r, lb = la + 8;
                        xa = vA[j] ? abase + la * 128 + (((t ^ (la & 7)) << 4) ^ kx) : zero;
                        xb = vB[j] ? abase + lb * 128 + (((t ^ (lb & 7)) << 4) ^ kx) : zero;
                    } else {
                        xa = vA[j] ? (abase + oa[j]) ^ kx : zero;
                        xb = vB[j] ? (abase + ta[j]) ^ kx : zero;
                    }
                    const uint32_t xt = vT[j] ? (bbase + ob[j]) ^ kx : zero;
                    const uint4 av = lds128p(smem + xa), aw = lds128p(smem + xb), bv = lds128p(smem + xt);
                    mma16816(ac[j][ch], av.x, aw.x, av.y, aw.y, bv.x, bv.y);
                    mma16816(ac[j][ch + 1], av.z, aw.z, av.w, aw.w, bv.z, bv.w);
                }
            }
        }
        long long ck2 = clock64();
        if (tr && threadIdx.x == 32) { tr[340 + tr_c0 + c] = ck1 - ck0; tr[400 + tr_c0 + c] = ck2 - ck1; tr[tr_c0 + c] = gtime_sync(); }
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[kk % kSlots]);
    }
    while (bend < NSEG) {  // slots past this warp's last k-block
        __syncwarp();
        if (lane == 0) mbar_arrive(&bempty[bb % kBSlots]);
        ++bb; bend += q;
        mbar_wait(&bfull[bb % kBSlots], (bb / kBSlots) & 1);
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&bempty[bb % kBSlots]);
    float acc[NIMAX][4];
#pragma unroll
    for (int j = 0; j < NIMAX; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[j][e] = (ac[j][0][e] + ac[j][1][e]) + (ac[j][2][e] + ac[j][3][e]);
    *pk = k0 + NCH;
    *pb = bb + 1;
    if (tr && threadIdx.x == 32 && KIND < 4) tr[46 + KIND] = gtime_sync();

    // k-group partial sums, fixed order: ((h0 + h1) + h2) + h3
    if constexpr (S > 1) {
        float* red = reinterpret_cast<float*>(smem + kSmemScr);  // [S-1][NT][32 lanes][4]
#pragma unroll
        for (int j = 0; j < NIMAX; ++j)
            if (j < ni && hw > 0)
                *reinterpret_cast<float4*>(red + (((hw - 1) * NT + in[j]) * 32 + lane) * 4) =
                    make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
        cons_sync();
#pragma unroll
        for (int j = 0; j < NIMAX; ++j)
            if (j < ni && hw == 0)
#pragma unroll
                for (int hh = 1; hh < S; ++hh) {
                    const float4 v = *reinterpret_cast<const float4*>(red + (((hh - 1) * NT + in[j]) * 32 + lane) * 4);
                    acc[j][0] += v.x; acc[j][1] += v.y; acc[j][2] += v.z; acc[j][3] += v.w;
                }
    }
    // epilogue. C fragment: c0, c1 = (row g, tokens 2t, 2t+1), c2, c3 = (row g + 8, same tokens)
    const float* rn = io.rn;
#pragma unroll
    for (int j = 0; j < NIMAX; ++j) {
        if (j >= ni || hw != 0) continue;
        const int ta = 8 * in[j] + 2 * t, tb = ta + 1;
        if constexpr (KIND == kKQKV) {
            bf16* out = io.out;
            const int r0 = io.r0, ra = 16 * im[j] + g, rb = ra + 8;
            if (ra < R) {
                if (ta < M) stg_bf16(out + (size_t)ta * kQKV + r0 + ra, rn[ta] * acc[j][0]);
                if (tb < M) stg_bf16(out + (size_t)tb * kQKV + r0 + ra, rn[tb] * acc[j][1]);
            }
            if (rb < R) {
                if (ta < M) stg_bf16(out + (size_t)ta * kQKV + r0 + rb, rn[ta] * acc[j][2]);
                if (tb < M) stg_bf16(out + (size_t)tb * kQKV + r0 + rb, rn[tb] * acc[j][3]);
            }
        } else if constexpr (KIND == kKGU) {
            bf16* out = io.out;
            const int r = 8 * im[j] + g;
            if (r < R) {
                auto act = [&](float gt, float up, float rr) { gt *= rr; return gt / (1.f + expf(-gt)) * (up * rr); };
                if (ta < M) stg_bf16(out + kmaj(io.r0 + r, ta, M), act(acc[j][0], acc[j][2], rn[ta]));
                if (tb < M) stg_bf16(out + kmaj(io.r0 + r, tb, M), act(acc[j][1], acc[j][3], rn[tb]));
            }
        } else if constexpr (KIND == kKO || KIND == kKDown) {
            // x += acc (rows owned by this SM), then publish the next normed GEMM's input:
            // u = bf16(x * w) and the per-token partial sum of squares (warp butterfly over the rows)
            float* x = io.x;
            const bf16* w = io.w;
            bf16* un = io.out;
            const int r0 = io.r0;
            float ssa = 0.f, ssb = 0.f;
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
                const int r = g + 8 * hr;
                if (r < R) {
                    const float wr = __bfloat162float(w[r0 + r]);
                    if (ta < M) {
                        const float v = x[ta * kMaxRowsX + r] + acc[j][2 * hr];
                        x[ta * kMaxRowsX + r] = v;
                        ssa += v * v;
                        if (un) stg_bf16(un + kmaj(r0 + r, ta, M), v * wr);
                    }
                    if (tb < M) {
                        const float v = x[tb * kMaxRowsX + r] + acc[j][2 * hr + 1];
                        x[tb * kMaxRowsX + r] = v;
                        ssb += v * v;
                        if (un) stg_bf16(un + kmaj(r0 + r, tb, M), v * wr);
                    }
                }
            }
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) {
                ssa += __shfl_xor_sync(0xffffffff, ssa, o);
                ssb += __shfl_xor_sync(0xffffffff, ssb, o);
            }
            if (un && g == 0) {
                if (ta < M) stg_u32(io.ss + (size_t)ta * kSSW + blockIdx.x, __float_as_uint(ssa));
                if (tb < M) stg_u32(io.ss + (size_t)tb * kSSW + blockIdx.x, __float_as_uint(ssb));
            }
        } else {  // lm_head: best (value, lowest row) per token over this tile -> per-warp running best
            const int ra = 16 * im[j] + g, rb = ra + 8, r0 = io.r0;
            u64 ka = 0, kb2 = 0;
            if (ra < R) {
                if (ta < M) ka = make_key(rn[ta] * acc[j][0], r0 + ra);
                if (tb < M) kb2 = make_key(rn[tb] * acc[j][1], r0 + ra);
                if (ta == 0) io.logits[r0 + ra] = rn[0] * acc[j][0];
            }
            if (rb < R) {
                if (ta < M) ka = max(ka, make_key(rn[ta] * acc[j][2], r0 + rb));
                if (tb < M) kb2 = max(kb2, make_key(rn[tb] * acc[j][3], r0 + rb));
                if (ta == 0) io.logits[r0 + rb] = rn[0] * acc[j][2];
            }
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) {
                ka = max(ka, __shfl_xor_sync(0xffffffff, ka, o));
                kb2 = max(kb2, __shfl_xor_sync(0xffffffff, kb2, o));
            }
            if (g == 0) {
                if (ta < M) io.wbest[cw * kMaxM + ta] = max(io.wbest[cw * kMaxM + ta], ka);
                if (tb < M) io.wbest[cw * kMaxM + tb] = max(io.wbest[cw * kMaxM + tb], kb2);
            }
        }
    }
    // previous step's outputs of this block -> sentinel (their readers finished before the step barrier)
    {
        const int Mp = io.Mp, tt = threadIdx.x - 32;
        if constexpr (KIND == kKQKV || KIND == kKGU) {
            for (int e = tt; e < Mp * R; e += kConsThreads) {
                const int m = e / R, r = e % R;
                if constexpr (KIND == kKQKV) stg_u16(io.out_prev + (size_t)m * kQKV + io.r0 + r, kSent16);
                else stg_u16(io.out_prev + kmaj(io.r0 + r, m, Mp), kSent16);
            }
        } else if constexpr (KIND == kKO || KIND == kKDown) {
            if (io.out_prev) {
                for (int e = tt; e < Mp * R; e += kConsThreads) {
                    const int m = e / R, r = e % R;
                    stg_u16(io.out_prev + kmaj(io.r0 + r, m, Mp), kSent16);
                }
                for (int m = tt; m < Mp; m += kConsThreads) stg_u32(io.ss_prev + (size_t)m * kSSW + blockIdx.x, kSent32);
            }
        }
    }
}

template <int KIND, typename F>
__device__ __forceinline__ void dispatch_nt(int M, F&& f) {
    switch ((M + 7) / 8) {
        case 1: f(std::integral_constant<int, 1>{}); break;
        case 2: f(std::integral_constant<int, 2>{}); break;
        case 3: f(std::integral_constant<int, 3>{}); break;
        default: f(std::integral_constant<int, 4>{}); break;
    }
}
template <int KIND>
__device__ __forceinline__ void gemm(const GemmIO& io, int& k, int& b, uint8_t* smem) {
    dispatch_nt<KIND>(io.M, [&](auto nc) { gemm_block<KIND, decltype(nc)::value>(io, &k, &b, smem); });
}

// x rows of this SM (smem) -> u = bf16(x * w) into the k-major buffer of the next normed GEMM, and the
// per-token partial sum of squares over these rows (fixed order); previous step's entries -> sentinel
__device__ void publish_x(const float* x, int r0, int R, int M, int Mp, const bf16* w, bf16* u, float* ss,
                          bf16* u_prev, float* ss_prev) {
    const int t = threadIdx.x - 32;
    for (int e = t; e < M * R; e += kConsThreads) {
        const int m = e / R, r = e % R;
        stg_bf16(u + kmaj(r0 + r, m, M), x[m * kMaxRowsX + r] * __bfloat162float(w[r0 + r]));
    }
    for (int m = t; m < M; m += kConsThreads) {
        float s = 0.f;
        for (int r = 0; r < R; ++r) s += x[m * kMaxRowsX + r] * x[m * kMaxRowsX + r];
        stg_u32(ss + (size_t)m * kSSW + blockIdx.x, __float_as_uint(s));
    }
    for (int e = t; e < Mp * R; e += kConsThreads) {
        const int m = e / R, r = e % R;
        stg_u16(u_prev + kmaj(r0 + r, m, Mp), kSent16);
    }
    for (int m = t; m < Mp; m += kConsThreads) stg_u32(ss_prev + (size_t)m * kSSW + blockIdx.x, kSent32);
}

// ---------------------------------------------------------------------------
// Attention helpers: q/k RMSNorm + RoPE (06), bf16 packing, sentinel-waited bf16 loads.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float4 norm_rope(float4 v, const bf16* nw, const float2* rope_pos, float eps, int lane) {
    float ss = warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    float r = rsqrtf(ss / kD + eps);
    uint2 nr = __ldg(reinterpret_cast<const uint2*>(nw) + lane);
    float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&nr.x));
    float2 b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&nr.y));
    v.x *= r * a.x; v.y *= r * a.y; v.z *= r * b.x; v.w *= r * b.y;
    float4 o;
    o.x = __shfl_xor_sync(0xffffffff, v.x, 16);
    o.y = __shfl_xor_sync(0xffffffff, v.y, 16);
    o.z = __shfl_xor_sync(0xffffffff, v.z, 16);
    o.w = __shfl_xor_sync(0xffffffff, v.w, 16);
    const int i0 = (lane & 15) * 4;
    const float sg = lane < 16 ? -1.f : 1.f;
    float2 c0 = __ldg(rope_pos + i0), c1 = __ldg(rope_pos + i0 + 1);
    float2 c2 = __ldg(rope_pos + i0 + 2), c3 = __ldg(rope_pos + i0 + 3);
    return make_float4(v.x * c0.x + sg * o.x * c0.y, v.y * c1.x + sg * o.y * c1.y,
                       v.z * c2.x + sg * o.z * c2.y, v.w * c3.x + sg * o.w * c3.y);
}
__device__ __forceinline__ uint2 pack_bf16x4(float4 v) {
    __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
    return make_uint2(*reinterpret_cast<uint32_t*>(&a), *reinterpret_cast<uint32_t*>(&b));
}
// 4 consecutive bf16 of the QKV output (2 words), waited on the sentinel -> float4
__device__ __forceinline__ float4 ld_bf4_wait(const bf16* p) {
    uint32_t w[2] = {ldg_u32(p), ldg_u32(p + 2)};
    bf_wait_all(w, [&](int j) { return (const void*)(p + 2 * j); });
    const float2 a = bf2_to_f2(w[0]), b = bf2_to_f2(w[1]);
    return make_float4(a.x, a.y, b.x, b.y);
}

// ---------------------------------------------------------------------------
// 07 attention (phase 2): tensor cores, any M <= kMaxM. Block b < 80: kv head b % 8, split b / 8.
// Query rows r = 2 m + g2 (token m, q head 2 kvh + g2) are the n dimension of mma.m16n8k16 (query tile qt =
// rows 8 qt .. 8 qt + 7, one tile per warp), keys the m dimension (16-key tiles on an absolute grid):
//   S^T = K Q^T : A = K tile (smem), B = Q^T fragments (registers, from the normed + roped bf16 q)
//   online softmax per query row over the tiles of its window (masked per row)
//   O^T += V^T P^T : A = V^T via ldmatrix.trans from the V tile, B = P^T via movmatrix.trans of S^T
// A query row sees exactly the tiles of its own window [t0_m, t1_m), in order, by one warp: the split length
// cl_m = 16 * ceil(ceil(T_m / 10) / 16) depends only on its position T_m = pos + m + 1 -> the result of a
// token does not depend on M. Tiles fully below pos come from the KV cache by TMA (128B swizzle); the tiles
// with the step's new keys are built in smem from the bf16 QKV output (k: RMSNorm + RoPE).
// Partials (acc[128], m, l) per (token, head, split) are LL words, merged across splits as in 06.
// ---------------------------------------------------------------------------
constexpr int kAttRing = 3;                    // K/V tile slots (8 KB each: K 4 KB | V 4 KB)
constexpr int kAttSlot = 8192;
static_assert(kAttRing * kAttSlot <= kBSlots * kBSlotB, "attention tile ring in the activation slots");
static_assert(2 * kMaxM * 256 <= kBSlots * kBSlotB, "q staging in the activation slots");
__device__ __forceinline__ void movtrans(uint32_t& x) {
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %0;" : "+r"(x));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
// byte offset of (row, dim d multiple of 8 .. +7) in a [2 halves][nrows][128 B] 128B-swizzled image
__device__ __forceinline__ uint32_t sw_off(int row, int d, int nrows) {
    const int L = (d >> 6) * nrows + row, u = (d & 63) >> 3;
    return L * 128 + ((u ^ (L & 7)) << 4);
}

__device__ __noinline__ void attention_tc(const Params& p, int l, int g, int pos, int M, int Mp, const LayerBufs& lb,
                                          bf16* att_prev, uint8_t* smem) {
    const int b = blockIdx.x;
    const int lane = threadIdx.x & 31, wid = (threadIdx.x >> 5) - 1, t = threadIdx.x - 32;
    const int gq = lane >> 2, tq = lane & 3;
    const LayerDev& L = c_layers[l];
    const unsigned tp = ll_tag(g, l, kTagPart);
    bf16* kc = p.kc + l * p.kv_layer_stride;
    bf16* vc = p.vc + l * p.kv_layer_stride;
    const bf16* qkvb = lb.qkv;
    // the step's new K/V row of token m, kv head h, this lane's 4 dims (k: RMSNorm + RoPE)
    auto new_rows = [&](int m, int h, uint2& kb, uint2& vb) {
        const bf16* kp = qkvb + (size_t)m * kQKV + kQ + h * kD + lane * 4;
        const float4 k4 = ld_bf4_wait(kp), v4 = ld_bf4_wait(kp + kKV);
        kb = pack_bf16x4(norm_rope(k4, L.kn, p.rope + (size_t)(pos + m) * (kD / 2), p.eps, lane));
        vb = pack_bf16x4(v4);
    };
    const int nidle = (int)gridDim.x - kNKV * kNSplit;
    if (b >= kNKV * kNSplit) {  // blocks without attention work write the new rows to the cache (06)
        for (int task = (b - kNKV * kNSplit) * kCons + wid; task < M * kNKV; task += nidle * kCons) {
            const int m = task / kNKV, h = task % kNKV;
            uint2 kb, vb;
            new_rows(m, h, kb, vb);
            const size_t o = (size_t)(pos + m) * p.kv_tok + h * p.kv_head + lane * 4;
            *reinterpret_cast<uint2*>(kc + o) = kb;
            *reinterpret_cast<uint2*>(vc + o) = vb;
        }
        return;
    }
    const int kvh = b % kNKV, split = b / kNKV;
    const bool write_cache = nidle == 0 && split == 0;
    uint8_t* region = smem + kOffB;
    const uint32_t region_s = smem_u32(region);
    uint64_t* abar = reinterpret_cast<uint64_t*>(smem + kOffBar) + 2 * kSlots + 3 * kBSlots;  // [kAttRing]

    // windows: union of the M queries' [t0, t1) on this split; tiles j0 .. j1-1 (absolute 16-key tiles)
    int U0 = 1 << 30, U1 = 0;
    for (int m = 0; m < M; ++m) {
        const int T = pos + m + 1, cl = att_cl(T), t0 = split * cl, t1 = min(t0 + cl, T);
        if (t0 < t1) { U0 = min(U0, t0); U1 = max(U1, t1); }
    }
    const int nq = (2 * M + 7) / 8;
    const bool mine = wid < nq;  // this warp's query tile = wid
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    float mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
    // rows of this lane in the query tile: 8 wid + 2 tq (+1) -> token, window
    int wt0[2], wt1[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r = 8 * wid + 2 * tq + i, m = r >> 1;
        if (mine && m < M) {
            const int T = pos + m + 1, cl = att_cl(T);
            wt0[i] = split * cl; wt1[i] = min(wt0[i] + cl, T);
        } else { wt0[i] = 0; wt1[i] = 0; }
    }

    if (U0 < U1) {
        // 1) q of all rows: RMSNorm + RoPE (fp32), * scale, bf16 -> smem staging (swizzled) -> B fragments
        const int NR = 2 * M;
        for (int r = wid; r < NR; r += kCons) {
            const int m = r >> 1, g2 = r & 1;
            const float4 q4 = ld_bf4_wait(qkvb + (size_t)m * kQKV + (kvh * kG + g2) * kD + lane * 4);
            float4 v = norm_rope(q4, L.qn, p.rope + (size_t)(pos + m) * (kD / 2), p.eps, lane);
            v.x *= p.scale; v.y *= p.scale; v.z *= p.scale; v.w *= p.scale;
            const int d = lane * 4;
            *reinterpret_cast<uint2*>(region + sw_off(r, d & ~7, NR) + (d & 4) * 2) = pack_bf16x4(v);
        }
        cons_sync();
        uint4 qf[4];  // B fragments: row 8 wid + gq, dims 32 kb + 8 tq .. +8
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const int r = 8 * wid + gq;
            qf[kb] = (mine && r < NR) ? *reinterpret_cast<const uint4*>(region + sw_off(r, 32 * kb + 8 * tq, NR))
                                      : make_uint4(0, 0, 0, 0);
        }
        cons_sync();  // the staging area becomes the tile ring

        // 2) tiles
        const int j0 = U0 >> 4, j1 = (U1 + 15) >> 4, jc = pos >> 4;  // tiles >= jc hold new keys
        const int ntile = j1 - j0;
        const size_t rowbase = (size_t)(l * kNKV + kvh) * p.cap;     // KV tensor-map row of position 0
        volatile int* auses = reinterpret_cast<volatile int*>(smem + kOffMisc) + 16;  // TMA uses per slot (persist)
        int uses[kAttRing] = {auses[0], auses[1], auses[2]};
        auto issue = [&](int i) {  // TMA tile j0 + i into slot i % kAttRing (thread 32)
            const int s = i % kAttRing, j = j0 + i;
            const uint32_t dst = region_s + s * kAttSlot;
            mbar_expect_tx(&abar[s], kAttSlot);
            tma_tile3(dst, &p.tm.kc, 0, (int)(rowbase + 16 * j), 0, &abar[s], policy_evict_first());
            tma_tile3(dst + 4096, &p.tm.vc, 0, (int)(rowbase + 16 * j), 0, &abar[s], policy_evict_first());
        };
        if (threadIdx.x == 32)
            for (int i = 0; i < min(ntile, kAttRing); ++i)
                if (j0 + i < jc) issue(i);
        for (int i = 0; i < ntile; ++i) {
            const int j = j0 + i, s = i % kAttRing;
            uint8_t* slot = region + s * kAttSlot;
            if (j >= jc) {  // tile with the step's new keys: build in smem (all warps), cache rows + new rows
                for (int kk = wid; kk < 16; kk += kCons) {
                    const int key = 16 * j + kk;
                    uint2 kb = make_uint2(0, 0), vb = make_uint2(0, 0);
                    if (key < pos) {
                        const size_t o = (size_t)key * p.kv_tok + kvh * p.kv_head + lane * 4;
                        kb = *reinterpret_cast<const uint2*>(kc + o);
                        vb = *reinterpret_cast<const uint2*>(vc + o);
                    } else if (key < pos + M) {
                        new_rows(key - pos, kvh, kb, vb);
                        if (write_cache) {
                            const size_t o = (size_t)key * p.kv_tok + kvh * p.kv_head + lane * 4;
                            *reinterpret_cast<uint2*>(kc + o) = kb;
                            *reinterpret_cast<uint2*>(vc + o) = vb;
                        }
                    }
                    const int d = lane * 4;
                    *reinterpret_cast<uint2*>(slot + sw_off(kk, d & ~7, 16) + (d & 4) * 2) = kb;
                    *reinterpret_cast<uint2*>(slot + 4096 + sw_off(kk, d & ~7, 16) + (d & 4) * 2) = vb;
                }
                cons_sync();
            } else {
                mbar_wait(&abar[s], uses[s] & 1);
            }
            if (j < jc) ++uses[s];
            const int kbase = 16 * j;
            // is this tile in any of this lane's two rows' windows? (warp-uniform skip if none in the tile)
            const bool live = mine && ((kbase < wt1[0] && kbase + 16 > wt0[0]) || (kbase < wt1[1] && kbase + 16 > wt0[1]));
            if (__any_sync(0xffffffff, live)) {
                // S^T = K Q^T (two chains: dims 0..63 | 64..127)
                float sa[4] = {0.f, 0.f, 0.f, 0.f}, sb[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    const uint4 ka = *reinterpret_cast<const uint4*>(slot + sw_off(gq, 32 * kb + 8 * tq, 16));
                    const uint4 kw = *reinterpret_cast<const uint4*>(slot + sw_off(gq + 8, 32 * kb + 8 * tq, 16));
                    float (&sc)[4] = kb < 2 ? sa : sb;
                    mma16816(sc, ka.x, kw.x, ka.y, kw.y, qf[kb].x, qf[kb].y);
                    mma16816(sc, ka.z, kw.z, ka.w, kw.w, qf[kb].z, qf[kb].w);
                }
                float sv[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) sv[e] = sa[e] + sb[e];
                // masks: sv[e]: key kbase + gq (+8 for e >= 2), row i = e & 1
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int key = kbase + gq + (e >> 1) * 8, i = e & 1;
                    if (key < wt0[i] || key >= wt1[i]) sv[e] = -INFINITY;
                }
                float pr[4], corr[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float mx = fmaxf(sv[i], sv[i + 2]);
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 4));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 8));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 16));
                    const float mn = fmaxf(mrow[i], mx);
                    if (mn == -INFINITY) {  // nothing in this row's window so far: exact no-op
                        corr[i] = 1.f; pr[i] = 0.f; pr[i + 2] = 0.f;
                    } else {
                        corr[i] = expf(mrow[i] - mn);  // mrow = -inf -> 0 (acc, l are 0)
                        pr[i] = expf(sv[i] - mn);
                        pr[i + 2] = expf(sv[i + 2] - mn);
                    }
                    float ps = pr[i] + pr[i + 2];
                    ps += __shfl_xor_sync(0xffffffff, ps, 4);
                    ps += __shfl_xor_sync(0xffffffff, ps, 8);
                    ps += __shfl_xor_sync(0xffffffff, ps, 16);
                    lrow[i] = lrow[i] * corr[i] + ps;
                    mrow[i] = mn;
                }
                // P^T (keys x rows) -> B fragment (rows x keys) via movmatrix
                __nv_bfloat162 p01 = __floats2bfloat162_rn(pr[0], pr[1]), p23 = __floats2bfloat162_rn(pr[2], pr[3]);
                uint32_t b0 = *reinterpret_cast<uint32_t*>(&p01), b1 = *reinterpret_cast<uint32_t*>(&p23);
                movtrans(b0);
                movtrans(b1);
                // O^T = corr * O^T + V^T P^T
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    acc[dt][0] *= corr[0]; acc[dt][1] *= corr[1]; acc[dt][2] *= corr[0]; acc[dt][3] *= corr[1];
                    const int sub = lane >> 3, key = (sub >> 1) * 8 + (lane & 7), d = 16 * dt + (sub & 1) * 8;
                    uint32_t a[4];
                    ldsm_x4_t(a, smem_u32(slot + 4096) + sw_off(key, d, 16));
                    mma16816(acc[dt], a[0], a[1], a[2], a[3], b0, b1);
                }
            }
            // slot reuse: every warp is done with tile i before tile i + kAttRing is loaded into it
            cons_sync();
            if (threadIdx.x == 32 && i + kAttRing < ntile && j0 + i + kAttRing < jc) issue(i + kAttRing);
        }
        if (threadIdx.x == 32) { auses[0] = uses[0]; auses[1] = uses[1]; auses[2] = uses[2]; }
    }
    // 3) partials of this warp's rows (LL): acc dims 16 dt + gq (+8), rows 2 tq (+1); m, l
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r = 8 * wid + 2 * tq + i, m = r >> 1, g2 = r & 1;
        if (!mine || m >= M) continue;
        u64* pw = p.part + (size_t)m * kPartStride + (size_t)((kvh * kG + g2) * kNSplit + split) * kPartW;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            st_ll(pw + 16 * dt + gq, acc[dt][i], tp);
            st_ll(pw + 16 * dt + gq + 8, acc[dt][2 + i], tp);
        }
        if (gq == 0) { st_ll(pw + kD, mrow[i], tp); st_ll(pw + kD + 1, lrow[i], tp); }
    }
    // 4) merge all splits -> att (bf16, k-major o_proj input). Unit u = (query, q head) on split u % kNSplit.
    float* smem_f = reinterpret_cast<float*>(region);
    const int nub = (M * kG - split + kNSplit - 1) / kNSplit;
    const int nubp = (Mp * kG - split + kNSplit - 1) / kNSplit;  // previous step's units -> sentinel
    for (int e = t; e < max(nubp, 0) * kD; e += kConsThreads) {
        const int i = e / kD, u = split + i * kNSplit, mq = u / kG, h = kvh * kG + u % kG, d = e % kD;
        stg_u16(att_prev + kmaj(h * kD + d, mq, Mp), kSent16);
    }
    if (nub <= 0) return;
    auto unit_ph = [&](int i) {
        const int u = split + i * kNSplit, mq = u / kG, h = kvh * kG + u % kG;
        return p.part + (size_t)mq * kPartStride + (size_t)h * kNSplit * kPartW;
    };
    float* ml = smem_f;  // [unit][kNSplit][2]
    for (int i0 = 0; i0 < nub; i0 += kConsThreads / (2 * kNSplit)) {  // <= 12 units per round
        const int nu = min(nub - i0, kConsThreads / (2 * kNSplit));
        cons_sync();
        {
            const int i = t / (2 * kNSplit), s = (t / 2) % kNSplit, c = t & 1;
            const bool mine2 = i < nu;
            const u64* a = mine2 ? unit_ph(i0 + i) + s * kPartW + kD + c : nullptr;
            u64 w1[1];
            if (mine2) w1[0] = ld_ll_raw(a);
            ll_wait_all(w1, [&](int) { return a; }, tp);
            if (mine2) ml[t] = ll_val(w1[0]);
        }
        cons_sync();
        for (int e = t; e < nu * kD; e += kConsThreads) {
            const int i = e / kD, u = split + (i0 + i) * kNSplit, mq = u / kG, g2 = u % kG, d = e % kD, h = kvh * kG + g2;
            const u64* ph = unit_ph(i0 + i);
            const float* mli = ml + i * 2 * kNSplit;
            u64 wa[kNSplit];
#pragma unroll
            for (int s = 0; s < kNSplit; ++s) wa[s] = ld_ll_raw(ph + s * kPartW + d);
            ll_wait_all(wa, [&](int s) { return ph + s * kPartW + d; }, tp);
            float ms[kNSplit], Mx = -INFINITY;
#pragma unroll
            for (int s = 0; s < kNSplit; ++s) { ms[s] = mli[2 * s]; Mx = fmaxf(Mx, ms[s]); }
            float num = 0.f, den = 0.f;
#pragma unroll
            for (int s = 0; s < kNSplit; ++s) {
                const float w = ms[s] == -INFINITY ? 0.f : expf(ms[s] - Mx);
                num += w * ll_val(wa[s]);
                den += w * mli[2 * s + 1];
            }
            stg_bf16(lb.att + kmaj(h * kD + d, mq, M), num / den);
        }
    }
}

// ---------------------------------------------------------------------------
// Step bookkeeping (05/06): drafts accepted while they equal the argmax; prompt-lookup drafting.
// Done redundantly by every block (identical inputs -> identical results).
// ---------------------------------------------------------------------------
__device__ void spec_accept(const Params& p, int g, int& pos, int& x0, bool writer, bool* stop = nullptr) {
    const int* d = p.desc + (size_t)(g - 1) * kDescW;
    const int ppos = __ldcg(d), pm = __ldcg(d + 1);
    int n = 0;
    x0 = key_to_token(__ldcg(p.keys + (size_t)(g - 1) * kMaxM));
    for (int j = 1; j < pm; ++j) {
        const int a = key_to_token(__ldcg(p.keys + (size_t)(g - 1) * kMaxM + j - 1));
        if (__ldcg(d + 2 + j) != a) break;
        n = j;
    }
    bool e = false;
    for (int j = 0; j <= n; ++j) {
        const int a = key_to_token(__ldcg(p.keys + (size_t)(g - 1) * kMaxM + j));
        x0 = a;
        p.seq[ppos + 1 + j] = a;
        if (writer) p.out[ppos + 1 + j - p.prompt_len] = a;
        for (int q = 0; q < p.n_eos; ++q) e |= a == p.eos[q];
    }
    pos = ppos + n + 1;
    if (writer) *p.last_pos = pos;
    if (stop) *stop = e || pos >= p.stop_pos;
}
__device__ void spec_draft(const Params& p, volatile int* st, int* scr) {
    const int t = threadIdx.x - 32, lane = threadIdx.x & 31, w = (threadIdx.x >> 5) - 1;
    const int pos = st[0], L = pos + 1;
    int sfx[kNGramCap];
#pragma unroll
    for (int i = 0; i < kNGramCap; ++i) sfx[i] = L - 1 - i >= 0 ? __ldcg(p.seq + L - 1 - i) : -1;
    int best = -1;
#pragma unroll 4
    for (int e = t; e < L - 1; e += kConsThreads) {
        if (__ldcg(p.seq + e) == sfx[0]) {
            int n = 1;
#pragma unroll
            for (int i = 1; i < kNGramCap; ++i)
                if (n == i && i < p.spec_nmax && e - i >= 0 && __ldcg(p.seq + e - i) == sfx[i]) n = i + 1;
            if (n >= p.spec_nmin) best = max(best, (n << 20) | e);
        }
    }
    for (int o = 16; o > 0; o >>= 1) best = max(best, __shfl_xor_sync(0xffffffff, best, o));
    if (lane == 0) scr[w] = best;
    cons_sync();
    if (t == 0) {
        int bb = -1;
        for (int i = 0; i < kCons; ++i) bb = max(bb, scr[i]);
        if (p.spec_policy == 3) {  // benchmark: always k drafts (match continuation, else the last tokens)
            const int e = bb >= 0 ? (bb & 0xFFFFF) : -1;
            const int nd = min(p.spec_k, p.cap - 2 - pos);
            for (int j = 0; j < nd; ++j) {
                const int src = (e >= 0 && e + 1 + j <= L - 1) ? e + 1 + j : max(0, L - 1 - j);
                st[3 + j] = __ldcg(p.seq + src);
            }
            if (nd > 0) { st[1] = 1 + nd; st[kStNg] = bb >= 0 ? bb >> 20 : 0; }
        } else if (bb >= 0) {
            const int e = bb & 0xFFFFF, ng = bb >> 20;
            const int want = p.spec_policy == 2 ? (ng >= p.spec_nbig ? p.spec_k : min(min(2, p.spec_k), ng))
                           : p.spec_policy == 1 ? min(p.spec_k, ng) : p.spec_k;
            const int nd = min(min(want, L - 1 - e), p.cap - 2 - pos);
            for (int j = 0; j < nd; ++j) st[3 + j] = __ldcg(p.seq + e + 1 + j);
            if (nd > 0) { st[1] = 1 + nd; st[kStNg] = ng; }
        }
    }
    cons_sync();
}
__device__ void step_begin(const Params& p, int g, volatile int* st, int* scr) {
    const int t = threadIdx.x - 32;
    if (t == 0) {
        int pos, x0;
        bool stop = false;
        if (g < p.prompt_len) { pos = g; x0 = p.prompt[g]; }
        else spec_accept(p, g, pos, x0, blockIdx.x == 0, &stop);
        st[0] = pos; st[1] = 1; st[2] = x0; st[kStNg] = 0; st[kStStop] = stop;
    }
    cons_sync();
    if (g >= p.prompt_len && p.spec_k > 0 && !st[kStStop]) spec_draft(p, st, scr);
    if (blockIdx.x == 0 && t == 0) {
        int* d = p.desc + (size_t)g * kDescW;
        d[0] = st[0]; d[1] = st[1];
        for (int j = 0; j < kMaxM; ++j) d[2 + j] = j < st[1] ? st[2 + j] : -1;
        d[2 + kMaxM] = st[kStNg];
    }
}
// tokens of step g - 1 (0 if it was not a megakernel step): their outputs are reset this step
__device__ __forceinline__ int prev_m(const Params& p, int g) {
    return g > p.pos0 || g > 0 ? __ldcg(p.desc + (size_t)(g - 1) * kDescW + 1) : 0;
}

// ---------------------------------------------------------------------------
// Loader warp main loop: mirrors the consumers' stage sequence (B operand of every GEMM)
// ---------------------------------------------------------------------------
__device__ void loader(const Params& p, uint8_t* smem) {
    const volatile int* misc = reinterpret_cast<volatile int*>(smem + kOffMisc);
    const volatile int* st = reinterpret_cast<volatile int*>(smem + kOffSt);
    float* rn = reinterpret_cast<float*>(smem + kOffRn);
    int bc = 0, nrm = 0;
    for (int step = 0; step < p.n_steps; ++step) {
        const int g = p.pos0 + step;
        int v;
        while ((v = misc[kMiscLdStep]) != g + 1 && v >= 0) __nanosleep(32);
        if (v < 0) return;  // sequence ended
        const int M = st[1], par = g & 1;
        for (int l = 0; l < kL; ++l) {
            const LayerBufs lb = layer_bufs(p.ab, l, par);
            u64* ltr = (p.trace && g == p.trace_pos && l == kTraceLayer) ? p.trace + (size_t)blockIdx.x * kTraceN + 760 : nullptr;
            load_stage_b(smem, lb.u_qkv, kNSegQKV, M, bc, lb.ss_qkv, p.eps, rn + (nrm++ & 1) * kMaxM, p.b_direct, ltr);
            const int natt = step * kL + l + 1;  // o_proj input only after this block's attention is done
            while (misc[kMiscLdAtt] < natt) __nanosleep(32);
            load_stage_b(smem, lb.att, kNSegO, M, bc, nullptr, 0.f, nullptr, p.b_direct, ltr ? ltr + 3 : nullptr);
            load_stage_b(smem, lb.u_gu, kNSegGU, M, bc, lb.ss_gu, p.eps, rn + (nrm++ & 1) * kMaxM, p.b_direct, ltr ? ltr + 6 : nullptr);
            load_stage_b(smem, lb.act, kNSegDown, M, bc, nullptr, 0.f, nullptr, p.b_direct, ltr ? ltr + 9 : nullptr);
        }
        if (g >= p.prompt_len - 1) {
            int r0, r1;
            unit_range(p.vocab, 0, r0, r1);
            const bf16* u = p.ab.u_lm + (size_t)par * kUW;
            const float* ss = p.ab.ss_lm + (size_t)par * kSSWords;
            float* r = rn + (nrm++ & 1) * kMaxM;
            for (int q0 = 0; q0 < r1 - r0; q0 += kLmG)  // lm_head: the input is re-read for every row group
                load_stage_b(smem, u, kNSegLM, M, bc, q0 == 0 ? ss : nullptr, p.eps, r, p.b_direct);
        }
    }
}

// ---------------------------------------------------------------------------
// The megakernel: p.n_steps steps starting at step index p.pos0.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads, 1) qwen_megakernel(const __grid_constant__ Params p) {
    extern __shared__ __align__(1024) uint8_t smem[];
    uint64_t* bars = reinterpret_cast<uint64_t*>(smem + kOffBar);
    volatile int* misc = reinterpret_cast<volatile int*>(smem + kOffMisc);
    volatile int* st = reinterpret_cast<volatile int*>(smem + kOffSt);
    float* x = reinterpret_cast<float*>(smem + kOffX);
    float* rn = reinterpret_cast<float*>(smem + kOffRn);

    if (threadIdx.x == 0) {
        if (smem_u32(smem) & 1023) __trap();  // swizzled TMA tiles need a 1024-B aligned base
        for (int s = 0; s < kSlots; ++s) { mbar_init(&bars[s], 1); mbar_init(&bars[kSlots + s], kCons); }
        for (int s = 0; s < kBSlots; ++s) {
            mbar_init(&bars[2 * kSlots + s], 1);                 // bfull (loader)
            mbar_init(&bars[2 * kSlots + kBSlots + s], kCons);   // bempty (consumer warps)
            mbar_init(&bars[2 * kSlots + 2 * kBSlots + s], 1);   // bland (TMA)
        }
        for (int s = 0; s < 3; ++s) mbar_init(&bars[2 * kSlots + 3 * kBSlots + s], 1);  // attention K/V tiles
        for (int i = 0; i < 24; ++i) misc[i] = 0;
        for (int i = 0; i < 32; ++i) reinterpret_cast<uint32_t*>(smem + kOffZero)[i] = 0u;
        st[0] = p.pos0;
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    if (warp == 0) {
        if (threadIdx.x == 0) producer(p, smem);
        return;
    }
    if (warp == kLoaderWarp) { loader(p, smem); return; }
    if (warp == kTouchWarp0) {
        if (p.l2_tail > 0) weight_toucher(p, smem);
        return;
    }
    if (warp == kTouchWarp0 + 1) {
        kv_toucher(p, smem);
        return;
    }

    const unsigned G = gridDim.x;
    const uint64_t pol_stream = policy_evict_first();
    float* smem_b = reinterpret_cast<float*>(smem + kOffB);
    u64* wbest = reinterpret_cast<u64*>(smem + kSmemScr);  // lm_head (the reduction scratch is free then)
    int k = 0, bcount = 0, nrm = 0;
    const int tcons = threadIdx.x - 32;
    auto phase_up = [&] {
        if (threadIdx.x == 32) { __threadfence_block(); misc[kMiscPhase] = misc[kMiscPhase] + 1; }
    };
    int xr0, xr1;
    unit_range(kH, 0, xr0, xr1);  // residual rows owned by this SM (o_proj / down_proj rows)
    const int XR = xr1 - xr0;

    for (int step = 0; step < p.n_steps; ++step) {
        const int g = p.pos0 + step;
        if (g > 0) cons_wait(p.step_cnt, G * g);
        step_begin(p, g, st, reinterpret_cast<int*>(const_cast<int*>(misc + kMiscDscr)));
        cons_sync();
        if (st[kStStop]) {
            if (threadIdx.x == 32) {
                misc[kMiscStop] = 1;
                misc[kMiscLdStep] = -1;
                if (blockIdx.x == 0) *p.steps_done = step;
            }
            return;
        }
        if (threadIdx.x == 32) misc[kMiscLdStep] = g + 1;
        const int pos = st[0], M = st[1], Mp = prev_m(p, g), par = g & 1;
        u64* const trs = (p.trace && g == p.trace_pos) ? p.trace + (size_t)blockIdx.x * kTraceN : nullptr;
        // layer 0 input: x = embedding rows of the step's tokens
        for (int e = tcons; e < M * XR; e += kConsThreads) {
            const int m = e / XR, r = e % XR;
            x[m * kMaxRowsX + r] = __bfloat162float(p.embed[(size_t)st[2 + m] * kH + xr0 + r]);
        }
        cons_sync();
        {
            const LayerBufs lb = layer_bufs(p.ab, 0, par), lp = layer_bufs(p.ab, 0, par ^ 1);
            publish_x(x, xr0, XR, M, Mp, c_layers[0].ln1, lb.u_qkv, lb.ss_qkv, lp.u_qkv, lp.ss_qkv);
        }
        for (int l = 0; l < kL; ++l) {
            const LayerDev& L = c_layers[l];
            const LayerBufs lb = layer_bufs(p.ab, l, par), lp = layer_bufs(p.ab, l, par ^ 1);
            GemmIO io{};
            io.M = M; io.Mp = Mp;
            io.tr = (trs && l == kTraceLayer) ? trs + 300 : nullptr;
            int r0, r1;
            // 1) QKV = r * W_qkv u   (u = bf16(x * ln1), r = per-token RMS scale)
            unit_range(kQKV, stage_rot(kStQKV, l), r0, r1);
            io.R = r1 - r0; io.r0 = r0; io.rn = rn + (nrm++ & 1) * kMaxM; io.out = lb.qkv; io.out_prev = lp.qkv; io.tr_c0 = 0;
            TR(l * 10 + 0);
            gemm<kKQKV>(io, k, bcount, smem);
            TR(l * 10 + 1);
            cons_sync();
            phase_up();  // -> toucher: gate/up tail
            // 2) attention -> att (bf16, k-major)
            TR(l * 10 + 2);
            attention_tc(p, l, g, pos, M, Mp, lb, lp.att, smem);
            TR(l * 10 + 3);
            cons_sync();  // the activation slots (attention scratch) are free again
            if (threadIdx.x == 32) misc[kMiscLdAtt] = step * kL + l + 1;
            // 3) o_proj: x += W_o att
            io.R = XR; io.r0 = xr0; io.rn = nullptr; io.x = x; io.tr_c0 = 16;
            io.w = L.ln2; io.out = lb.u_gu; io.ss = lb.ss_gu; io.out_prev = lp.u_gu; io.ss_prev = lp.ss_gu;
            TR(l * 10 + 4);
            gemm<kKO>(io, k, bcount, smem);
            TR(l * 10 + 5);
            // 4) gate/up -> act = silu(r g) * (r u)
            unit_range(kI, stage_rot(kStGU, l), r0, r1);
            io.R = r1 - r0; io.r0 = r0; io.rn = rn + (nrm++ & 1) * kMaxM; io.out = lb.act; io.out_prev = lp.act; io.tr_c0 = 20;
            TR(l * 10 + 6);
            gemm<kKGU>(io, k, bcount, smem);
            TR(l * 10 + 7);
            cons_sync();
            phase_up();  // -> toucher: down tail, next KV rows, next QKV tail
            // 5) down_proj: x += W_down act; publish the next normed input
            io.R = XR; io.r0 = xr0; io.rn = nullptr; io.x = x; io.tr_c0 = 36;
            if (l + 1 < kL) {
                const LayerBufs nb = layer_bufs(p.ab, l + 1, par), np = layer_bufs(p.ab, l + 1, par ^ 1);
                io.w = c_layers[l + 1].ln1; io.out = nb.u_qkv; io.ss = nb.ss_qkv; io.out_prev = np.u_qkv; io.ss_prev = np.ss_qkv;
            } else if (g >= p.prompt_len - 1) {
                io.w = p.final_norm; io.out = p.ab.u_lm + (size_t)par * kUW; io.ss = p.ab.ss_lm + (size_t)par * kSSWords;
                io.out_prev = p.ab.u_lm + (size_t)(par ^ 1) * kUW; io.ss_prev = p.ab.ss_lm + (size_t)(par ^ 1) * kSSWords;
            } else {
                io.w = p.final_norm; io.out = nullptr; io.out_prev = nullptr;
            }
            TR(l * 10 + 8);
            gemm<kKDown>(io, k, bcount, smem);
            TR(l * 10 + 9);
        }
        if (g >= p.prompt_len - 1) {  // lm_head + argmax
            for (int e = tcons; e < kCons * kMaxM; e += kConsThreads) wbest[e] = 0ull;
            cons_sync();
            int r0, r1;
            unit_range(p.vocab, 0, r0, r1);
            GemmIO io{};
            io.M = M; io.Mp = Mp; io.rn = rn + (nrm++ & 1) * kMaxM; io.logits = p.logits; io.wbest = wbest;
            TR(280);
            for (int q0 = 0; q0 < r1 - r0; q0 += kLmG) {
                io.R = min(kLmG, r1 - r0 - q0); io.r0 = r0 + q0;
                TR(360 + q0 / kLmG);
                gemm<kKLM>(io, k, bcount, smem);
            }
            cons_sync();
            if (tcons < M) {
                u64 best = 0;
                for (int w = 0; w < kCons; ++w) best = max(best, wbest[w * kMaxM + tcons]);
                atomicMax(p.keys + (size_t)g * kMaxM + tcons, best);
            }
            TR(281);
        }
        cons_arrive(p.step_cnt);
    }
    if (threadIdx.x == 32) misc[kMiscLdStep] = -1;
    const int glast = p.pos0 + p.n_steps - 1;
    if (blockIdx.x == 0 && threadIdx.x == 32) *p.steps_done = p.n_steps;
    if (blockIdx.x == 0 && glast >= p.prompt_len - 1) {
        cons_wait(p.step_cnt, G * (glast + 1));
        if (threadIdx.x == 32) { int ps, x0; spec_accept(p, glast + 1, ps, x0, true); }
    }
}

// ===========================================================================
// Batched prefill (03). The megakernel above processes the prompt one token per step, so every
// prompt token streams all 1.2 GB of weights again (GEMV, ~1 FLOP/byte). Here all P prompt tokens
// go through each layer together as ordinary kernels: every linear layer becomes a GEMM
// [P, K] x [K, N], and each weight byte loaded on chip is reused for many tokens. How much it is
// reused is decided by the tiling of the GEMM kernel, which is what the variants compare:
//   naive : 1 thread = 1 output, operands straight from global memory (no on-chip reuse besides
//           what L1/L2 happen to keep; lanes walk different weight rows -> uncoalesced)
//   simt  : 64x64 block tile, 32-deep K slices staged in smem with coalesced loads, 4x4 register
//           tile per thread, fp32 FMA (same numerics class as the decode path)
//   mma   : 64x64 block tile on tensor cores (mma.sync m16n8k16 bf16 -> fp32), 4-stage cp.async
//           pipeline. The fp32 activation is split into bf16 hi + lo (x = hi + lo exactly up to
//           2^-17 relative) and both halves are multiplied with the bf16 weight, so the result
//           stays close to the fp32 path (mma1 = hi only, plain bf16 activations).
// Attention (causal, GQA) is a tiled flash-attention in fp32 shared by all three variants.
// After prefill the KV cache, keys[P-1] (first token) and the step counter are in exactly the state
// the megakernel would have left, so decoding continues with the megakernel.
// ===========================================================================
enum { kPfMega = 0, kPfNaive = 1, kPfSimt = 2, kPfMma = 3 };

__device__ __forceinline__ void cp_async16(void* dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem_u32(dst)), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}

// X[m][:] = embed[tok[m]]  (fp32 residual stream)
__global__ void pf_embed(float* X, const bf16* emb, const int* tok) {
    const bf16* r = emb + (size_t)tok[blockIdx.x] * kH;
    for (int i = threadIdx.x; i < kH; i += blockDim.x) X[(size_t)blockIdx.x * kH + i] = __bfloat162float(r[i]);
}

// GEMM A operand from row m of src [*, K]: optional RMSNorm * w, written as fp32 (a32) and/or a
// bf16 hi/lo pair (ahi, alo).  block = 256 threads per row.
template <int K>
__global__ void __launch_bounds__(256) pf_prep(const float* src, const bf16* norm_w, float eps, float* a32,
                                                bf16* ahi, bf16* alo) {
    const size_t m = blockIdx.x;
    const float* x = src + m * K;
    float r = 1.f;
    if (norm_w) {
        __shared__ float red[8];
        float ss = 0.f;
        for (int i = threadIdx.x; i < K; i += 256) ss += x[i] * x[i];
        ss = warp_sum(ss);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
        __syncthreads();
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += red[w];
        r = rsqrtf(tot / K + eps);
    }
    for (int i = threadIdx.x; i < K; i += 256) {
        float v = norm_w ? x[i] * (r * __bfloat162float(norm_w[i])) : x[i];
        if (a32) a32[m * K + i] = v;
        if (ahi) {
            bf16 h = __float2bfloat16_rn(v);
            ahi[m * K + i] = h;
            if (alo) alo[m * K + i] = __float2bfloat16_rn(v - __bfloat162float(h));
        }
    }
}

// All GEMMs write fp32 partial sums Y[s][m][n] = sum_{k in split s} A[m][k] * W[n][k]
// (W row-major [N][K] = nn.Linear layout). Split-K (s) only exists to give small-P GEMMs enough
// blocks to saturate DRAM; the epilogue kernels add the splits in a fixed order (deterministic).

// naive: grid (N/32, ceil(M/8), S), block (32, 8)
__global__ void pf_gemm_naive(const float* A, const bf16* W, float* Y, int M, int N, int K, int ks) {
    const int n = blockIdx.x * 32 + threadIdx.x, m = blockIdx.y * 8 + threadIdx.y, s = blockIdx.z;
    if (m >= M) return;
    const float* a = A + (size_t)m * K + (size_t)s * ks;
    const bf16* w = W + (size_t)n * K + (size_t)s * ks;
    float acc = 0.f;
    for (int k = 0; k < ks; ++k) acc += a[k] * __bfloat162float(w[k]);
    Y[((size_t)s * M + m) * N + n] = acc;
}

// simt: 64x64 tile, BK = 32, 256 threads, 4x4 outputs per thread. The next K slice is loaded into
// registers while the current one is computed from smem.
constexpr int kSB = 64, kSK = 32;
__global__ void __launch_bounds__(256) pf_gemm_simt(const float* A, const bf16* W, float* Y, int M, int N, int K, int ks) {
    __shared__ __align__(16) float As[kSK][kSB + 4];  // transposed: As[k][m]
    __shared__ __align__(16) float Ws[kSK][kSB + 4];  // transposed: Ws[k][n]
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int m0 = blockIdx.y * kSB, n0 = blockIdx.x * kSB, s = blockIdx.z, kb = s * ks;
    float acc[4][4] = {};
    float4 ra[2];
    uint4 rw;
    auto gload = [&](int k0) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256, r = idx >> 3, c = (idx & 7) * 4, m = m0 + r;
            ra[i] = m < M ? *reinterpret_cast<const float4*>(A + (size_t)m * K + k0 + c) : make_float4(0, 0, 0, 0);
        }
        rw = __ldg(reinterpret_cast<const uint4*>(W + (size_t)(n0 + (tid >> 2)) * K + k0 + (tid & 3) * 8));
    };
    gload(kb);
    for (int k0 = kb; k0 < kb + ks; k0 += kSK) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256, r = idx >> 3, c = (idx & 7) * 4;
            As[c][r] = ra[i].x; As[c + 1][r] = ra[i].y; As[c + 2][r] = ra[i].z; As[c + 3][r] = ra[i].w;
        }
        {
            const int r = tid >> 2, c = (tid & 3) * 8;
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&rw);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(w2[j]);
                Ws[c + 2 * j][r] = f.x; Ws[c + 2 * j + 1][r] = f.y;
            }
        }
        __syncthreads();
        if (k0 + kSK < kb + ks) gload(k0 + kSK);
#pragma unroll
        for (int kk = 0; kk < kSK; ++kk) {
            const float4 a = *reinterpret_cast<const float4*>(&As[kk][ty * 4]);
            const float4 b = *reinterpret_cast<const float4*>(&Ws[kk][tx * 4]);
            const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += av[i] * bv[j];
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + ty * 4 + i;
        if (m < M)
            *reinterpret_cast<float4*>(&Y[((size_t)s * M + m) * N + n0 + tx * 4]) =
                make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    }
}

// mma: 64x64 tile, BK = 32, 4 warps (2x2, 32x32 each), kMSt-stage cp.async ring.
// smem rows padded to 40 bf16 (80 B = 20 banks): the 32-bit fragment loads of 8 rows x 4 columns
// hit 32 distinct banks.
constexpr int kMB = 64, kMK = 32, kMLd = kMK + 8, kMSt = 4, kMTile = kMB * kMLd;
template <bool SPLIT>
constexpr int mma_smem() { return kMSt * (SPLIT ? 3 : 2) * kMTile * 2; }
__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <bool SPLIT>
__global__ void __launch_bounds__(128) pf_gemm_mma(const bf16* Ahi, const bf16* Alo, const bf16* W, float* Y,
                                                    int M, int N, int K, int ks) {
    extern __shared__ __align__(128) uint8_t smem[];
    constexpr int NT = SPLIT ? 3 : 2;  // tiles per stage: W, Ahi, (Alo)
    bf16* sb = reinterpret_cast<bf16*>(smem);
    auto tile = [&](int st, int t) { return sb + (st * NT + t) * kMTile; };
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 1, wn = warp & 1;
    const int g = lane >> 2, tg = lane & 3;
    const int m0 = blockIdx.y * kMB, n0 = blockIdx.x * kMB, s = blockIdx.z, kb = s * ks, nk = ks / kMK;
    float c[2][4][4] = {};

    auto load_stage = [&](int st, int kt) {
        const int k0 = kb + kt * kMK;
#pragma unroll
        for (int i = 0; i < 2; ++i) {  // 64 rows x 4 chunks of 16 B per tile
            const int idx = tid + i * 128, r = idx >> 2, ch = (idx & 3) * 8;
            cp_async16(tile(st, 0) + r * kMLd + ch, W + (size_t)(n0 + r) * K + k0 + ch, 16);
            const int m = m0 + r;
            const size_t ao = (size_t)(m < M ? m : 0) * K + k0 + ch;
            cp_async16(tile(st, 1) + r * kMLd + ch, Ahi + ao, m < M ? 16 : 0);  // OOB rows -> zeros
            if (SPLIT) cp_async16(tile(st, 2) + r * kMLd + ch, Alo + ao, m < M ? 16 : 0);
        }
    };
#pragma unroll
    for (int st = 0; st < kMSt - 1; ++st) {
        if (st < nk) load_stage(st, st);
        cp_async_commit();
    }
    auto ld32 = [](const bf16* p) { return *reinterpret_cast<const uint32_t*>(p); };
    for (int kt = 0; kt < nk; ++kt) {
        cp_async_wait<kMSt - 2>();
        __syncthreads();  // stage kt landed for everyone; stage kt-1 is free again
        if (kt + kMSt - 1 < nk) load_stage((kt + kMSt - 1) % kMSt, kt + kMSt - 1);
        cp_async_commit();
        const int st = kt % kMSt;
        const bf16* tw = tile(st, 0);
#pragma unroll
        for (int kk = 0; kk < kMK; kk += 16) {
            uint32_t b[4][2];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const bf16* pw = tw + (wn * 32 + j * 8 + g) * kMLd + kk + tg * 2;
                b[j][0] = ld32(pw); b[j][1] = ld32(pw + 8);
            }
#pragma unroll
            for (int h = 0; h < (SPLIT ? 2 : 1); ++h) {
                const bf16* ta = tile(st, 1 + h);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const bf16* pa = ta + (wm * 32 + i * 16 + g) * kMLd + kk + tg * 2;
                    uint32_t a[4] = {ld32(pa), ld32(pa + 8 * kMLd), ld32(pa + 8), ld32(pa + 8 * kMLd + 8)};
#pragma unroll
                    for (int j = 0; j < 4; ++j) mma_bf16(c[i][j], a, b[j][0], b[j][1]);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = m0 + wm * 32 + i * 16 + g, col = n0 + wn * 32 + j * 8 + tg * 2;
            if (r < M) *reinterpret_cast<float2*>(&Y[((size_t)s * M + r) * N + col]) = make_float2(c[i][j][0], c[i][j][1]);
            if (r + 8 < M) *reinterpret_cast<float2*>(&Y[((size_t)s * M + r + 8) * N + col]) = make_float2(c[i][j][2], c[i][j][3]);
        }
}

// QKV epilogue: one warp per (token, head slot): q heads 0..15, k heads 16..23, v heads 24..31.
// q/k: RMSNorm + RoPE (q also * scale, as in decode); k/v -> bf16 KV cache.  block = 1024.
__global__ void __launch_bounds__(1024) pf_qkv_epi(const float* Y, int S, int M, const bf16* qn, const bf16* kn,
                                                    const float2* rope, float eps, float scale, float* Q,
                                                    bf16* kc, bf16* vc, size_t kv_tok, size_t kv_head) {
    const int m = blockIdx.x, h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float4 y = *reinterpret_cast<const float4*>(Y + (size_t)m * kQKV + h * kD + lane * 4);
    for (int s = 1; s < S; ++s) {
        float4 t = *reinterpret_cast<const float4*>(Y + ((size_t)s * M + m) * kQKV + h * kD + lane * 4);
        y.x += t.x; y.y += t.y; y.z += t.z; y.w += t.w;
    }
    const float2* rp = rope + (size_t)m * (kD / 2);
    if (h < kNH) {
        float4 q = norm_rope(y, qn, rp, eps, lane);
        q.x *= scale; q.y *= scale; q.z *= scale; q.w *= scale;
        *reinterpret_cast<float4*>(Q + (size_t)m * kQ + h * kD + lane * 4) = q;
    } else if (h < kNH + kNKV) {
        float4 k = norm_rope(y, kn, rp, eps, lane);
        *reinterpret_cast<uint2*>(kc + (size_t)m * kv_tok + (h - kNH) * kv_head + lane * 4) = pack_bf16x4(k);
    } else {
        *reinterpret_cast<uint2*>(vc + (size_t)m * kv_tok + (h - kNH - kNKV) * kv_head + lane * 4) = pack_bf16x4(y);
    }
}
// X += sum_s Y[s]   (o_proj / down_proj residual), n4 float4 elements
__global__ void pf_resid_epi(float* X, const float* Y, int S, size_t n4) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 a = reinterpret_cast<const float4*>(Y)[i];
    for (int s = 1; s < S; ++s) {
        float4 t = reinterpret_cast<const float4*>(Y)[s * n4 + i];
        a.x += t.x; a.y += t.y; a.z += t.z; a.w += t.w;
    }
    float4 x = reinterpret_cast<float4*>(X)[i];
    x.x += a.x; x.y += a.y; x.z += a.z; x.w += a.w;
    reinterpret_cast<float4*>(X)[i] = x;
}
// act[m][i] = silu(gate) * up, gate|up = columns [0, kI) | [kI, 2 kI) of the fused GEMM
__global__ void pf_gu_epi(float* act, const float* Y, int S, int M) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)M * kI) return;
    const size_t m = i / kI, c = i % kI;
    float a = 0.f, b = 0.f;
    for (int s = 0; s < S; ++s) {
        a += Y[((size_t)s * M + m) * 2 * kI + c];
        b += Y[((size_t)s * M + m) * 2 * kI + kI + c];
    }
    act[i] = a / (1.f + expf(-a)) * b;
}

// Prefill attention kernels (03's two fp32 SIMT kernels + 04's tensor-core flash-attention) live in
// prefill_attention.cuh, shared with the PyTorch / cuDNN comparison in bench/attn_bench.py.
#include "prefill_attention.cuh"
static_assert(pfa::kD == kD && pfa::kG == kG && pfa::kQ == kQ && pfa::kNKV == kNKV, "attention shapes");

// lm_head for the last prompt position + argmax -> keys[P-1] (same key packing as the megakernel)
__global__ void __launch_bounds__(256) pf_lm_head(const float* xn, const bf16* W, int V, float* logits, u64* key) {
    __shared__ __align__(16) float xs[kH];
    for (int i = threadIdx.x; i < kH; i += 256) xs[i] = xn[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, nw = gridDim.x * 8;
    float best = -INFINITY;
    int bi = 0;
    for (int row = blockIdx.x * 8 + (threadIdx.x >> 5); row < V; row += nw) {
        const bf16* w = W + (size_t)row * kH;
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < kH / 256; ++i) {
            uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + i * 256 + lane * 8));
            const float4* x4 = reinterpret_cast<const float4*>(xs);
            acc += dot8(wv, x4[i * 64 + lane * 2], x4[i * 64 + lane * 2 + 1]);
        }
        acc = warp_sum(acc);
        if (lane == 0) logits[row] = acc;
        if (acc > best) { best = acc; bi = row; }
    }
    if (lane == 0 && best > -INFINITY)
        atomicMax(key, ((u64)float_to_ordered(best) << 32) | (0xFFFFFFFFu - (uint32_t)bi));
}
// first generated token + megakernel step counter (as if steps 0..P-1 had run)
// 05: + the step descriptor of the last prompt step (pos P-1, M = 1) and the emitted position, as the
// megakernel's step_begin / spec_accept would have left them
__global__ void pf_finish(const u64* key, int* out, unsigned* step_cnt, unsigned target, int* desc,
                          const int* prompt, int P, int* last_pos) {
    out[0] = key_to_token(*key);
    *step_cnt = target;
    int* d = desc + (size_t)(P - 1) * kDescW;
    d[0] = P - 1; d[1] = 1; d[2] = prompt[P - 1];
    *last_pos = P;
}


// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------
typedef CUresult (*TmEncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                               const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                               CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

class MegaEngine {
public:
    static constexpr int kDefaultPinMB = 40;

    MegaEngine(const QwenModel& model, int max_seq)
        : m_(model), c_(model.cfg), max_seq_(max_seq), cap_(max_seq + kSpecPad) {
        const int H = c_.hidden_size, Q = c_.q_dim(), KV = c_.kv_dim(), I = c_.intermediate_size;
        if (H != kH || Q != kQ || KV != kKV || I != kI || c_.head_dim != kD || c_.num_heads != kNH ||
            c_.num_kv_heads != kNKV || c_.num_layers != kL)
            die("megakernel is specialized for Qwen3-0.6B shapes");
        if (cap_ > c_.max_position) die("max_seq > max_position_embeddings");
        LayerDev hl[kL];
        for (int l = 0; l < kL; ++l) {
            const LayerWeights& L = m_.w.layers[l];
            if (L.k_proj != L.q_proj + (size_t)Q * H || L.v_proj != L.k_proj + (size_t)KV * H)
                die("q/k/v weights are not contiguous");
            if (L.up_proj != L.gate_proj + (size_t)I * H) die("gate/up weights are not contiguous");
            hl[l] = {L.q_proj, L.o_proj, L.gate_proj, L.up_proj, L.down_proj,
                     L.input_layernorm, L.post_attention_layernorm, L.q_norm, L.k_norm};
        }
        CUDA_CHECK(cudaMemcpyToSymbol(c_layers, hl, sizeof(hl)));

        CUDA_CHECK(cudaDeviceGetAttribute(&sms_, cudaDevAttrMultiProcessorCount, 0));
        if (int cap = env_int("QWEN_SMS", 0); cap > 0) sms_ = std::min(sms_, cap);
        if ((kH + sms_ - 1) / sms_ > kMaxRowsX) die("too few SMs for kMaxRowsX");
        if (sms_ < kNKV * kNSplit) die("attention needs at least 80 SMs");
        if (sms_ > kSSW) die("more SMs than kSSW");
        if (spec_k_ < 0 || spec_k_ > kMaxM - 1) die("QWEN_SPEC_K must be 0.." + std::to_string(kMaxM - 1));
        if (spec_nmin_ < 1 || spec_nmax_ < spec_nmin_ || spec_nmax_ > kNGramCap) die("bad QWEN_SPEC_NMIN/NMAX");
        CUDA_CHECK(cudaFuncSetAttribute(qwen_megakernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemTotal));
        int per_sm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, qwen_megakernel, kThreads, kSmemTotal));
        if (per_sm < 1) die("megakernel does not fit on an SM");
        pfa::pf_attention_setup();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaFuncSetAttribute(pf_gemm_mma<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, mma_smem<true>()));
        CUDA_CHECK(cudaFuncSetAttribute(pf_gemm_mma<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, mma_smem<false>()));

        // activation buffers (sentinel protocol): per layer and step parity
        act_bytes_ = 0;
        auto carve = [&](size_t bytes) { size_t o = act_bytes_; act_bytes_ += (bytes + 255) / 256 * 256; return o; };
        const size_t o_uq = carve(kL * 2 * kUW * 2), o_qkv = carve(kL * 2 * kQKVW * 2), o_att = carve(kL * 2 * kAttW * 2),
                     o_ug = carve(kL * 2 * kUW * 2), o_act = carve(kL * 2 * kActW * 2), o_ul = carve(2 * kUW * 2),
                     o_sq = carve(kL * 2 * kSSWords * 4), o_sg = carve(kL * 2 * kSSWords * 4), o_sl = carve(2 * kSSWords * 4);
        CUDA_CHECK(cudaMalloc(&act_, act_bytes_));
        uint8_t* a8 = (uint8_t*)act_;
        ab_.u_qkv = (bf16*)(a8 + o_uq); ab_.qkv = (bf16*)(a8 + o_qkv); ab_.att = (bf16*)(a8 + o_att);
        ab_.u_gu = (bf16*)(a8 + o_ug); ab_.act = (bf16*)(a8 + o_act); ab_.u_lm = (bf16*)(a8 + o_ul);
        ab_.ss_qkv = (float*)(a8 + o_sq); ab_.ss_gu = (float*)(a8 + o_sg); ab_.ss_lm = (float*)(a8 + o_sl);
        part_words_ = (size_t)kMaxM * kPartStride;
        CUDA_CHECK(cudaMalloc(&part_, part_words_ * sizeof(u64)));

        CUDA_CHECK(cudaMalloc(&logits_, c_.vocab_size * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&prompt_, cap_ * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&out_, cap_ * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&keys_, (size_t)cap_ * kMaxM * sizeof(u64)));
        CUDA_CHECK(cudaMalloc(&seq_, cap_ * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&desc_, (size_t)cap_ * kDescW * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&last_pos_, 2 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&step_cnt_, 128));
        CUDA_CHECK(cudaMallocHost(&h_out_, cap_ * sizeof(int)));

        kv_layer_stride_ = (size_t)cap_ * KV;
        kv_tok_ = (size_t)kD;             // head-major [L][kvh][pos][D]
        kv_head_ = (size_t)cap_ * kD;
        kv_bytes_ = (size_t)kL * kv_layer_stride_ * sizeof(bf16);
        CUDA_CHECK(cudaMalloc(&k_cache_, kv_bytes_));
        CUDA_CHECK(cudaMalloc(&v_cache_, kv_bytes_));

        std::vector<float2> rope((size_t)cap_ * (kD / 2));
        for (int pos = 0; pos < cap_; ++pos)
            for (int i = 0; i < kD / 2; ++i) {
                float inv = 1.0f / powf(c_.rope_theta, (float)(2 * i) / (float)kD);
                float ang = (float)pos * inv;
                rope[(size_t)pos * (kD / 2) + i] = make_float2((float)cos((double)ang), (float)sin((double)ang));
            }
        CUDA_CHECK(cudaMalloc(&rope_, rope.size() * sizeof(float2)));
        CUDA_CHECK(cudaMemcpy(rope_, rope.data(), rope.size() * sizeof(float2), cudaMemcpyHostToDevice));

        const char* pe = getenv("QWEN_L2_PIN_MB");
        pin_mb_ = pe ? atoi(pe) : kDefaultPinMB;
        pin_rows_ = (int)std::min<size_t>(((size_t)pin_mb_ << 20) / (kH * 2), (size_t)c_.vocab_size);
        build_tmaps();

        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
        if (const char* tp = getenv("QWEN_TRACE")) {
            trace_pos_ = atoi(tp);
            CUDA_CHECK(cudaMalloc(&trace_, trace_len() * 8));
            CUDA_CHECK(cudaMemset(trace_, 0, trace_len() * 8));
        }
    }
    ~MegaEngine() {
        for (auto& e : ev_pool_) cudaEventDestroy(e);
        for (void* b : {(void*)pf_x_, (void*)pf_a32_, (void*)pf_ahi_, (void*)pf_alo_, (void*)pf_q_, (void*)pf_att_,
                        (void*)pf_act_, (void*)pf_xn_, (void*)pf_y_})
            if (b) cudaFree(b);
        cudaStreamDestroy(stream_);
        cudaFree(act_); cudaFree(part_); cudaFree(logits_);
        cudaFree(prompt_); cudaFree(out_); cudaFree(keys_); cudaFree(step_cnt_); cudaFree(rope_);
        cudaFree(seq_); cudaFree(desc_); cudaFree(last_pos_);
        cudaFreeHost(h_out_);
        cudaFree(k_cache_); cudaFree(v_cache_);
        if (trace_) cudaFree(trace_);
    }
    MegaEngine(const MegaEngine&) = delete;
    MegaEngine& operator=(const MegaEngine&) = delete;

    size_t kv_cache_bytes() const { return 2 * kv_bytes_; }
    size_t act_bytes() const { return act_bytes_ + part_words_ * 8; }
    const float* logits() const { return logits_; }
    int pin_mb() const { return pin_mb_; }
    int sms() const { return sms_; }

    void reset(const std::vector<int>& prompt) {
        if ((int)prompt.size() > max_seq_) die("prompt exceeds max_seq");
        prompt_len_ = (int)prompt.size();
        pos_ = 0;
        CUDA_CHECK(cudaMemcpyAsync(prompt_, prompt.data(), prompt.size() * sizeof(int), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemsetAsync(act_, 0xFF, act_bytes_, stream_));  // every activation "not yet written"
        CUDA_CHECK(cudaMemsetAsync(part_, 0, part_words_ * sizeof(u64), stream_));
        CUDA_CHECK(cudaMemsetAsync(keys_, 0, (size_t)cap_ * kMaxM * sizeof(u64), stream_));
        CUDA_CHECK(cudaMemcpyAsync(seq_, prompt.data(), prompt.size() * sizeof(int), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemsetAsync(step_cnt_, 0, 128, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    int prefill() {
        if (prefill_mode_ == kPfMega) {
            while (pos_ < prompt_len_) run(std::min(64, prompt_len_ - pos_));
        } else {
            prefill_batched();
        }
        return fetch(0, 1)[0];
    }
    void set_prefill(int mode, bool mma_split) { prefill_mode_ = mode; mma_split_ = mma_split; }
    void set_profile(bool on) { profile_ = on; }
    void print_profile() {
        if (!profile_ || prof_.empty()) return;
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        std::map<std::string, float> tot;
        for (auto& e : prof_) { float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, e.a, e.b)); tot[e.cat] += ms; }
        float sum = 0.f;
        for (auto& [k, v] : tot) sum += v;
        fprintf(stderr, "prefill breakdown (GPU ms):");
        for (auto& [k, v] : tot) fprintf(stderr, " %s %.2f (%.0f%%)", k.c_str(), v, 100.f * v / sum);
        fprintf(stderr, "\n");
    }
    void decode_async(int n) { run(n); }
    int emitted() {
        int h[2] = {0, 0};
        CUDA_CHECK(cudaMemcpyAsync(h, last_pos_, 2 * sizeof(int), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        pos_ -= last_launch_ - h[1];
        last_launch_ = h[1];
        return h[0] - prompt_len_ + 1;
    }
    void set_stop(int max_new, const std::vector<int>& eos) {
        max_new_ = max_new;
        eos_ = eos;
        if (eos_.size() > 4) eos_.resize(4);
    }
    int steps() const { return pos_; }
    int spec_k() const { return spec_k_; }
    std::vector<int> descs(int g0, int g1) {
        std::vector<int> h((size_t)std::max(0, g1 - g0) * kDescW);
        if (!h.empty())
            CUDA_CHECK(cudaMemcpy(h.data(), desc_ + (size_t)g0 * kDescW, h.size() * sizeof(int), cudaMemcpyDeviceToHost));
        return h;
    }
    const int* fetch(int first, int n) {
        CUDA_CHECK(cudaMemcpyAsync(h_out_ + first, out_ + first, n * sizeof(int), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        return h_out_ + first;
    }
    size_t trace_len() const { return (size_t)sms_ * kTraceN; }
    void dump_trace(const char* path) {
        if (!trace_) return;
        std::vector<u64> h(trace_len());
        CUDA_CHECK(cudaMemcpy(h.data(), trace_, h.size() * 8, cudaMemcpyDeviceToHost));
        FILE* f = fopen(path, "wb");
        if (!f) die(std::string("cannot write ") + path);
        fwrite(h.data(), 8, h.size(), f);
        fclose(f);
        fprintf(stderr, "trace    : step %d -> %s\n", trace_pos_, path);
    }

private:
    const QwenModel& m_;
    const QwenConfig& c_;
    int max_seq_, cap_, sms_ = 0, pin_mb_ = 0, pin_rows_ = 0;
    int prompt_len_ = 0, pos_ = 0;
    int *seq_ = nullptr, *desc_ = nullptr, *last_pos_ = nullptr;
    int max_new_ = 1 << 30, last_launch_ = 0;
    std::vector<int> eos_;
    static int env_int(const char* n, int d) { const char* v = getenv(n); return v ? atoi(v) : d; }
    int spec_k_ = env_int("QWEN_SPEC_K", 2);
    int spec_nmin_ = env_int("QWEN_SPEC_NMIN", 1), spec_nmax_ = env_int("QWEN_SPEC_NMAX", 3);
    int spec_policy_ = env_int("QWEN_SPEC_POLICY", 1);
    int spec_nbig_ = env_int("QWEN_SPEC_NBIG", 4);
    void* act_ = nullptr;
    size_t act_bytes_ = 0, part_words_ = 0;
    ActBufs ab_{};
    u64* part_ = nullptr;
    TMaps tm_{};
    float* logits_;
    int *prompt_, *out_, *h_out_;
    u64* keys_;
    unsigned* step_cnt_;
    float2* rope_;
    bf16 *k_cache_, *v_cache_;
    size_t kv_layer_stride_, kv_bytes_, kv_tok_ = 0, kv_head_ = 0;
    cudaStream_t stream_;
    u64* trace_ = nullptr;
    int trace_pos_ = -1;
    int l2_tail_ = env_int("QWEN_L2_TAIL", 1);
    int inflight_b_ = std::max(kSlotB, env_int("QWEN_INFLIGHT_KB", 13) * 1024);
    int kv_touch_ = env_int("QWEN_KV_TOUCH", 1);
    int b_direct_ = env_int("QWEN_B_DIRECT", 8192);
    int touch_lead_ = env_int("QWEN_TOUCH_LEAD", 30);

    // TMA tensor maps of the weights (k-major tiles of the row range of one SM)
    void build_tmaps() {
        TmEncodeFn enc = nullptr;
        cudaDriverEntryPointQueryResult q;
        CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&enc, 12000, cudaEnableDefault, &q));
        if (!enc) die("cuTensorMapEncodeTiled not available");
        const LayerWeights& L0 = m_.w.layers[0];
        const size_t ls = (size_t)((const uint8_t*)m_.w.layers[1].q_proj - (const uint8_t*)L0.q_proj);  // layer stride
        for (int l = 1; l < kL; ++l) {
            const LayerWeights& L = m_.w.layers[l];
            auto d = [&](const bf16* a, const bf16* b) { return (size_t)((const uint8_t*)a - (const uint8_t*)b); };
            if (d(L.q_proj, L0.q_proj) != l * ls || d(L.o_proj, L0.o_proj) != l * ls || d(L.gate_proj, L0.gate_proj) != l * ls ||
                d(L.down_proj, L0.down_proj) != l * ls)
                die("layer tensors are not at a constant stride");
        }
        auto mk = [&](CUtensorMap* tm, const bf16* base, int nd, std::vector<cuuint64_t> dims, std::vector<cuuint64_t> strides,
                      std::vector<cuuint32_t> box) {
            cuuint32_t es[5] = {1, 1, 1, 1, 1};
            CUresult r = enc(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, nd, (void*)base, dims.data(), strides.data(), box.data(), es,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
            if (r != CUDA_SUCCESS) die("cuTensorMapEncodeTiled failed (" + std::to_string((int)r) + ")");
        };
        auto lohi = [&](int units, int* r) { r[0] = units / sms_; r[1] = (units + sms_ - 1) / sms_; };
        int rq[2], ro[2], rg[2], rl[2];
        lohi(kQKV, rq); lohi(kH, ro); lohi(kI, rg); lohi(c_.vocab_size, rl);
        for (int i = 0; i < 2; ++i) {
            // W[rows][K] viewed as {64, rows, K/64, layer}: one 128-byte line per (row, 64-k segment)
            mk(&tm_.qkv[i], L0.q_proj, 4, {64, (cuuint64_t)kQKV, kH / 64, kL}, {kH * 2, 128, ls}, {64, (cuuint32_t)rq[i], kNKQKV, 1});
            mk(&tm_.o[i], L0.o_proj, 4, {64, (cuuint64_t)kH, kQ / 64, kL}, {kQ * 2, 128, ls}, {64, (cuuint32_t)ro[i], kNKO, 1});
            mk(&tm_.gu[i], L0.gate_proj, 5, {64, (cuuint64_t)kI, kH / 64, 2, kL}, {kH * 2, 128, (cuuint64_t)kI * kH * 2, ls},
               {64, (cuuint32_t)rg[i], 1, 2, 1});
            mk(&tm_.down[i], L0.down_proj, 4, {64, (cuuint64_t)kH, kI / 64, kL}, {kI * 2, 128, ls}, {64, (cuuint32_t)ro[i], kNKDown, 1});
        }
        const cuuint64_t V = (cuuint64_t)c_.vocab_size;
        mk(&tm_.lm[0], m_.w.lm_head, 3, {64, V, kH / 64}, {kH * 2, 128}, {64, kLmG, 1});
        for (int i = 0; i < 2; ++i) {
            const int tail = rl[i] % kLmG;
            mk(&tm_.lm[1 + i], m_.w.lm_head, 3, {64, V, kH / 64}, {kH * 2, 128}, {64, (cuuint32_t)(tail ? tail : kLmG), 1});
        }
        for (int i = 0; i < 2; ++i) {  // KV cache [L][kvh][cap][D] viewed as {64 dims, L*kvh*cap rows, 2 halves}
            const cuuint64_t rows = (cuuint64_t)kL * kNKV * cap_;
            mk(i ? &tm_.vc : &tm_.kc, i ? v_cache_ : k_cache_, 3, {64, rows, 2}, {kD * 2, 128}, {64, 16, 2});
        }
        if ((size_t)rq[1] * 128 * kNKQKV > kSlotB || (size_t)ro[1] * 128 * kNKO > kSlotB || (size_t)rg[1] * 256 > kSlotB ||
            (size_t)kLmG * 128 > kSlotB)
            die("weight chunk larger than a ring slot (too few SMs)");
    }

    // ---- batched prefill state ----
    int prefill_mode_ = kPfMma;
    bool mma_split_ = true, profile_ = false;
    int pf_att_mode_ = env_int("QWEN_PF_ATT", 3);
    pfa::TcOpts tc_opts_{env_int("QWEN_TC_ST", pfa::kTcSt) == 1 ? 1 : pfa::kTcSt, env_int("QWEN_TC_SKIP", 0) != 0,
                         env_int("QWEN_TC_ORDER", 1) != 0};
    int pf_cap_ = 0;
    float *pf_x_ = nullptr, *pf_a32_ = nullptr, *pf_q_ = nullptr, *pf_att_ = nullptr, *pf_act_ = nullptr;
    float *pf_xn_ = nullptr, *pf_y_ = nullptr;
    bf16 *pf_ahi_ = nullptr, *pf_alo_ = nullptr;
    size_t pf_y_cap_ = 0;
    struct Prof { std::string cat; cudaEvent_t a, b; };
    std::vector<Prof> prof_;
    std::vector<cudaEvent_t> ev_pool_;
    size_t ev_next_ = 0;

    cudaEvent_t next_event() {
        if (ev_next_ == ev_pool_.size()) {
            cudaEvent_t e;
            CUDA_CHECK(cudaEventCreate(&e));
            ev_pool_.push_back(e);
        }
        return ev_pool_[ev_next_++];
    }
    template <typename F>
    void timed(const char* cat, F&& f) {
        if (!profile_) { f(); return; }
        cudaEvent_t a = next_event(), b = next_event();
        CUDA_CHECK(cudaEventRecord(a, stream_));
        f();
        CUDA_CHECK(cudaEventRecord(b, stream_));
        prof_.push_back({cat, a, b});
    }

    void pf_reserve(int P) {
        if (P <= pf_cap_) return;
        for (void* b : {(void*)pf_x_, (void*)pf_a32_, (void*)pf_ahi_, (void*)pf_alo_, (void*)pf_q_, (void*)pf_att_,
                        (void*)pf_act_, (void*)pf_xn_})
            if (b) CUDA_CHECK(cudaFree(b));
        CUDA_CHECK(cudaMalloc(&pf_x_, (size_t)P * kH * 4));
        CUDA_CHECK(cudaMalloc(&pf_a32_, (size_t)P * kI * 4));
        CUDA_CHECK(cudaMalloc(&pf_ahi_, (size_t)P * kI * 2));
        CUDA_CHECK(cudaMalloc(&pf_alo_, (size_t)P * kI * 2));
        CUDA_CHECK(cudaMalloc(&pf_q_, (size_t)P * kQ * 4));
        CUDA_CHECK(cudaMalloc(&pf_att_, (size_t)P * kQ * 4));
        CUDA_CHECK(cudaMalloc(&pf_act_, (size_t)P * kI * 4));
        CUDA_CHECK(cudaMalloc(&pf_xn_, kH * 4));
        pf_cap_ = P;
    }
    void pf_reserve_y(int P) {  // split-K workspace for this P
        size_t need = 0;
        const int shapes[4][2] = {{kQKV, kH}, {kH, kQ}, {2 * kI, kH}, {kH, kI}};
        for (auto& s : shapes) need = std::max(need, (size_t)pf_split(P, s[0], s[1]) * P * s[0]);
        if (need <= pf_y_cap_) return;
        if (pf_y_) CUDA_CHECK(cudaFree(pf_y_));
        CUDA_CHECK(cudaMalloc(&pf_y_, need * 4));
        pf_y_cap_ = need;
    }

    int pf_split(int M, int N, int K) const {
        int S = 1;
        if (prefill_mode_ != kPfNaive) {  // split K until there are >= 2 blocks per SM
            const int tiles = (N / 64) * ((M + 63) / 64);
            while (S < 8 && tiles * S < 2 * sms_ && (K / 32) % (2 * S) == 0) S *= 2;
        }
        return S;
    }
    // Y[s][M][N] partials of A[M][K] x W[N][K]^T; returns the split count S
    int pf_gemm(const float* a32, const bf16* ahi, const bf16* alo, const bf16* W, int M, int N, int K) {
        const int S = pf_split(M, N, K);
        if ((size_t)S * M * N > pf_y_cap_) die("split-K workspace too small");
        const int ks = K / S;
        timed("gemm", [&] {
            if (prefill_mode_ == kPfNaive) {
                pf_gemm_naive<<<dim3(N / 32, (M + 7) / 8, S), dim3(32, 8), 0, stream_>>>(a32, W, pf_y_, M, N, K, ks);
            } else if (prefill_mode_ == kPfSimt) {
                pf_gemm_simt<<<dim3(N / kSB, (M + kSB - 1) / kSB, S), 256, 0, stream_>>>(a32, W, pf_y_, M, N, K, ks);
            } else if (mma_split_) {
                pf_gemm_mma<true><<<dim3(N / kMB, (M + kMB - 1) / kMB, S), 128, mma_smem<true>(), stream_>>>(
                    ahi, alo, W, pf_y_, M, N, K, ks);
            } else {
                pf_gemm_mma<false><<<dim3(N / kMB, (M + kMB - 1) / kMB, S), 128, mma_smem<false>(), stream_>>>(
                    ahi, nullptr, W, pf_y_, M, N, K, ks);
            }
        });
        CUDA_CHECK(cudaGetLastError());
        return S;
    }
    // GEMM A operand from src rows (optional RMSNorm): fp32 for naive/simt, bf16 hi(/lo) for mma.
    // Returns the fp32 operand pointer (src itself when there is nothing to do).
    template <int K>
    const float* pf_operand(const float* src, const bf16* norm_w, int M) {
        const bool mma = prefill_mode_ == kPfMma;
        if (!mma && !norm_w) return src;
        timed("norm/convert", [&] {
            pf_prep<K><<<M, 256, 0, stream_>>>(src, norm_w, c_.rms_norm_eps, mma ? nullptr : pf_a32_,
                                               mma ? pf_ahi_ : nullptr, mma && mma_split_ ? pf_alo_ : nullptr);
        });
        return pf_a32_;
    }
    void prefill_batched() {
        const int P = prompt_len_;
        if (pos_ != 0) die("batched prefill starts at position 0");
        pf_reserve(P);
        pf_reserve_y(P);
        prof_.clear();
        ev_next_ = 0;
        pf_launch_all(P);
        pos_ = P;
    }
    void pf_launch_all(int P) {
        const float eps = c_.rms_norm_eps, scale = 1.f / sqrtf((float)kD);
        timed("other", [&] { pf_embed<<<P, 256, 0, stream_>>>(pf_x_, m_.w.embed_tokens, prompt_); });
        for (int l = 0; l < kL; ++l) {
            const LayerWeights& L = m_.w.layers[l];
            bf16* kc = k_cache_ + l * kv_layer_stride_;
            bf16* vc = v_cache_ + l * kv_layer_stride_;
            // QKV
            const float* a = pf_operand<kH>(pf_x_, L.input_layernorm, P);
            int S = pf_gemm(a, pf_ahi_, pf_alo_, L.q_proj, P, kQKV, kH);
            timed("other", [&] {
                pf_qkv_epi<<<P, 1024, 0, stream_>>>(pf_y_, S, P, L.q_norm, L.k_norm, rope_, eps, scale, pf_q_, kc, vc,
                                                    kv_tok_, kv_head_);
            });
            // attention
            timed("attention", [&] {
                pfa::pf_attention_launch(pf_att_mode_, pf_q_, kc, vc, kv_tok_, kv_head_, P, pf_att_, stream_, tc_opts_);
            });
            // o_proj + residual
            a = pf_operand<kQ>(pf_att_, nullptr, P);
            S = pf_gemm(a, pf_ahi_, pf_alo_, L.o_proj, P, kH, kQ);
            const size_t n4 = (size_t)P * kH / 4;
            timed("other", [&] { pf_resid_epi<<<(unsigned)((n4 + 255) / 256), 256, 0, stream_>>>(pf_x_, pf_y_, S, n4); });
            // gate/up (fused: up rows follow gate rows in the arena) + SiLU
            a = pf_operand<kH>(pf_x_, L.post_attention_layernorm, P);
            S = pf_gemm(a, pf_ahi_, pf_alo_, L.gate_proj, P, 2 * kI, kH);
            timed("other", [&] {
                pf_gu_epi<<<(unsigned)(((size_t)P * kI + 255) / 256), 256, 0, stream_>>>(pf_act_, pf_y_, S, P);
            });
            // down + residual
            a = pf_operand<kI>(pf_act_, nullptr, P);
            S = pf_gemm(a, pf_ahi_, pf_alo_, L.down_proj, P, kH, kI);
            timed("other", [&] { pf_resid_epi<<<(unsigned)((n4 + 255) / 256), 256, 0, stream_>>>(pf_x_, pf_y_, S, n4); });
        }
        timed("lm_head", [&] {
            pf_prep<kH><<<1, 256, 0, stream_>>>(pf_x_ + (size_t)(P - 1) * kH, m_.w.final_norm, eps, pf_xn_, nullptr, nullptr);
            u64* key = keys_ + (size_t)(P - 1) * kMaxM;
            pf_lm_head<<<sms_ * 4, 256, 0, stream_>>>(pf_xn_, m_.w.lm_head, c_.vocab_size, logits_, key);
            pf_finish<<<1, 1, 0, stream_>>>(key, out_, step_cnt_, (unsigned)sms_ * P, desc_, prompt_, P, last_pos_);
        });
        CUDA_CHECK(cudaGetLastError());
    }

    void run(int n_steps) {
        if (pos_ + n_steps > cap_) die("sequence exceeds max_seq");
        Params p{};
        p.tm = tm_;
        p.embed = m_.w.embed_tokens;
        p.lm_head = m_.w.lm_head;
        p.final_norm = m_.w.final_norm;
        p.ab = ab_;
        p.part = part_;
        p.logits = logits_;
        p.kc = k_cache_; p.vc = v_cache_;
        p.rope = rope_;
        p.prompt = prompt_;
        p.keys = keys_;
        p.out = out_;
        p.step_cnt = step_cnt_;
        p.pin_rows = pin_rows_;
        p.kv_layer_stride = kv_layer_stride_; p.kv_tok = kv_tok_; p.kv_head = kv_head_;
        p.prompt_len = prompt_len_;
        p.pos0 = pos_;
        p.n_steps = n_steps;
        p.vocab = c_.vocab_size;
        p.eps = c_.rms_norm_eps;
        p.scale = 1.f / sqrtf((float)kD);
        p.l2_tail = l2_tail_;
        p.inflight_b = inflight_b_;
        p.kv_touch = kv_touch_;
        p.b_direct = b_direct_;
        p.touch_lead = touch_lead_;
        p.trace = trace_;
        p.trace_pos = trace_pos_;
        p.seq = seq_; p.desc = desc_; p.last_pos = last_pos_;
        p.spec_k = spec_k_; p.spec_nmin = spec_nmin_; p.spec_nmax = spec_nmax_; p.spec_policy = spec_policy_;
        p.spec_nbig = spec_nbig_;
        p.cap = cap_;
        p.stop_pos = prompt_len_ + max_new_ - 1;
        p.n_eos = (int)eos_.size();
        for (int i = 0; i < p.n_eos; ++i) p.eos[i] = eos_[i];
        p.steps_done = last_pos_ + 1;
        last_launch_ = n_steps;
        void* args[] = {&p};
        CUDA_CHECK(cudaLaunchCooperativeKernel((void*)qwen_megakernel, dim3(sms_), dim3(kThreads), args, kSmemTotal, stream_));
        pos_ += n_steps;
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
            "  --dump-logits FILE   write fp32 logits of the first generated step\n"
            "  --prefill MODE       mega (02: token by token in the megakernel) | naive | simt | mma (default)\n"
            "                       | mma1 (mma without the bf16 lo half)   batched modes: all prompt tokens at once\n"
            "  env QWEN_PF_PROFILE=1  per-category GPU time of a batched prefill\n",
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
    std::string dump_logits, prefill = "mma";
    std::vector<int> prompt;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) usage(argv[0]); return argv[++i]; };
        if (a == "--model") model_dir = next();
        else if (a == "--max-new") max_new = std::stoi(next());
        else if (a == "--max-seq") max_seq = std::stoi(next());
        else if (a == "--ignore-eos") ignore_eos = true;
        else if (a == "--dump-logits") dump_logits = next();
        else if (a == "--prefill") prefill = next();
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
    MegaEngine engine(model, max_seq);
    fprintf(stderr, "kv cache : %.1f MB (max_seq=%d)\n", engine.kv_cache_bytes() / 1e6, max_seq);
    fprintf(stderr, "mega     : %d blocks x %d threads, %d B smem, L2 pin %d MB, activations %.1f MB\n", engine.sms(),
            kThreads, kSmemTotal, engine.pin_mb(), engine.act_bytes() / 1e6);
    {
        int mode = prefill == "mega" ? kPfMega : prefill == "naive" ? kPfNaive : prefill == "simt" ? kPfSimt
                 : (prefill == "mma" || prefill == "mma1") ? kPfMma : -1;
        if (mode < 0) usage(argv[0]);
        engine.set_prefill(mode, prefill != "mma1");
        fprintf(stderr, "prefill  : %s\n", prefill.c_str());
    }
    std::vector<int> eos = load_eos_ids(model_dir, model.cfg);
    auto is_eos = [&](int t) { return std::find(eos.begin(), eos.end(), t) != eos.end(); };
    engine.set_stop(max_new, ignore_eos ? std::vector<int>{} : eos);

    // warmup, then start over (batched prefill: with the real prompt length, so buffers are allocated)
    if (prefill == "mega") engine.reset({prompt[0], prompt[0]});
    else engine.reset(prompt);
    engine.prefill();
    engine.decode_async(kSyncEvery);
    engine.fetch(0, 1);
    engine.reset(prompt);

    t0 = now();
    if (getenv("QWEN_PF_PROFILE")) engine.set_profile(true);
    int tok = engine.prefill();
    double prefill_ms = ms_since(t0);
    engine.print_profile();

    if (!dump_logits.empty()) {
        std::vector<float> h(model.cfg.vocab_size);
        CUDA_CHECK(cudaMemcpy(h.data(), engine.logits(), h.size() * sizeof(float), cudaMemcpyDeviceToHost));
        FILE* f = fopen(dump_logits.c_str(), "wb");
        if (!f) die("cannot write " + dump_logits);
        fwrite(h.data(), sizeof(float), h.size(), f);
        fclose(f);
    }

    // decode: one kernel launch per kSyncEvery steps, then sync once and check EOS.
    // 05: a step emits 1..kMaxM tokens, so the host reads how many were emitted. Tokens after an
    // EOS or past max_new are discarded.
    std::vector<int> out{tok};
    bool done = is_eos(tok) && !ignore_eos;
    const int g_start = engine.steps();
    t0 = now();
    while (!done && (int)out.size() < max_new) {
        int first = (int)out.size();
        int n = std::min(kSyncEvery, max_new - first);
        engine.decode_async(n);
        const int total = engine.emitted();
        const int* got = engine.fetch(first, total - first);
        for (int j = 0; j < total - first && !done && (int)out.size() < max_new; ++j) {
            out.push_back(got[j]);
            done = is_eos(got[j]) && !ignore_eos;
        }
    }
    double decode_ms = ms_since(t0);
    int decode_steps = (int)out.size() - 1;
    engine.dump_trace("mega_trace.bin");
    // speculation stats over the decode steps: tokens per step, drafted / accepted tokens
    const int g_end = engine.steps();
    std::vector<int> dsc = engine.descs(g_start, g_end + 1 <= max_seq + kSpecPad ? g_end : g_end);
    long drafted = 0, accepted = 0;
    const int nsteps = g_end - g_start;
    FILE* slog = getenv("QWEN_SPEC_LOG") ? fopen(getenv("QWEN_SPEC_LOG"), "w") : nullptr;
    for (int i = 0; i < nsteps; ++i) {
        const int pos = dsc[(size_t)i * kDescW], m = dsc[(size_t)i * kDescW + 1];
        const int next = i + 1 < nsteps ? dsc[(size_t)(i + 1) * kDescW] : engine.emitted() + (int)prompt.size() - 1;
        drafted += m - 1;
        accepted += next - pos - 1;
        if (slog) fprintf(slog, "%d %d %d %d\n", pos, m, dsc[(size_t)i * kDescW + 2 + kMaxM], next - pos - 1);
    }
    if (slog) fclose(slog);
    printf("generated:");
    for (int t : out) printf(" %d", t);
    printf("\n");
    fprintf(stderr, "prefill  : %zu tokens in %.1f ms (%.1f tok/s)\n", prompt.size(), prefill_ms,
            prompt.size() / prefill_ms * 1e3);
    if (decode_steps > 0)
        fprintf(stderr, "decode   : %d tokens in %.1f ms (%.1f tok/s)\n", decode_steps, decode_ms,
                decode_steps / decode_ms * 1e3);
    if (nsteps > 0)
        fprintf(stderr, "spec     : k=%d  %d steps, %.3f tokens/step, drafted %ld, accepted %ld (%.1f%%)\n",
                engine.spec_k(), nsteps, (double)(engine.emitted() - 1) / nsteps, drafted, accepted,
                drafted ? 100.0 * accepted / drafted : 0.0);
    return 0;
}
