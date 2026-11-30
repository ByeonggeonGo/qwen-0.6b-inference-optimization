// qwen_inference.cu  (06: cheaper multi-token decode steps, M <= 6, on top of 05)
//
// 06 changes (decode only; same numerics -- the output is bit-identical to 05 / 04):
//   o_proj / down_proj for all M tokens of a step in ONE pass over the ring chunks (gemv_resid_m,
//     QWEN_KSPLIT=1 default): K is split into parts so the M input vectors fit the 12 KB xs buffer;
//     the per-lane accumulators stay in registers across parts (same dot8 chain -> same bits).
//   batched LL waits (ll_wait_all, -DQWEN_LL_BATCH=1 default): every poll round re-issues the loads
//     of ALL stale words; 05 re-polled one word per L2 round trip, so a block that reached a stage
//     before its producers paid one round trip per word.
//   attention: q words (and the split merge's m / l words) are polled once per block and shared
//     through smem (-DQWEN_Q_SMEM=1), not by every warp; the step's new K/V cache rows are written by
//     the blocks without attention work (b >= 80), not by split 0; the split merge of (query, head)
//     u runs on split u % 10 instead of all on split 0; the new rows are built one token per warp.
//   M <= 6 (kMaxM, 05: 3): the K = 1024 stages keep tokens 0..2 in registers and 3..5 in xs
//     (load_xs_split + gemv_stage_big); the M > 3 stages and attention run behind __noinline__ calls
//     (stage_big, resid_big, attention_big) so they do not degrade the kernel's register allocation;
//     attention for M > 3 walks the KV once for up to 6 queries with q in smem. Drafting:
//     QWEN_SPEC_K <= 5, QWEN_SPEC_POLICY=2 (k drafts on an n-gram >= QWEN_SPEC_NBIG, else min(2, n)),
//     n-gram up to 8. Per-block scratch smem 1 -> 2 KB (100,352 B total).
//   QWEN_SMS=<n> (debug): run the megakernel on at most n SMs.
//
// --- 05 header ---
// (05: speculative decoding + layer-0 table in the megakernel, on top of 04)
//
// 05 changes (decode only; prefill is 04's):
//   speculative decoding (QWEN_SPEC_K = 0..2, default 2): a step carries M <= 3 tokens -- the current
//     token + drafts from prompt lookup (the most recent earlier occurrence of the longest suffix
//     n-gram, n <= QWEN_SPEC_NMAX; QWEN_SPEC_POLICY=1 drafts min(k, n) tokens). The weights stream
//     once per step for all M tokens; drafts are accepted while they equal the argmax, so the greedy
//     output is unchanged (bit-identical: a token's arithmetic does not depend on M). Drafting,
//     acceptance and the position update run on the GPU in every block -- no host round trip.
//   layer-0 QKV table (QWEN_L0_TABLE = 0 | 1 pinned host memory over PCIe | 2 VRAM): layer 0's QKV
//     output is a function of the token id, precomputed for the vocabulary (2.5 GB fp32).
//   early stop: a launch ends at EOS / max_new instead of running its remaining steps.
//   QWEN_SPEC_LOG=<file> writes per-step (pos, M, n-gram length, accepted drafts).
//
// --- 04 header ---
// (04: tensor-core flash-attention for the batched prefill, on top of 03)
//
// 04 change: the prefill attention kernels moved to prefill_attention.cuh, which adds a tensor-core
// flash-attention (mma.sync m16n8k16, FA2 dataflow). QWEN_PF_ATT = 0 | 1 (03's fp32 SIMT kernels) |
// 2 (tensor cores, bf16 Q/P) | 3 (tensor cores, bf16 hi+lo Q/P; default). Ablation knobs of the
// tensor-core kernel: QWEN_TC_ST=1|2 (cp.async stages), QWEN_TC_SKIP=0|1 (diagonal chunk skip),
// QWEN_TC_ORDER=0|1 (heaviest blocks first). Everything else is 03.
//
// --- 03 header ---
// Qwen3-0.6B bs=1 greedy decoding as ONE persistent kernel, with L2-resident weights (from ../02),
// plus a batched, tiled prefill. Same loader / same numerics as ../01 (fp32 activations, bf16
// weights + KV cache).
//
// 03 changes:
//   decode  : xs staged in a bank-conflict-free permuted smem layout and held in registers per stage
//             (QWEN_XS), head-major KV cache (QWEN_KV_LAYOUT), token-tiled decode attention
//             (QWEN_ATT_TILE). All three keep 02's output token for token.
//   prefill : --prefill mega (02: the megakernel walks the prompt one token per step) or batched:
//             all prompt tokens per layer as GEMMs -- naive | simt (smem + register tiles, fp32) |
//             mma (tensor cores, bf16 hi+lo split of the fp32 activation) | mma1 (hi only); causal
//             flash-attention with an 8-row register tile (QWEN_PF_ATT). See "Batched prefill" below.
//
// Weights never change, so streaming them never has to wait for anything; only the activations
// (a few KB, L2-resident) carry dependencies. One cooperative launch runs 16 decode steps.
//
//   grid = #SMs (cooperative launch: all blocks co-resident), block = 10 warps:
//   warp 0 (producer) : walks this SM's fixed weight schedule (every stage, layer and step) and
//                       streams 12 KB chunks into a 7-slot smem ring with cp.async.bulk (TMA) +
//                       mbarriers. Waits only for free slots -- and keeps at most QWEN_INFLIGHT (1)
//                       loads outstanding: a deeper DRAM queue makes even L2 hits on the critical
//                       path (the activation handoffs) wait behind it.
//   warps 1-7 (consumers): per stage, stage the input vector (+ RMSNorm) in smem, dot the rows in
//                       the ring, write outputs. Dependencies use the LL protocol (as in NCCL): an
//                       activation word is (tag | fp32) in one 8-byte store, readers poll until the
//                       tag matches -> no fences or counters within a step; one release/acquire grid
//                       barrier per step (KV-cache rows, argmax).
//   warps 8-9 (L2 tail toucher): the part of a stage that does not fit in the ring (gate/up: ~62 KB
//                       per SM) would be fetched only when the stage opens, as a DRAM burst on the
//                       critical path. While the consumers wait on a dependency, these warps load
//                       exactly that tail (and the next layer's KV rows) into L2.
//   stages / layer    : QKV -> attention (flash-decoding, q/k-norm + RoPE fused, split merge by one
//                       block per kv head) -> o_proj(+res) -> gate/up(+SiLU) -> down(+res);
//                       per step: + lm_head(+argmax)
//   L2 residency      : the first QWEN_L2_PIN_MB (40) of the weight arena (= the first lm_head rows)
//                       are loaded with an L2 evict_last policy, the rest of the weights and the KV
//                       cache with evict_first, so the pinned part hits in L2 on every step.
//
// Specialized for Qwen3-0.6B shapes (hidden 1024, q_dim 2048, inter 3072, head_dim 128, GQA 2).
//
// Build:
//   nvcc -O3 -std=c++17 -arch=sm_120 qwen_inference.cu -o build/qwen_inference
// Run:
//   ./build/qwen_inference [--prefill mega|naive|simt|mma|mma1] [--max-new N] [--ignore-eos] TOKEN_ID...
//   uv run python ../compare_hf.py "prompt" --bin build/qwen_inference
// Knobs (env, for ablations): QWEN_L2_PIN_MB=40  QWEN_INFLIGHT=1  QWEN_L2_TAIL=1  QWEN_KV_TOUCH=1
//   03: QWEN_XS=2  QWEN_KV_LAYOUT=1  QWEN_ATT_TILE=8  QWEN_PF_PROFILE=1   04: QWEN_PF_ATT=3
//   QWEN_TRACE=<pos> writes that step's per-block timeline to mega_trace.bin (scripts/analyze_trace.py)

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

constexpr int kCons = 7;                     // consumer warps per block
constexpr int kConsThreads = kCons * 32;     // 224
constexpr int kThreads = kConsThreads + 96;  // + producer warp (0) + 2 L2 tail-toucher warps (8, 9)
constexpr int kSlots = 7;                    // smem ring depth (slot s is owned by consumer warp s)
constexpr int kChunk = 12288;                // bytes per ring slot (6 rows of K=1024, 3 of 2048, 2 of 3072)
constexpr int kNSplit = 10;                  // attention: sequence splits per kv head (80 blocks)
constexpr int kSyncEvery = 16;               // decode steps per kernel launch / host EOS check
constexpr int kMaxRowsPerSM = 16;
// 05: speculative decoding. A step processes M <= kMaxM tokens (the current token + up to kMaxM - 1
// drafted ones). kMaxM is bounded by smem: the K = 1024 stages keep all M input vectors in the 12 KB
// xs buffer at once (3 x 4 KB); o_proj / down_proj take one token per pass.
// 06: kMaxM = 6. The K = 1024 stages keep tokens 0..2 of a step in registers and tokens 3..5 in xs
// (gemv_stage_big); o_proj / down_proj split K so that M input slices fit xs (gemv_resid_m).
constexpr int kMaxM = 6;
constexpr int kMR = 3;                       // tokens held in registers by the K = 1024 stages
constexpr int kDescW = 12;                   // ints per step descriptor: pos, M, tok[kMaxM], n-gram
constexpr int kSpecPad = kMaxM * kSyncEvery + 8;  // positions a launch can run past max_new
constexpr int kAttTile = 8;                  // tokens per warp iteration in tiled decode attention (QWEN_ATT_TILE=8)            // o_proj / down rows per SM (1024 / #SMs, rounded up)

// smem: [0, 2048) mbarriers and small per-block state (offsets below); then the ring, then the input
// vector xs. 06: 2 KB (05: 1 KB) for kMaxM-sized scratch.
constexpr int kSmemBar = 2048;
constexpr int kOffRed = 256;                 // float [kMaxM][kCons]   RMSNorm partial sums
constexpr int kOffDscr = 448;                // int [kCons]            draft search reduction
constexpr int kOffPhase = 480;               // int                    stages done (-> toucher)
constexpr int kOffStop = 484;                // int                    sequence ended (-> producer / toucher)
constexpr int kOffSt = 512;                  // int [16]               step: pos, M, tok[kMaxM], n-gram, stop
constexpr int kOffBase = 640;                // float [kMaxM][kMaxRowsPerSM]  residual bases
constexpr int kOffSink = 2040, kOffTrace = 2044;  // toucher sink, trace dependency word
constexpr int kStNg = 2 + kMaxM, kStStop = 3 + kMaxM;  // st[] indices: n-gram length, stop flag
static_assert(kOffRed + kMaxM * kCons * 4 <= kOffDscr && kOffDscr + kCons * 4 <= kOffPhase, "smem map");
static_assert(kStStop < 16 && kOffSt + 64 <= kOffBase && kOffBase + kMaxM * kMaxRowsPerSM * 4 <= kOffSink, "smem map");
constexpr int kSmemRing = kSlots * kChunk;            // 86016
constexpr int kSmemXs = kI * 4;                       // 12288: input vector (largest K = 3072)
constexpr int kSmemTotal = kSmemBar + kSmemRing + kSmemXs;  // 100352 (<= 101376 opt-in on sm_120)
static_assert(kSlots == kCons, "slot s is owned by consumer warp s");

// LL tags: every activation word is (tag << 32 | fp32 bits); tag identifies (pos, layer, producer).
enum { kTagQKV = 0, kTagPart = 1, kTagAtt = 2, kTagO = 3, kTagGU = 4, kTagDown = 5 };
__host__ __device__ __forceinline__ unsigned ll_tag(int pos, int l, int what) {
    return 1u + ((unsigned)pos * kL + (unsigned)l) * 8u + (unsigned)what;  // 0 = never written
}

struct LayerDev {
    const bf16 *qkv, *o, *gate, *up, *down;     // qkv = q_proj base (q|k|v contiguous)
    const bf16 *ln1, *ln2, *qn, *kn;
};
__constant__ LayerDev c_layers[kL];  // per-layer pointers: uniform reads -> constant memory

using u64 = unsigned long long;
struct Params {
    const bf16* embed;
    const bf16* lm_head;
    const bf16* final_norm;
    u64 *x, *qkv, *att, *act, *part;  // LL activation buffers (part: [kNH][kNSplit][kD + 2])
    float* logits;
    bf16 *kc, *vc;                    // [L][max_seq][kKV]
    const float2* rope;               // [max_seq][kD/2] (cos, sin)
    const int* prompt;
    u64* keys;                        // [cap][kMaxM] packed argmax per (step, token slot)
    int* out;                         // generated tokens (out[t - prompt_len] = token at position t)
    unsigned* step_cnt;               // per-step grid barrier counter
    const uint8_t *pin_lo, *pin_hi;   // L2 evict_last byte range
    size_t kv_layer_stride;           // elements
    int prompt_len, pos0, n_steps, vocab;  // pos0 = first STEP index g of this launch (05: a step can
                                           // advance the position by up to kMaxM; g == pos without spec)
    float eps, scale;
    int l2_tail;                      // L2 tail toucher on/off (QWEN_L2_TAIL, default 1)
    int inflight;                     // max outstanding TMA chunk loads per SM (QWEN_INFLIGHT)
    int kv_touch;                     // toucher also pulls the next layer's KV rows (QWEN_KV_TOUCH)
    u64* trace;                       // optional timeline: [block][kTraceN] globaltimer stamps
    int trace_pos;                    // position whose step is traced
    // --- 03 additions ---
    int xs_mode;                      // QWEN_XS: 0 = 02 layout (2-way bank conflict), 1 = permuted smem,
                                      //          2 = permuted smem + xs held in registers per stage
    size_t kv_tok, kv_head;           // KV element strides: position, kv head (QWEN_KV_LAYOUT)
    int att_tile;                     // QWEN_ATT_TILE: tokens per warp iteration in decode attention (1 or 8)
    // --- 05 additions ---
    const float* l0tab;               // QWEN_L0_TABLE: [vocab][kQKV] layer-0 QKV outputs (host-mapped or
                                      // device); nullptr = stream layer 0's QKV weights as before
    int* seq;                         // [cap] token at each position (prompt, then accepted tokens)
    int* desc;                        // [cap][kDescW] per step: pos, M, input tokens
    int* last_pos;                    // position of the last emitted token (host reads it)
    int spec_k;                       // QWEN_SPEC_K: max drafted tokens per step (0 = off, <= kMaxM - 1)
    int spec_nmin, spec_nmax;         // n-gram lengths searched (QWEN_SPEC_NMIN / NMAX)
    int spec_policy;                  // QWEN_SPEC_POLICY: 0 = always spec_k drafts, 1 = min(spec_k, n)
    int cap;                          // positions allocated (max_seq + kSpecPad)
    int stop_pos;                     // stop once a token at this position is emitted (max_new)
    int eos[4], n_eos;                // ... or an EOS (n_eos = 0 with --ignore-eos)
    int* steps_done;                  // steps actually run by the last launch (host stats)
    // --- 06 additions ---
    int ksplit;                       // QWEN_KSPLIT: o_proj / down for all M tokens in one K-split pass
    int spec_nbig;                    // QWEN_SPEC_NBIG: n-gram length for long drafts (QWEN_SPEC_POLICY=2)
};
constexpr int kPartW = kD + 2;  // LL words per (head, split) partial: acc[128], m, l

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
// 1-D TMA: global -> shared, completion counted on an mbarrier, with an L2 cache policy
__device__ __forceinline__ void tma_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
        :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
__device__ __forceinline__ uint64_t policy_evict_first() {
    uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t policy_evict_last() {
    uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint2 ld_stream_u2(const void* p, uint64_t pol) {  // L2-only, evict_first
    uint2 v;
    asm volatile("ld.global.cg.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
    return v;
}

// LL protocol (as in NCCL): an aligned 8-byte relaxed store is single-copy atomic, so a reader
// that sees the expected tag also sees the value -- no fence or counter needed per dependency.
__device__ __forceinline__ void st_ll(u64* p, float v, unsigned tag) {
    u64 w = ((u64)tag << 32) | __float_as_uint(v);
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(w) : "memory");
}
__device__ __forceinline__ u64 ld_ll_raw(const u64* p) {
    u64 w; asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(w) : "l"(p) : "memory"); return w;
}
__device__ __forceinline__ float ll_wait(const u64* p, u64 w, unsigned tag) {  // re-poll until tagged
    while ((unsigned)(w >> 32) != tag) w = ld_ll_raw(p);
    return __uint_as_float((unsigned)w);
}
__device__ __forceinline__ float ld_ll(const u64* p, unsigned tag) { return ll_wait(p, ld_ll_raw(p), tag); }
// 06: wait for N words loaded up front. ll_wait on each word in turn re-polls one word per L2 round
// trip, so a block that arrives before its producers pays one round trip PER stale word (14 words
// per thread at M = 3: ~10 us, measured). Here every round re-issues the loads of all stale words at
// once. addr(j) = address of word j, or nullptr if this thread has no word j.
#ifndef QWEN_LL_BATCH
#define QWEN_LL_BATCH 1
#endif
template <int N, typename Addr>
__device__ __forceinline__ void ll_wait_all(u64 (&w)[N], Addr&& addr, unsigned tag) {
#if QWEN_LL_BATCH
    for (;;) {
        bool stale = false;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const u64* a = addr(j);
            if (a && (unsigned)(w[j] >> 32) != tag) { stale = true; w[j] = ld_ll_raw(a); }
        }
        if (!stale) break;
    }
#else
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const u64* a = addr(j);
        if (a) w[j] = ((u64)tag << 32) | __float_as_uint(ll_wait(a, w[j], tag));
    }
#endif
}
__device__ __forceinline__ float ll_val(u64 w) { return __uint_as_float((unsigned)w); }

// Once-per-step grid barrier (KV-cache rows and the argmax must be visible to the next step).
__device__ __forceinline__ void red_release_add(unsigned* p, unsigned v) {
    asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {
    unsigned v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
// barrier among the consumer warps only (the producer warp never joins)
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
// 05: warp_sum of 8 values at once (reduce-scatter butterfly + broadcast): 17 shuffles instead of
// 8 x 5 = 40. Every sum is formed by the same pairing as warp_sum (xor 16, 8, 4, 2, 1; each step
// `mine + partner's`), and float addition is commutative, so each result is bit-identical to
// warp_sum(v[j]). Decode attention is bound by shuffle throughput (~1 warp shuffle / clock / SM).
#ifndef QWEN_SUM8
#define QWEN_SUM8 1
#endif
__device__ __forceinline__ void warp_sum8(float (&v)[8]) {
    const int lane = threadIdx.x & 31;
    const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
    float a[4], b[2], c;
#pragma unroll
    for (int i = 0; i < 4; ++i) {  // xor 16: keep tokens 0-3 (bit4 = 0) or 4-7 (bit4 = 1)
        const float keep = b4 ? v[i + 4] : v[i], send = b4 ? v[i] : v[i + 4];
        a[i] = keep + __shfl_xor_sync(0xffffffff, send, 16);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {  // xor 8
        const float keep = b3 ? a[i + 2] : a[i], send = b3 ? a[i] : a[i + 2];
        b[i] = keep + __shfl_xor_sync(0xffffffff, send, 8);
    }
    {  // xor 4
        const float keep = b2 ? b[1] : b[0], send = b2 ? b[0] : b[1];
        c = keep + __shfl_xor_sync(0xffffffff, send, 4);
    }
    c += __shfl_xor_sync(0xffffffff, c, 2);
    c += __shfl_xor_sync(0xffffffff, c, 1);
    // lane holds the sum of token (bit4, bit3, bit2) -> broadcast all 8
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = __shfl_sync(0xffffffff, c, ((j & 4) << 2) | ((j & 2) << 2) | ((j & 1) << 2));
}
__device__ __forceinline__ uint32_t float_to_ordered(float f) {
    uint32_t b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ int key_to_token(u64 k) { return (int)(0xFFFFFFFFu - (uint32_t)(k & 0xFFFFFFFFull)); }

// ---- timeline tracing (QWEN_TRACE=<pos>) ----
constexpr int kTraceN = 512;
__device__ __forceinline__ u64 gtime() {
    u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}
// BAR.SYNC is DEFER_BLOCKING: a timer read right after a barrier can issue before the barrier
// completes. A preceding shared-memory load does wait, so read the timer after one.
__device__ __forceinline__ u64 gtime_sync() {
    extern __shared__ __align__(128) uint8_t smem[];
    unsigned v = *reinterpret_cast<volatile unsigned*>(smem + kOffTrace);
    u64 t;
    asm volatile("{ .reg .u32 d; mov.u32 d, %1; mov.u64 %0, %%globaltimer; }" : "=l"(t) : "r"(v));
    return t;
}
// consumer events (thread 32): l*10 + {0 QKV in, 1 QKV done, 2 attn in, 3 attn done, 4 O in,
//   5 O done, 6 GU in, 7 GU done, 8 down in, 9 down done}, 280 LM in, 281 LM done ("in" = inputs
//   staged in smem; "done" = thread 32's warp done -- the block is done at the next "in").
// 06 attention events (first query group only): 300 + 4l + {3 attn_queries entry, 0 q staged
//   (normed + roped), 1 KV walk done, 2 warp merges done}, 420 + l attention() entry, 450 + l before
//   the query groups, 478 + l q words valid.
#define TR(e) do { if (p.trace && g == p.trace_pos && threadIdx.x == 32) \
                       p.trace[blockIdx.x * kTraceN + (e)] = gtime_sync(); } while (0)

// ---------------------------------------------------------------------------
// Work partition: each stage's rows ("units") are split into one contiguous range per SM.
// The SM that gets the extra unit rotates per stage, so per-SM DRAM bytes stay balanced.
// Producer and consumers call the same functions, so they agree on the chunk sequence.
// ---------------------------------------------------------------------------
enum { kStQKV = 0, kStO = 1, kStGU = 2, kStDown = 3 };
__device__ __forceinline__ void unit_range(int units, int rot, int& r0, int& r1) {
    // 05: 32-bit math (u * units < 85 * 151936 < 2^31); the 64-bit division of 02-04 is a ~100-instruction
    // software routine, called at every GEMV stage
    const unsigned G = gridDim.x, u = (blockIdx.x + rot) % G;
    r0 = (int)(u * (unsigned)units / G);
    r1 = (int)((u + 1) * (unsigned)units / G);
}
__device__ __forceinline__ int stage_rot(int stage, int l) { return (stage * 23 + l * 11) % gridDim.x; }

// ---------------------------------------------------------------------------
// Weight schedule: the fixed sequence of chunks this SM consumes, for every stage of every step
// of the launch. Producer (TMA into the ring) and L2 toucher walk the same sequence; consumers
// mirror it with unit_range(). visit(src0, bytes0, src1, bytes1) per chunk; on_layer(l, pos)
// before each layer's chunks.
// ---------------------------------------------------------------------------
template <typename Visit, typename OnLayer>
__device__ __forceinline__ void walk_schedule(const Params& p, Visit&& visit, OnLayer&& on_layer) {
    auto stream = [&](const bf16* W, int K, int units, int per, int rot) {  // rows of length K
        int r0, r1;
        unit_range(units, rot, r0, r1);
        for (int c = r0; c < r1; c += per) visit(W + (size_t)c * K, (uint32_t)(min(per, r1 - c) * K * 2), nullptr, 0u);
    };
    for (int step = 0; step < p.n_steps; ++step) {
        const int pos = p.pos0 + step;  // step index g (the weight schedule does not depend on M)
        for (int l = 0; l < kL; ++l) {
            const LayerDev& L = c_layers[l];
            on_layer(l, pos);
            if (!(l == 0 && p.l0tab)) stream(L.qkv, kH, kQKV, 6, stage_rot(kStQKV, l));  // 05: table
            stream(L.o, kQ, kH, 3, stage_rot(kStO, l));
            int r0, r1;  // gate rows c.. and up rows c.. share a slot
            unit_range(kI, stage_rot(kStGU, l), r0, r1);
            for (int c = r0; c < r1; c += 3) {
                uint32_t b = (uint32_t)(min(3, r1 - c) * kH * 2);
                visit(L.gate + (size_t)c * kH, b, L.up + (size_t)c * kH, b);
            }
            stream(L.down, kI, kH, 2, stage_rot(kStDown, l));
        }
        on_layer(kL, pos);
        if (pos >= p.prompt_len - 1) stream(p.lm_head, kH, p.vocab, 6, 0);
    }
}

// Producer (warp 0, lane 0): TMA every chunk into the smem ring. Waits only for free slots (and the
// in-flight cap), never for activations.
// 05: `stop` (smem) is set by the consumers when the sequence ends inside the launch (EOS / max_new):
// the producer stops issuing, waits for its loads in flight and exits.
__device__ void producer(const Params& p, uint8_t* ring, uint64_t* full, uint64_t* empty,
                         const volatile int* stop) {
    const uint64_t pf = policy_evict_first(), pl = policy_evict_last();
    int k = 0;
    walk_schedule(p, [&](const bf16* s0, uint32_t b0, const bf16* s1, uint32_t b1) {
        if (*stop) return;
        const int s = k % kSlots;
        if (k >= kSlots)
            while (!mbar_try(&empty[s], ((k / kSlots) - 1) & 1))
                if (*stop) return;
        // In-flight cap: at most p.inflight TMA loads outstanding (the ring still buffers 7 chunks).
        // With all 7 in flight on every SM, the DRAM queue is so deep that L2 *hits* -- the LL
        // handoffs on the critical path -- wait several us behind it (bench/ll_fanin.cu).
        if (k >= p.inflight) {
            const int kk = k - p.inflight;
            mbar_wait(&full[kk % kSlots], (kk / kSlots) & 1);
        }
        mbar_expect_tx(&full[s], b0 + b1);
        uint8_t* dst = ring + (size_t)s * kChunk;
        auto pol = [&](const void* a) {
            return ((const uint8_t*)a >= p.pin_lo && (const uint8_t*)a < p.pin_hi) ? pl : pf;
        };
        tma_load(dst, s0, b0, &full[s], pol(s0));
        if (b1) tma_load(dst + b0, s1, b1, &full[s], pol(s1));
        ++k;
    }, [](int, int) {});
    for (int kk = max(0, k - p.inflight); kk < k; ++kk) mbar_wait(&full[kk % kSlots], (kk / kSlots) & 1);
}

// L2 tail toucher (warps 8-9). The ring holds 7 chunks, so when a stage opens only its first 7
// chunks can already be on chip; the rest (the "tail": ~62 KB/SM of gate/up, ~16 KB/SM of QKV)
// is requested only then, as a GPU-wide DRAM burst on the critical path. The toucher reads exactly
// those tails into L2 *while the consumers wait on a dependency*:
//   after this block's QKV stage -> gate/up tail (fetched during attention + o_proj)
//   after this block's gate/up   -> next layer's KV rows + QKV tail (fetched during down_proj)
// so the later TMA loads (and the attention's KV loads) hit L2. Reads must be real register loads: prefetch.global.L2, cp.async.bulk.prefetch.L2
// and even cp.async were measured not to leave the data in L2 on this GPU (bench/l2_prefetch.cu).
// One 4 B ld.global.cg per 32 B sector is enough: a warp instruction covers 1 KB. kTouchWarps warps
// split each range in 1 KB blocks with kTouchB loads in flight per lane, so a whole gate/up tail
// (<= 72 KB/SM) is requested at once -- DRAM latency under load is several us, so a shallow
// toucher falls behind the consumers and is useless.
constexpr int kTouchWarps = 2, kTouchB = 36;
__device__ __forceinline__ void touch_range(unsigned& acc, const bf16* src, size_t bytes, int tw, int lane) {
    const char* c = reinterpret_cast<const char*>(src);
    for (size_t o0 = (size_t)tw * 1024; o0 < bytes; o0 += (size_t)kTouchWarps * kTouchB * 1024) {
        unsigned v[kTouchB];
#pragma unroll
        for (int u = 0; u < kTouchB; ++u) {
            size_t o = o0 + (size_t)u * kTouchWarps * 1024 + lane * 32;
            v[u] = o < bytes ? __ldcg(reinterpret_cast<const unsigned*>(c + o)) : 0u;
        }
#pragma unroll
        for (int u = 0; u < kTouchB; ++u) acc ^= v[u];
    }
}
// The loaded values must actually be consumed right after each touch: if only the end of the
// function uses them, the loads do not complete in time (measured: no effect at all). A shared-
// memory store of the xor makes the warp wait for every load of the touch.
__device__ void l2_tail_toucher(const Params& p, const volatile int* cons_phase, volatile unsigned* sink,
                                const volatile int* cur_pos, const volatile int* stop) {
    const int lane = threadIdx.x & 31, tw = (threadIdx.x - 32 - kConsThreads) >> 5;
    unsigned acc = 0;
    int ph = 0;
    // wait until the consumers reach phase ph; returns false if they are already past it
    // (touching now would be too late to help)
    bool quit = false;
    auto wait_phase = [&]() -> bool {
        ++ph;
        int cur = 0;
        if (lane == 0) {
            while ((cur = *cons_phase) < ph) {
                if (*stop) { cur = -1; break; }
                __nanosleep(64);
            }
        }
        cur = __shfl_sync(0xffffffff, cur, 0);
        quit = cur < 0;
        return cur == ph;
    };
    for (int step = 0; step < p.n_steps; ++step) {
        for (int l = 0; l < kL; ++l) {
            int r0, r1;
            bool on_time = wait_phase();  // this block finished QKV(l)
            if (quit) return;
            unit_range(kI, stage_rot(kStGU, l), r0, r1);
            int c0 = r0 + kSlots * 3;  // rows beyond the first 7 chunks of 3 rows
            if (on_time && c0 < r1) {
                touch_range(acc, c_layers[l].gate + (size_t)c0 * kH, (size_t)(r1 - c0) * kH * 2, tw, lane);
                touch_range(acc, c_layers[l].up + (size_t)c0 * kH, (size_t)(r1 - c0) * kH * 2, tw, lane);
                *sink = acc;  // wait for the loads
            }
            on_time = wait_phase();  // this block finished gate/up(l)
            if (quit) return;
            const int nl = l + 1 < kL ? l + 1 : (step + 1 < p.n_steps ? 0 : -1);
            if (on_time && nl >= 0 && p.kv_touch && blockIdx.x < kNKV * kNSplit) {
                // KV rows the next layer's attention on this block will read (positions < its pos)
                // 05: the step's position comes from the consumers (smem); the next step's is unknown
                // before its argmax, so pos + 1 (exact without spec) -- it only picks rows to touch
                const int npos = *cur_pos + (nl == 0 ? 1 : 0);
                const int kvh = blockIdx.x % kNKV, split = blockIdx.x / kNKV;
                const int T = npos + 1, cl = (T + kNSplit - 1) / kNSplit, t0 = split * cl;
                const int t1 = min(t0 + cl, npos);
                const char* kc = reinterpret_cast<const char*>(p.kc + nl * p.kv_layer_stride + kvh * p.kv_head);
                const char* vc = reinterpret_cast<const char*>(p.vc + nl * p.kv_layer_stride + kvh * p.kv_head);
                // a 256 B row slice = 8 sectors: lane -> row tb + lane/8 (+8 per u), sector lane%8
                for (int tb = t0 + tw * 4; tb < t1; tb += kTouchWarps * 4 * kTouchB / 2) {
                    unsigned v[kTouchB];
#pragma unroll
                    for (int u = 0; u < kTouchB / 2; ++u) {
                        int tt = tb + u * kTouchWarps * 4 + (lane >> 3);
                        bool ok = tt < t1;
                        size_t o = (size_t)tt * p.kv_tok * 2 + (lane & 7) * 32;
                        v[2 * u] = ok ? __ldcg(reinterpret_cast<const unsigned*>(kc + o)) : 0u;
                        v[2 * u + 1] = ok ? __ldcg(reinterpret_cast<const unsigned*>(vc + o)) : 0u;
                    }
#pragma unroll
                    for (int u = 0; u < kTouchB; ++u) acc ^= v[u];
                }
                *sink = acc;
            }
            if (on_time && nl >= 0 && !(nl == 0 && p.l0tab)) {
                unit_range(kQKV, stage_rot(kStQKV, nl), r0, r1);
                c0 = r0 + kSlots * 6;
                if (c0 < r1) {
                    touch_range(acc, c_layers[nl].qkv + (size_t)c0 * kH, (size_t)(r1 - c0) * kH * 2, tw, lane);
                    *sink = acc;  // wait for the loads
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Consumer helpers
// ---------------------------------------------------------------------------
// xs smem layout (03, QWEN_XS >= 1). dot_smem gives lane `lane` the 8 consecutive elements
// lane*8..lane*8+7 of every 256-element block (to match its 16 B weight load). In the plain layout
// the two float4 reads are 32 B apart per lane -> lanes 4 apart share banks (2-way conflict, 16
// wavefronts per 256 elements instead of 8). The permuted layout stores logical float4 g of a
// 256-block at (g & 1) * 32 + (g >> 1), so each of the two reads is 32 lanes x 16 B contiguous.
// Same per-lane values in the same order -> bit-identical results.
__device__ __forceinline__ int xs_phys4(int g, bool perm) {  // logical float4 index -> stored index
    return perm ? ((g & ~63) | ((g & 1) << 5) | ((g & 63) >> 1)) : g;
}

// xs[0..K) = f(input) staged in smem; input = LL activation words with `tag` (all loads issued
// before any tag check) or a bf16 embedding row; f = optional RMSNorm * norm_w.
template <int K>
__device__ __forceinline__ void load_xs(float* xs, const u64* src, unsigned tag, const bf16* emb_row,
                                        const bf16* norm_w, float eps, float* red, bool perm) {
    const int t = threadIdx.x - 32;
    float ss = 0.f;
    if (emb_row) {
        for (int i = t; i < K / 4; i += kConsThreads) {
            uint2 r = __ldg(reinterpret_cast<const uint2*>(emb_row) + i);
            float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&r.x));
            float2 b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&r.y));
            reinterpret_cast<float4*>(xs)[xs_phys4(i, perm)] = make_float4(a.x, a.y, b.x, b.y);
            ss += a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y;
        }
    } else {
        constexpr int NW = (K + kConsThreads - 1) / kConsThreads;
        u64 w[NW];
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            int i = t + j * kConsThreads;
            if (i < K) w[j] = ld_ll_raw(src + i);
        }
        ll_wait_all(w, [&](int j) { int i = t + j * kConsThreads; return i < K ? src + i : nullptr; }, tag);
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            int i = t + j * kConsThreads;
            if (i < K) {
                float v = ll_val(w[j]);
                xs[xs_phys4(i >> 2, perm) * 4 + (i & 3)] = v;
                ss += v * v;
            }
        }
    }
    if (norm_w) {
        ss = warp_sum(ss);
        if ((threadIdx.x & 31) == 0) red[(threadIdx.x >> 5) - 1] = ss;
        cons_sync();
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < kCons; ++w) tot += red[w];  // fixed order -> deterministic
        const float r = rsqrtf(tot / K + eps);
        for (int i = t; i < K / 4; i += kConsThreads) {
            float4* q = reinterpret_cast<float4*>(xs) + xs_phys4(i, perm);
            float4 v = *q;
            uint2 nr = __ldg(reinterpret_cast<const uint2*>(norm_w) + i);
            float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&nr.x));
            float2 b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&nr.y));
            v.x *= r * a.x; v.y *= r * a.y; v.z *= r * b.x; v.w *= r * b.y;
            *q = v;
        }
    }
    cons_sync();
}

// 05: load_xs for the M tokens of a step (K = kH stages): xs[m*K..] = f(input of token m), input =
// LL words src[m*K..] or the embedding row of tok[m]. All LL loads of all tokens are issued before
// any tag check, and the M RMSNorm reductions share one barrier. Per token the arithmetic and its
// order are exactly load_xs's (same per-thread element order, same fixed-order warp total).
template <int M>
__device__ __forceinline__ void load_xs_m(float* xs, const u64* src, unsigned tag, const bf16* emb,
                                          const int* tok, const bf16* norm_w, float eps, float* red,
                                          bool perm) {
    constexpr int K = kH, NW = (K + kConsThreads - 1) / kConsThreads;
    const int t = threadIdx.x - 32;
    float ss[M];
    if (emb) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            ss[m] = 0.f;
            const bf16* er = emb + (size_t)tok[m] * K;
            float* xm = xs + m * K;
            for (int i = t; i < K / 4; i += kConsThreads) {
                uint2 r = __ldg(reinterpret_cast<const uint2*>(er) + i);
                float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&r.x));
                float2 b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&r.y));
                reinterpret_cast<float4*>(xm)[xs_phys4(i, perm)] = make_float4(a.x, a.y, b.x, b.y);
                ss[m] += a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y;
            }
        }
    } else {
        u64 w[M][NW];
#pragma unroll
        for (int m = 0; m < M; ++m) {
#pragma unroll
            for (int j = 0; j < NW; ++j) {
                int i = t + j * kConsThreads;
                if (i < K) w[m][j] = ld_ll_raw(src + (size_t)m * K + i);
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m)
            ll_wait_all(w[m], [&](int j) { int i = t + j * kConsThreads; return i < K ? src + (size_t)m * K + i : nullptr; }, tag);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            ss[m] = 0.f;
#pragma unroll
            for (int j = 0; j < NW; ++j) {
                int i = t + j * kConsThreads;
                if (i < K) {
                    float v = ll_val(w[m][j]);
                    xs[m * K + xs_phys4(i >> 2, perm) * 4 + (i & 3)] = v;
                    ss[m] += v * v;
                }
            }
        }
    }
    if (norm_w) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float s2 = warp_sum(ss[m]);
            if ((threadIdx.x & 31) == 0) red[m * kCons + (threadIdx.x >> 5) - 1] = s2;
        }
        cons_sync();
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float tot = 0.f;
#pragma unroll
            for (int w2 = 0; w2 < kCons; ++w2) tot += red[m * kCons + w2];  // fixed order -> deterministic
            const float r = rsqrtf(tot / K + eps);
            for (int i = t; i < K / 4; i += kConsThreads) {
                float4* q = reinterpret_cast<float4*>(xs + m * K) + xs_phys4(i, perm);
                float4 v = *q;
                uint2 nr = __ldg(reinterpret_cast<const uint2*>(norm_w) + i);
                float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&nr.x));
                float2 b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&nr.y));
                v.x *= r * a.x; v.y *= r * a.y; v.z *= r * b.x; v.w *= r * b.y;
                *q = v;
            }
        }
    }
    cons_sync();
}

// residual bases for this SM's rows [r0, r1) of a residual stage, fetched in parallel
// (base = embedding row at layer 0's o_proj, else the tagged x words)
__device__ __forceinline__ void load_base(float* base, int r0, int r1, const u64* x, unsigned tag,
                                          const bf16* emb_row) {
    const int t = threadIdx.x - 32;
    if (t < r1 - r0) base[t] = emb_row ? __bfloat162float(emb_row[r0 + t]) : ld_ll(x + r0 + t, tag);
}

// 8 products of one 16 B weight load, summed in the order of ../01 dot_row
__device__ __forceinline__ float dot8(uint4 wv, float4 x0, float4 x1) {
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float2 a = __bfloat1622float2(w2[0]), b = __bfloat1622float2(w2[1]);
    float2 c = __bfloat1622float2(w2[2]), d = __bfloat1622float2(w2[3]);
    return a.x * x0.x + a.y * x0.y + b.x * x0.z + b.y * x0.w +
           c.x * x1.x + c.y * x1.y + d.x * x1.z + d.y * x1.w;
}
// dot(bf16 row in smem, xs in smem), reduced across the warp (same order as ../01 dot_row).
// perm: xs in the permuted layout (see xs_phys4) -> conflict-free float4 reads.
template <int K>
__device__ __forceinline__ float dot_smem(const bf16* w, const float* xs, int lane, bool perm) {
    const float4* x4 = reinterpret_cast<const float4*>(xs);
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < K / 256; ++i) {
        uint4 wv = *reinterpret_cast<const uint4*>(w + i * 256 + lane * 8);
        float4 x0 = perm ? x4[i * 64 + lane] : x4[i * 64 + lane * 2];
        float4 x1 = perm ? x4[i * 64 + 32 + lane] : x4[i * 64 + lane * 2 + 1];
        acc += dot8(wv, x0, x1);
    }
    return warp_sum(acc);
}
// same dot with this lane's xs slice in registers (xr[2i], xr[2i+1] = elements i*256 + lane*8 ..+8)
template <int K>
__device__ __forceinline__ float dot_reg(const bf16* w, const float4* xr, int lane) {
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < K / 256; ++i) {
        uint4 wv = *reinterpret_cast<const uint4*>(w + i * 256 + lane * 8);
        acc += dot8(wv, xr[2 * i], xr[2 * i + 1]);
    }
    return warp_sum(acc);
}

enum { kModeStore = 0, kModeResid = 1, kModeGU = 2, kModeLM = 3 };

// One GEMV stage on this SM: walk the same chunk sequence as the producer; warp `me` handles
// chunks k with k % kCons == me (always ring slot me).
//   kModeStore: y[r] = dot            kModeResid: y[r] = base[r - r0] + dot
//   kModeGU   : y[r] = silu(dot_gate) * dot_up       kModeLM: logits[r] = dot, track argmax
// Outputs are LL words with `tag` (LM: plain fp32 logits).
// 05: release = false keeps the chunks in the ring (the next pass of the same stage, for the next
// token of the step, reads them again). Needs <= kSlots chunks per SM for that stage (o/down: <= 7).
#ifndef QWEN_ROW_ILP
#define QWEN_ROW_ILP 1
#endif
// 05 (QWEN_ROW_ILP=1): all rows of a chunk are dotted first and stored afterwards. Each row's dot is
// a serial dependency chain (8-term dot8 sums accumulated block by block, then warp_sum); with the
// LL store (asm volatile, memory clobber) between rows the compiler could not overlap the chains.
// Same per-row arithmetic -> bit-identical results.
template <int K, int MODE, int PER, typename Dot>
__device__ __forceinline__ void gemv_rows(int units, int rot, int& k,
                                          const uint8_t* ring, uint64_t* full, uint64_t* empty,
                                          u64* y, unsigned tag, const float* base, float* logits,
                                          float& best, int& best_i, Dot&& dot, bool release = true) {
    const int lane = threadIdx.x & 31, me = (threadIdx.x >> 5) - 1;
    constexpr int per = PER;
    int r0, r1;
    unit_range(units, rot, r0, r1);
    for (int c = r0; c < r1; c += per, ++k) {
        if (k % kCons != me) continue;
        const int s = k % kSlots, n = min(per, r1 - c);
        mbar_wait(&full[s], (k / kSlots) & 1);
        const bf16* w = reinterpret_cast<const bf16*>(ring + (size_t)s * kChunk);
#if QWEN_ROW_ILP
        if (n == PER) {  // full chunk: independent row chains
            float a[PER], b[PER];
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                a[j] = dot(w + (size_t)j * K);
                if constexpr (MODE == kModeGU) b[j] = dot(w + (size_t)(PER + j) * K);
            }
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const int row = c + j;
                if constexpr (MODE == kModeGU) {
                    if (lane == 0) st_ll(y + row, a[j] / (1.f + expf(-a[j])) * b[j], tag);
                } else if constexpr (MODE == kModeResid) {
                    if (lane == 0) st_ll(y + row, base[row - r0] + a[j], tag);
                } else if constexpr (MODE == kModeStore) {
                    if (lane == 0) st_ll(y + row, a[j], tag);
                } else {
                    if (lane == 0) logits[row] = a[j];
                    if (a[j] > best) { best = a[j]; best_i = row; }  // rows ascend -> first index on ties
                }
            }
            __syncwarp();
            if (release && lane == 0) mbar_arrive(&empty[s]);
            continue;
        }
#endif
        for (int j = 0; j < n; ++j) {
            const int row = c + j;
            float a = dot(w + (size_t)j * K);
            if constexpr (MODE == kModeGU) {
                float b = dot(w + (size_t)(n + j) * K);
                if (lane == 0) st_ll(y + row, a / (1.f + expf(-a)) * b, tag);
            } else if constexpr (MODE == kModeResid) {
                if (lane == 0) st_ll(y + row, base[row - r0] + a, tag);
            } else if constexpr (MODE == kModeStore) {
                if (lane == 0) st_ll(y + row, a, tag);
            } else {
                if (lane == 0) logits[row] = a;
                if (a > best) { best = a; best_i = row; }  // rows ascend -> first index on ties
            }
        }
        __syncwarp();
        if (release && lane == 0) mbar_arrive(&empty[s]);
    }
}

template <int K, int MODE, int PER>
__device__ __forceinline__ void gemv_stage(int units, int rot, int& k, const float* xs,
                                           const uint8_t* ring, uint64_t* full, uint64_t* empty,
                                           u64* y, unsigned tag, const float* base, float* logits,
                                           float& best, int& best_i, int xs_mode, bool release = true) {
    const int lane = threadIdx.x & 31;
    if (xs_mode == 2) {  // this lane's xs slice -> registers once per stage (K/32 floats)
        float4 xr[K / 128];
        const float4* x4 = reinterpret_cast<const float4*>(xs);
#pragma unroll
        for (int i = 0; i < K / 256; ++i) { xr[2 * i] = x4[i * 64 + lane]; xr[2 * i + 1] = x4[i * 64 + 32 + lane]; }
        gemv_rows<K, MODE, PER>(units, rot, k, ring, full, empty, y, tag, base, logits, best, best_i,
                                [&](const bf16* w) { return dot_reg<K>(w, xr, lane); }, release);
    } else {
        const bool perm = xs_mode == 1;
        gemv_rows<K, MODE, PER>(units, rot, k, ring, full, empty, y, tag, base, logits, best, best_i,
                                [&](const bf16* w) { return dot_smem<K>(w, xs, lane, perm); }, release);
    }
}

// 05: a K = 1024 stage (QKV, gate/up, lm_head) for the M tokens of a step in one pass. xs holds M
// vectors of kH floats (permuted layout); each lane keeps its slice of all of them in registers and
// every weight row is loaded from the ring once for the M dots. Per token the arithmetic is exactly
// dot_reg's (same dot8 order, same warp_sum), so a token's result does not depend on M.
// ldy: LL words between the tokens' outputs.
template <int M, int MODE>
__device__ __forceinline__ void gemv_stage_m(int units, int per, int rot, int& k, const float* xs,
                                             const uint8_t* ring, uint64_t* full, uint64_t* empty,
                                             u64* y, int ldy, unsigned tag, float* logits,
                                             float (&best)[kMaxM], int (&best_i)[kMaxM]) {
    constexpr int K = kH, NI = K / 256;
    const int lane = threadIdx.x & 31, me = (threadIdx.x >> 5) - 1;
    float4 xr[M][2 * NI];
    const float4* x4 = reinterpret_cast<const float4*>(xs);
#pragma unroll
    for (int m = 0; m < M; ++m) {
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            xr[m][2 * i] = x4[m * (K / 4) + i * 64 + lane];
            xr[m][2 * i + 1] = x4[m * (K / 4) + i * 64 + 32 + lane];
        }
    }
    int r0, r1;
    unit_range(units, rot, r0, r1);
    for (int c = r0; c < r1; c += per, ++k) {
        if (k % kCons != me) continue;
        const int s = k % kSlots, n = min(per, r1 - c);
        mbar_wait(&full[s], (k / kSlots) & 1);
        const bf16* w = reinterpret_cast<const bf16*>(ring + (size_t)s * kChunk);
        for (int j = 0; j < n; ++j) {
            const int row = c + j;
            uint4 wa[NI], wb[NI];
#pragma unroll
            for (int i = 0; i < NI; ++i) wa[i] = *reinterpret_cast<const uint4*>(w + (size_t)j * K + i * 256 + lane * 8);
            if constexpr (MODE == kModeGU) {
#pragma unroll
                for (int i = 0; i < NI; ++i)
                    wb[i] = *reinterpret_cast<const uint4*>(w + (size_t)(n + j) * K + i * 256 + lane * 8);
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                {
                    float a = 0.f;
#pragma unroll
                    for (int i = 0; i < NI; ++i) a += dot8(wa[i], xr[m][2 * i], xr[m][2 * i + 1]);
                    a = warp_sum(a);
                    if constexpr (MODE == kModeGU) {
                        float b = 0.f;
#pragma unroll
                        for (int i = 0; i < NI; ++i) b += dot8(wb[i], xr[m][2 * i], xr[m][2 * i + 1]);
                        b = warp_sum(b);
                        if (lane == 0) st_ll(y + (size_t)m * ldy + row, a / (1.f + expf(-a)) * b, tag);
                    } else if constexpr (MODE == kModeStore) {
                        if (lane == 0) st_ll(y + (size_t)m * ldy + row, a, tag);
                    } else {
                        if (m == 0 && lane == 0) logits[row] = a;
                        if (a > best[m]) { best[m] = a; best_i[m] = row; }
                    }
                }
            }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[s]);
    }
}

// compile-time loop: f(std::integral_constant<int, i>) for i = B..E-1 (array indices stay constant,
// so register arrays are never demoted to local memory)
template <int B, int E, typename F>
__device__ __forceinline__ void static_for(F&& f) {
    if constexpr (B < E) { f(std::integral_constant<int, B>{}); static_for<B + 1, E>(f); }
}
// 06: input of a K = 1024 stage (RMSNorm) for M > kMR tokens. xs holds 3 vectors, so every thread keeps
// its raw elements of all M tokens in registers, the M norms are reduced together, and xs is written
// in two rounds: tokens 0..kMR-1 -> xs -> on_first() (each lane copies its slice to registers) ->
// tokens kMR..M-1 -> xs (read from smem by the GEMV). Per element the arithmetic is load_xs_m's:
// ss summed in the same per-thread order, the same fixed-order block total, x * (r * w) -- so the
// staged values are bit-identical (load_xs_m scales float4 groups in place; the product per element
// is the same). Needs the permuted layout and a norm.
template <int M, typename OnFirst>
__device__ __forceinline__ void load_xs_split(float* xs, const u64* src, unsigned tag, const bf16* emb,
                                              const int* tok, const bf16* norm_w, float eps, float* red,
                                              OnFirst&& on_first) {
    constexpr int K = kH, NW = (K + kConsThreads - 1) / kConsThreads, NE = (K / 4 + kConsThreads - 1) / kConsThreads;
    static_assert(M > kMR && M - kMR <= kMR, "two rounds of <= 3 vectors");
    const int t = threadIdx.x - 32;
    float ss[M], r[M];
    u64 w[M][NW];    // LL path: element t + j * 224 of token m
    uint2 eb[M][NE]; // embedding path: float4 group t + j * 224 of token m (4 bf16)
    if (emb) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            ss[m] = 0.f;
            const bf16* er = emb + (size_t)tok[m] * K;
#pragma unroll
            for (int j = 0; j < NE; ++j) {
                const int i = t + j * kConsThreads;
                if (i < K / 4) {
                    eb[m][j] = __ldg(reinterpret_cast<const uint2*>(er) + i);
                    float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&eb[m][j].x));
                    float2 b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&eb[m][j].y));
                    ss[m] += a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y;
                }
            }
        }
    } else {
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
            for (int j = 0; j < NW; ++j) {
                const int i = t + j * kConsThreads;
                if (i < K) w[m][j] = ld_ll_raw(src + (size_t)m * K + i);
            }
#pragma unroll
        for (int m = 0; m < M; ++m)
            ll_wait_all(w[m], [&](int j) { int i = t + j * kConsThreads; return i < K ? src + (size_t)m * K + i : nullptr; }, tag);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            ss[m] = 0.f;
#pragma unroll
            for (int j = 0; j < NW; ++j) {
                const int i = t + j * kConsThreads;
                if (i < K) { const float v = ll_val(w[m][j]); ss[m] += v * v; }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float s2 = warp_sum(ss[m]);
        if ((threadIdx.x & 31) == 0) red[m * kCons + (threadIdx.x >> 5) - 1] = s2;
    }
    cons_sync();
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float tot = 0.f;
#pragma unroll
        for (int w2 = 0; w2 < kCons; ++w2) tot += red[m * kCons + w2];  // fixed order -> deterministic
        r[m] = rsqrtf(tot / K + eps);
    }
    auto write = [&](auto mc, float* xm) {  // normalized token m -> xm (permuted layout)
        constexpr int m = decltype(mc)::value;
        if (emb) {
#pragma unroll
            for (int j = 0; j < NE; ++j) {
                const int i = t + j * kConsThreads;
                if (i < K / 4) {
                    float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&eb[m][j].x));
                    float2 b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&eb[m][j].y));
                    uint2 nr = __ldg(reinterpret_cast<const uint2*>(norm_w) + i);
                    float2 na = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&nr.x));
                    float2 nb = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&nr.y));
                    float4 v = make_float4(a.x, a.y, b.x, b.y);
                    v.x *= r[m] * na.x; v.y *= r[m] * na.y; v.z *= r[m] * nb.x; v.w *= r[m] * nb.y;
                    reinterpret_cast<float4*>(xm)[xs_phys4(i, true)] = v;
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < NW; ++j) {
                const int i = t + j * kConsThreads;
                if (i < K) {
                    float v = ll_val(w[m][j]);
                    v *= r[m] * __bfloat162float(norm_w[i]);
                    xm[xs_phys4(i >> 2, true) * 4 + (i & 3)] = v;
                }
            }
        }
    };
    static_for<0, kMR>([&](auto mc) { write(mc, xs + decltype(mc)::value * K); });
    cons_sync();
    on_first();
    cons_sync();
    static_for<kMR, M>([&](auto mc) { write(mc, xs + (decltype(mc)::value - kMR) * K); });
    cons_sync();
}

// 06: a K = 1024 stage (QKV, gate/up, lm_head) for M > kMR tokens. As gemv_stage_m, every weight row
// is loaded from the ring once for all M dots; tokens 0..kMR-1 come from registers, tokens kMR..M-1
// from xs (load_xs_split's second round). Per token the arithmetic is dot_reg's -> bit-identical.
template <int M, int MODE, typename Stage>
__device__ __forceinline__ void gemv_stage_big(int units, int per, int rot, int& k, const float* xs, Stage&& stage,
                                               const uint8_t* ring, uint64_t* full, uint64_t* empty,
                                               u64* y, int ldy, unsigned tag, float* logits,
                                               float (&best)[kMaxM], int (&best_i)[kMaxM]) {
    constexpr int K = kH, NI = K / 256;
    const int lane = threadIdx.x & 31, me = (threadIdx.x >> 5) - 1;
    float4 xr[kMR][2 * NI];
    const float4* x4 = reinterpret_cast<const float4*>(xs);
    stage([&] {
#pragma unroll
        for (int m = 0; m < kMR; ++m)
#pragma unroll
            for (int i = 0; i < NI; ++i) {
                xr[m][2 * i] = x4[m * (K / 4) + i * 64 + lane];
                xr[m][2 * i + 1] = x4[m * (K / 4) + i * 64 + 32 + lane];
            }
    });
    auto xv = [&](auto mc, int i, int h) -> float4 {  // this lane's float4 h of block i of token m
        constexpr int m = decltype(mc)::value;
        if constexpr (m < kMR) return xr[m][2 * i + h];
        else return x4[(m - kMR) * (K / 4) + i * 64 + h * 32 + lane];
    };
    int r0, r1;
    unit_range(units, rot, r0, r1);
    for (int c = r0; c < r1; c += per, ++k) {
        if (k % kCons != me) continue;
        const int s = k % kSlots, n = min(per, r1 - c);
        mbar_wait(&full[s], (k / kSlots) & 1);
        const bf16* w = reinterpret_cast<const bf16*>(ring + (size_t)s * kChunk);
        for (int j = 0; j < n; ++j) {
            const int row = c + j;
            uint4 wa[NI], wb[NI];
#pragma unroll
            for (int i = 0; i < NI; ++i) wa[i] = *reinterpret_cast<const uint4*>(w + (size_t)j * K + i * 256 + lane * 8);
            if constexpr (MODE == kModeGU) {
#pragma unroll
                for (int i = 0; i < NI; ++i)
                    wb[i] = *reinterpret_cast<const uint4*>(w + (size_t)(n + j) * K + i * 256 + lane * 8);
            }
            static_for<0, M>([&](auto mc) {
                constexpr int m = decltype(mc)::value;
                // gate and up chains interleaved per block: each x float4 is live for one block only
                // (each chain still adds its blocks in order -> same bits)
                float a = 0.f, b = 0.f;
#pragma unroll
                for (int i = 0; i < NI; ++i) {
                    const float4 x0 = xv(mc, i, 0), x1 = xv(mc, i, 1);
                    a += dot8(wa[i], x0, x1);
                    if constexpr (MODE == kModeGU) b += dot8(wb[i], x0, x1);
                }
                a = warp_sum(a);
                if constexpr (MODE == kModeGU) {
                    b = warp_sum(b);
                    if (lane == 0) st_ll(y + (size_t)m * ldy + row, a / (1.f + expf(-a)) * b, tag);
                } else if constexpr (MODE == kModeStore) {
                    if (lane == 0) st_ll(y + (size_t)m * ldy + row, a, tag);
                } else {
                    if (m == 0 && lane == 0) logits[row] = a;
                    if (a > best[m]) { best[m] = a; best_i[m] = row; }
                }
            });
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[s]);
    }
}

// M = 2..kMaxM as a compile-time constant
template <typename F>
__device__ __forceinline__ void dispatch_m(int M, F&& f) {
    static_assert(kMaxM == 6, "dispatch_m covers 2..6");
    switch (M) {
        case 2: f(std::integral_constant<int, 2>{}); break;
        case 3: f(std::integral_constant<int, 3>{}); break;
        case 4: f(std::integral_constant<int, 4>{}); break;
        case 5: f(std::integral_constant<int, 5>{}); break;
        default: f(std::integral_constant<int, 6>{}); break;
    }
}

// 06: o_proj / down_proj (+ residual) for the M tokens of a step in ONE pass over this SM's chunks.
// 05 ran one pass per token (restage xs, re-read every weight row from smem, M barriers + M LL
// round trips). The M input vectors (M * K floats) do not fit the 12 KB xs buffer together, so K is
// split into P parts of KP floats: part p stages elements [p*KP, (p+1)*KP) of all M inputs, and every
// lane keeps its PER x M dot accumulators in registers across the parts. A lane's accumulator still
// adds dot8(block i) for i = 0, 1, ..., K/256 - 1 in order -- exactly dot_reg's chain -- so the
// result of every (row, token) is bit-identical to the M = 1 path. The LL loads of part p+1 are
// issued before part p's dots, so the restaging latency hides behind them.
// Each warp owns at most one chunk of the stage (<= kCons chunks per SM, as in 05) and keeps it in
// its ring slot across the parts. Needs the permuted xs layout (QWEN_XS >= 1).
// largest part (multiple of 256 dividing K) whose M slices fit xs: K = 2048 -> 1024 (M <= 3), 512;
// K = 3072 -> 1536 (M = 2), 1024 (3), 768 (4), 512 (5, 6)
__host__ __device__ constexpr int ksplit_kp(int K, int M) {
    for (int kp = K; kp >= 256; kp -= 256)
        if (K % kp == 0 && M * kp <= kSmemXs / 4) return kp;
    return 0;
}
template <int K, int PER, int M, typename OnStaged>
__device__ __forceinline__ void gemv_resid_m(int units, int rot, int& k, float* xs, const u64* src,
                                             unsigned tag_in, const uint8_t* ring, uint64_t* full,
                                             uint64_t* empty, u64* y, unsigned tag, const float* base,
                                             OnStaged&& on_staged) {
    constexpr int KP = ksplit_kp(K, M);            // floats per token per part
    constexpr int P = K / KP, NB = KP / 256;       // parts, 256-blocks per part
    static_assert(KP > 0 && KP * P == K && KP % 256 == 0 && M * KP <= kSmemXs / 4, "K split");
    constexpr int NWORD = M * KP, NW = (NWORD + kConsThreads - 1) / kConsThreads;
    const int lane = threadIdx.x & 31, me = (threadIdx.x >> 5) - 1, t = threadIdx.x - 32;
    int r0, r1;
    unit_range(units, rot, r0, r1);
    int c = -1, s = 0, n = 0;
    unsigned par = 0;
    for (int cc = r0; cc < r1; cc += PER, ++k)
        if (k % kCons == me) { c = cc; s = k % kSlots; n = min(PER, r1 - cc); par = (k / kSlots) & 1; }

    u64 w[NW];
    auto issue = [&](int pp) {
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            const int e = t + j * kConsThreads;
            if (e < NWORD) w[j] = ld_ll_raw(src + (size_t)(e / KP) * K + pp * KP + e % KP);
        }
    };
    auto stage = [&](int pp) {
        ll_wait_all(w, [&](int j) {
            const int e = t + j * kConsThreads;
            return e < NWORD ? src + (size_t)(e / KP) * K + pp * KP + e % KP : nullptr;
        }, tag_in);
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            const int e = t + j * kConsThreads;
            if (e < NWORD) {
                const int m = e / KP, i = e % KP;
                xs[m * KP + xs_phys4(i >> 2, true) * 4 + (i & 3)] = ll_val(w[j]);
            }
        }
    };
    float acc[PER][M];
#pragma unroll
    for (int j = 0; j < PER; ++j)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[j][m] = 0.f;
    const bf16* wr = reinterpret_cast<const bf16*>(ring + (size_t)s * kChunk);
    const float4* x4 = reinterpret_cast<const float4*>(xs);

    issue(0);
#pragma unroll
    for (int pp = 0; pp < P; ++pp) {
        stage(pp);
        if (pp + 1 < P) issue(pp + 1);
        cons_sync();
        if (pp == 0) on_staged();
        if (c >= 0) {
            if (pp == 0) mbar_wait(&full[s], par);
#pragma unroll
            for (int ib = 0; ib < NB; ++ib) {
                float4 x0[M], x1[M];
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    x0[m] = x4[m * (KP / 4) + ib * 64 + lane];
                    x1[m] = x4[m * (KP / 4) + ib * 64 + 32 + lane];
                }
#pragma unroll
                for (int j = 0; j < PER; ++j) {
                    if (j < n) {
                        const uint4 wv = *reinterpret_cast<const uint4*>(wr + (size_t)j * K + pp * KP + ib * 256 + lane * 8);
#pragma unroll
                        for (int m = 0; m < M; ++m) acc[j][m] += dot8(wv, x0[m], x1[m]);
                    }
                }
            }
        }
        if (pp + 1 < P) cons_sync();  // everyone is done reading xs before it is restaged
    }
    if (c >= 0) {
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            if (j < n) {
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float a = warp_sum(acc[j][m]);
                    if (lane == 0) st_ll(y + (size_t)m * kH + c + j, base[m * kMaxRowsPerSM + c + j - r0] + a, tag);
                }
            }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[s]);
    }
}

// 06: the M > kMR stages as separate (noinline) functions. Inlined into the megakernel, their register
// demand degraded the allocation of the whole kernel (spills 0.8 -> 3.6 KB, M <= 3 steps 1.5% slower);
// behind a call, the kernel keeps 05's allocation and these get all registers to themselves.
// k (the chunk counter) goes in and out by value; tr = trace slot or nullptr.
__device__ __forceinline__ void tr_stamp(u64* tr) { if (tr && threadIdx.x == 32) *tr = gtime_sync(); }
template <int M, int MODE>
__device__ __noinline__ int stage_big(int units, int per, int rot, int k, float* xs, const u64* src, unsigned tag_in,
                                      const bf16* emb, const int* tok, const bf16* norm_w, float eps, float* red,
                                      const uint8_t* ring, uint64_t* full, uint64_t* empty, u64* y, int ldy,
                                      unsigned tag, float* logits, u64* keys, u64* tr) {
    float best[kMaxM];
    int best_i[kMaxM];
#pragma unroll
    for (int m = 0; m < kMaxM; ++m) { best[m] = -INFINITY; best_i[m] = 0; }
    gemv_stage_big<M, MODE>(units, per, rot, k, xs, [&](auto&& first) {
        load_xs_split<M>(xs, src, tag_in, emb, tok, norm_w, eps, red, first);
        tr_stamp(tr);
    }, ring, full, empty, y, ldy, tag, logits, best, best_i);
    if constexpr (MODE == kModeLM) {  // this warp's argmax per token -> keys (as the kernel does for M <= 3)
        if ((threadIdx.x & 31) == 0) {
#pragma unroll
            for (int m = 0; m < M; ++m)
                if (best[m] > -INFINITY) {
                    u64 key = ((u64)float_to_ordered(best[m]) << 32) | (0xFFFFFFFFu - (uint32_t)best_i[m]);
                    atomicMax(keys + m, key);
                }
        }
    }
    return k;
}
template <int K, int PER, int M>
__device__ __noinline__ int resid_big(int units, int rot, int k, float* xs, const u64* src, unsigned tag_in,
                                      const uint8_t* ring, uint64_t* full, uint64_t* empty, u64* y, unsigned tag,
                                      const float* base, u64* tr) {
    gemv_resid_m<K, PER, M>(units, rot, k, xs, src, tag_in, ring, full, empty, y, tag, base, [&] { tr_stamp(tr); });
    return k;
}

// q/k head vector (lane owns dims 4*lane..4*lane+3): RMSNorm * w, then RoPE at `pos`.
// RoPE pairs dim d with d +- 64, which lives in lane ^ 16.
__device__ __forceinline__ float4 norm_rope(float4 v, const bf16* nw, const float2* rope_pos,
                                            float eps, int lane) {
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
    const float sg = lane < 16 ? -1.f : 1.f;  // d < 64: x*c - x[d+64]*s ; else x*c + x[d-64]*s
    float2 c0 = __ldg(rope_pos + i0), c1 = __ldg(rope_pos + i0 + 1);
    float2 c2 = __ldg(rope_pos + i0 + 2), c3 = __ldg(rope_pos + i0 + 3);
    return make_float4(v.x * c0.x + sg * o.x * c0.y, v.y * c1.x + sg * o.y * c1.y,
                       v.z * c2.x + sg * o.z * c2.y, v.w * c3.x + sg * o.w * c3.y);
}
// 4 consecutive LL words (issue all loads, then wait on each)
__device__ __forceinline__ float4 ld_ll4(const u64* p, unsigned tag) {
    u64 w[4] = {ld_ll_raw(p), ld_ll_raw(p + 1), ld_ll_raw(p + 2), ld_ll_raw(p + 3)};
    ll_wait_all(w, [&](int j) { return p + j; }, tag);
    return make_float4(ll_val(w[0]), ll_val(w[1]), ll_val(w[2]), ll_val(w[3]));
}
__device__ __forceinline__ uint2 pack_bf16x4(float4 v) {
    __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
    return make_uint2(*reinterpret_cast<uint32_t*>(&a), *reinterpret_cast<uint32_t*>(&b));
}

// Attention for layer l (flash-decoding). Block b < kNKV*kNSplit handles kv head b % kNKV, sequence
// split b / kNKV, for both q heads of the GQA group; q/k RMSNorm + RoPE are done here. Partials go
// out as LL words; block `kvh` (split 0) then merges all splits of its kv head.
// 05: the step's M query tokens sit at positions pos..pos+M-1. Query m attends to positions
// <= pos+m and keeps the split ranges of T = pos+m+1 -- exactly what a step with M = 1 at that
// position would use, so its result does not depend on M. The step's new K/V rows (positions >= pos)
// are not read from the cache: each block that needs them builds them from the QKV words into smem
// (same norm_rope + bf16 rounding as the cache rows), and split 0 writes them to the cache for later
// steps. Rows of rejected drafts are overwritten when the next step reaches those positions.
constexpr int kPartStride = kNH * kNSplit * kPartW;  // LL words of one token's partials

// merge the 7 warps' (acc, m, l) in smem -> this split's partial as LL words (one shared copy of the
// code for every query: the instruction cache cannot hold an unrolled copy per query)
__device__ __forceinline__ void attn_warp_merge_body(u64* part, int kvh, int split, unsigned tp, const float* w_acc,
                                                    const float* w_m, const float* w_l) {
    for (int idx = threadIdx.x - 32; idx < kG * kD; idx += kConsThreads) {
        const int g2 = idx / kD, d = idx % kD;
        float Mx = -INFINITY;
#pragma unroll
        for (int w = 0; w < kCons; ++w) Mx = fmaxf(Mx, w_m[w * kG + g2]);
        float a = 0.f, Ls = 0.f;
        if (Mx > -INFINITY) {  // empty split -> (-inf, 0, 0)
#pragma unroll
            for (int w = 0; w < kCons; ++w) {
                float c = expf(w_m[w * kG + g2] - Mx);  // warps without positions: exp(-inf) = 0
                a += c * w_acc[(w * kG + g2) * kD + d];
                Ls += c * w_l[w * kG + g2];
            }
        }
        u64* pw = part + (size_t)((kvh * kG + g2) * kNSplit + split) * kPartW;
        st_ll(pw + d, a, tp);
        if (d == 0) { st_ll(pw + kD, Mx, tp); st_ll(pw + kD + 1, Ls, tp); }
    }
}
__device__ __noinline__ void attn_warp_merge(u64* part, int kvh, int split, unsigned tp, const float* w_acc,
                                             const float* w_m, const float* w_l) {
    attn_warp_merge_body(part, kvh, split, tp, w_acc, w_m, w_l);
}

// QN queries mq0..mq0+QN-1 of the step on this (kv head, split) block, all with the same split
// length cl (hence the same t0 and tile walk); query q covers [t0, t1_q). Each KV tile is loaded
// once for all of them. A query only processes the tiles with tb < t1_q, with exactly the per-tile
// arithmetic of the single-query loop, so its partial is bit-identical to a step with M = 1.
// TT = 1: 02's one-token-per-iteration loop (QN must be 1).  Ends with this block's LL partials.
#ifndef QWEN_Q_SMEM
#define QWEN_Q_SMEM 1
#endif
// 06: QSM = true keeps the normed q of all QN queries in smem (w_acc area) instead of registers, so one
// KV walk can serve up to 6 queries (M > 3 steps): each warp normalizes some (query, head) vectors in
// place, the tile loop reads q from smem. Same values, same arithmetic -> same bits.
template <int TT, int QN, bool QSM = false, typename KvLoad>
__device__ __forceinline__ void attn_queries(const Params& p, const LayerDev& L, int split, int kvh, int pos,
                                             int mq0, KvLoad&& kv_load, unsigned tq, unsigned tp,
                                             float* w_acc, float* w_m, float* w_l, int tev) {
    // 06 trace: tev >= 0 -> stamps tev+0 q staged, +1 KV walk done, +2 warp merges done
    auto stamp = [&](int e) { if (tev >= 0 && mq0 == 0 && threadIdx.x == 32) p.trace[blockIdx.x * kTraceN + tev + e] = gtime_sync(); };
    stamp(3);
    const int lane = threadIdx.x & 31, wid = (threadIdx.x >> 5) - 1, t = threadIdx.x - 32;
    int t0 = 0, t1[QN], tmax = 0;
#pragma unroll
    for (int q = 0; q < QN; ++q) {
        const int T = pos + mq0 + q + 1, cl = (T + kNSplit - 1) / kNSplit;
        t0 = split * cl;
        t1[q] = min(t0 + cl, T);
        tmax = max(tmax, t1[q]);
    }
    float4 qv[QN][kG], acc[QN][kG];
    float m[QN][kG], lsum[QN][kG];
#if QWEN_Q_SMEM
    // 06: the block polls each q word ONCE (spread over its 224 threads) and stages q in smem (the
    // w_acc area, free until the warp merges); 05 had all 7 warps poll the same q words (24 per lane
    // at QN = 3), 7x the L2 polling traffic on the critical path.
    constexpr int QW = QN * kG * kD, QNW = (QW + kConsThreads - 1) / kConsThreads;
    if (mq0 > 0) cons_sync();  // the previous group's warp merges have finished reading w_acc
    {
        u64 qw[QNW];
        auto qa = [&](int j) -> const u64* {
            const int e = t + j * kConsThreads;  // e = (q * kG + g2) * kD + d
            return e < QW ? p.qkv + (size_t)(mq0 + e / (kG * kD)) * kQKV + kvh * kG * kD + e % (kG * kD) : nullptr;
        };
#pragma unroll
        for (int j = 0; j < QNW; ++j) if (qa(j)) qw[j] = ld_ll_raw(qa(j));
        ll_wait_all(qw, qa, tq);
#pragma unroll
        for (int j = 0; j < QNW; ++j) if (qa(j)) w_acc[t + j * kConsThreads] = ll_val(qw[j]);
    }
    cons_sync();
#else
    u64 qw[QN * kG * 4];  // all q words of all queries in flight before the first tag check
#pragma unroll
    for (int q = 0; q < QN; ++q)
#pragma unroll
        for (int g2 = 0; g2 < kG; ++g2)
#pragma unroll
            for (int c = 0; c < 4; ++c)
                qw[(q * kG + g2) * 4 + c] = ld_ll_raw(p.qkv + (size_t)(mq0 + q) * kQKV + (kvh * kG + g2) * kD + lane * 4 + c);
    ll_wait_all(qw, [&](int j) {
        return p.qkv + (size_t)(mq0 + j / (kG * 4)) * kQKV + (kvh * kG + (j / 4) % kG) * kD + lane * 4 + j % 4;
    }, tq);
#endif
    if (tev >= 0 && mq0 == 0 && threadIdx.x == 32) p.trace[blockIdx.x * kTraceN + 478 + (tev - 300) / 4] = gtime_sync();
    if constexpr (QSM) {
        static_assert(QWEN_Q_SMEM && TT > 1, "QSM needs the smem-staged q and the tiled walk");
        for (int pr = wid; pr < QN * kG; pr += kCons) {  // (query, head) pair pr = q * kG + g2, in place
            float4* qp = reinterpret_cast<float4*>(w_acc + pr * kD + lane * 4);
            float4 v = norm_rope(*qp, L.qn, p.rope + (size_t)(pos + mq0 + pr / kG) * (kD / 2), p.eps, lane);
            v.x *= p.scale; v.y *= p.scale; v.z *= p.scale; v.w *= p.scale;
            *qp = v;
        }
#pragma unroll
        for (int q = 0; q < QN; ++q)
#pragma unroll
            for (int g2 = 0; g2 < kG; ++g2) { m[q][g2] = -INFINITY; lsum[q][g2] = 0.f; acc[q][g2] = make_float4(0, 0, 0, 0); }
        cons_sync();
    } else
#pragma unroll
    for (int q = 0; q < QN; ++q) {
        const float2* rp = p.rope + (size_t)(pos + mq0 + q) * (kD / 2);
#pragma unroll
        for (int g2 = 0; g2 < kG; ++g2) {
#if QWEN_Q_SMEM
            const float4 r = *reinterpret_cast<const float4*>(w_acc + (q * kG + g2) * kD + lane * 4);
#else
            const u64* qx = qw + (q * kG + g2) * 4;
            float4 r = make_float4(ll_val(qx[0]), ll_val(qx[1]), ll_val(qx[2]), ll_val(qx[3]));
#endif
            qv[q][g2] = norm_rope(r, L.qn, rp, p.eps, lane);
            qv[q][g2].x *= p.scale; qv[q][g2].y *= p.scale; qv[q][g2].z *= p.scale; qv[q][g2].w *= p.scale;
            m[q][g2] = -INFINITY; lsum[q][g2] = 0.f; acc[q][g2] = make_float4(0, 0, 0, 0);
        }
    }
#if QWEN_Q_SMEM
    if constexpr (!QSM) cons_sync();  // every warp has its q in registers before w_acc is overwritten by the merges
#endif
    stamp(0);
    if constexpr (TT == 1) {  // 02: one token per warp iteration, online softmax per token
#pragma unroll 4
        for (int tt = t0 + wid; tt < t1[0]; tt += kCons) {
            uint2 kr, vr;
            kv_load(tt, kr, vr);
            float2 k0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&kr.x));
            float2 k1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&kr.y));
            float2 v0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&vr.x));
            float2 v1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&vr.y));
#pragma unroll
            for (int g2 = 0; g2 < kG; ++g2) {
                float s = warp_sum(qv[0][g2].x * k0.x + qv[0][g2].y * k0.y + qv[0][g2].z * k1.x + qv[0][g2].w * k1.y);
                float mn = fmaxf(m[0][g2], s);
                float corr = expf(m[0][g2] - mn), pr = expf(s - mn);
                lsum[0][g2] = lsum[0][g2] * corr + pr;
                acc[0][g2].x = acc[0][g2].x * corr + pr * v0.x;
                acc[0][g2].y = acc[0][g2].y * corr + pr * v0.y;
                acc[0][g2].z = acc[0][g2].z * corr + pr * v1.x;
                acc[0][g2].w = acc[0][g2].w * corr + pr * v1.y;
                m[0][g2] = mn;
            }
        }
    } else {
        // 03 token tile: a warp takes TT tokens per iteration (tb, tb+7, tb+14, ...). All 2*TT row
        // loads are issued before any math, the scores are independent warp reductions, and the
        // online softmax rescales once per tile.
        for (int tb = t0 + wid; tb < tmax; tb += kCons * TT) {
            uint2 kr[TT], vr[TT];
#pragma unroll
            for (int j = 0; j < TT; ++j) {
                const int tt = tb + j * kCons;
                if (tt < tmax) kv_load(tt, kr[j], vr[j]);
                else { kr[j] = make_uint2(0, 0); vr[j] = make_uint2(0, 0); }
            }
#pragma unroll
            for (int q = 0; q < QN; ++q) {
                if (tb >= t1[q]) continue;  // warp-uniform: this tile is past query q's range
#pragma unroll
                for (int g2 = 0; g2 < kG; ++g2) {
                    float s[TT];
                    float mn = m[q][g2];
                    float4 qq;
                    if constexpr (QSM) qq = *reinterpret_cast<const float4*>(w_acc + (q * kG + g2) * kD + lane * 4);
                    else qq = qv[q][g2];
#pragma unroll
                    for (int j = 0; j < TT; ++j) {
                        float2 k0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&kr[j].x));
                        float2 k1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&kr[j].y));
                        s[j] = qq.x * k0.x + qq.y * k0.y + qq.z * k1.x + qq.w * k1.y;
                    }
                    if constexpr (TT == 8 && QWEN_SUM8) warp_sum8(s);
                    else {
#pragma unroll
                        for (int j = 0; j < TT; ++j) s[j] = warp_sum(s[j]);
                    }
#pragma unroll
                    for (int j = 0; j < TT; ++j) {
                        if (tb + j * kCons >= t1[q]) s[j] = -INFINITY;
                        mn = fmaxf(mn, s[j]);
                    }
                    const float corr = expf(m[q][g2] - mn);  // tb < t1 -> mn is finite
                    float4 a = make_float4(acc[q][g2].x * corr, acc[q][g2].y * corr, acc[q][g2].z * corr,
                                           acc[q][g2].w * corr);
                    float ls = lsum[q][g2] * corr;
#pragma unroll
                    for (int j = 0; j < TT; ++j) {
                        const float pr = expf(s[j] - mn);  // masked: exp(-inf) = 0
                        float2 v0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&vr[j].x));
                        float2 v1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&vr[j].y));
                        ls += pr;
                        a.x += pr * v0.x; a.y += pr * v0.y; a.z += pr * v1.x; a.w += pr * v1.y;
                    }
                    acc[q][g2] = a; lsum[q][g2] = ls; m[q][g2] = mn;
                }
            }
        }
    }
    stamp(1);
    // per query: merge the 7 warps -> this split's partial (LL); w_acc is reused per query
#pragma unroll
    for (int q = 0; q < QN; ++q) {
        if (q > 0 || mq0 > 0 || QSM) cons_sync();  // previous query's merge (QSM: every warp's walk) is done with w_acc
#pragma unroll
        for (int g2 = 0; g2 < kG; ++g2) {
            *reinterpret_cast<float4*>(&w_acc[(wid * kG + g2) * kD + lane * 4]) = acc[q][g2];
            if (lane == 0) { w_m[wid * kG + g2] = m[q][g2]; w_l[wid * kG + g2] = lsum[q][g2]; }
        }
        cons_sync();
        if constexpr (QN == 1) attn_warp_merge_body(p.part + (size_t)mq0 * kPartStride, kvh, split, tp, w_acc, w_m, w_l);
        else attn_warp_merge(p.part + (size_t)(mq0 + q) * kPartStride, kvh, split, tp, w_acc, w_m, w_l);
    }
    stamp(2);
}
template <bool BIG>
__device__ __forceinline__ void attention_impl(const Params& p, int l, int g, int pos, int M, float* smem_f,
                                               uint64_t pol_stream) {
    const int b = blockIdx.x;
    if (p.trace && g == p.trace_pos && threadIdx.x == 32) p.trace[b * kTraceN + 420 + l] = gtime_sync();  // 06 trace
    const int lane = threadIdx.x & 31, wid = (threadIdx.x >> 5) - 1, t = threadIdx.x - 32;
    const LayerDev& L = c_layers[l];
    const unsigned tq = ll_tag(g, l, kTagQKV), tp = ll_tag(g, l, kTagPart);
    bf16* kc = p.kc + l * p.kv_layer_stride;
    bf16* vc = p.vc + l * p.kv_layer_stride;
    // the step's new K/V rows of token m, kv head h, for this lane's 4 dims (one batched LL wait)
    auto new_rows = [&](int m, int h, uint2& kb, uint2& vb) {
        const u64* kp = p.qkv + (size_t)m * kQKV + kQ + h * kD + lane * 4;
        const u64* vp = kp + kKV;
        u64 w[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) { w[j] = ld_ll_raw(kp + j); w[4 + j] = ld_ll_raw(vp + j); }
        ll_wait_all(w, [&](int j) { return j < 4 ? kp + j : vp + j - 4; }, tq);
        const float4 kk = norm_rope(make_float4(ll_val(w[0]), ll_val(w[1]), ll_val(w[2]), ll_val(w[3])), L.kn,
                                    p.rope + (size_t)(pos + m) * (kD / 2), p.eps, lane);
        kb = pack_bf16x4(kk);
        vb = pack_bf16x4(make_float4(ll_val(w[4]), ll_val(w[5]), ll_val(w[6]), ll_val(w[7])));
    };
    // 06: the blocks without attention work (b >= 80) write the step's new K/V rows to the cache,
    // one (token, kv head) per warp; 05 did this in the split-0 blocks, on the attention's critical path
    const int nidle = (int)gridDim.x - kNKV * kNSplit;
    if (b >= kNKV * kNSplit) {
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
    const bool write_cache = nidle == 0 && split == 0;  // fallback (80 SMs): 05's split-0 write
    float* w_acc = smem_f;                       // [kCons][kG][kD]
    float* w_m = smem_f + kCons * kG * kD;       // [kCons][kG]
    float* w_l = w_m + kCons * kG;               // [kCons][kG]
    uint2* knew = reinterpret_cast<uint2*>(smem_f + 2048);  // [kMaxM][32] (byte 8192 of xs)
    uint2* vnew = knew + kMaxM * 32;
    static_assert(8192 + 2 * kMaxM * 32 * 8 <= kSmemXs, "knew / vnew in xs");

    // does any query's range on this block reach the step's new rows (t1 > pos)?
    bool need = write_cache;
    for (int m = 0; m < M; ++m) {
        const int T = pos + m + 1, cl = (T + kNSplit - 1) / kNSplit, t0 = split * cl;
        need |= t0 < T && min(t0 + cl, T) > pos;
    }
    if (need) {  // block-uniform
        for (int m = wid; m < M; m += kCons) {  // 06: token m on warp m (05: all on warp 0, in turn)
            uint2 kb, vb;
            new_rows(m, kvh, kb, vb);
            knew[m * 32 + lane] = kb;
            vnew[m * 32 + lane] = vb;
            if (write_cache) {
                const size_t o = (size_t)(pos + m) * p.kv_tok + kvh * p.kv_head + lane * 4;
                *reinterpret_cast<uint2*>(kc + o) = kb;
                *reinterpret_cast<uint2*>(vc + o) = vb;
            }
        }
        cons_sync();
    }
    const size_t off = (size_t)kvh * p.kv_head + lane * 4;
    auto kv_load = [&](int tt, uint2& kr, uint2& vr) {
        if (tt >= pos) { kr = knew[(tt - pos) * 32 + lane]; vr = vnew[(tt - pos) * 32 + lane]; }
        else {
            kr = ld_stream_u2(kc + (size_t)tt * p.kv_tok + off, pol_stream);
            vr = ld_stream_u2(vc + (size_t)tt * p.kv_tok + off, pol_stream);
        }
    };

    const int tev = (p.trace && g == p.trace_pos) ? 300 + l * 4 : -1;
    if (tev >= 0 && threadIdx.x == 32) p.trace[b * kTraceN + 450 + l] = gtime_sync();
    if (p.att_tile == 1) {
        for (int mq = 0; mq < M; ++mq) attn_queries<1, 1>(p, L, split, kvh, pos, mq, kv_load, tq, tp, w_acc, w_m, w_l, tev);
    } else {
        // queries whose T gives the same split length cl share t0 and the tile walk -> one KV pass
        for (int mq = 0; mq < M;) {
            const int cl = (pos + mq + 1 + kNSplit - 1) / kNSplit;
            int n = 1;
            // <= 3 queries per walk with q in registers; 06 (BIG, M > 3): <= 6 with q in smem
            while (mq + n < M && n < (BIG ? 6 : 3) && (pos + mq + n + 1 + kNSplit - 1) / kNSplit == cl) ++n;
            if constexpr (BIG) {
                auto run = [&](auto nc) {
                    attn_queries<kAttTile, decltype(nc)::value, true>(p, L, split, kvh, pos, mq, kv_load, tq, tp,
                                                                      w_acc, w_m, w_l, tev);
                };
                switch (n) {
                    case 1: run(std::integral_constant<int, 1>{}); break;
                    case 2: run(std::integral_constant<int, 2>{}); break;
                    case 3: run(std::integral_constant<int, 3>{}); break;
                    case 4: run(std::integral_constant<int, 4>{}); break;
                    case 5: run(std::integral_constant<int, 5>{}); break;
                    default: run(std::integral_constant<int, 6>{}); break;
                }
            } else {
                if (n == 1) attn_queries<kAttTile, 1>(p, L, split, kvh, pos, mq, kv_load, tq, tp, w_acc, w_m, w_l, tev);
                else if (n == 2) attn_queries<kAttTile, 2>(p, L, split, kvh, pos, mq, kv_load, tq, tp, w_acc, w_m, w_l, tev);
                else attn_queries<kAttTile, 3>(p, L, split, kvh, pos, mq, kv_load, tq, tp, w_acc, w_m, w_l, tev);
            }
            mq += n;
        }
    }
    // merge all splits -> att (LL). 06: unit u = (query mq, q head g2) = mq * kG + g2 is merged by the
    // block of split u % kNSplit (05: all units on split 0) -- the M queries' merges run on different
    // blocks, one 128-element unit per block for M <= 5. Same per-element arithmetic.
    const unsigned ta = ll_tag(g, l, kTagAtt);
    const int nub = (M * kG - split + kNSplit - 1) / kNSplit;  // units on this block
    if (nub <= 0) return;
    auto unit_ph = [&](int i) {  // partials of this block's i-th unit
        const int u = split + i * kNSplit, mq = u / kG, h = kvh * kG + u % kG;
        return p.part + (size_t)mq * kPartStride + (size_t)h * kNSplit * kPartW;
    };
    // 06: each unit's 2 x kNSplit (m, l) words are polled once (threads t < 2 * kNSplit * nub) and
    // shared through smem; 05 had every one of the 128 d-threads poll all 20 of them
    float* ml = smem_f + 1824;  // [unit][kNSplit][2] (bytes 7296..7456 of xs: after w_m / w_l, before knew)
    cons_sync();                // the warp merges are done with smem
    {
        const int i = t / (2 * kNSplit), s = (t / 2) % kNSplit, c = t & 1;
        const bool mine = i < nub;
        const u64* a = mine ? unit_ph(i) + s * kPartW + kD + c : nullptr;
        u64 w1[1];
        if (mine) w1[0] = ld_ll_raw(a);
        ll_wait_all(w1, [&](int) { return a; }, tp);
        if (mine) ml[t] = ll_val(w1[0]);
    }
    cons_sync();
    for (int e = t; e < nub * kD; e += kConsThreads) {
        const int i = e / kD, u = split + i * kNSplit, mq = u / kG, g2 = u % kG, d = e % kD, h = kvh * kG + g2;
        const u64* ph = unit_ph(i);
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
            float w = expf(ms[s] - Mx);
            num += w * ll_val(wa[s]);
            den += w * mli[2 * s + 1];
        }
        st_ll(p.att + (size_t)mq * kQ + h * kD + d, num / den, ta);
    }
}

// 06: M > 3 steps run the attention behind a call (as stage_big): one KV walk for up to 6 queries
__device__ __noinline__ void attention_big(const Params& p, int l, int g, int pos, int M, float* smem_f,
                                           uint64_t pol_stream) {
    attention_impl<true>(p, l, g, pos, M, smem_f, pol_stream);
}
__device__ void attention(const Params& p, int l, int g, int pos, int M, float* smem_f, uint64_t pol_stream) {
    if (M > kMR && p.att_tile != 1) attention_big(p, l, g, pos, M, smem_f, pol_stream);
    else attention_impl<false>(p, l, g, pos, M, smem_f, pol_stream);
}

// ---------------------------------------------------------------------------
// 05: step bookkeeping, done redundantly by every block (identical inputs -> identical results, so
// no extra grid-wide handoff is needed). Runs right after the per-step grid barrier.
// ---------------------------------------------------------------------------
// Accept the drafts of step g-1: its inputs were x_0 (known) and drafts d_1..d_{M-1}; its argmaxes
// a_0..a_{M-1} are the model's next tokens after each input. d_j is accepted while d_j == a_{j-1};
// with n accepted, a_0..a_n are emitted (greedy output is unchanged: every emitted token is an
// argmax computed from a correct prefix). Thread 32 only.
__device__ void spec_accept(const Params& p, int g, int& pos, int& x0, bool writer, bool* stop = nullptr) {
    const int* d = p.desc + (size_t)(g - 1) * kDescW;
    const int ppos = __ldcg(d), pm = __ldcg(d + 1);
    int a[kMaxM], dr[kMaxM];
#pragma unroll
    for (int j = 0; j < kMaxM; ++j) {
        a[j] = j < pm ? key_to_token(__ldcg(p.keys + (size_t)(g - 1) * kMaxM + j)) : -1;
        dr[j] = j < pm ? __ldcg(d + 2 + j) : -2;
    }
    int n = 0;
#pragma unroll
    for (int j = 1; j < kMaxM; ++j)
        if (n == j - 1 && j < pm && dr[j] == a[j - 1]) n = j;
    x0 = a[0];
#pragma unroll
    for (int j = 0; j < kMaxM; ++j) {
        if (j > n) break;
        x0 = a[j];
        p.seq[ppos + 1 + j] = a[j];
        if (writer) p.out[ppos + 1 + j - p.prompt_len] = a[j];
    }
    pos = ppos + n + 1;
    if (writer) *p.last_pos = pos;
    if (stop) {  // the sequence ends with this step's tokens (EOS emitted, or max_new reached)
        bool e = pos >= p.stop_pos;
        for (int j = 0; j <= n && j < kMaxM; ++j)
            for (int q = 0; q < p.n_eos; ++q) e |= a[j] == p.eos[q];
        *stop = e;
    }
}

// Prompt-lookup drafting: find the most recent earlier occurrence of the longest suffix n-gram of
// seq[0..pos] (nmin <= n <= nmax) and propose the tokens that followed it. All consumer threads
// scan the history in parallel (~L/224 positions each); ties -> longest n, then most recent.
constexpr int kNGramCap = 8;  // 06: 4 -> 8 (QWEN_SPEC_POLICY=2 drafts long only on long matches)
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
        if (bb >= 0) {
            const int e = bb & 0xFFFFF;
            // policy 1 (default): draft as many tokens as the n-gram matched (n = 1 -> 1 token). A
            // 1-token match is a weak signal (~30% acceptance) and the 3rd token of a step costs more
            // than the 2nd (o/down passes, attention), see scripts/policy_sim.py
            // 06: policy 2 drafts up to spec_k tokens only on an n-gram of >= spec_nbig tokens (acceptance
            // ~85-92% there), min(2, n) otherwise
            const int ng = bb >> 20;
            const int want = p.spec_policy == 2 ? (ng >= p.spec_nbig ? p.spec_k : min(min(2, p.spec_k), ng))
                           : p.spec_policy == 1 ? min(p.spec_k, ng) : p.spec_k;
            const int nd = min(min(want, L - 1 - e), p.cap - 2 - pos);
            for (int j = 0; j < nd; ++j) st[3 + j] = __ldcg(p.seq + e + 1 + j);
            if (nd > 0) { st[1] = 1 + nd; st[kStNg] = bb >> 20; }  // + matched n-gram length
        }
    }
    cons_sync();
}

// Step descriptor of step g -> st (smem): st[0] = pos, st[1] = M, st[2..] = input tokens.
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

// ---------------------------------------------------------------------------
// The megakernel: p.n_steps steps starting at step index p.pos0.
// Within a step, every dependency is resolved by polling LL-tagged activation words; one grid
// barrier (release/acquire) per step orders the KV-cache writes and the argmax.
// 05: a step carries M <= kMaxM tokens (current token + drafts). The weight stream is the same for
// any M (the producer never knows M); the consumers do M dots per weight row. M == 1 runs exactly
// 04's code path. LL tags, keys and the step barrier are indexed by the step g, not the position.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads, 1) qwen_megakernel(Params p) {
    extern __shared__ __align__(128) uint8_t smem[];
    uint64_t* full = reinterpret_cast<uint64_t*>(smem);
    uint64_t* empty = full + kSlots;
    float* red = reinterpret_cast<float*>(smem + kOffRed);
    int* dscr = reinterpret_cast<int*>(smem + kOffDscr);
    volatile int* cons_phase = reinterpret_cast<volatile int*>(smem + kOffPhase);
    float* base = reinterpret_cast<float*>(smem + kOffBase);
    volatile int* st = reinterpret_cast<volatile int*>(smem + kOffSt);
    volatile int* stopf = reinterpret_cast<volatile int*>(smem + kOffStop);
    uint8_t* ring = smem + kSmemBar;
    float* xs = reinterpret_cast<float*>(smem + kSmemBar + kSmemRing);

    if (threadIdx.x == 0) {
        for (int s = 0; s < kSlots; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 1); }
        *cons_phase = 0;
        *stopf = 0;
        st[0] = p.pos0;
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    if (threadIdx.x < 32) {  // producer warp
        if (threadIdx.x == 0) producer(p, ring, full, empty, stopf);
        return;
    }
    if (threadIdx.x >= 32 + kConsThreads) {  // L2 tail-toucher warps
        if (p.l2_tail > 0)
            l2_tail_toucher(p, cons_phase, reinterpret_cast<volatile unsigned*>(smem + kOffSink), st, stopf);
        return;
    }

    const unsigned G = gridDim.x;
    const uint64_t pol_stream = policy_evict_first();
    int k = 0;  // chunk counter, mirrors the producer
    float best[kMaxM];
    int best_i[kMaxM];
    const bool perm = p.xs_mode >= 1;
    const int* tok = const_cast<const int*>(st + 2);  // the step's input tokens (smem)
    auto phase_up = [&] {  // -> toucher (after st[] is written)
        if (threadIdx.x == 32) { __threadfence_block(); *cons_phase = *cons_phase + 1; }
    };

    for (int step = 0; step < p.n_steps; ++step) {
        const int g = p.pos0 + step;
        if (g > 0) cons_wait(p.step_cnt, G * g);  // previous step complete (KV rows, argmax)
        step_begin(p, g, st, dscr);
        cons_sync();
        if (st[kStStop]) {  // the previous step emitted EOS / the last wanted token: end the launch here
            if (threadIdx.x == 32) {
                *stopf = 1;
                if (blockIdx.x == 0) *p.steps_done = step;
            }
            return;
        }
        const int pos = st[0], M = st[1];
        u64* const trs = (p.trace && g == p.trace_pos) ? p.trace + (size_t)blockIdx.x * kTraceN : nullptr;
        const bf16* emb_row = p.embed + (size_t)tok[0] * kH;

        for (int l = 0; l < kL; ++l) {
            const LayerDev& L = c_layers[l];
            const unsigned tx = l == 0 ? 0 : ll_tag(g, l - 1, kTagDown);  // x after previous layer
            int r0, r1;
            // 1) x -> RMSNorm -> fused QKV
            if (l == 0 && p.l0tab) {
                // 05: layer 0's QKV output depends only on the token id -> precomputed table row
                // (bit-identical: built with load_xs + dot_smem). This SM's rows only, no weights.
                unit_range(kQKV, stage_rot(kStQKV, 0), r0, r1);
                TR(0);
                for (int m = 0; m < M; ++m) {
                    const float* row = p.l0tab + (size_t)tok[m] * kQKV;
                    for (int r = r0 + threadIdx.x - 32; r < r1; r += kConsThreads)
                        st_ll(p.qkv + (size_t)m * kQKV + r, __ldcg(row + r), ll_tag(g, 0, kTagQKV));
                }
                TR(1);
            } else if (M == 1) {
                load_xs<kH>(xs, p.x, tx, l == 0 ? emb_row : nullptr, L.ln1, p.eps, red, perm);
                TR(l * 10 + 0);
                gemv_stage<kH, kModeStore, 6>(kQKV, stage_rot(kStQKV, l), k, xs, ring, full, empty, p.qkv,
                                           ll_tag(g, l, kTagQKV), nullptr, nullptr, best[0], best_i[0], p.xs_mode);
                TR(l * 10 + 1);
            } else {
                dispatch_m(M, [&](auto mc) {
                    constexpr int MM = decltype(mc)::value;
                    if constexpr (MM <= kMR) {
                        load_xs_m<MM>(xs, p.x, tx, l == 0 ? p.embed : nullptr, tok, L.ln1, p.eps, red, perm);
                        TR(l * 10 + 0);
                        gemv_stage_m<MM, kModeStore>(kQKV, 6, stage_rot(kStQKV, l), k, xs, ring, full, empty, p.qkv,
                                                     kQKV, ll_tag(g, l, kTagQKV), nullptr, best, best_i);
                    } else {
                        k = stage_big<MM, kModeStore>(kQKV, 6, stage_rot(kStQKV, l), k, xs, p.x, tx,
                                                      l == 0 ? p.embed : nullptr, tok, L.ln1, p.eps, red, ring, full,
                                                      empty, p.qkv, kQKV, ll_tag(g, l, kTagQKV), nullptr, nullptr,
                                                      trs ? trs + l * 10 + 0 : nullptr);
                    }
                });
                TR(l * 10 + 1);
            }
            cons_sync();  // xs is reused as attention scratch
            phase_up();   // -> toucher: gate/up tail
            // 2) attention
            TR(l * 10 + 2);
            attention(p, l, g, pos, M, xs, pol_stream);
            TR(l * 10 + 3);
            // 3) o_proj + residual: one token per pass, the chunks stay in the ring until the last
            unit_range(kH, stage_rot(kStO, l), r0, r1);
            cons_sync();
            for (int m = 0; m < M; ++m)
                load_base(base + m * kMaxRowsPerSM, r0, r1, p.x + (size_t)m * kH, tx,
                          l == 0 ? p.embed + (size_t)tok[m] * kH : nullptr);
            if (M > 1 && p.ksplit) {  // 06: all M tokens in one pass, K split into parts
                auto run = [&](auto mc) {
                    constexpr int MM = decltype(mc)::value;
                    if constexpr (MM <= kMR)
                        gemv_resid_m<kQ, 3, MM>(kH, stage_rot(kStO, l), k, xs, p.att, ll_tag(g, l, kTagAtt), ring, full,
                                                empty, p.x, ll_tag(g, l, kTagO), base, [&] { TR(l * 10 + 4); });
                    else
                        k = resid_big<kQ, 3, MM>(kH, stage_rot(kStO, l), k, xs, p.att, ll_tag(g, l, kTagAtt), ring, full,
                                                 empty, p.x, ll_tag(g, l, kTagO), base, trs ? trs + l * 10 + 4 : nullptr);
                };
                dispatch_m(M, run);
            } else {
                const int k0 = k;
                for (int m = 0; m < M; ++m) {
                    if (m > 0) { cons_sync(); k = k0; }
                    load_xs<kQ>(xs, p.att + (size_t)m * kQ, ll_tag(g, l, kTagAtt), nullptr, nullptr, p.eps, red, perm);
                    if (m == 0) TR(l * 10 + 4);
                    gemv_stage<kQ, kModeResid, 3>(kH, stage_rot(kStO, l), k, xs, ring, full, empty,
                                               p.x + (size_t)m * kH, ll_tag(g, l, kTagO), base + m * kMaxRowsPerSM,
                                               nullptr, best[0], best_i[0], p.xs_mode, m == M - 1);
                }
            }
            TR(l * 10 + 5);
            // 4) RMSNorm -> gate/up -> SiLU*up
            cons_sync();
            if (M == 1) {
                load_xs<kH>(xs, p.x, ll_tag(g, l, kTagO), nullptr, L.ln2, p.eps, red, perm);
                TR(l * 10 + 6);
                gemv_stage<kH, kModeGU, 3>(kI, stage_rot(kStGU, l), k, xs, ring, full, empty, p.act,
                                        ll_tag(g, l, kTagGU), nullptr, nullptr, best[0], best_i[0], p.xs_mode);
            } else {
                dispatch_m(M, [&](auto mc) {
                    constexpr int MM = decltype(mc)::value;
                    if constexpr (MM <= kMR) {
                        load_xs_m<MM>(xs, p.x, ll_tag(g, l, kTagO), nullptr, tok, L.ln2, p.eps, red, perm);
                        TR(l * 10 + 6);
                        gemv_stage_m<MM, kModeGU>(kI, 3, stage_rot(kStGU, l), k, xs, ring, full, empty, p.act, kI,
                                                  ll_tag(g, l, kTagGU), nullptr, best, best_i);
                    } else {
                        k = stage_big<MM, kModeGU>(kI, 3, stage_rot(kStGU, l), k, xs, p.x, ll_tag(g, l, kTagO), nullptr,
                                                   tok, L.ln2, p.eps, red, ring, full, empty, p.act, kI,
                                                   ll_tag(g, l, kTagGU), nullptr, nullptr, trs ? trs + l * 10 + 6 : nullptr);
                    }
                });
            }
            TR(l * 10 + 7);
            // 5) down_proj + residual (one token per pass, as o_proj)
            unit_range(kH, stage_rot(kStDown, l), r0, r1);
            cons_sync();
            phase_up();  // -> toucher: next KV rows + QKV tail
            for (int m = 0; m < M; ++m)
                load_base(base + m * kMaxRowsPerSM, r0, r1, p.x + (size_t)m * kH, ll_tag(g, l, kTagO), nullptr);
            if (M > 1 && p.ksplit) {
                auto run = [&](auto mc) {
                    constexpr int MM = decltype(mc)::value;
                    if constexpr (MM <= kMR)
                        gemv_resid_m<kI, 2, MM>(kH, stage_rot(kStDown, l), k, xs, p.act, ll_tag(g, l, kTagGU), ring, full,
                                                empty, p.x, ll_tag(g, l, kTagDown), base, [&] { TR(l * 10 + 8); });
                    else
                        k = resid_big<kI, 2, MM>(kH, stage_rot(kStDown, l), k, xs, p.act, ll_tag(g, l, kTagGU), ring,
                                                 full, empty, p.x, ll_tag(g, l, kTagDown), base,
                                                 trs ? trs + l * 10 + 8 : nullptr);
                };
                dispatch_m(M, run);
            } else {
                const int k0 = k;
                for (int m = 0; m < M; ++m) {
                    if (m > 0) { cons_sync(); k = k0; }
                    load_xs<kI>(xs, p.act + (size_t)m * kI, ll_tag(g, l, kTagGU), nullptr, nullptr, p.eps, red, perm);
                    if (m == 0) TR(l * 10 + 8);
                    gemv_stage<kI, kModeResid, 2>(kH, stage_rot(kStDown, l), k, xs, ring, full, empty,
                                               p.x + (size_t)m * kH, ll_tag(g, l, kTagDown), base + m * kMaxRowsPerSM,
                                               nullptr, best[0], best_i[0], p.xs_mode, m == M - 1);
                }
            }
            TR(l * 10 + 9);
            cons_sync();
        }
        if (g >= p.prompt_len - 1) {  // lm_head + argmax (per token of the step)
#pragma unroll
            for (int m = 0; m < kMaxM; ++m) { best[m] = -INFINITY; best_i[m] = 0; }
            if (M == 1) {
                load_xs<kH>(xs, p.x, ll_tag(g, kL - 1, kTagDown), nullptr, p.final_norm, p.eps, red, perm);
                TR(280);
                gemv_stage<kH, kModeLM, 6>(p.vocab, 0, k, xs, ring, full, empty, nullptr, 0, nullptr,
                                        p.logits, best[0], best_i[0], p.xs_mode);
            } else {
                dispatch_m(M, [&](auto mc) {
                    constexpr int MM = decltype(mc)::value;
                    if constexpr (MM <= kMR) {
                        load_xs_m<MM>(xs, p.x, ll_tag(g, kL - 1, kTagDown), nullptr, tok, p.final_norm, p.eps, red, perm);
                        TR(280);
                        gemv_stage_m<MM, kModeLM>(p.vocab, 6, 0, k, xs, ring, full, empty, nullptr, 0, 0,
                                                  p.logits, best, best_i);
                    } else {
                        k = stage_big<MM, kModeLM>(p.vocab, 6, 0, k, xs, p.x, ll_tag(g, kL - 1, kTagDown), nullptr, tok,
                                                   p.final_norm, p.eps, red, ring, full, empty, nullptr, 0, 0, p.logits,
                                                   p.keys + (size_t)g * kMaxM, trs ? trs + 280 : nullptr);
                    }
                });
            }
            if ((threadIdx.x & 31) == 0) {
#pragma unroll
                for (int m = 0; m < kMaxM; ++m)
                    if (m < M && best[m] > -INFINITY) {
                        u64 key = ((u64)float_to_ordered(best[m]) << 32) | (0xFFFFFFFFu - (uint32_t)best_i[m]);
                        atomicMax(p.keys + (size_t)g * kMaxM + m, key);
                    }
            }
            TR(281);
        }
        cons_arrive(p.step_cnt);
    }
    // the last step's tokens: emitted by block 0 once every block has finished that step
    const int glast = p.pos0 + p.n_steps - 1;
    if (blockIdx.x == 0 && threadIdx.x == 32) *p.steps_done = p.n_steps;
    if (blockIdx.x == 0 && glast >= p.prompt_len - 1) {
        cons_wait(p.step_cnt, G * (glast + 1));
        if (threadIdx.x == 32) { int ps, x0; spec_accept(p, glast + 1, ps, x0, true); }
    }
}

// ---------------------------------------------------------------------------
// 05: layer-0 QKV table. Before layer 0's attention everything is a function of the token id alone:
// x = embed[tok] -> RMSNorm(ln1) -> Wqkv0 x. So T[v] = Wqkv0 RMSNorm(embed[v]) can be computed once
// for the whole vocabulary, and a decode step reads 4096 floats (one row) instead of 8 MB of weights.
// Built with the megakernel's own load_xs (same RMSNorm reduction order) and the same per-lane dot8
// order + warp_sum as dot_reg / dot_smem, so every entry is bit-identical to what the QKV stage
// computes. 256 threads: warp 0 idles, warps 1-7 play the 7 consumer warps (load_xs uses bar 1, 224).
// kL0TB tokens per block share each weight row load.
// ---------------------------------------------------------------------------
constexpr int kL0TB = 16;
__global__ void __launch_bounds__(256) l0_table_kernel(const bf16* emb, const bf16* ln1, const bf16* wqkv,
                                                       float eps, float* out, int v0, int v1) {
    extern __shared__ __align__(128) uint8_t smem[];
    float* red = reinterpret_cast<float*>(smem);        // [kCons]
    float* xs = reinterpret_cast<float*>(smem + 128);   // [kL0TB][kH], permuted layout
    if (threadIdx.x < 32) return;
    const int t0 = v0 + blockIdx.x * kL0TB, nt = min(kL0TB, v1 - t0);
    for (int j = 0; j < nt; ++j)
        load_xs<kH>(xs + j * kH, nullptr, 0, emb + (size_t)(t0 + j) * kH, ln1, eps, red, true);
    const int lane = threadIdx.x & 31, w = (threadIdx.x >> 5) - 1;
    for (int r = w; r < kQKV; r += kCons) {
        const bf16* wr = wqkv + (size_t)r * kH;
        uint4 wv[kH / 256];
#pragma unroll
        for (int i = 0; i < kH / 256; ++i) wv[i] = __ldg(reinterpret_cast<const uint4*>(wr + i * 256 + lane * 8));
        for (int j = 0; j < nt; ++j) {
            const float4* x4 = reinterpret_cast<const float4*>(xs + j * kH);
            float acc = 0.f;
#pragma unroll
            for (int i = 0; i < kH / 256; ++i) acc += dot8(wv[i], x4[i * 64 + lane], x4[i * 64 + 32 + lane]);
            acc = warp_sum(acc);
            if (lane == 0) out[(size_t)(t0 + j - v0) * kQKV + r] = acc;
        }
    }
}
constexpr int kL0Smem = 128 + kL0TB * kH * 4;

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
        if (int cap = env_int("QWEN_SMS", 0); cap > 0) sms_ = std::min(sms_, cap);  // 06: debug, fewer blocks
        if ((kH + sms_ - 1) / sms_ > kMaxRowsPerSM) die("too few SMs for kMaxRowsPerSM");
        // 05: o_proj / down_proj keep all of an SM's chunks in the ring across the token passes
        if ((kH + sms_ - 1) / sms_ > 2 * kSlots) die("too few SMs for multi-token o/down passes");
        if (spec_k_ < 0 || spec_k_ > kMaxM - 1) die("QWEN_SPEC_K must be 0.." + std::to_string(kMaxM - 1));
        if (spec_k_ > 0 && xs_mode_ != 2) die("QWEN_SPEC_K > 0 needs QWEN_XS=2");
        if (spec_nmin_ < 1 || spec_nmax_ < spec_nmin_ || spec_nmax_ > kNGramCap) die("bad QWEN_SPEC_NMIN/NMAX");
        if (sms_ < kNKV * kNSplit) die("attention needs at least 80 SMs");
        CUDA_CHECK(cudaFuncSetAttribute(qwen_megakernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        kSmemTotal));
        int per_sm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, qwen_megakernel, kThreads,
                                                                 kSmemTotal));
        if (per_sm < 1) die("megakernel does not fit on an SM");
        pfa::pf_attention_setup();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaFuncSetAttribute(pf_gemm_mma<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, mma_smem<true>()));
        CUDA_CHECK(cudaFuncSetAttribute(pf_gemm_mma<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, mma_smem<false>()));

        ll_words_ = (size_t)kMaxM * (kH + kQKV + kQ + kI + (size_t)kPartStride);  // per token slot
        CUDA_CHECK(cudaMalloc(&ll_, ll_words_ * sizeof(u64)));
        x_ = ll_; qkv_ = x_ + kMaxM * kH; att_ = qkv_ + kMaxM * kQKV; act_ = att_ + kMaxM * kQ;
        part_ = act_ + kMaxM * kI;
        CUDA_CHECK(cudaMalloc(&logits_, c_.vocab_size * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&prompt_, cap_ * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&out_, cap_ * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&keys_, (size_t)cap_ * kMaxM * sizeof(u64)));
        CUDA_CHECK(cudaMalloc(&seq_, cap_ * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&desc_, (size_t)cap_ * kDescW * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&last_pos_, 2 * sizeof(int)));  // last_pos, steps_done
        CUDA_CHECK(cudaMalloc(&step_cnt_, 128));
        CUDA_CHECK(cudaMallocHost(&h_out_, cap_ * sizeof(int)));

        kv_layer_stride_ = (size_t)cap_ * KV;
        // QWEN_KV_LAYOUT=0: [L][pos][kvh][D] (02)   1: [L][kvh][pos][D] (head-major: a split's rows
        // of one kv head are one contiguous range)
        kv_tok_ = kv_layout_ ? (size_t)kD : (size_t)kKV;
        kv_head_ = kv_layout_ ? (size_t)cap_ * kD : (size_t)kD;
        kv_bytes_ = (size_t)kL * kv_layer_stride_ * sizeof(bf16);
        CUDA_CHECK(cudaMalloc(&k_cache_, kv_bytes_));
        CUDA_CHECK(cudaMalloc(&v_cache_, kv_bytes_));

        // RoPE table, computed like HF in fp32: inv_freq = 1/theta^(2i/D), angle = fp32(pos * inv_freq)
        std::vector<float2> rope((size_t)cap_ * (kD / 2));
        for (int pos = 0; pos < cap_; ++pos)
            for (int i = 0; i < kD / 2; ++i) {
                float inv = 1.0f / powf(c_.rope_theta, (float)(2 * i) / (float)kD);
                float ang = (float)pos * inv;
                rope[(size_t)pos * (kD / 2) + i] = make_float2((float)cos((double)ang), (float)sin((double)ang));
            }
        CUDA_CHECK(cudaMalloc(&rope_, rope.size() * sizeof(float2)));
        CUDA_CHECK(cudaMemcpy(rope_, rope.data(), rope.size() * sizeof(float2), cudaMemcpyHostToDevice));

        // L2 residency: the first QWEN_L2_PIN_MB of the weight arena are loaded with evict_last
        const char* pe = getenv("QWEN_L2_PIN_MB");
        pin_mb_ = pe ? atoi(pe) : kDefaultPinMB;
        size_t pin = std::min((size_t)pin_mb_ << 20, m_.w.arena_bytes);
        pin_lo_ = (const uint8_t*)m_.w.arena;
        pin_hi_ = pin_lo_ + pin;

        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
        if (l0_mode_) build_l0_table();
        if (const char* tp = getenv("QWEN_TRACE")) {  // QWEN_TRACE=<pos>: record that step's timeline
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
        cudaFree(ll_); cudaFree(logits_);
        cudaFree(prompt_); cudaFree(out_); cudaFree(keys_); cudaFree(step_cnt_); cudaFree(rope_);
        cudaFree(seq_); cudaFree(desc_); cudaFree(last_pos_);
        cudaFreeHost(h_out_);
        cudaFree(k_cache_); cudaFree(v_cache_);
        if (trace_) cudaFree(trace_);
        if (l0_host_) cudaFreeHost(l0_host_);
        if (l0_mode_ == 2 && l0_dev_) cudaFree(l0_dev_);
    }
    MegaEngine(const MegaEngine&) = delete;
    MegaEngine& operator=(const MegaEngine&) = delete;

    size_t kv_cache_bytes() const { return 2 * kv_bytes_; }
    int l0_mode() const { return l0_mode_; }
    const float* logits() const { return logits_; }
    int pin_mb() const { return pin_mb_; }
    int sms() const { return sms_; }

    // Start a new sequence. LL buffers are cleared so no stale tag from a previous sequence matches.
    void reset(const std::vector<int>& prompt) {
        if ((int)prompt.size() > max_seq_) die("prompt exceeds max_seq");
        prompt_len_ = (int)prompt.size();
        pos_ = 0;
        CUDA_CHECK(cudaMemcpyAsync(prompt_, prompt.data(), prompt.size() * sizeof(int),
                                   cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemsetAsync(ll_, 0, ll_words_ * sizeof(u64), stream_));
        CUDA_CHECK(cudaMemsetAsync(keys_, 0, (size_t)cap_ * kMaxM * sizeof(u64), stream_));
        CUDA_CHECK(cudaMemcpyAsync(seq_, prompt.data(), prompt.size() * sizeof(int), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemsetAsync(step_cnt_, 0, 128, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    // The last prompt position produces the first output token.
    //   kPfMega: the megakernel walks the prompt one token per step (02), in launches of 64 steps
    //   others : batched prefill (all prompt tokens per layer), then decode continues in the megakernel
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
    // per-category GPU time of the last batched prefill (QWEN_PF_PROFILE=1)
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
    // 05: number of tokens emitted so far (a step emits 1..kMaxM tokens)
    // (the last launch may have ended early at EOS / max_new: the step counter follows the steps run)
    int emitted() {
        int h[2] = {0, 0};
        CUDA_CHECK(cudaMemcpyAsync(h, last_pos_, 2 * sizeof(int), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        pos_ -= last_launch_ - h[1];
        last_launch_ = h[1];
        return h[0] - prompt_len_ + 1;
    }
    // stop inside a launch once max_new tokens are out or an EOS is emitted (eos empty: never)
    void set_stop(int max_new, const std::vector<int>& eos) {
        max_new_ = max_new;
        eos_ = eos;
        if (eos_.size() > 4) eos_.resize(4);
    }
    int steps() const { return pos_; }
    int spec_k() const { return spec_k_; }
    // per-step descriptors of steps [g0, g1): {pos, M}
    std::vector<int> descs(int g0, int g1) {
        std::vector<int> h((size_t)std::max(0, g1 - g0) * kDescW);
        if (!h.empty())
            CUDA_CHECK(cudaMemcpy(h.data(), desc_ + (size_t)g0 * kDescW, h.size() * sizeof(int), cudaMemcpyDeviceToHost));
        return h;
    }
    const int* fetch(int first, int n) {
        CUDA_CHECK(cudaMemcpyAsync(h_out_ + first, out_ + first, n * sizeof(int),
                                   cudaMemcpyDeviceToHost, stream_));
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
        fprintf(stderr, "trace    : pos %d -> %s\n", trace_pos_, path);
    }

private:
    const QwenModel& m_;
    const QwenConfig& c_;
    int max_seq_, cap_, sms_ = 0, pin_mb_ = 0;
    int prompt_len_ = 0, pos_ = 0;   // pos_: next step index g (== position without spec)
    int *seq_ = nullptr, *desc_ = nullptr, *last_pos_ = nullptr;
    int max_new_ = 1 << 30, last_launch_ = 0;
    std::vector<int> eos_;
    // 05 speculative decoding knobs: max drafted tokens per step (0 = off) and n-gram lengths
    int spec_k_ = env_int("QWEN_SPEC_K", 2);
    int spec_nmin_ = env_int("QWEN_SPEC_NMIN", 1), spec_nmax_ = env_int("QWEN_SPEC_NMAX", 3);
    int spec_policy_ = env_int("QWEN_SPEC_POLICY", 1);
    int ksplit_ = env_int("QWEN_KSPLIT", 1);  // 06
    int spec_nbig_ = env_int("QWEN_SPEC_NBIG", 4);
    u64 *ll_, *x_, *qkv_, *att_, *act_, *part_;
    size_t ll_words_;
    float* logits_;
    int *prompt_, *out_, *h_out_;
    u64* keys_;
    unsigned* step_cnt_;
    float2* rope_;
    bf16 *k_cache_, *v_cache_;
    size_t kv_layer_stride_, kv_bytes_;
    const uint8_t *pin_lo_, *pin_hi_;
    cudaStream_t stream_;
    u64* trace_ = nullptr;
    int trace_pos_ = -1;
    int l2_tail_ = getenv("QWEN_L2_TAIL") ? atoi(getenv("QWEN_L2_TAIL")) : 1;
    int inflight_ = std::max(1, std::min(kSlots, getenv("QWEN_INFLIGHT") ? atoi(getenv("QWEN_INFLIGHT")) : 1));
    int kv_touch_ = getenv("QWEN_KV_TOUCH") ? atoi(getenv("QWEN_KV_TOUCH")) : 1;
    static int env_int(const char* n, int d) { const char* v = getenv(n); return v ? atoi(v) : d; }
    int xs_mode_ = env_int("QWEN_XS", 2);
    int kv_layout_ = env_int("QWEN_KV_LAYOUT", 1);
    int att_tile_ = env_int("QWEN_ATT_TILE", kAttTile) == 1 ? 1 : kAttTile;
    size_t kv_tok_ = 0, kv_head_ = 0;

    // ---- 05: layer-0 QKV table (QWEN_L0_TABLE = 0 off | 1 pinned host memory, read over PCIe
    //      (zero-copy; VRAM unchanged) | 2 device memory (+2.5 GB VRAM, for comparison)) ----
    int l0_mode_ = env_int("QWEN_L0_TABLE", 0);
    float* l0_host_ = nullptr;   // pinned + mapped host table (mode 1)
    float* l0_dev_ = nullptr;    // pointer the kernel reads (device alias of l0_host_, or VRAM)
    void build_l0_table() {
        const int V = c_.vocab_size;
        const size_t bytes = (size_t)V * kQKV * sizeof(float);
        auto t0 = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaFuncSetAttribute(l0_table_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kL0Smem));
        const LayerWeights& L = m_.w.layers[0];
        const int kBatch = 8192;  // tokens per staging batch
        float* stage = nullptr;
        if (l0_mode_ == 2) {
            CUDA_CHECK(cudaMalloc(&l0_dev_, bytes));
        } else {
            CUDA_CHECK(cudaHostAlloc(&l0_host_, bytes, cudaHostAllocMapped));
            CUDA_CHECK(cudaHostGetDevicePointer(&l0_dev_, l0_host_, 0));
            CUDA_CHECK(cudaMalloc(&stage, (size_t)kBatch * kQKV * sizeof(float)));
        }
        for (int v0 = 0; v0 < V; v0 += kBatch) {
            const int v1 = std::min(V, v0 + kBatch);
            float* dst = l0_mode_ == 2 ? l0_dev_ + (size_t)v0 * kQKV : stage;
            l0_table_kernel<<<(v1 - v0 + kL0TB - 1) / kL0TB, 256, kL0Smem, stream_>>>(
                m_.w.embed_tokens, L.input_layernorm, L.q_proj, c_.rms_norm_eps, dst, v0, v1);
            CUDA_CHECK(cudaGetLastError());
            if (stage)
                CUDA_CHECK(cudaMemcpyAsync(l0_host_ + (size_t)v0 * kQKV, stage, (size_t)(v1 - v0) * kQKV * 4,
                                           cudaMemcpyDeviceToHost, stream_));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        if (stage) CUDA_CHECK(cudaFree(stage));
        fprintf(stderr, "l0 table : %.0f MB in %s, built in %.0f ms\n", bytes / 1e6,
                l0_mode_ == 2 ? "VRAM" : "pinned host memory (zero-copy)",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }

    // ---- batched prefill state ----
    int prefill_mode_ = kPfMma;
    bool mma_split_ = true, profile_ = false;
    // prefill attention: 0 = 03 one row at a time, 1 = 03 8-row register tile (fp32 SIMT),
    //                    2 = 04 tensor cores bf16 Q/P, 3 = 04 tensor cores bf16 hi+lo Q/P
    int pf_att_mode_ = env_int("QWEN_PF_ATT", 3);
    // tensor-core attention ablation knobs (04 defaults: 2 stages, no diagonal chunk skip, heaviest first)
    pfa::TcOpts tc_opts_{env_int("QWEN_TC_ST", pfa::kTcSt) == 1 ? 1 : pfa::kTcSt, env_int("QWEN_TC_SKIP", 0) != 0,
                         env_int("QWEN_TC_ORDER", 1) != 0};
    int pf_cap_ = 0;                  // prompt rows the buffers hold
    float *pf_x_ = nullptr, *pf_a32_ = nullptr, *pf_q_ = nullptr, *pf_att_ = nullptr, *pf_act_ = nullptr;
    float *pf_xn_ = nullptr, *pf_y_ = nullptr;
    bf16 *pf_ahi_ = nullptr, *pf_alo_ = nullptr;
    size_t pf_y_cap_ = 0;             // floats in pf_y_ (split-K partials)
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
    // launch f() and, when profiling, attribute its GPU time to `cat`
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
        p.embed = m_.w.embed_tokens;
        p.lm_head = m_.w.lm_head;
        p.final_norm = m_.w.final_norm;
        p.x = x_; p.qkv = qkv_; p.att = att_; p.act = act_; p.part = part_;
        p.logits = logits_;
        p.kc = k_cache_; p.vc = v_cache_;
        p.rope = rope_;
        p.prompt = prompt_;
        p.keys = keys_;
        p.out = out_;
        p.step_cnt = step_cnt_;
        p.pin_lo = pin_lo_; p.pin_hi = pin_hi_;
        p.kv_layer_stride = kv_layer_stride_;
        p.prompt_len = prompt_len_;
        p.pos0 = pos_;
        p.n_steps = n_steps;
        p.vocab = c_.vocab_size;
        p.eps = c_.rms_norm_eps;
        p.scale = 1.f / sqrtf((float)kD);
        p.l2_tail = l2_tail_;
        p.inflight = inflight_;
        p.kv_touch = kv_touch_;
        p.trace = trace_;
        p.trace_pos = trace_pos_;
        p.xs_mode = xs_mode_;
        p.kv_tok = kv_tok_; p.kv_head = kv_head_;
        p.att_tile = att_tile_;
        p.l0tab = l0_mode_ ? l0_dev_ : nullptr;
        p.seq = seq_; p.desc = desc_; p.last_pos = last_pos_;
        p.spec_k = spec_k_; p.spec_nmin = spec_nmin_; p.spec_nmax = spec_nmax_; p.spec_policy = spec_policy_;
        p.ksplit = ksplit_; p.spec_nbig = spec_nbig_;
        p.cap = cap_;
        p.stop_pos = prompt_len_ + max_new_ - 1;
        p.n_eos = (int)eos_.size();
        for (int i = 0; i < p.n_eos; ++i) p.eos[i] = eos_[i];
        p.steps_done = last_pos_ + 1;
        last_launch_ = n_steps;
        void* args[] = {&p};
        CUDA_CHECK(cudaLaunchCooperativeKernel((void*)qwen_megakernel, dim3(sms_), dim3(kThreads), args,
                                               kSmemTotal, stream_));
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
    fprintf(stderr, "mega     : %d blocks x %d threads, %d B smem, L2 pin %d MB\n", engine.sms(), kThreads,
            kSmemTotal, engine.pin_mb());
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
