// prefill_attention.cuh  (04: causal GQA prefill attention kernels, shared by qwen_inference.cu and
// the PyTorch comparison in bench/attn_bench.py)
//
// Self-contained: only needs <cuda_bf16.h>. Shapes are Qwen3-0.6B's (head_dim 128, 16 q heads,
// 8 kv heads -> 2 q heads per kv head).
//
// Data layout (same for every kernel):
//   Q   fp32 [P][16 * 128], already q-normed, RoPE'd and multiplied by 1/sqrt(128)
//   K,V bf16, row of (position t, kv head h) at kc + h * kv_head + t * kv_tok   (128 contiguous)
//   out fp32 [P][16 * 128]
//
// Kernels:
//   pf_attention     (03, QWEN_PF_ATT=0) fp32 SIMT, one query row at a time per warp
//   pf_attention_rt  (03, QWEN_PF_ATT=1) fp32 SIMT, 8-row register tile per warp
//   pf_attention_tc  (04, QWEN_PF_ATT=2/3) tensor cores (mma.sync m16n8k16 bf16 -> fp32), FA2 style.
//                    SPLIT=false: Q and P rounded to bf16 (standard flash-attention numerics).
//                    SPLIT=true : Q and P split into bf16 hi + lo (2 MMAs per product), so the result
//                                 stays close to the fp32 kernels. K and V are bf16 in the cache
//                                 already, so the B operands are exact either way.
#pragma once
#include <cuda_bf16.h>
#include <cstdint>

namespace pfa {

constexpr int kD = 128;        // head dim
constexpr int kG = 2;          // q heads per kv head
constexpr int kNH = 16;        // q heads
constexpr int kNKV = 8;        // kv heads
constexpr int kQ = kNH * kD;   // Q / out row stride (floats)

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ uint32_t tc_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// ===========================================================================
// 03 kernels (unchanged apart from the namespace)
// ===========================================================================
// Causal GQA flash-attention for the prompt, fp32. Block = (32 query positions, kv head): 64 query
// rows (both q heads of the group) share each 32-key K/V tile staged in smem. Warp w owns 8 rows.
// Scores: lane j computes the full 128-dim dot for key j (K tile row stride 132 floats -> the
// float4 reads of 8 lanes hit distinct banks; q is a broadcast), so there is no shuffle reduction
// per key; probabilities go through smem and lane d4 accumulates dims 4*d4..4*d4+3 of P.V.
constexpr int kAQ = 32, kAK = 32, kAKLd = kD + 4;
constexpr int kAttSmem = (kG * kAQ * kD + kAK * kAKLd + kAK * kD + 8 * kAK) * 4;
__global__ void __launch_bounds__(256) pf_attention(const float* Q, const __nv_bfloat16* kc, const __nv_bfloat16* vc,
                                                     size_t kv_tok, size_t kv_head, int P, float* att) {
    extern __shared__ __align__(16) float smf[];
    float* Qs = smf;
    float* Ks = Qs + kG * kAQ * kD;
    float* Vs = Ks + kAK * kAKLd;
    float* Ps = Vs + kAK * kD;
    const int q0 = blockIdx.x * kAQ, kvh = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    for (int idx = tid; idx < kG * kAQ * kD / 4; idx += 256) {
        const int r = idx >> 5, d4 = idx & 31, g = r / kAQ, pos = q0 + r % kAQ;
        reinterpret_cast<float4*>(Qs)[idx] =
            pos < P ? reinterpret_cast<const float4*>(Q + (size_t)pos * kQ + (kvh * kG + g) * kD)[d4] : make_float4(0, 0, 0, 0);
    }
    const int g = w >> 2, rb = (w & 3) * 8, qb = q0 + rb;  // rows g*kAQ + rb + i, positions qb + i
    float mrow[8], lrow[8];
    float4 orow[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { mrow[i] = -INFINITY; lrow[i] = 0.f; orow[i] = make_float4(0, 0, 0, 0); }
    const int qmax = min(q0 + kAQ, P) - 1;
    const __nv_bfloat16* kbase = kc + kvh * kv_head;
    const __nv_bfloat16* vbase = vc + kvh * kv_head;
    for (int k0 = 0; k0 <= qmax; k0 += kAK) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2; ++i) {  // 32 rows x 16 chunks of 8 bf16, for K and V
            const int idx = tid + i * 256, r = idx >> 4, c = (idx & 15) * 8, key = k0 + r;
            uint4 kr = make_uint4(0, 0, 0, 0), vr = make_uint4(0, 0, 0, 0);  // keys >= P: zeros (never NaN)
            if (key < P) {
                kr = *reinterpret_cast<const uint4*>(kbase + (size_t)key * kv_tok + c);
                vr = *reinterpret_cast<const uint4*>(vbase + (size_t)key * kv_tok + c);
            }
            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kr);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vr);
            float2 a = __bfloat1622float2(k2[0]), b = __bfloat1622float2(k2[1]);
            float2 cc = __bfloat1622float2(k2[2]), d = __bfloat1622float2(k2[3]);
            *reinterpret_cast<float4*>(Ks + r * kAKLd + c) = make_float4(a.x, a.y, b.x, b.y);
            *reinterpret_cast<float4*>(Ks + r * kAKLd + c + 4) = make_float4(cc.x, cc.y, d.x, d.y);
            a = __bfloat1622float2(v2[0]); b = __bfloat1622float2(v2[1]);
            cc = __bfloat1622float2(v2[2]); d = __bfloat1622float2(v2[3]);
            *reinterpret_cast<float4*>(Vs + r * kD + c) = make_float4(a.x, a.y, b.x, b.y);
            *reinterpret_cast<float4*>(Vs + r * kD + c + 4) = make_float4(cc.x, cc.y, d.x, d.y);
        }
        __syncthreads();
        if (qb + 7 < k0) continue;  // every row of this warp precedes the tile (warp-uniform)
        const float4* kr4 = reinterpret_cast<const float4*>(Ks + lane * kAKLd);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int pos = qb + i;
            if (pos < k0 || pos >= P) continue;  // warp-uniform
            const float4* q4 = reinterpret_cast<const float4*>(Qs + (g * kAQ + rb + i) * kD);
            float s = 0.f;
#pragma unroll 8
            for (int d4 = 0; d4 < kD / 4; ++d4) {
                const float4 q = q4[d4], k = kr4[d4];
                s += q.x * k.x + q.y * k.y + q.z * k.z + q.w * k.w;
            }
            if (k0 + lane > pos) s = -INFINITY;
            const float mn = fmaxf(mrow[i], warp_max(s));
            const float corr = expf(mrow[i] - mn), pr = expf(s - mn);
            lrow[i] = lrow[i] * corr + pr;  // per-lane partial; reduced once at the end
            Ps[w * kAK + lane] = pr;
            __syncwarp();
            float4 o = make_float4(orow[i].x * corr, orow[i].y * corr, orow[i].z * corr, orow[i].w * corr);
            const int jn = min(kAK, pos - k0 + 1);  // keys beyond pos have p = 0
            for (int j = 0; j < jn; ++j) {
                const float pj = Ps[w * kAK + j];
                const float4 v = reinterpret_cast<const float4*>(Vs + j * kD)[lane];
                o.x += pj * v.x; o.y += pj * v.y; o.z += pj * v.z; o.w += pj * v.w;
            }
            __syncwarp();
            orow[i] = o; mrow[i] = mn;
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int pos = qb + i;
        if (pos >= P) continue;
        const float l = warp_sum(lrow[i]);
        *reinterpret_cast<float4*>(att + (size_t)pos * kQ + (kvh * kG + g) * kD + lane * 4) =
            make_float4(orow[i].x / l, orow[i].y / l, orow[i].z / l, orow[i].w / l);
    }
}

// Register-tiled variant (03 default): the warp computes its 8 rows together, so each K float4 read
// from smem feeds 8 rows (8 q broadcasts + 1 K read per 32 FMAs instead of 2 reads per 4 FMAs), and
// each V float4 feeds 8 rows in P.V (probabilities read 4 keys at a time). Rows that lie entirely
// before the tile need no special case: tile 0 always contains key 0 <= pos, so their running max is
// finite and a fully masked tile gives corr = 1, p = 0.
constexpr int kAttSmemRT = (kG * kAQ * kD + kAK * kAKLd + kAK * kD + 8 * 8 * kAK) * 4;
__global__ void __launch_bounds__(256) pf_attention_rt(const float* Q, const __nv_bfloat16* kc, const __nv_bfloat16* vc,
                                                        size_t kv_tok, size_t kv_head, int P, float* att) {
    extern __shared__ __align__(16) float smf[];
    float* Qs = smf;
    float* Ks = Qs + kG * kAQ * kD;
    float* Vs = Ks + kAK * kAKLd;
    float* Ps = Vs + kAK * kD;  // [warp][row][key]
    const int q0 = blockIdx.x * kAQ, kvh = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    for (int idx = tid; idx < kG * kAQ * kD / 4; idx += 256) {
        const int r = idx >> 5, d4 = idx & 31, g = r / kAQ, pos = q0 + r % kAQ;
        reinterpret_cast<float4*>(Qs)[idx] =
            pos < P ? reinterpret_cast<const float4*>(Q + (size_t)pos * kQ + (kvh * kG + g) * kD)[d4] : make_float4(0, 0, 0, 0);
    }
    const int g = w >> 2, rb = (w & 3) * 8, qb = q0 + rb;
    float mrow[8], lrow[8];
    float4 orow[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { mrow[i] = -INFINITY; lrow[i] = 0.f; orow[i] = make_float4(0, 0, 0, 0); }
    const int qmax = min(q0 + kAQ, P) - 1;
    const __nv_bfloat16* kbase = kc + kvh * kv_head;
    const __nv_bfloat16* vbase = vc + kvh * kv_head;
    const float4* q4 = reinterpret_cast<const float4*>(Qs + (g * kAQ + rb) * kD);
    float* pw = Ps + w * 8 * kAK;
    for (int k0 = 0; k0 <= qmax; k0 += kAK) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256, r = idx >> 4, c = (idx & 15) * 8, key = k0 + r;
            uint4 kr = make_uint4(0, 0, 0, 0), vr = make_uint4(0, 0, 0, 0);
            if (key < P) {
                kr = *reinterpret_cast<const uint4*>(kbase + (size_t)key * kv_tok + c);
                vr = *reinterpret_cast<const uint4*>(vbase + (size_t)key * kv_tok + c);
            }
            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kr);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vr);
            float2 a = __bfloat1622float2(k2[0]), b = __bfloat1622float2(k2[1]);
            float2 cc = __bfloat1622float2(k2[2]), d = __bfloat1622float2(k2[3]);
            *reinterpret_cast<float4*>(Ks + r * kAKLd + c) = make_float4(a.x, a.y, b.x, b.y);
            *reinterpret_cast<float4*>(Ks + r * kAKLd + c + 4) = make_float4(cc.x, cc.y, d.x, d.y);
            a = __bfloat1622float2(v2[0]); b = __bfloat1622float2(v2[1]);
            cc = __bfloat1622float2(v2[2]); d = __bfloat1622float2(v2[3]);
            *reinterpret_cast<float4*>(Vs + r * kD + c) = make_float4(a.x, a.y, b.x, b.y);
            *reinterpret_cast<float4*>(Vs + r * kD + c + 4) = make_float4(cc.x, cc.y, d.x, d.y);
        }
        __syncthreads();
        if (qb + 7 < k0 || qb >= P) continue;  // warp-uniform
        const float4* kr4 = reinterpret_cast<const float4*>(Ks + lane * kAKLd);
        float s[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i] = 0.f;
#pragma unroll 4
        for (int d4 = 0; d4 < kD / 4; ++d4) {
            const float4 k = kr4[d4];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 q = q4[i * (kD / 4) + d4];
                s[i] += q.x * k.x + q.y * k.y + q.z * k.z + q.w * k.w;
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (k0 + lane > qb + i) s[i] = -INFINITY;
            const float mn = fmaxf(mrow[i], warp_max(s[i]));
            const float corr = expf(mrow[i] - mn), pr = expf(s[i] - mn);
            lrow[i] = lrow[i] * corr + pr;
            pw[i * kAK + lane] = pr;
            orow[i].x *= corr; orow[i].y *= corr; orow[i].z *= corr; orow[i].w *= corr;
            mrow[i] = mn;
        }
        __syncwarp();
        const int jn = min(kAK, qb + 7 - k0 + 1);  // keys past the warp's last row have p = 0
        for (int j = 0; j < jn; j += 4) {          // jn > 0; p beyond jn is 0, so rounding up is safe
            const float4* v4 = reinterpret_cast<const float4*>(Vs + j * kD) + lane;
            const float4 v0 = v4[0], v1 = v4[kD / 4], v2 = v4[2 * kD / 4], v3 = v4[3 * kD / 4];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 p = *reinterpret_cast<const float4*>(pw + i * kAK + j);
                orow[i].x += p.x * v0.x + p.y * v1.x + p.z * v2.x + p.w * v3.x;
                orow[i].y += p.x * v0.y + p.y * v1.y + p.z * v2.y + p.w * v3.y;
                orow[i].z += p.x * v0.z + p.y * v1.z + p.z * v2.z + p.w * v3.z;
                orow[i].w += p.x * v0.w + p.y * v1.w + p.z * v2.w + p.w * v3.w;
            }
        }
        __syncwarp();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int pos = qb + i;
        if (pos >= P) continue;
        const float l = warp_sum(lrow[i]);
        *reinterpret_cast<float4*>(att + (size_t)pos * kQ + (kvh * kG + g) * kD + lane * 4) =
            make_float4(orow[i].x / l, orow[i].y / l, orow[i].z / l, orow[i].w / l);
    }
}

// ===========================================================================
// 04: tensor-core flash-attention (FA2 dataflow on mma.sync m16n8k16)
// ===========================================================================
// Block = (kTcPos query positions, kv head) = kG * kTcPos rows, both q heads of the GQA group, so
// every K/V tile in smem is used by 2 heads. Warp w owns 16 rows: head w / (kTcW/2), positions
// q0 + (w % (kTcW/2)) * 16 + 0..15. Per 64-key tile:
//   S[16 x 64]  = Q K^T   Q fragments live in registers for the whole kernel (loaded once, split
//                         into bf16 hi[/lo]); K fragments via ldmatrix from a padded smem tile
//   online softmax        each row is spread over the 4 lanes of a quad -> 2 shuffles per max/sum
//   O[16 x 128] += P V    the S accumulator layout (m16n8, fp32) of two adjacent n8 tiles equals the
//                         A-operand layout (m16k16) -> P never leaves registers. V fragments via
//                         ldmatrix.trans (V is [key][dim] in smem, the MMA wants it k-major)
// K/V tiles: bf16 straight from the cache with cp.async (no fp32 conversion), kTcSt-stage ring,
// rows padded to 136 bf16 (272 B: 8 rows of an ldmatrix phase hit 8 distinct 16 B bank groups).
// Blocks are issued heaviest first (causal: block x needs x + 1 tiles).
// Ablation template knobs (defaults = the 04 kernel): ST = cp.async stages (1 = load, wait, compute),
// SKIP = skip the 16-key chunks of the diagonal tile that lie past the warp's last row (off: it does not
// shorten the block, whose last warp needs every chunk, and costs ~1%), HEAVY = issue
// the heaviest blocks first (otherwise block index order = lightest first).
//
// Fragment layouts of mma.m16n8k16 (gid = lane / 4, tq = lane % 4):
//   A (16x16, row): a0 = A[gid][2tq..+1]  a1 = A[gid+8][2tq..+1]  a2 = A[gid][2tq+8..]  a3 = A[gid+8][2tq+8..]
//   B (16x8, col) : b0 = B[2tq..+1][gid]  b1 = B[2tq+8..+9][gid]
//   C (16x8)      : c0,c1 = C[gid][2tq..+1]   c2,c3 = C[gid+8][2tq..+1]
// Tile config (overridable with -DTC_W= -DTC_N= -DTC_ST= for sweeps; 8/64/2 is fastest for bf16 at
// P = 2048; 4 warps is ~5% faster for hi+lo; 3 stages of 64 keys exceed the 99 KB smem limit)
#ifndef TC_W
#define TC_W 8
#endif
#ifndef TC_N
#define TC_N 64
#endif
#ifndef TC_ST
#define TC_ST 2
#endif
constexpr int kTcW = TC_W;              // warps per block
constexpr int kTcPos = kTcW / kG * 16;  // query positions per block (64)
constexpr int kTcN = TC_N;              // keys per tile
constexpr int kTcLd = kD + 8;           // padded smem row (bf16)
constexpr int kTcSt = TC_ST;            // cp.async stages
constexpr int kTcTile = kTcN * kTcLd;   // bf16 per K (or V) tile
constexpr int kAttSmemTC = kTcSt * 2 * kTcTile * 2;
constexpr int tc_smem(int st) { return st * 2 * kTcTile * 2; }

__device__ __forceinline__ void tc_mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void tc_cp16(uint32_t dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void tc_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void tc_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }

// x (lower column) and y -> one bf16x2 register; hi = rn(x), lo = rn(x - hi)
__device__ __forceinline__ uint32_t pack_hi(float x, float y, float& rx, float& ry) {
    __nv_bfloat162 h = __floats2bfloat162_rn(x, y);
    const float2 f = __bfloat1622float2(h);
    rx = x - f.x; ry = y - f.y;
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t pack_bf(float x, float y) {
    __nv_bfloat162 h = __floats2bfloat162_rn(x, y);
    return *reinterpret_cast<uint32_t*>(&h);
}

template <bool SPLIT, int ST = kTcSt, bool SKIP = false, bool HEAVY = true>
__global__ void __launch_bounds__(kTcW * 32) pf_attention_tc(const float* Q, const __nv_bfloat16* kc,
                                                             const __nv_bfloat16* vc, size_t kv_tok,
                                                             size_t kv_head, int P, float* att) {
    extern __shared__ __align__(128) __nv_bfloat16 smb[];  // [stage][K | V][kTcN][kTcLd]
    const int qblk = HEAVY ? gridDim.x - 1 - blockIdx.x : blockIdx.x;  // heaviest blocks first
    const int q0 = qblk * kTcPos, kvh = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, gid = lane >> 2, tq = lane & 3;
    const int head = kvh * kG + w / (kTcW / kG);
    const int pw0 = q0 + (w % (kTcW / kG)) * 16;  // first position of this warp's 16 rows
    const int pA = pw0 + gid, pB = pA + 8;        // the two rows this lane holds

    // ---- Q -> A fragments (registers, whole kernel) ----
    uint32_t qh[kD / 16][4], ql[SPLIT ? kD / 16 : 1][4];
    {
        const float* qa = Q + (size_t)min(pA, P - 1) * kQ + head * kD + 2 * tq;
        const float* qb = Q + (size_t)min(pB, P - 1) * kQ + head * kD + 2 * tq;
#pragma unroll
        for (int kk = 0; kk < kD / 16; ++kk) {
            const float2 x0 = *reinterpret_cast<const float2*>(qa + kk * 16);
            const float2 x1 = *reinterpret_cast<const float2*>(qb + kk * 16);
            const float2 x2 = *reinterpret_cast<const float2*>(qa + kk * 16 + 8);
            const float2 x3 = *reinterpret_cast<const float2*>(qb + kk * 16 + 8);
            if constexpr (SPLIT) {
                float r0, r1, r2, r3, r4, r5, r6, r7;
                qh[kk][0] = pack_hi(x0.x, x0.y, r0, r1); ql[kk][0] = pack_bf(r0, r1);
                qh[kk][1] = pack_hi(x1.x, x1.y, r2, r3); ql[kk][1] = pack_bf(r2, r3);
                qh[kk][2] = pack_hi(x2.x, x2.y, r4, r5); ql[kk][2] = pack_bf(r4, r5);
                qh[kk][3] = pack_hi(x3.x, x3.y, r6, r7); ql[kk][3] = pack_bf(r6, r7);
            } else {
                qh[kk][0] = pack_bf(x0.x, x0.y); qh[kk][1] = pack_bf(x1.x, x1.y);
                qh[kk][2] = pack_bf(x2.x, x2.y); qh[kk][3] = pack_bf(x3.x, x3.y);
            }
        }
    }

    float o[kD / 8][4];
#pragma unroll
    for (int j = 0; j < kD / 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float mA = -INFINITY, mB = -INFINITY, lA = 0.f, lB = 0.f;  // running max (log2 domain) / sum
    constexpr float kLog2e = 1.4426950408889634f;

    const int last = min(q0 + kTcPos, P) - 1;  // last query position of the block
    const int ntiles = last / kTcN + 1;
    const __nv_bfloat16* kbase = kc + kvh * kv_head;
    const __nv_bfloat16* vbase = vc + kvh * kv_head;
    const uint32_t sbase = tc_smem_u32(smb);

    auto load_tile = [&](int t) {  // K and V rows t*64 .. t*64+63 into stage t % ST
        const uint32_t ks = sbase + (uint32_t)((t % ST) * 2 * kTcTile) * 2, vs = ks + kTcTile * 2;
#pragma unroll
        for (int i = 0; i < kTcN * kD / 8 / (kTcW * 32); ++i) {  // 16 B chunks per thread, K and V each
            const int idx = tid + i * kTcW * 32, r = idx >> 4, c = (idx & 15) * 8, key = t * kTcN + r;
            const int ok = key < P;
            const size_t off = (size_t)(ok ? key : 0) * kv_tok + c;
            const uint32_t so = (uint32_t)(r * kTcLd + c) * 2;
            tc_cp16(ks + so, kbase + off, ok ? 16 : 0);  // keys >= P: zero-filled (never NaN)
            tc_cp16(vs + so, vbase + off, ok ? 16 : 0);
        }
    };
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) {
        if (s < ntiles) load_tile(s);
        tc_commit();
    }

    // ldmatrix lane addressing (byte offsets within a tile)
    //   K (non-trans, B of S):   matrices (keys +0, dims +0) (keys +0, dims +8) (keys +8, dims +0) (keys +8, dims +8)
    //   V (trans, B of P.V):     matrices (keys +0, dims +0) (keys +8, dims +0) (keys +0, dims +8) (keys +8, dims +8)
    const int mi = lane >> 3, mr = lane & 7;
    const uint32_t koff = (uint32_t)(((mi >> 1) * 8 + mr) * kTcLd + (mi & 1) * 8) * 2;
    const uint32_t voff = (uint32_t)(((mi & 1) * 8 + mr) * kTcLd + (mi >> 1) * 8) * 2;

    for (int t = 0; t < ntiles; ++t) {
        if (t + ST - 1 < ntiles) load_tile(t + ST - 1);
        tc_commit();
        tc_wait<ST - 1>();
        __syncthreads();
        const int k0 = t * kTcN;
        if (k0 <= pw0 + 15) {  // warp-uniform: some key of the tile is visible to some row
            const uint32_t ks = sbase + (uint32_t)((t % ST) * 2 * kTcTile) * 2, vs = ks + kTcTile * 2;
            // keys visible to this warp: only the 16-key chunks that start at or before its last row
            const int nch = SKIP ? min(kTcN / 16, (pw0 + 15 - k0) / 16 + 1) : kTcN / 16;

            // ---- S = Q K^T ----
            float s[kTcN / 8][4];
#pragma unroll
            for (int j = 0; j < kTcN / 8; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
            for (int kk = 0; kk < kD / 16; ++kk) {
#pragma unroll
                for (int np = 0; np < kTcN / 16; ++np) {
                    if (np < nch) {
                        uint32_t b[4];
                        ldsm_x4(b, ks + koff + (uint32_t)(np * 16 * kTcLd + kk * 16) * 2);
                        tc_mma(s[2 * np], qh[kk], b[0], b[1]);
                        tc_mma(s[2 * np + 1], qh[kk], b[2], b[3]);
                        if constexpr (SPLIT) {
                            tc_mma(s[2 * np], ql[kk], b[0], b[1]);
                            tc_mma(s[2 * np + 1], ql[kk], b[2], b[3]);
                        }
                    }
                }
            }
            // ---- causal mask + online softmax (rows pA, pB) ----
            float tA = -INFINITY, tB = -INFINITY;
#pragma unroll
            for (int j = 0; j < kTcN / 8; ++j) {
                const int key = k0 + j * 8 + 2 * tq;
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    s[j][e] = (j / 2 < nch && key + e <= pA) ? s[j][e] * kLog2e : -INFINITY;
                    s[j][2 + e] = (j / 2 < nch && key + e <= pB) ? s[j][2 + e] * kLog2e : -INFINITY;
                    tA = fmaxf(tA, s[j][e]);
                    tB = fmaxf(tB, s[j][2 + e]);
                }
            }
            tA = fmaxf(tA, __shfl_xor_sync(0xffffffff, tA, 1));
            tA = fmaxf(tA, __shfl_xor_sync(0xffffffff, tA, 2));
            tB = fmaxf(tB, __shfl_xor_sync(0xffffffff, tB, 1));
            tB = fmaxf(tB, __shfl_xor_sync(0xffffffff, tB, 2));
            // tile 0 holds key 0 <= every row, so after it m is finite; a fully masked later tile
            // gives tA = -inf -> mn = m, corr = 1, p = 0
            const float mnA = fmaxf(mA, tA), mnB = fmaxf(mB, tB);
            const float cA = exp2f(mA - mnA), cB = exp2f(mB - mnB);
            mA = mnA; mB = mnB;
            float sumA = 0.f, sumB = 0.f;
#pragma unroll
            for (int j = 0; j < kTcN / 8; ++j) {
                s[j][0] = exp2f(s[j][0] - mnA); s[j][1] = exp2f(s[j][1] - mnA);
                s[j][2] = exp2f(s[j][2] - mnB); s[j][3] = exp2f(s[j][3] - mnB);
                sumA += s[j][0] + s[j][1];
                sumB += s[j][2] + s[j][3];
            }
            lA = lA * cA + sumA;  // per-lane partial; reduced over the quad at the end
            lB = lB * cB + sumB;
#pragma unroll
            for (int j = 0; j < kD / 8; ++j) { o[j][0] *= cA; o[j][1] *= cA; o[j][2] *= cB; o[j][3] *= cB; }

            // ---- O += P V  (P straight from the S accumulators) ----
#pragma unroll
            for (int kc2 = 0; kc2 < kTcN / 16; ++kc2) {
                if (kc2 < nch) {
                    uint32_t ph[4], pl[4];
                    if constexpr (SPLIT) {
                        float r0, r1, r2, r3, r4, r5, r6, r7;
                        ph[0] = pack_hi(s[2 * kc2][0], s[2 * kc2][1], r0, r1);         pl[0] = pack_bf(r0, r1);
                        ph[1] = pack_hi(s[2 * kc2][2], s[2 * kc2][3], r2, r3);         pl[1] = pack_bf(r2, r3);
                        ph[2] = pack_hi(s[2 * kc2 + 1][0], s[2 * kc2 + 1][1], r4, r5); pl[2] = pack_bf(r4, r5);
                        ph[3] = pack_hi(s[2 * kc2 + 1][2], s[2 * kc2 + 1][3], r6, r7); pl[3] = pack_bf(r6, r7);
                    } else {
                        ph[0] = pack_bf(s[2 * kc2][0], s[2 * kc2][1]);
                        ph[1] = pack_bf(s[2 * kc2][2], s[2 * kc2][3]);
                        ph[2] = pack_bf(s[2 * kc2 + 1][0], s[2 * kc2 + 1][1]);
                        ph[3] = pack_bf(s[2 * kc2 + 1][2], s[2 * kc2 + 1][3]);
                    }
#pragma unroll
                    for (int dp = 0; dp < kD / 16; ++dp) {
                        uint32_t b[4];
                        ldsm_x4_t(b, vs + voff + (uint32_t)(kc2 * 16 * kTcLd + dp * 16) * 2);
                        tc_mma(o[2 * dp], ph, b[0], b[1]);
                        tc_mma(o[2 * dp + 1], ph, b[2], b[3]);
                        if constexpr (SPLIT) {
                            tc_mma(o[2 * dp], pl, b[0], b[1]);
                            tc_mma(o[2 * dp + 1], pl, b[2], b[3]);
                        }
                    }
                }
            }
        }
        __syncthreads();  // the stage is overwritten by the next iteration's load
    }
    tc_wait<0>();

    lA += __shfl_xor_sync(0xffffffff, lA, 1);
    lA += __shfl_xor_sync(0xffffffff, lA, 2);
    lB += __shfl_xor_sync(0xffffffff, lB, 1);
    lB += __shfl_xor_sync(0xffffffff, lB, 2);
    const float iA = 1.f / lA, iB = 1.f / lB;
    float* oa = att + (size_t)pA * kQ + head * kD + 2 * tq;
    float* ob = att + (size_t)pB * kQ + head * kD + 2 * tq;
#pragma unroll
    for (int j = 0; j < kD / 8; ++j) {
        if (pA < P) *reinterpret_cast<float2*>(oa + j * 8) = make_float2(o[j][0] * iA, o[j][1] * iA);
        if (pB < P) *reinterpret_cast<float2*>(ob + j * 8) = make_float2(o[j][2] * iB, o[j][3] * iB);
    }
}

// host-side launch helpers (mode: 0 = 03 row-at-a-time, 1 = 03 register tile, 2 = 04 tc bf16,
// 3 = 04 tc hi+lo). TcOpts selects the ablation variants of the tensor-core kernel.
// Call pf_attention_setup() once before the first launch.
struct TcOpts {
    int stages = kTcSt;  // 1 or kTcSt
    bool skip = false;  // measured 0.5-1% slower: the block still waits for its last warp at __syncthreads
    bool heavy_first = true;
};
template <bool SPLIT, int ST, bool SKIP, bool HEAVY>
inline void tc_set_smem() {
    cudaFuncSetAttribute(pf_attention_tc<SPLIT, ST, SKIP, HEAVY>, cudaFuncAttributeMaxDynamicSharedMemorySize, tc_smem(ST));
}
template <bool SPLIT, int ST>
inline void tc_set_smem_all() {
    tc_set_smem<SPLIT, ST, false, false>(); tc_set_smem<SPLIT, ST, false, true>();
    tc_set_smem<SPLIT, ST, true, false>();  tc_set_smem<SPLIT, ST, true, true>();
}
inline void pf_attention_setup() {
    cudaFuncSetAttribute(pf_attention, cudaFuncAttributeMaxDynamicSharedMemorySize, kAttSmem);
    cudaFuncSetAttribute(pf_attention_rt, cudaFuncAttributeMaxDynamicSharedMemorySize, kAttSmemRT);
    tc_set_smem_all<false, 1>(); tc_set_smem_all<false, kTcSt>();
    tc_set_smem_all<true, 1>();  tc_set_smem_all<true, kTcSt>();
}
template <bool SPLIT, int ST>
inline void tc_launch(const TcOpts& o, dim3 grid, cudaStream_t st, const float* Q, const __nv_bfloat16* kc,
                      const __nv_bfloat16* vc, size_t kv_tok, size_t kv_head, int P, float* att) {
    constexpr int smem = tc_smem(ST);
    const int threads = kTcW * 32;
    if (o.skip && o.heavy_first)  pf_attention_tc<SPLIT, ST, true, true><<<grid, threads, smem, st>>>(Q, kc, vc, kv_tok, kv_head, P, att);
    else if (o.skip)              pf_attention_tc<SPLIT, ST, true, false><<<grid, threads, smem, st>>>(Q, kc, vc, kv_tok, kv_head, P, att);
    else if (o.heavy_first)       pf_attention_tc<SPLIT, ST, false, true><<<grid, threads, smem, st>>>(Q, kc, vc, kv_tok, kv_head, P, att);
    else                          pf_attention_tc<SPLIT, ST, false, false><<<grid, threads, smem, st>>>(Q, kc, vc, kv_tok, kv_head, P, att);
}
inline void pf_attention_launch(int mode, const float* Q, const __nv_bfloat16* kc, const __nv_bfloat16* vc,
                                size_t kv_tok, size_t kv_head, int P, float* att, cudaStream_t st,
                                const TcOpts& o = TcOpts{}) {
    if (mode >= 2) {
        const dim3 grid((P + kTcPos - 1) / kTcPos, kNKV);
        const bool one = o.stages == 1;
        if (mode == 3) { if (one) tc_launch<true, 1>(o, grid, st, Q, kc, vc, kv_tok, kv_head, P, att);
                         else     tc_launch<true, kTcSt>(o, grid, st, Q, kc, vc, kv_tok, kv_head, P, att); }
        else           { if (one) tc_launch<false, 1>(o, grid, st, Q, kc, vc, kv_tok, kv_head, P, att);
                         else     tc_launch<false, kTcSt>(o, grid, st, Q, kc, vc, kv_tok, kv_head, P, att); }
    } else {
        const dim3 grid((P + kAQ - 1) / kAQ, kNKV);
        if (mode == 1) pf_attention_rt<<<grid, 256, kAttSmemRT, st>>>(Q, kc, vc, kv_tok, kv_head, P, att);
        else           pf_attention<<<grid, 256, kAttSmem, st>>>(Q, kc, vc, kv_tok, kv_head, P, att);
    }
}

}  // namespace pfa
