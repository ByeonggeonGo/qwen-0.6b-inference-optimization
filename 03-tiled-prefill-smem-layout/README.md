# 03 · Tiled batched prefill + smem / KV layout

[← all sub-projects](../README.md)

This sub-project tests where **memory coalescing and tiling** pay off in Qwen3-0.6B inference. Two
places are tried:

- **decode:** the activation vector's smem layout, and the KV cache layout with a token tile in
  attention
- **prefill:** a batched prefill. All prompt tokens go through each layer together, so every linear
  layer becomes a GEMM, compared across naive, smem/register-tiled and tensor-core kernels

The reference point is [02](../02-l2-persist-megakernel/). `qwen_inference.cu` keeps 02's megakernel
for decode, the same loader and the same numerics: fp32 activations, bf16 weights and KV cache.
(bs=1, greedy decoding, RTX 5080)

| prefill time | 16 tokens | 256 tokens | 2048 tokens |
|---|---|---|---|
| 02 megakernel (token by token) | 16.4 ms | 259 ms | 2338 ms |
| **03 batched, tensor-core GEMM** | **3.1 ms (5.3×)** | **9.6 ms (27×)** | **85.5 ms (27×)** |

Decode stays at 02's speed: 759 / 720 / 670 tok/s for 128 / 1024 / 2048 tokens. Greedy output
matches 02 token for token, for decode (same md5 over 512 tokens) and for every prefill mode. At
2048 tokens the batched prefill runs the linear layers at 71 TFLOPS of tensor-core work; cuBLAS bf16
reaches 100 TFLOPS on the same shapes.

![prefill time per mode](docs/prefill.png)

Prefill of a P-token prompt:

```mermaid
flowchart LR
  subgraph A["02: P decode steps in the megakernel (GEMV, every weight streamed P times)"]
    direction LR
    a1["token 0: 28 layers"] --> a2["token 1: 28 layers"] --> a3["..."] --> a4["token P-1: 28 layers + lm_head"]
  end
  subgraph B["03: 28 layers, each over all P tokens (GEMM, every weight tile reused from smem)"]
    direction LR
    b1["RMSNorm → QKV GEMM [P,4096]"] --> b2["q/k-norm+RoPE → KV cache"] --> b3["causal flash-attention"]
    b3 --> b4["o_proj GEMM +res"] --> b5["gate/up GEMM [P,6144] → SiLU·up"] --> b6["down GEMM +res"]
  end
  B -->|"KV cache, first token, step counter"| D["decode: 02 megakernel"]
```

## Optimization techniques

| # | Technique | 02 megakernel | 03 |
|---|---|---|---|
| 1 | **xs smem layout** | Lane `l` reads xs `l*8..l*8+7` as two `float4` loads. Lanes are 32 B apart, so lanes 4 apart share banks: a 2-way conflict, 16 wavefronts per 256 elements | `QWEN_XS=1`: float4 `g` of each 256-block is stored at `(g&1)*32 + (g>>1)`, so each load is 32 lanes × 16 B contiguous. `QWEN_XS=2`: a lane's slice is loaded into registers once per stage, leaving only the weight load in the row loop. Both are bit-identical |
| 2 | **KV layout + token tile** | `[L][pos][kv_head][128]`. A warp handles one token per iteration, with the online softmax per token | `[L][kv_head][pos][128]`, so a split's positions are one contiguous range. A warp loads 8 tokens' K/V before any math, runs 8 independent reductions and rescales once per tile |
| 3 | **Batched prefill** | The prompt runs as P decode steps: GEMV, ~1 FLOP/byte | All P tokens per layer as GEMMs `[P,K]×[K,N]`, in ordinary kernels. Split-K at small P, fixed-order epilogues. Hands off to the megakernel for decode |
| 4 | **GEMM tiling** | – | `simt`: 64×64 block tile staged in smem (coalesced 16 B loads, next K slice prefetched), 4×4 register tile, fp32 FMA. `mma`: 64×64 tile, 4-stage `cp.async` ring, `mma.sync m16n8k16` bf16 → fp32, 80 B padded smem rows (conflict-free fragments). The fp32 activation is split into bf16 hi + lo |
| 5 | **Prefill attention register tile** | – | Causal flash-attention, 32-query × 32-key tiles in smem. Each warp computes 8 query rows at once, so each K/V `float4` read from smem feeds 8 rows |

## Per-technique impact (ablation)

**Prefill.** Time in ms, median of 3 runs (`scripts/prefill_bench.sh`). Each row adds one technique
to the row above.

| Technique | What it reduces | 16 tokens | 256 tokens | 2048 tokens |
|---|---|---|---|---|
| 02 megakernel (token by token) | | 16.4 | 259.3 | 2337.8 |
| Batched prefill, naive GEMM | number of kernel passes over the weights | +23.7 | +261.0 | +1720.2 |
| smem + register tiles (`simt`) | bytes moved per FLOP | **−36.0** | **−507.0** | **−3947.4** |
| Tensor cores, bf16 hi + lo (`mma`) | FMA issue time | −1.0 | −3.7 | −25.1 |
| **03 default (`mma`)** | | **3.1** | **9.6** | **85.5** |
| *alt:* tensor cores, hi only (`mma1`) | half the MMAs (bf16 activations) | −0.7 | −3.7 | −26.5 |
| *ablation:* one attention row at a time | (attention register tile removed) | +0.1 | +1.2 | **+33.8** |

**Decode.** Step time in µs (1e6 / decode tok/s, median of 3; `scripts/decode_ablation.sh`). Each
row adds one knob to the row above.

| Technique | What it reduces | 128 tokens | 1024 tokens | 2048 tokens |
|---|---|---|---|---|
| 02 megakernel | | 1317 µs | 1390 µs | 1498 µs |
| 03, all knobs off (= 02) | | +3 | +8 | +11 |
| xs permuted smem layout | smem bank conflicts | −1 | −5 | −7 |
| xs in registers | xs smem reads | −2 | −3 | −4 |
| KV head-major layout | scattered KV rows | 0 | 0 | +2 |
| Attention token tile 8 | serial softmax chain per token | +2 | −4 | −9 |
| **03 decode** | | **1320 µs** | **1386 µs** | **1491 µs** |

Takeaways:

- **Batching alone makes prefill 2× *slower*.** The naive GEMM gives each output its own thread,
  which reads a whole W row and A row (K × 6 B). The 32 lanes of a warp read 32 different W rows,
  so the loads are uncoalesced. Nothing is reused on chip except what L1/L2 happen to keep, about
  5.4 TB of traffic at P = 2048: 0.45 TFLOPS. 02's GEMV is limited by DRAM, but it reads each row
  once with coalesced 16 B TMA loads.
- **Tiling is what turns batching into speed.** With a 64×64 smem tile, each element loaded from
  global is used 64 times, and the 4×4 register tile uses each smem read for 4 FMAs. `simt` reaches
  23.5 TFLOPS (82% of cuBLAS fp32 SGEMM) and is 37× faster than `naive`. Above a few hundred tokens,
  prefill is compute-bound: the linear layers are 1.80 TFLOP at P = 2048. Tensor cores then help:
  `mma1` reaches 72.7 TFLOPS, 73% of cuBLAS bf16. `mma` runs two MMAs per product to keep fp32
  activation accuracy, which costs about 2× the tensor-core time of `mma1` and is still 1.3×
  faster than `simt`.
- **Attention needs the same treatment.** Causal attention at P = 2048 is 481 GFLOP. One query row
  per warp needs two smem reads per 4 FMAs, which made it smem-bound at 7.5 TFLOPS (64 ms). With
  8 rows per warp sharing each K/V read, it runs at 16 TFLOPS (30 ms). Attention is now the largest
  part of the 2048-token prefill (35%), and it still runs on fp32 SIMT cores.
- **At small P the batched prefill is not at the floor.** At P = 16, `mma` takes 3.1 ms; reading
  the weights once from DRAM takes 1.3 ms. Capturing the ~310 launches into a CUDA Graph changed
  nothing, so launch gaps are not the cause. The cause is the GEMM kernel itself:
  - a 64-row tile is ¾ empty at M = 16;
  - its 61 KB of smem allows only 1 block per SM;
  - split-K blocks with only 8 K slices spend much of their time filling and draining the
    pipeline.

  A small-M kernel would be the next step.
- **Decode does not change (all deltas within ±10 µs of noise).** The timeline trace below shows
  that the xs fix makes compute stages faster on the *median* block. Each stage still waits for
  its *slowest* SM, and that SM waits for weight bytes from DRAM and for the activation handoff,
  not for smem. The token tile has the same problem: at position 1500 attention shortens by 0.5 µs
  (median block), but the KV bytes still come from L2/DRAM next to the 1.2 GB weight stream.
- **bs=1 decode has no reuse to tile.** Every linear layer is a GEMV whose loads were already
  coalesced (1-D TMA of whole rows, 256 B KV rows per warp), and 02 already reaches 96% of the
  DRAM floor. Coalescing and tiling matter where data is reused: batched prefill, or larger
  batches.

<details>
<summary>Prefill GPU time per category at P = 2048 (QWEN_PF_PROFILE=1)</summary>

| mode | GEMM | attention | other (norm, epilogues, lm_head) | total |
|---|---|---|---|---|
| naive | 4025 ms | 30 ms | 4 ms | 4059 ms |
| simt | 76.8 ms | 30.3 ms | 4.2 ms | 111 ms |
| mma | 51.0 ms | 30.1 ms | 5.1 ms | 86 ms |
| mma1 | 24.8 ms | 30.1 ms | 4.8 ms | 60 ms |
| mma, one attention row at a time | 51.0 ms | 63.9 ms | 5.1 ms | 120 ms |

Raw output of the benchmark script, all 5 prompt lengths: `docs/prefill_bench.md`.

</details>

<details>
<summary>GEMM throughput vs cuBLAS (P = 2048, the four linear-layer shapes × 28 layers)</summary>

| | GEMM time | TFLOPS | cuBLAS, same shapes (torch) |
|---|---|---|---|
| naive | 4025 ms | 0.45 | – |
| simt (fp32 FMA) | 76.8 ms | 23.5 | SGEMM fp32: 62.8 ms, 28.7 TFLOPS |
| mma (bf16 hi + lo, 2 MMAs) | 51.0 ms | 35.4 useful (70.8 tensor) | – |
| mma1 (bf16 hi) | 24.8 ms | 72.7 | bf16: 18.1 ms, 99.6 TFLOPS |

The remaining gap to cuBLAS comes from the 64×64 tiles and from fragment loads without `ldmatrix`.

</details>

<details>
<summary>Decode timeline of one layer (QWEN_TRACE, µs from layer start: median / max over blocks)</summary>

| | 02 layout (`QWEN_XS=0`) | xs in registers (`QWEN_XS=2`) |
|---|---|---|
| QKV done | 3.95 / 6.72 | 3.69 / 6.62 |
| gate/up done | 24.70 / 26.11 | 24.32 / 25.79 |
| down done | 30.31 / 34.31 | 30.47 / 34.36 |
| **layer period** | **36.58** | **36.51** |

Decode attention at position 1500 (`QWEN_ATT_TILE=1` → `8`): the attention stage (median block)
shortens from 8.64 to 8.07 µs, and the layer period from 44.87 to 44.67 µs.

ncu performance counters were not available on this machine (`ERR_NVGPUCTRPERM`). The bank
conflict count comes from the access pattern, and its effect was measured with this trace.

</details>

## Reproducing

| | |
|---|---|
| GPU | RTX 5080 16 GB, sm_120 (84 SMs, 64 MB L2) |
| CUDA | nvcc 13.5 |
| Python | 3.12 (uv), torch 2.15.0+cu132, transformers 5.24.0 (for the HF comparison) |
| Model | `Qwen/Qwen3-0.6B` bf16 (`~/.cache/huggingface`) |

Run from this folder (the decode ablation also needs 02's binary):

```bash
cd 03-tiled-prefill-smem-layout
nvcc -O3 -std=c++17 -arch=sm_120 qwen_inference.cu -o build/qwen_inference

# Benchmark (token ids in; stats on stderr). --prefill mma|mma1|simt|naive|mega (default mma)
./build/qwen_inference --max-new 1024 --ignore-eos 9707 11 847 829 374

# Prefill table + breakdown, and the chart
bash scripts/prefill_bench.sh > docs/prefill_bench.md
uv run python scripts/plot_prefill.py        # writes docs/prefill.png
QWEN_PF_PROFILE=1 ./build/qwen_inference --prefill simt --max-new 1 $(seq 1000 3047)

# Decode ablation (knobs: QWEN_XS=2 QWEN_KV_LAYOUT=1 QWEN_ATT_TILE=8)
bash scripts/decode_ablation.sh

# Timeline of one decode step
QWEN_TRACE=69 ./build/qwen_inference --prefill mega --max-new 128 --ignore-eos 9707 11 847 829 374
uv run python scripts/analyze_trace.py mega_trace.bin

# Accuracy of every prefill mode against HF fp32 (long prompts), and of the binary on short prompts
uv run python scripts/check_prefill.py
uv run python ../02-l2-persist-megakernel/scripts/check_vs_hf.py --bin build/qwen_inference
```

Other knobs:
- `QWEN_PF_ATT=0` switches prefill attention to one row at a time.
- 02's knobs (`QWEN_L2_PIN_MB`, `QWEN_INFLIGHT`, `QWEN_L2_TAIL`, `QWEN_KV_TOUCH`) work as before.

Constraints:
- The decode kernel is specialized for Qwen3-0.6B shapes, like 02.
- Batched prefill starts at position 0 and needs `--max-seq` ≥ prompt + new tokens (default 4096).

**Accuracy**: Against HF **fp32** on long prompts (the first 512 and 1900 tokens of 02's README,
64 generated tokens), every prefill mode generates exactly 02's tokens.
- Max |Δlogit| at the first step is 0.06-0.12 for all modes, 02 included. `mma1` is the highest at
  0.115, because its activations are plain bf16.
- At 512 tokens all modes match HF 64/64.
- At 1900 tokens all modes, 02 included, leave HF at the same step: a near-tie with a top-2 gap of
  0.014, caused by the bf16 KV cache and weights rather than by the prefill.
- On the short prompts of 02's `check_vs_hf.py`, the 03 binary matches 02 exactly: 128/128, 39/128
  (near-tie, gap 0.019) and 54/54.
- `mma` keeps fp32 activations as bf16 hi + lo (about 2⁻¹⁷ relative error). Split-K partials are
  added in a fixed order, so runs are deterministic.

Full output: `docs/check_prefill.txt`.
