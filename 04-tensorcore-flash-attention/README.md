# 04 · Tensor-core flash-attention for the batched prefill

[← all sub-projects](../README.md)

This sub-project moves the last fp32 SIMT part of the batched prefill onto tensor cores. In
[03](../03-tiled-prefill-smem-layout/) every linear layer of the prefill runs on tensor cores, but causal
attention runs on fp32 FMA. At 2048 tokens it was 30 ms: 35% of the `mma` prefill and 50% of `mma1`.
Here it becomes a flash-attention on `mma.sync m16n8k16` (FlashAttention-2 dataflow). The kernel is
compared with 03's kernels and with PyTorch SDPA (flash, cuDNN, memory-efficient, math) on the same
inputs.

The reference point is 03. `qwen_inference.cu` keeps 03's GEMMs, decode megakernel, loader and
numerics: fp32 activations, bf16 weights and KV cache. (bs=1, greedy decoding, RTX 5080)

| prefill time | 1024 tokens | 2048 tokens | 4096 tokens |
|---|---|---|---|
| 03 `mma` (SIMT attention) | 38.5 ms | 85.6 ms | 222.2 ms |
| **04 `mma` + tensor-core attention, hi + lo** | **33.7 ms (1.14×)** | **68.0 ms (1.26×)** | **154.2 ms (1.44×)** |
| 03 `mma1` (SIMT attention) | 24.5 ms | 59.1 ms | 168.7 ms |
| **04 `mma1` + tensor-core attention, bf16** | **17.7 ms (1.38×)** | **35.6 ms (1.66×)** | **82.1 ms (2.05×)** |
| HF transformers, bf16 + SDPA (PyTorch) | 18.1 ms | 35.1 ms | 78.1 ms |

Attention alone at 2048 tokens drops from 30.4 ms to 12.1 ms (hi + lo, the default, as accurate as
03's fp32 kernel) or 6.75 ms (bf16). From 1024 tokens up the bf16 kernel runs at 51-86 TFLOPS: as fast as
PyTorch's flash backend or slightly faster, and within 2% of cuDNN. At 256 tokens it is 9-14% behind
both. Decode does not change, and
greedy output matches 03 token for token (same md5 over 512 decode tokens; 64/64 on a 512-token
prompt).

![attention time and prefill breakdown](docs/prefill.png)

One 64-key step of the tensor-core attention (per block: 64 query positions × 2 q heads of one kv
head):

```mermaid
flowchart LR
  A["K, V tile (bf16)<br>cp.async → smem<br>2-stage ring, 272 B rows"] --> B["S = Q·Kᵀ<br>mma m16n8k16<br>K via ldmatrix"]
  Q["Q fragments<br>registers, whole kernel<br>(bf16 hi [+ lo])"] --> B
  B --> C["causal mask +<br>online softmax<br>(quad shuffles, exp2)"]
  C --> D["P = S accumulators<br>repacked as A operand<br>(no smem)"]
  D --> E["O += P·V<br>mma m16n8k16<br>V via ldmatrix.trans"]
  A --> E
```

## Optimization techniques

| # | Technique | 03 (`pf_attention_rt`) | 04 (`pf_attention_tc`) |
|---|---|---|---|
| 1 | **Tensor-core MMA** | fp32 FMA. Lane j computes the 128-dim dot for key j; 8 query rows share each K read | `mma.sync m16n8k16` bf16 → fp32 for both Q·Kᵀ and P·V: 4096 MACs per warp instruction. Warp = 16 query rows, block = 64 positions × 2 q heads, so every K/V tile serves both heads of the GQA group |
| 2 | **K/V staging and fragments** | bf16 → fp32 conversion while storing to smem (2× smem, ALU work), float4 smem reads | bf16 copied as-is. `ldmatrix.x4` for K, `ldmatrix.x4.trans` for V (V is `[key][dim]`; the MMA wants it k-major). Rows padded to 136 bf16 = 272 B: the 8 rows of an ldmatrix phase hit 8 different 16 B bank groups |
| 3 | **P stays in registers** | probabilities written to smem, read back for P·V | The m16n8 fp32 accumulators of two adjacent n8 tiles have the m16k16 A-operand layout, so P is repacked to bf16 in place (the FA2 trick). A row lives in one quad: max/sum take 2 shuffles instead of 5, and `exp2f` uses scores pre-multiplied by log2(e) |
| 4 | **cp.async pipeline** | plain loads, then `__syncthreads`, then compute | 2-stage ring: tile t+1 loads while tile t computes |
| 5 | **Heaviest blocks first** | blocks in index order | Causal block x needs x + 1 tiles. Reversing the order puts the long blocks in the first wave, so the tail wave holds short ones |
| 6 | **bf16 hi + lo** (default) | – | K/V are bf16 in the cache already, so the B operands are exact. Q and P (fp32) are split into `hi = bf16(x)`, `lo = bf16(x − hi)` and multiplied twice into the same fp32 accumulator, as 03's `mma` GEMM does (≈ 2⁻¹⁷ relative error) |

Techniques 1-3 are one kernel design and cannot be switched off separately, so the ablation measures
them together.

## Per-technique impact (ablation)

Attention GPU time in ms, summed over the 28 layers (`QWEN_PF_PROFILE=1`, median of 3;
`scripts/attn_ablation.sh`). Each row adds one technique to the row above. The last column is the
end-to-end prefill (`--prefill mma`) at 4096 tokens.

| Technique | What it reduces | 256 tokens | 1024 tokens | 2048 tokens | 4096 tokens | prefill @ 4096 |
|---|---|---|---|---|---|---|
| 03 SIMT attention (register tile) | | 1.15 | 9.06 | 30.05 | 108.61 | 222.7 |
| Tensor cores, bf16 (1 stage, index order) | FMA issue, smem reads per MAC, fp32 conversion | **−0.55** | **−6.26** | **−21.91** | **−81.64** | **−80.9** |
| cp.async 2-stage ring | load latency between tiles | −0.03 | −0.28 | −0.86 | −2.98 | −2.7 |
| Heaviest blocks first | causal tail wave | 0.00 | −0.13 | −0.49 | −1.85 | −2.1 |
| **04, bf16 Q and P** (`QWEN_PF_ATT=2`) | | **0.57** | **2.39** | **6.79** | **22.14** | **137.0** |
| bf16 hi + lo split of Q and P | (adds MMAs: bf16 rounding of Q, P) | +0.30 | +1.78 | +5.31 | +17.92 | +18.0 |
| **04 default, hi + lo** (`QWEN_PF_ATT=3`) | | **0.87** | **4.17** | **12.10** | **40.06** | **155.0** |
| *alt:* skip diagonal 16-key chunks past the warp's last row | (MMAs on the diagonal tile) | +0.02 | +0.05 | +0.16 | +0.48 | +0.5 |

Takeaways:

- **The tensor cores bring almost all of the gain.** The first tensor-core row alone takes attention
  from 30.1 to 8.1 ms at 2048 tokens (3.7×). 03's kernel was bound by smem reads: two per 4 FMAs
  for one query row, and still about one per 4 FMAs with the 8-row tile. One `mma.sync` does
  16×8×16 MACs from fragments that were read from smem once (Q once per kernel, K/V once per tile),
  and P never goes to smem.
- **The pipeline and the block order are small but real.** At 2048-4096 tokens the 2-stage ring
  takes 11% and the block order another 7-8%. The
  2-stage ring hides the global → smem latency of the next tile. With 64-position blocks there are
  32 × 8 = 256 blocks for 84 SMs at P = 2048 (one block per SM: 70 KB smem, 201/234 registers), so the
  order of the causal blocks decides how long the last wave runs.
- **Skipping work inside the diagonal tile does not help (tried, left off).** Only the last warp of a
  block needs all 4 chunks of the diagonal tile, and every warp waits for it at the next
  `__syncthreads`. The skip makes the block no shorter and costs 0.5-1% in branches and registers.
- **hi + lo costs 1.8× the bf16 attention and buys fp32 accuracy.** It doubles the MMAs. At
  2048 tokens that is +5.3 ms out of the 68 ms prefill, for logits that match 03's fp32 attention to
  within 0.001 (below). Plain bf16 is what PyTorch's fused backends do.
- **The attention runs at library speed, so the GEMMs are now the bottleneck.** On sm_120 (RTX 5080)
  there is no `wgmma` and no `tcgen05`/TMEM, so cuDNN and FlashAttention use `mma.sync` too. The same
  dataflow gets the same 70-86 TFLOPS. At 2048 tokens attention is 11-29% of the prefill, down from
  35-50%. The fastest mode (`mma1` + bf16 attention) is level with HF transformers (35.6 vs 35.1 ms).
  The rest of the gap is 03's GEMM, which reaches 73% of cuBLAS (64×64 tiles, no `ldmatrix`).

<details>
<summary>Attention alone vs 03 and PyTorch SDPA (bench/attn_bench.py)</summary>

The kernels are loaded into PyTorch as an extension ([bench/attn_ext.cu](bench/attn_ext.cu), built
from the same header as the binary) and timed next to `F.scaled_dot_product_attention` on identical
data. Each contender runs 28 times back to back (one prefill's layers), captured into a CUDA Graph, so
Python launch overhead is excluded. Each runs in its own native layout, so layout conversions are not
timed.

| ms, 28 layers | 256 | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|
| 03 SIMT fp32, row at a time | 2.20 | 6.27 | 18.98 | 63.85 | 232.00 |
| 03 SIMT fp32, 8-row register tile | 1.09 | 3.04 | 9.08 | 30.42 | 110.41 |
| **04 tensor cores, hi + lo** | 0.81 | 1.54 | 4.14 | 12.09 | 40.46 |
| **04 tensor cores, bf16** | 0.50 | 0.90 | 2.36 | 6.75 | 22.44 |
| torch SDPA flash (bf16) | 0.46 | 0.84 | 2.40 | 7.04 | 23.18 |
| torch SDPA cuDNN (bf16) | 0.44 | 0.81 | 2.34 | 6.71 | 22.09 |
| torch SDPA mem-efficient (bf16) | 0.64 | 1.61 | 4.48 | 14.06 | 49.25 |
| torch SDPA math (fp32) | 1.99 | 5.78 | 31.00 | 123.55 | 519.61 |

| TFLOPS (causal FLOPs) | 256 | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|
| 03 SIMT fp32, 8-row register tile | 6.9 | 9.9 | 13.2 | 15.8 | 17.4 |
| **04 tensor cores, hi + lo** (useful; 2× on the tensor cores) | 9.3 | 19.6 | 29.0 | 39.8 | 47.6 |
| **04 tensor cores, bf16** | 15.2 | 33.5 | 50.9 | 71.2 | 85.7 |
| torch SDPA flash | 16.3 | 36.0 | 50.0 | 68.3 | 83.0 |
| torch SDPA cuDNN | 17.2 | 37.1 | 51.5 | 71.7 | 87.1 |

At short prompts cuDNN leads by up to 14% (P = 256: only 32 blocks for 84 SMs). Its schedule for that
case was not investigated. Raw output: `docs/attn_bench.md`.

</details>

<details>
<summary>Attention accuracy vs fp64 (real Q/K/V of all 28 layers)</summary>

Q/K/V captured from HF fp32 on the first 1900 tokens of 02's README; K/V rounded to bf16 (= the KV
cache). The reference is fp64 attention of exactly the inputs our kernels get (fp32 Q, bf16 K/V). The
fused SDPA backends only take bf16 Q, so their Q is rounded too.

| max over layers | max abs err | rel err ‖o − ref‖ / ‖ref‖ |
|---|---|---|
| 03 SIMT fp32 (register tile) | 3.7e-5 | 5.7e-7 |
| **04 tensor cores, hi + lo** | **6.9e-4** | **7.9e-6** |
| 04 tensor cores, bf16 | 4.8e-1 | 5.2e-3 |
| torch SDPA flash / cuDNN / mem-efficient (bf16) | 5.3e-1 | 5.4e-3 |
| torch SDPA math (fp32) | 7.9e-5 | 1.0e-6 |

</details>

<details>
<summary>End-to-end prefill per GEMM × attention mode, and GPU time per category</summary>

`scripts/prefill_bench.sh`, median of 3. The first row is 03's own binary. `QWEN_PF_ATT=1` runs 03's
kernel from the shared header and reproduces 03 within noise.

| prefill ms | 16 | 64 | 256 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|---|
| 03 binary: `mma` + SIMT attention | 3.1 | 3.5 | 9.6 | 38.5 | 85.6 | 222.2 |
| 04: `mma` + SIMT attention (= 03) | 3.1 | 3.5 | 9.6 | 38.5 | 85.6 | 222.0 |
| **04: `mma` + TC attention hi + lo (default)** | 3.1 | 3.4 | 9.4 | 33.7 | 68.0 | 154.2 |
| 04: `mma` + TC attention bf16 | 3.0 | 3.3 | 9.0 | 31.9 | 62.5 | 136.2 |
| 03 binary: `mma1` + SIMT attention | 2.4 | 2.6 | 5.9 | 24.5 | 59.1 | 168.7 |
| 04: `mma1` + TC attention hi + lo | 2.5 | 2.6 | 5.7 | 19.5 | 41.0 | 100.1 |
| **04: `mma1` + TC attention bf16** | 2.4 | 2.5 | 5.4 | 17.7 | 35.6 | 82.1 |
| *HF transformers bf16 + SDPA (eager)* | *7.1* | *7.2* | *7.3* | *18.1* | *35.1* | *78.1* |

HF is timed eager (`scripts/hf_prefill_time.py`), so its short-prompt times are ~7 ms of Python
dispatch. Under CUDA Graph capture HF passes an explicit mask, which rules out flash/cuDNN.

| P = 2048, GPU ms | GEMM | attention | other (norm, epilogues, lm_head) | total |
|---|---|---|---|---|
| 03 `mma` | 50.95 | 30.16 (35%) | 5.22 | 86.3 |
| 04 `mma` + TC hi + lo | 51.33 | 12.11 (18%) | 5.17 | 68.6 |
| 04 `mma` + TC bf16 | 51.20 | 6.79 (11%) | 5.16 | 63.2 |
| 03 `mma1` | 24.77 | 30.12 (50%) | 4.79 | 59.7 |
| 04 `mma1` + TC hi + lo | 24.74 | 12.10 (29%) | 4.81 | 41.7 |
| 04 `mma1` + TC bf16 | 24.73 | 6.78 (19%) | 4.82 | 36.3 |

Raw output, including P = 4096: `docs/prefill_bench.md`; HF: `docs/hf_prefill.md`.

</details>

<details>
<summary>Tile configuration sweep (attention ms at P = 2048)</summary>

Built with `-DTC_W=<warps> -DTC_N=<keys per tile> -DTC_ST=<stages>`. Measured with the diagonal chunk
skip on, which the ablation above shows costs ~1% uniformly.

| warps × keys per tile × stages | bf16 | hi + lo |
|---|---|---|
| **8 × 64 × 2 (default)** | **6.84** | 12.23 |
| 4 × 64 × 2 | 7.26 | 11.64 |
| 8 × 32 × 2 | 7.08 | 12.53 |
| 8 × 32 × 3 | 7.08 | 12.56 |
| 4 × 32 × 3 | 7.34 | 12.37 |
| 8 × 64 × 3, 8 × 128 × 2 | over the 99 KB smem limit | |

4 warps would make hi + lo about 5% faster. One configuration is kept for both variants.

</details>

## Reproducing

| | |
|---|---|
| GPU | RTX 5080 16 GB, sm_120 (84 SMs, 64 MB L2, 99 KB smem per block) |
| CUDA | nvcc 13.5 |
| Python | 3.12 (uv), torch 2.15.0+cu132 (cuDNN 9.26), transformers 5.24.0 |
| Model | `Qwen/Qwen3-0.6B` bf16 (`~/.cache/huggingface`) |

Run from this folder (the prefill comparison also needs 03's binary):

```bash
cd 04-tensorcore-flash-attention
nvcc -O3 -std=c++17 -arch=sm_120 qwen_inference.cu -o build/qwen_inference

# Benchmark (token ids in; stats on stderr). --prefill mma|mma1|simt|naive|mega (default mma)
./build/qwen_inference --max-new 1024 --ignore-eos 9707 11 847 829 374
QWEN_PF_ATT=2 QWEN_PF_PROFILE=1 ./build/qwen_inference --prefill mma1 --max-new 1 $(seq 1000 3047)

# Ablation table (knobs: QWEN_PF_ATT QWEN_TC_ST QWEN_TC_ORDER QWEN_TC_SKIP)
bash scripts/attn_ablation.sh > docs/attn_ablation.md

# Attention alone: 03 / 04 kernels vs torch SDPA flash / cuDNN / mem-efficient / math, speed + accuracy
# (builds the extension into ../.torch_extensions on first run)
uv run python -W ignore bench/attn_bench.py > docs/attn_bench.md

# End-to-end prefill vs 03 and vs HF, and the chart
bash scripts/prefill_bench.sh > docs/prefill_bench.md
uv run python -W ignore scripts/hf_prefill_time.py > docs/hf_prefill.md
uv run python scripts/plot_prefill.py        # writes docs/prefill.png

# Accuracy of every GEMM × attention mode against HF fp32 (long prompts), and on short prompts
uv run python scripts/check_prefill.py
uv run python ../02-l2-persist-megakernel/scripts/check_vs_hf.py --bin build/qwen_inference
```

Knobs:
- `QWEN_PF_ATT`: prefill attention. `0` = 03 one row at a time, `1` = 03 register tile (fp32 SIMT),
  `2` = tensor cores bf16, `3` = tensor cores hi + lo (default).
- `QWEN_TC_ST=1|2` (cp.async stages, default 2), `QWEN_TC_ORDER=0|1` (heaviest blocks first,
  default 1), `QWEN_TC_SKIP=0|1` (diagonal chunk skip, default 0): ablation variants of the
  tensor-core kernel.
- 03's knobs (`QWEN_XS`, `QWEN_KV_LAYOUT`, `QWEN_ATT_TILE`, `QWEN_PF_PROFILE`) and 02's
  (`QWEN_L2_PIN_MB`, `QWEN_INFLIGHT`, `QWEN_L2_TAIL`, `QWEN_KV_TOUCH`) work as before.

Constraints:
- The attention kernels (`prefill_attention.cuh`) are specialized for 128-dim heads with 2 q heads per
  kv head, and the decode kernel for Qwen3-0.6B shapes, like 03.
- Batched prefill starts at position 0 and needs `--max-seq` ≥ prompt + new tokens (default 4096).

**Accuracy**: Against HF **fp32** on long prompts (the first 512 and 1900 tokens of 02's README, 64
generated tokens; `scripts/check_prefill.py`):
- hi + lo attention cannot be told apart from 03's fp32 attention. With `mma`, max |Δlogit| at the
  first step is 0.0992 vs 0.0995 (512 tokens) and 0.0579 vs 0.0580 (1900 tokens), and the generated
  tokens equal `mega` (02's token-by-token prefill) 64/64 on both prompts.
- bf16 attention adds about as much logit error as `mma1`'s bf16 activations, and the two add up:
  0.114 with `mma`, 0.165 with `mma1` (512 tokens). At 512 tokens every mode matches HF 64/64.
- At 1900 tokens every mode, 02 included, leaves HF at the same near-tie (top-2 gap 0.014, caused by
  the bf16 KV cache). The bf16-attention modes then also leave `mega` at a later near-tie: 56/64
  (`mma`) and 24/64 (`mma1`).
- On the short prompts of 02's `check_vs_hf.py` the 04 binary matches 02 and 03: 128/128, 39/128
  (near-tie, gap 0.019) and 54/54.

Full output: `docs/check_prefill.txt`.
