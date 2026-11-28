# 01 · CUDA Graph + kernel fusion + flash-decoding

[← all sub-projects](../README.md)

This sub-project tests how far Qwen3-0.6B inference can be optimized with five techniques: **CUDA Graph,
kernel fusion, GEMV specialization, flash-decoding attention, and PDL (Programmatic Dependent Launch)**.
The reference point is a baseline written in plain CUDA C++ with no torch or vLLM at runtime
(`basic_qwen_inference.cu`). The optimized version (`optimized_qwen_inference.cu`) keeps the same loader
and the same numerics (fp32 activations, bf16 weights and KV cache) and rewrites only the forward pass.
(bs=1, greedy decoding, RTX 5080)

| decode tok/s | 128 tokens | 1024 tokens |
|---|---|---|
| HF transformers (eager, bf16) | 132 | – |
| CUDA baseline | 468 | 289 |
| **CUDA optimized** | **606 (1.29×)** | **588 (2.03×)** |

Greedy output matches HF fp32 token for token. The optimized version reaches **79%** of the theoretical floor
(1.19 GB of weights ÷ 910 GB/s DRAM ≈ 1.31 ms/token, 765 tok/s).

![decode step time breakdown](docs/step_breakdown.png)

Kernels per layer (12 → 7; per token 340 → 199):

```mermaid
flowchart LR
  subgraph B["Baseline: 12 kernels per layer"]
    direction LR
    b1[RMSNorm] --> b2[q GEMV] --> b3[k GEMV] --> b4[v GEMV] --> b5[qk-norm+RoPE] --> b6[attention] --> b7[o_proj +res]
    b7 --> b8[RMSNorm] --> b9[gate GEMV] --> b10[up GEMV] --> b11[SiLU·up] --> b12[down_proj +res]
  end
  subgraph O["Optimized: 7 kernels per layer (replayed as one CUDA Graph, boundaries overlapped with PDL)"]
    direction LR
    o1[RMSNorm+QKV GEMV] --> o2[qk-norm+RoPE] --> o3[attn split] --> o4[attn combine] --> o5[o_proj +res]
    o5 --> o6[RMSNorm+gate/up GEMV+SiLU·up] --> o7[down_proj +res]
  end
```

## Optimization techniques

| # | Technique | Baseline | Optimized |
|---|---|---|---|
| 1 | **CUDA Graph** | Host launches 340 kernels per token and syncs every token with `cudaMemcpy` | The whole step is captured once and replayed. `pos/token/prompt` live on the device (`StepState`), so one graph serves every step. The host syncs every 16 tokens |
| 2 | **Kernel fusion** | RMSNorm, q/k/v, gate/up, SiLU, and argmax are separate kernels | RMSNorm→QKV (one fused `[Q+2KV, H]` matrix), RMSNorm→gate/up→SiLU·up, RMSNorm→lm_head→argmax (`atomicMax`). The residual add happens inside the GEMV |
| 3 | **GEMV specialization** | K is a runtime value and x is read from global memory | K is a template constant (fully unrolled). The whole row is loaded into registers before the FMAs, x is staged in shared memory, and the grid is capped at 3×SMs |
| 4 | **Flash-decoding attention** | One block per q head (16 blocks); a 3-pass softmax with all scores stored in shared memory | Blocks cover (kv head × up to 32 splits). The 2 GQA q heads share one K/V read, each warp runs an online softmax in registers, and a small combine kernel merges the splits |
| 5 | **PDL** | Each kernel starts only after the previous one finishes | Each kernel starts during the previous kernel's tail and prefetches its weights before `griddepcontrol.wait` (disable with `QWEN_NO_PDL=1`) |

## Per-technique impact (nsys profiling)

The time for one decode step (one token) is split by kernel category. The difference between the baseline and
the optimized version with PDL off is attributed to each technique. With PDL on, kernels overlap and the time
can't be split by category, so the PDL gain is measured as the wall-time difference between PDL on and off.

| Technique | What it reduces | 128 tokens | 1024 tokens |
|---|---|---|---|
| Baseline | | 2137 µs | 3464 µs |
| Flash-decoding attention | attention + RoPE kernel time | −152 µs | **−1406 µs** (1625 → 219, 7.4×) |
| Kernel fusion + GEMV specialization | GEMV, RMSNorm, SiLU, lm_head, and argmax kernel time | −145 µs | −145 µs |
| CUDA Graph + async sync | GPU idle time between kernels | −56 µs (94 → 38) | −55 µs (93 → 38) |
| PDL | ramp-up/tail overlap at kernel boundaries | −135 µs | −160 µs |
| **Optimized** | | **1649 µs** | **1700 µs** |

Takeaways:

- **For long sequences, attention is the key.** The baseline launches only 16 blocks, so most SMs sit idle,
  and its V summation runs sequentially over T. At 1024 tokens attention takes 47% of the step time.
  With flash-decoding, an 8× longer sequence barely changes throughput (606 → 588 tok/s).
- **For short sequences, the gains are spread out.** At 128 tokens, fusion, PDL, and attention each account
  for about 30% of the gain, and CUDA Graph for about 10%.
- **A single GEMV kernel is not faster.** As the table below shows, both versions read each matrix at about
  650–800 GB/s. The GEMV gains come from fewer kernels (two RMSNorms, SiLU, and argmax removed; q/k/v and
  gate/up merged) and from PDL weight prefetch.

<details>
<summary>Per-GEMV measurements (nsys, PDL off, median)</summary>

| Baseline | Time | Bandwidth | Optimized | Time | Bandwidth |
|---|---|---|---|---|---|
| RMSNorm | 2.6 µs | – | | | |
| q / k / v (4+2+2 MB) | 5.6 + 3.3 + 3.3 µs | 640–750 GB/s | RMSNorm+QKV (8 MB) | 12.1 µs | 692 GB/s |
| o_proj (4 MB) | 5.8 µs | 724 GB/s | o_proj (4 MB) | 6.5 µs | 649 GB/s |
| RMSNorm + gate + up + SiLU (12 MB) | 2.6 + 7.9 + 7.9 + 0.8 µs | 793 GB/s | RMSNorm+gate/up+SiLU (12 MB) | 16.7 µs | 753 GB/s |
| down_proj (6 MB) | 8.5 µs | 736 GB/s | down_proj (6 MB) | 9.5 µs | 664 GB/s |
| lm_head (311 MB) + argmax | 342 + 45 µs | 910 GB/s | lm_head+argmax (311 MB) | 346 µs | 898 GB/s |

</details>

Most of the remaining gap (1.65 ms vs 1.31 ms) is overhead at the 199 kernel boundaries.
Both versions still run prefill one token at a time (500-token prefill: 752 tok/s optimized vs 439 tok/s baseline).

## Reproducing

| | |
|---|---|
| GPU | RTX 5080 16 GB, sm_120 |
| CUDA | nvcc 13.5 |
| Python | 3.12 (uv), torch 2.15.0+cu132, transformers 5.24.0 (for the HF comparison) |
| Model | `Qwen/Qwen3-0.6B` bf16 (`~/.cache/huggingface`) |

Run from this folder (the Python environment comes from `uv sync` at the repo root):

```bash
cd 01-cuda-graph-fusion-flashdecode
nvcc -O3 -std=c++17 -arch=sm_120 basic_qwen_inference.cu     -o build/basic_qwen_inference
nvcc -O3 -std=c++17 -arch=sm_120 optimized_qwen_inference.cu -o build/optimized_qwen_inference

# Benchmark (token ids in; stats on stderr)
./build/optimized_qwen_inference --max-new 1024 --ignore-eos 9707 11 847 829 374

# Accuracy check against HF (text prompt)
uv run python ../compare_hf.py "The capital of France is" --bin build/optimized_qwen_inference

# Profiling: per-step breakdown (profile the optimized version with QWEN_NO_PDL=1)
QWEN_NO_PDL=1 nsys profile -t cuda --cuda-graph-trace=node -o /tmp/opt \
    ./build/optimized_qwen_inference --max-new 1024 --ignore-eos 9707 11 847 829 374
nsys export -t sqlite -o /tmp/opt.sqlite /tmp/opt.nsys-rep
uv run python scripts/profile_breakdown.py /tmp/opt.sqlite --steps 1023
uv run python scripts/plot_breakdown.py      # writes docs/step_breakdown.png
```

**Accuracy**: both versions match HF **fp32** greedy output token for token (3 prompts, up to 128 tokens).
They diverge from HF bf16 after a few dozen tokens because HF rounds activations to bf16.
Over about 2000 generated tokens, the optimized version first differs from the baseline at a near-tie
(top-2 logit gap 0.002), and there HF fp32 picks the optimized version's token.
