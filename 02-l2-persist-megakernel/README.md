# 02 · Persistent megakernel + L2-resident weights

[← all sub-projects](../README.md)

This sub-project tests how far Qwen3-0.6B decoding gets when the whole forward pass runs as **one
persistent kernel**: 16 tokens per launch, the weight stream decoupled from the dependency chain,
and a part of the weights **resident in L2**. The reference point is the optimized version of
[01](../01-cuda-graph-fusion-flashdecode/) (`megakernel_qwen_inference.cu` keeps the same loader
and the same numerics: fp32 activations, bf16 weights and KV cache).
(bs=1, greedy decoding, RTX 5080)

| decode tok/s | 128 tokens | 1024 tokens | 2048 tokens |
|---|---|---|---|
| 01 optimized | 605 | 587 | 563 |
| **02 megakernel** | **759 (1.25×)** | **719 (1.23×)** | **667 (1.18×)** |

Greedy output matches 01 token for token (512 tokens, identical md5). The megakernel reaches
**96%** of the theoretical floor (1152 MB of weights from DRAM, the other 40 MB from L2,
÷ 910 GB/s ≈ 1.27 ms/token, 790 tok/s).

![decode step time per technique](docs/step_ablation.png)

Kernels per token (199 → 1/16, one launch per 16 tokens):

```mermaid
flowchart LR
  subgraph A["01: 7 kernels per layer, 199 per token (CUDA Graph + PDL)"]
    direction LR
    a1[RMSNorm+QKV] --> a2[qk-norm+RoPE] --> a3[attn split] --> a4[attn combine] --> a5[o_proj] --> a6[gate/up] --> a7[down]
  end
  subgraph B["02: one persistent kernel, 84 blocks x 10 warps, 16 tokens per launch"]
    direction LR
    p["warp 0: producer<br/>weights → 7-slot smem ring (TMA)"] -->|chunks| c["warps 1-7: consumers<br/>QKV → attn → o_proj → gate/up → down"]
    t["warps 8-9: toucher<br/>ring overflow + KV rows → L2"] -.->|L2 hits| p
    c -->|"LL words (tag + fp32)"| c
  end
```

## Optimization techniques

| # | Technique | 01 optimized | Megakernel |
|---|---|---|---|
| 1 | **Persistent megakernel** | 199 kernels per token in a CUDA Graph, overlapped with PDL | One cooperative kernel (one block per SM) runs 16 decode steps. Warp 0 TMA-loads each SM's fixed weight schedule into a 7-slot smem ring and never waits for activations. Warps 1-7 compute |
| 2 | **LL-protocol dependencies** | Kernel boundaries order the stages | Every activation word is one 8-byte store `tag<<32 \| fp32`, and readers poll until the tag matches (as in NCCL). No fences or atomics within a step; one release/acquire grid barrier per step (KV cache, argmax) |
| 3 | **DRAM in-flight cap** | – | At most 1 TMA load outstanding per SM. The ring still buffers 7 chunks; only the number of loads *in flight* is limited |
| 4 | **L2 tail + KV touch** | – | gate/up needs 146 KB/SM, but the ring holds 84 KB. While the consumers wait on a dependency, two warps load the rest (and the next layer's QKV overflow and KV rows) into L2 |
| 5 | **L2-pinned weights** | – | The first 40 MB of the weight arena (lm_head rows) are loaded with an `evict_last` TMA cache policy and the rest with `evict_first`. The pinned part hits L2 on every step |

## Per-technique impact (ablation)

Time for one decode step (one token), from the median of 3 runs (`scripts/ablation.sh`). Each row
adds one technique to the row above.

| Technique | What it reduces | 128 tokens | 1024 tokens | 2048 tokens |
|---|---|---|---|---|
| 01 optimized | | 1652 µs | 1704 µs | 1776 µs |
| Persistent megakernel + LL | kernel boundaries | −3 µs | −10 µs | −16 µs |
| DRAM in-flight cap (1 load/SM) | queueing delay of critical-path L2 hits | **−187 µs** | **−146 µs** | **−142 µs** |
| L2 tail touch | DRAM burst when gate/up opens | −80 µs | −26 µs | +12 µs |
| KV-row touch | attention's KV loads on the critical path | −22 µs | **−98 µs** | **−130 µs** |
| L2 pin 40 MB | DRAM bytes (40 of 1192 MB) | −42 µs | −33 µs | −1 µs |
| **Megakernel** | | **1318 µs** | **1390 µs** | **1499 µs** |

Takeaways:

- **Removing kernel boundaries alone gains nothing (−3 µs).** The traced cost of a grid-wide
  barrier is only 0.16 µs. The real cost is structural: every stage is all-to-all (each output row
  needs the whole input vector), so each stage waits for the slowest SM. While the consumers wait,
  the ring is already full of arrived data, so the producer has nowhere to put the next chunk and
  DRAM sits idle. A ring cannot hide a dependency gap by construction.
- **Biggest win: keep the DRAM queue short.** With 7 × 12 KB in flight on every SM (7 MB total),
  small L2 *hits* on the critical path wait behind the weight stream. An all-to-all handoff of a
  1024-word vector takes 1.6 µs on an idle GPU and 4.1 µs under that stream. One load in flight per
  SM (1 MB total) still saturates DRAM.
- **L2 is most useful as a second buffer.** Touching the ring overflow and the KV rows into L2
  during dependency waits gains more than pinning weights there, especially for long sequences
  (−130 µs at 2048 tokens). Pinning is capped at 40 of 1192 MB, about 3%.
- **On this GPU only real loads put data into L2.** `prefetch.global.L2`,
  `cp.async.bulk.prefetch.L2` and `cp.async` all leave it in DRAM. The loaded values also have to be
  consumed right away; otherwise the touch completes too late and has no effect.

<details>
<summary>Per-stage timeline of one layer (QWEN_TRACE, median over blocks)</summary>

`QWEN_TRACE=<pos>` records per-block globaltimer stamps for one step, and
`scripts/analyze_trace.py` summarizes them. "in" means the stage's inputs are staged in smem.

| | megakernel only | all techniques |
|---|---|---|
| QKV in → attention in | 4.2 µs | 4.9 µs |
| attention in → o_proj in | 13.0 µs | 10.7 µs |
| o_proj in → gate/up in | 5.1 µs | 2.7 µs |
| gate/up in → down in | 15.7 µs | 8.4 µs |
| down in → next QKV in | 8.1 µs | 9.9 µs |
| **layer period** (DRAM time 34.6 µs) | **46.0 µs** | **36.6 µs** |
| lm_head + argmax | 340 µs | 299 µs |

</details>

<details>
<summary>Micro-benchmarks behind the design decisions (bench/)</summary>

| Benchmark | Result |
|---|---|
| `stream_bw` | A TMA ring and `__ldg` both stream 1192 MB at 917 GB/s. `evict_last` on 40 MB saves 45 µs/pass, with no carve-out needed |
| `l2_prefetch` | TMA re-read of 192 KB/SM after a "prefetch": none 18.7 µs, `prefetch.global.L2` 15.9, `cp.async.bulk.prefetch.L2` 16.3, `cp.async` 17.0, **`ld.global.cg` (4 B per 32 B sector) 5.8** (L2 hits). Touched lines survive 126 MB of `evict_first` streaming |
| `ll_latency` | Single LL handoff between two SMs: 0.22 µs, also while all SMs stream |
| `ll_fanin` | All-to-all handoff of 1024 LL words (84 writers, 84 × 224 pollers), by TMA loads in flight per SM: 0 → 1.59 µs, 1 → 1.71, 2 → 1.82, 4 → 2.19, **7 → 4.14** |

Other findings: `BAR.SYNC` is `DEFER_BLOCKING`, so a timer read right after a barrier can issue
before the barrier completes (`gtime_sync()` reads the timer after a dependent smem load).
`__threadfence()` cost ~1.5–6 µs per stage while TMA loads were in flight. Backing off while
polling or using fewer polling threads both made handoffs slower.

</details>

The remaining gap to the floor (1.32 ms vs 1.27 ms) is mostly the attention chain (q/k/v from the
slowest QKV writer → split partials → merge → o_proj) and the handoff latency at stage boundaries.
Prefill still runs one token at a time (5-token prompt: 937 tok/s).

## Reproducing

| | |
|---|---|
| GPU | RTX 5080 16 GB, sm_120 (84 SMs, 64 MB L2) |
| CUDA | nvcc 13.5 |
| Python | 3.12 (uv), torch 2.15.0+cu132, transformers 5.24.0 (for the HF comparison) |
| Model | `Qwen/Qwen3-0.6B` bf16 (`~/.cache/huggingface`) |

Run from this folder (the ablation also needs 01's binary):

```bash
cd 02-l2-persist-megakernel
nvcc -O3 -std=c++17 -arch=sm_120 megakernel_qwen_inference.cu -o build/megakernel_qwen_inference

# Benchmark (token ids in; stats on stderr)
./build/megakernel_qwen_inference --max-new 1024 --ignore-eos 9707 11 847 829 374

# Ablation table (knobs: QWEN_L2_PIN_MB=40 QWEN_INFLIGHT=1 QWEN_L2_TAIL=1 QWEN_KV_TOUCH=1)
bash scripts/ablation.sh
uv run python scripts/plot_ablation.py       # writes docs/step_ablation.png

# Timeline of one step
QWEN_TRACE=69 ./build/megakernel_qwen_inference --max-new 128 --ignore-eos 9707 11 847 829 374
uv run python scripts/analyze_trace.py mega_trace.bin

# Accuracy against HF fp32 (and 01)
uv run python scripts/check_vs_hf.py --bin ../01-cuda-graph-fusion-flashdecode/build/optimized_qwen_inference \
    --bin build/megakernel_qwen_inference

# Micro-benchmarks
for b in stream_bw l2_prefetch ll_latency ll_fanin; do
    nvcc -O3 -std=c++17 -arch=sm_120 bench/$b.cu -o build/$b && ./build/$b; done
```

The kernel is specialized for Qwen3-0.6B shapes. It needs ≥ 80 SMs (one attention split per block)
and 97 KB of shared memory per block.

**Accuracy**: against HF **fp32** (3 prompts, 128 tokens), the megakernel gives the same result as
01 on every prompt: 128/128, 54/54 (EOS), and on "Explain KV cache." both diverge from HF at
token 39, a near-tie (top-2 gap 0.019). Over 2000 tokens it matches 01 exactly on the benchmark
prompt. On a chat prompt it first differs from 01 at token 97, also a near-tie (gap 0.018), where
HF fp32 picks 01's token. The reduction order differs slightly: RMSNorm over 224 threads,
10 attention splits, and RoPE from a host table. Runs are deterministic: no float atomics and
fixed-order reductions.
