# 07 · Tensor-core decode megakernel (bs=1, M = 1..32 tokens per step) — work in progress

[← all sub-projects](../README.md)

Goal: verify tens of draft tokens (a speculation tree) per weight stream, so that a bs=1 step becomes
compute- rather than bandwidth-bound. 06's CUDA-core megakernel pays +40% / +76% for M = 4 / 6. 07
rewrites every GEMM stage and the attention of the megakernel for tensor cores (`mma.sync m16n8k16`,
weight rows = m, tokens = n). Stage 1, this folder: the kernel for M ≤ 32 (no tree yet).

**Status (stage 1, first version)**: correct, bit-identical for every M, measured. The cost is flat up
to M = 8, but grows after that. c(32) = 2.38 is far from the ≤ 1.15 target, and M = 1 is 9% slower
than 06. The bottlenecks are identified (see below).

| step time (5-token prompt, 512 tokens, forced drafting) | M = 1 | 2 | 4 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|
| 07 | 1491 µs | 1499 | 1510 | 1528 | 1899 | 2207 | 2876 | 3554 |
| c(M) = step(M) / step(1) | 1.00 | 1.01 | 1.01 | 1.03 | 1.27 | 1.48 | 1.93 | 2.38 |
| 06 (CUDA cores, M ≤ 6), 1024 tokens | 1371 | 1424 (1.04) | 1921 (1.40) | – | – | – | – | – |

All M give the same 512 tokens (md5 `a194a77c`). M = 1 at 1024 tokens: 1523 µs (06: 1371 µs, 1.11×).
Up to M = 8 (one n8 tile) an extra token costs < 0.5%.

## Numerics (new reference)

- **bf16 activations** into every GEMM (as HF). The residual stream x stays fp32.
- **RMSNorm split**: the SM that owns a slice of x publishes `u = bf16(x * w)` and a per-token partial
  sum of squares. The consumer GEMM multiplies its output by `r = rsqrt(sum / 1024 + eps)`. The 84
  partials are added in a fixed order.
- q/k/v come out of the QKV GEMM as bf16 (HF rounds there too). q/k RMSNorm and RoPE run in fp32.
  Attention uses bf16 Q, K, P and fp32 accumulation and softmax statistics.
- **Bit identity**: a token's arithmetic does not depend on M.
  - The columns of an mma are independent (checked in `bench/tmap_check.cu`).
  - The K splits and summation orders are fixed per stage.
  - In attention, every query row walks the tiles of its own window, on an absolute 16-key grid, in
    one warp. Its split length depends only on its position.
  - The new reference is the M = 1 path of this kernel: every M and every drafting policy must give the same tokens.
- vs HF bf16, "Explain KV cache." (chat, 128 tokens): same first-step top-1/top-5 (the batched
  prefill is 06's). 33/128 leading greedy tokens match (06: 39/128).

## Design

| | 06 | 07 |
|---|---|---|
| GEMM | dot8 + warp_sum per row and token | `mma.m16n8k16`, A = 16 weight rows, B = 8 tokens. Lane (g, t) loads 16 B (8 consecutive k) of its rows and token and splits them over two mma (same k permutation for A and B). 4 independent accumulator chains per item |
| weights | 12 KB contiguous row chunks (1-D TMA) | **TMA tensor maps** with 128B swizzle: k-major tiles "this SM's rows × 64 k" (QKV 2 segments, o / down 8, gate/up 1 per chunk). The weights keep their layout; the maps view W[rows][K] as {64, rows, K/64, layer}. Conflict-free fragment loads |
| activation handoff | LL words: 8 B per fp32 value | **dense bf16 + 0xFFFF sentinel** (4× less data). One buffer per layer and step parity. The writer resets its elements one step later (the step barrier orders the reset before the next use). No fence |
| GEMM input | consumers poll LL words into `xs` | a **loader warp** copies each input to smem slots with TMA bulk copies (k-major layout, contiguous for M tokens), scans for the sentinel and re-polls only stale 16-B units. Small slots are polled directly with LDG |
| residual x | LL buffer, read by everyone | fp32 in the smem of the owning SM for the whole step (o_proj / down_proj use the same row split in every layer) |
| attention | CUDA cores, ≤ 3 queries per KV walk | tensor cores: keys = m (16-key tiles), query rows = n. S^T = K Q^T; online softmax per row; P^T via `movmatrix.trans`; V^T via `ldmatrix.trans`. K/V tiles by TMA (3-slot ring). The tiles holding the step's new keys are built in smem |
| L2 toucher | phase-driven tail touches | warp 10 walks the producer's chunk schedule 30 chunks ahead with `ld.global.L2::256B` (one chunk at a time). Warp 11 touches KV rows |
| block | 10 warps | 12 warps: producer, 8 consumers, loader, 2 touchers (168 registers) |

smem: 4 KB scratch, 6 KB K-group reduction, 5 × 13 KB weight ring, 2 × 12 KB activation slots
(= 101,376 B, the sm_120 limit).

## Micro-benchmarks behind the design (bench/)

| benchmark | result |
|---|---|
| `bcast_peaks` | clusters of 2 / 4 can use all 84 SMs and DSMEM works, but **TMA multicast ~0.1 GB/s** (ptxas: "substantially reduced performance"). A release fence (`fence.acq_rel` / `st.release` / `red.release`) waits for the SM's TMA loads in flight: 0.2 µs idle, **0.65 µs with 1, 13 µs with 7**, so flag + fence handoffs are out |
| `dsmem_bw` | DSMEM: ~5 GB/s per SM (ld.shared::cluster and bulk push), useless for sharing activations. TMA broadcast read (all SMs, same data): 48–58 GB/s per SM, ~4.1–4.9 TB/s total |
| `ldg_bw` | ld.global.cg saturates at **29 GB/s per SM** (TMA: ~50–58) |
| `tma_rate` | one issuing thread: ~65 ns per TMA op (16 lanes: ~20–36 ns). Single SM from L2: 83 GB/s |
| `tma_tile_rate` | tensor-map tiles from L2: 56–88 GB/s per SM for every box shape (no line-rate limit) |
| `stream_order` | k-major tiles stream DRAM at 880 GB/s with ≥ 12 KB in flight per SM (same as contiguous rows) |
| `tmap_check` | 3-D view with non-monotonic strides + 128B swizzle gives the expected smem image. **mma columns are bit-independent**. Multi-lane TMA issue |

## What was learned while bringing it up

- **The per-k-block code path is the M = 1 critical path.** One warp's k loop first ran at ~700
  cycles per 32-k block. Causes: `asm volatile` loads and mma (no scheduling), a runtime division per
  segment, struct fields reloaded after every barrier, and items assigned so that only 2 of the 4
  sub-partitions worked. Fixes: plain smem loads, non-volatile mma, counters, precomputed fragment
  addresses with a zero page for padding rows, and items spread over sub-partitions. Now it is ~240
  cycles; still 3–4× the tensor-pipe limit (31 cycles per mma per sub-partition).
- **RMS partial sums polled one by one** (84 L2 round trips per token) cost 12 µs per normed stage.
  Polling all 84 lanes in parallel fixed it. The sum stays in a fixed order.
- **Barrier parity across modes.** Any mbarrier whose phase can be skipped (B slots polled without
  TMA, attention tiles across layers) needs persistent per-slot counters. Two hangs came from this.
- **The toucher competes for issue slots and DRAM queue depth.**
  - A runtime division per touched sector made the whole step 11% slower, because the toucher warps
    share sub-partitions with the consumers.
  - Every deeper prefetch (more toucher chunks in flight, a larger producer in-flight cap) made it
    slower: deep DRAM queues delay the critical-path L2 hits (02's finding again).
- Ring depth matters (4 → 5 slots: −2% at M = 1), but smem is shared with the activation slots.

## Where the time goes (QWEN_TRACE, `scripts/crit_trace.py`, `scripts/chunk_trace.py`)

**M = 1** (layer period ~40 µs vs 06's 37.4): QKV chunks still arrive at DRAM latency (~1.1 µs per
12.5 KB chunk, one in flight). Each GEMM input handoff costs 1.5–3 µs. o_proj / down_proj are consumer
bound (4 busy warps, ~1000 cycles per 13 KB chunk).

**M = 32** (layer period 112 µs):
- o_proj 19 µs and down_proj 29 µs. Chunks wait on activation slots. The loader moves ~12 KB per
  1.7 µs (TMA + single-warp sentinel scan with 2 slots, ~7 GB/s). More slots did not help (3 + 4: slower).
- QKV / gate-up: ~250 cycles per (k-block × item), so the consumers, not DRAM, set the pace.
- Attention: 14 µs (8 query tiles; tiles synchronized with a block barrier each; new-key tiles built
  per block).

## Next steps

1. Consumer k loop: a fast path with no barrier inside a chunk (align activation slots to chunk
   boundaries) so loads pipeline across k-blocks. Target ~80 cycles per k-block-item.
2. Activation ingestion at large M: cheaper validation (several warps, or a per-producer completion
   check before the TMA so one copy suffices), more bytes in flight. Make the smem split M-dependent
   per step (weights need ~11 GB/s per SM; at M = 32 the activations are larger than the weights).
3. o_proj / down_proj at M = 1: all 8 warps (S = 8 K groups, larger reduction scratch).
4. Attention: no block barrier per tile (empty barriers), new keys built once per layer, fewer
   splits' partial traffic at large M.
5. Then: tree attention (ancestor masks), drafting on the GPU, token recycling, `tree_sim.py` policy.

## Reproducing

```bash
cd 07-tensorcore-decode-megakernel
nvcc -O3 -std=c++17 -arch=sm_120a qwen_inference.cu -o build/qwen_inference

bash scripts/msweep.sh build/qwen_inference            # step time per M (forced drafting) + md5
KS="0 1 2" bash scripts/ab.sh build/qwen_inference      # 06's always-k drafting (M limited by the match)
QWEN_SPEC_POLICY=3 QWEN_SPEC_K=31 QWEN_TRACE=60 ./build/qwen_inference --max-new 512 --ignore-eos 9707 11 847 829 374
uv run python scripts/crit_trace.py mega_trace.bin      # per-layer critical path
uv run python scripts/chunk_trace.py mega_trace.bin     # layer 10: chunk / slot / loader timeline
uv run python ../compare_hf.py "Explain KV cache." --chat --max-new 128 --bin build/qwen_inference
for b in bcast_peaks dsmem_bw ldg_bw tma_rate tma_tile_rate stream_order tmap_check; do
    nvcc -O3 -std=c++17 -arch=sm_120a bench/$b.cu -o build/$b && ./build/$b; done
```

Knobs: `QWEN_SPEC_K` 0..31, `QWEN_SPEC_POLICY=3` (benchmark: always k drafts), `QWEN_INFLIGHT_KB` (13),
`QWEN_TOUCH_LEAD` (30 chunks), `QWEN_L2_TAIL=0` (weight toucher off), `QWEN_KV_TOUCH`, `QWEN_B_DIRECT`
(8192: activation slots up to this size are polled without TMA), `QWEN_L2_PIN_MB` (40), `QWEN_TRACE`.
Prefill is 06's batched prefill (`--prefill mma`) or `--prefill mega`.
