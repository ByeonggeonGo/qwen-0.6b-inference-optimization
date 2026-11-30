# 06 · Cheaper multi-token steps (K-split GEMV, batched LL waits, attention handoffs, M ≤ 6)

[← all sub-projects](../README.md)

05 made a decode step carry up to M = 3 tokens (the current token plus prompt-lookup drafts), but
each extra token still cost a lot: an M = 2 step took 10% longer than M = 1, an M = 3 step 30%
longer. This sub-project cuts that cost without touching the numerics, then raises the limit to
M = 6 tokens per step. The output stays bit-identical to 05 and 04. Lower step cost raises the
speedup on every prompt. Steps with M > 3 work and are opt-in, but they gain only 3–4% on the
copying tasks (see [M > 3](#m--3-opt-in)).

The reference point is 05: same loader, prefill, weight stream, drafting and numerics (fp32
activations, bf16 weights and KV cache). (bs=1, greedy decoding, RTX 5080)

| | 05 | **06** |
|---|---|---|
| step time M = 1 / 2 / 3 (5-token prompt, 1024 tokens) | 1395 / 1534 / 1812 µs | **1371 / 1424 / 1560 µs** |
| extra cost of M = 2 / M = 3 over M = 1 | +10.0% / +29.9% | **+3.9% / +13.8%** |
| extra cost of M = 4 / 5 / 6 over M = 1 | – (M ≤ 3) | +40% / +58% / +76% |
| copying tasks: code edit, JSON extraction, summary, grounded QA (tok/s) | 980–1262 (1.34–1.78×) | **1070–1447 (1.44–2.00×)** |
| writing tasks: story, explanation, math, translation (tok/s) | 753–957 (1.01–1.31×) | **786–1062 (1.04–1.43×)** |
| same, with up to 5 drafts on 8-token matches (opt-in, M ≤ 6) | – | code edit 1.81×, JSON 2.07×, the rest within −0.02× |
| 5-token prompt, 128 / 1024 tokens, speculation off (tok/s) | 754 / 717 | **765 / 730** |

Speedups are against each version's own no-speculation run. Against 05 with speculation (default
policy for both), 06 is 4–15% faster per prompt (+13% code edit, +15% JSON, +11% math).

![speedup per prompt](docs/spec_speedup.png)

## Optimization techniques

| # | Technique | 05 | 06 |
|---|---|---|---|
| 1 | **One-pass o_proj / down_proj for M tokens** | One pass per token: restage the input vector, re-read every weight row from smem, one barrier and one LL round trip per pass | `gemv_resid_m`: all M tokens in one pass over the SM's ring chunks. The M inputs (M × 8 KB or M × 12 KB) do not fit the 12 KB `xs` buffer, so K is split into parts of 1024–1536 floats. Each lane keeps its rows × M accumulators in registers across the parts and adds `dot8(block i)` for i = 0, 1, … in the same order as `dot_reg`, so the result is the same to the bit. The next part's LL loads are issued before the current part's dots (`QWEN_KSPLIT`) |
| 2 | **Batched LL waits** | `ll_wait` checks the words one by one; a stale word is re-polled alone until it is valid | `ll_wait_all`: every poll round re-issues the loads of *all* stale words at once (`-DQWEN_LL_BATCH`) |
| 3 | **K/V cache rows written by idle blocks** | The split-0 block of each kv head builds the step's new K/V rows and writes them to the cache, on the attention's critical path | Blocks 80–83 have no attention work. They write the new rows, one (token, kv head) per warp. Attention blocks build the rows in smem only if their range reaches them, one token per warp (05: all tokens on warp 0, in turn) |
| 4 | **Split merges spread over blocks** | Split 0 merges all 10 splits for every query and head (M × 256 outputs on one block) | Unit (query, head) u is merged on split u % 10: one 128-output unit per block for M ≤ 5, and the M queries merge in parallel |
| 5 | **Each LL word polled once per block** | All 7 warps poll the same q words (24 per lane at M = 3). In the split merge, all 128 d-threads poll the same 20 (m, l) words | q is polled once, spread over the 224 threads, and staged in smem (the `w_acc` area, free until the warp merges). (m, l) are polled by 20 threads and shared through smem (`-DQWEN_Q_SMEM`) |
| 6 | **M ≤ 6 in the K = 1024 stages** | All M inputs in the 12 KB `xs` buffer and in registers: M ≤ 3 | QKV, gate/up and lm_head keep tokens 0–2 in registers (as before) and tokens 3–5 in `xs`, read per row. `load_xs_split` normalizes in registers and stages in two rounds: tokens 0–2 → `xs` → registers, then tokens 3–5 → `xs`. The weight ring is unchanged. o_proj / down_proj only need a smaller K part (512–768 floats). The per-block scratch area grows from 1 to 2 KB (100,352 of 101,376 B of smem) |
| 7 | **M > 3 paths behind calls** | – | Inlined, the M > 3 code raised the kernel's spills from 0.8 to 3.6 KB and slowed M ≤ 3 steps by 1.5%. As `__noinline__` functions (`stage_big`, `resid_big`, `attention_big`), they leave the kernel's register allocation as it was |
| 8 | **One KV walk for up to 6 queries** | ≤ 3 queries per walk (q in registers) | For M > 3, the normalized q of all queries sits in smem and the tile loop reads it from there |
| 9 | **Long drafts on long matches** | n-gram ≤ 4, min(k, n) drafts | `QWEN_SPEC_POLICY=2`: k drafts when the n-gram match is ≥ `QWEN_SPEC_NBIG` tokens, min(2, n) otherwise; n-gram up to 8 (`QWEN_SPEC_NMAX`) |

## Per-technique impact (ablation)

Step time on the 5-token prompt, 1024 tokens, always-k drafting (`QWEN_SPEC_POLICY=0`), from
`scripts/ab.sh`. Most steps carry M = k + 1 tokens (93% of steps at k = 1, 90% at k = 2). Each row
adds one change to the row above. Every row gives the same md5 over the 1024 tokens:

| Technique | k = 0 (M = 1) | k = 1 | k = 2 |
|---|---|---|---|
| 05 | 1395 µs | 1534 µs (+10.0%) | 1812 µs (+29.9%) |
| + one-pass K-split o_proj / down (05's word-by-word LL wait) | 1395 | 1592 | **1947** |
| + batched LL waits | 1372 | 1510 | 1716 |
| + idle blocks write K/V rows, split merges spread, new rows one token per warp | 1369 | 1450 | 1628 |
| + q and (m, l) polled once per block | 1368 | 1425 (+4.2%) | 1586 (+15.9%) |
| + kMaxM = 6 (M > 3 paths behind calls, attention split into `attention_impl<BIG>`) | **1371** | **1424 (+3.9%)** | **1560 (+13.8%)** |

The batched waits alone (`QWEN_KSPLIT=0`) give 1372 / 1528 / 1781 µs. The last row's M = 3
gain comes from a different register allocation of the kernel, not from a change to the M = 3 path.

**Decode tok/s per prompt** (`scripts/spec_bench.py`, median of 3, chat template, thinking off,
stop at EOS, ≤ 512 tokens). The default policy drafts min(2, n) tokens. All variants give the
same tokens, and the text equals 05's on every prompt:

| Prompt | Copied | 05 no spec | 05 default | 06 no spec | 1 draft | 2 drafts | **min(2, n)** (default) | ≤ 5 drafts (M ≤ 6) |
|---|---|---|---|---|---|---|---|---|
| code_edit | 61% | 734 | 1157 (1.58×) | 745 | 1.55× | 1.72× | **1308 (1.75×)** | 1349 (1.81×) |
| json_extract | 48% | 710 | 1262 (1.78×) | 724 | 1.64× | 2.10× | **1447 (2.00×)** | 1498 (2.07×) |
| summarize | 23% | 731 | 980 (1.34×) | 742 | 1.36× | 1.43× | **1070 (1.44×)** | 1059 (1.43×) |
| grounded_qa | 28% | 729 | 1018 (1.40×) | 740 | 1.39× | 1.47× | **1121 (1.51×)** | 1120 (1.51×) |
| story | 2% | 748 | 763 (1.02×) | 759 | 1.07× | 1.03× | **804 (1.06×)** | 804 (1.06×) |
| explain | 0% | 736 | 908 (1.23×) | 747 | 1.26× | 1.30× | **984 (1.32×)** | 969 (1.30×) |
| math | 6% | 733 | 957 (1.31×) | 744 | 1.37× | 1.42× | **1062 (1.43×)** | 1046 (1.41×) |
| translate | 1% | 743 | 753 (1.01×) | 755 | 1.04× | 1.01× | **786 (1.04×)** | 786 (1.04×) |

"≤ 5 drafts" = `QWEN_SPEC_K=5 QWEN_SPEC_POLICY=2 QWEN_SPEC_NMAX=8 QWEN_SPEC_NBIG=8`: 5 drafts when the
last 8 tokens occur earlier in the context, min(2, n) otherwise.

The drafting policy was re-checked offline with the new step costs (`scripts/policy_sim.py`,
COST = 1 / 1.041 / 1.159). min(2, n) is still the best or within 0.09× of the best on every prompt.
Always drafting 2 now wins only on json_extract (2.10×).

## Takeaways

- **The 12 KB `xs` buffer did not need to hold all M inputs, only one K slice of them.** A lane's dot
  product is a running sum over 256-element blocks in a fixed order, so the sum can pause at a part
  boundary and resume after the next part is staged. The order of the additions does not change, so
  neither does the result. o_proj fell from 4.5 to 2.3 µs and down_proj from 9.5 to 5.8 µs per layer
  at M = 3.
- **That alone made M = 3 slower (1812 → 1947 µs).** The faster stage moved the waiting to the next
  LL handoff, and the handoff behaved badly. `ll_wait` re-polls one stale word per L2 round trip, so
  a block that arrives *before* its producers pays one round trip per word: 14 words per thread at
  M = 3, close to 10 µs. The trace showed the pattern directly: the blocks that finished down_proj
  *first* entered the next QKV stage *last*. Re-issuing all stale words each round fixed it and also
  helped M = 1 (1395 → 1372 µs).
- **Redundant polling was the biggest single cost in multi-query attention.** At M = 3, every q word
  was complete 1.7 µs into attention, yet q staging finished at ~6 µs. All 7 warps of each of the 80
  blocks polled the same 24 words per lane: 430K loads per round to a few hot L2 lines. One poll per
  word per block made q valid at 1.8 µs, right when the producers finished.
- **Medians per block hide the critical path.** The "next stage starts when the last block finishes"
  view (`scripts/crit_trace.py`) found both problems. In the per-block medians (`stage_trace.py`)
  the K-split looked like a pure win. Two traps in the trace itself: "done" stamps record one warp,
  not the block; and when two query groups run in one step, the second overwrites the first's stamps
  (step 305 has two groups, so 06 traces step 300).
- **What did not work:** a ~100–300 ns back-off between poll rounds (+2% / +4% at M = 3, so latency
  matters more than polling traffic); polling one sentinel word before re-issuing the rest (+9%);
  prefetching the next KV tile during the current tile's math (1.8 KB of extra register spills,
  +10%); splitting 3 queries into 2 + 1 KV walks (+1%).

<details>
<summary>Where the remaining M = 3 cost is (QWEN_TRACE, step 300, µs after the layer's first QKV-in, median over layers 1–26)</summary>

`scripts/crit_trace.py`: when the median block and the last block reach each event. A stage can
only start after the last block finishes the previous one:

| event | 05 M=1 median / last | 05 M=3 | 06 M=1 | 06 M=3 |
|---|---|---|---|---|
| attn in (QKV complete) | 4.6 / 6.8 | 6.1 / 7.7 | 3.8 / 6.8 | 7.2 / 8.1 |
| attn done | 9.2 / 15.3 | 17.7 / 25.8 | 8.1 / 12.2 | 18.3 / 19.3 |
| O done | 17.2 / 17.8 | 29.7 / 31.7 | 14.1 / 14.7 | 22.3 / 23.5 |
| GU done | 23.8 / 25.3 | 41.6 / 42.7 | 22.8 / 24.9 | 33.5 / 35.3 |
| down done | 30.7 / 35.6 | 53.5 / 55.6 | 28.9 / 34.9 | 43.0 / 45.5 |
| **next layer's QKV in (layer period)** | **37.9** | **58.2** | **37.4** | **49.7** |

Of 06's remaining +12.3 µs per layer at M = 3, attention accounts for about +5.6 µs (`attn_trace.py`):
the KV walk takes 5.2 µs (M = 1: 1.1) and the warp merges 2.2 µs (0.5). Three queries × two heads ×
eight tokens per tile are 3× the math of M = 1 in a large unrolled loop body. The rest is in the
LL handoffs, which carry M× the data: RMSNorm staging +1.3 µs (O → GU) and +2.2 µs (down → QKV),
o_proj +1.4 µs, down_proj +0.8 µs.

</details>

## M > 3 (opt-in)

Step cost per M (`KS="0 1 2 3 4 5" bash scripts/ab.sh`, always-k drafting, all md5-identical):

| M | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| step time | 1371 µs | 1424 µs | 1560 µs | 1921 µs | 2172 µs | 2406 µs |
| vs M = 1 | – | +3.9% | +13.8% | +40% | +58% | +76% |

Up to M = 3, an extra token costs ~7%. Each token beyond M = 3 costs 12–26%. The offline
simulation had assumed +8–12%, which would have given 2.0–2.1× on code_edit and 2.3–2.5× on
json_extract. With the measured costs, long drafts pay only where the match is long. The best policy
in the simulation and in the measurement drafts 5 tokens only on an 8-token match: code_edit 1.75×
→ 1.81×, json_extract 2.00× → 2.07×, and the other prompts within −0.02×. On JSON, always drafting 2
(2.10×) is still better. M > 3 therefore stays opt-in, and the default remains min(2, n).

Why the tokens beyond 3 are expensive (QWEN_TRACE, M = 6 vs M = 3, µs per layer at the critical
path; layer period 46 → 80 µs):

- **The cost is spread over every stage.** Attention +9 (two query groups or 6 merges instead of 3),
  gate/up +6, the two RMSNorm stagings +4 and +3, QKV +3.5, o_proj +3.3, down_proj +2.3. Throughput is
  not the limit: the extra FMAs and shuffles of 3 tokens are ~1 µs per layer. Each stage sits on the
  critical path, and its latency grows with the per-token work of the slowest SM.
- **Register pressure sets the shape.** With 320 threads per block, ptxas caps the kernel at 168
  registers. Tokens 0–2 in registers take 96 of them in the K = 1024 stages, so tokens 3–5 must come
  from smem, and their staging needs a second round (4 barriers instead of 2). At M = 6, o_proj and
  down_proj split K into 4 and 6 parts (M = 3: 2 and 3), each with a barrier and an LL round.
- **One KV walk for 6 queries did not help.** It removed the second walk (2 × 2.3 → 3.7 µs), but the 6
  warp merges (2.7 µs) and the split merge of 12 units on 10 blocks (5 µs) took it back.

To go further, the per-token cost of the stages has to drop, not the instruction count. Candidates:
merge the queries' warp merges into one pass (`w_acc` holds one query at a time today), batch the
`warp_sum`s of the M × rows dot products (bit-identical reduce-scatter, as `warp_sum8`), and overlap
o_proj / down_proj K parts (stage part p+1 while part p is dotted, in two half-size buffers).

## Reproducing

| | |
|---|---|
| GPU | RTX 5080 16 GB, sm_120 (84 SMs, 64 MB L2, 99 KB smem per block) |
| CUDA | nvcc 13.5 |
| Python | 3.12 (uv), torch 2.15.0+cu132, transformers 5.24.0 (tokenizer, HF comparison) |
| Model | `Qwen/Qwen3-0.6B` bf16 (`~/.cache/huggingface`) |

Run from this folder:

```bash
cd 06-multitoken-ksplit-gemv
nvcc -O3 -std=c++17 -arch=sm_120 qwen_inference.cu -o build/qwen_inference

# Step time per M (+ md5 of the tokens); 05's binary for comparison
bash scripts/ab.sh build/qwen_inference              # KS="0 1 2 3 4 5" for M up to 6
nvcc -O3 -std=c++17 -arch=sm_120 ../05-spec-decode-l0-table/qwen_inference.cu -o build/qwen_ref
bash scripts/ab.sh build/qwen_ref

# Prompt set: speed of each variant + a check that every variant gives the same tokens
uv run python scripts/spec_bench.py --out docs/spec_bench.md --json docs/spec_bench.json
uv run python scripts/plot_spec.py           # writes docs/spec_speedup.png
uv run python scripts/policy_sim.py          # drafting policies, offline, with 06's step costs

# Timeline of one step (step index g): critical path, attention sub-stages, per-block medians
QWEN_SPEC_K=2 QWEN_SPEC_POLICY=0 QWEN_TRACE=300 ./build/qwen_inference --max-new 1024 --ignore-eos 9707 11 847 829 374
uv run python scripts/crit_trace.py mega_trace.bin [other.bin ...]
uv run python scripts/attn_trace.py mega_trace.bin
uv run python scripts/stage_trace.py mega_trace.bin

# Accuracy against HF
uv run python ../compare_hf.py "Explain KV cache." --chat --max-new 128 --bin build/qwen_inference
```

Knobs (new in 06):
- `QWEN_SPEC_K`: now `0`..`5` (M ≤ 6). `QWEN_SPEC_POLICY=2`: k drafts on an n-gram match of at least
  `QWEN_SPEC_NBIG` (default 4) tokens, min(2, n) otherwise. `QWEN_SPEC_NMAX` up to 8.
  The opt-in setting: `QWEN_SPEC_K=5 QWEN_SPEC_POLICY=2 QWEN_SPEC_NMAX=8 QWEN_SPEC_NBIG=8`.
- `QWEN_KSPLIT`: `1` (default) one-pass K-split o_proj / down for M > 1, `0` = 05's per-token passes.
- Compile-time: `-DQWEN_LL_BATCH=0` (05's word-by-word waits), `-DQWEN_Q_SMEM=0` (every warp polls
  q, as in 05). Bit-identical either way.
- `QWEN_SMS=<n>` (debug): run the megakernel on at most n SMs. With 80 there is no idle block, and
  split 0 writes the K/V rows as in 05.
- All of 05's knobs (`QWEN_SPEC_K`, `QWEN_SPEC_POLICY`, `QWEN_L0_TABLE`, ...) and earlier ones work
  as before.

Constraints are 05's: speculation needs `QWEN_XS=2`, at most 14 o_proj / down rows per SM (≥ 74 SMs),
attention needs ≥ 80 SMs. M ≤ 6 (05: 3). The kernel needs 100,352 B of smem per block (05: 99,328).

**Accuracy**: Greedy output is identical to 05 under every combination tested: `QWEN_SPEC_K` 0–5,
`QWEN_SPEC_POLICY` 0/1/2, `QWEN_ATT_TILE=1`, `QWEN_L0_TABLE` 1/2, `QWEN_KSPLIT=0`, `QWEN_L2_TAIL=0`,
`QWEN_SPEC_NMIN=2`, and `--prefill mega|mma` (same md5 over 512 tokens), as well as `QWEN_SMS` 80, 81
and 82 (also with M = 5 and 6). All 8 benchmark prompts give the same text as 05. Against HF bf16, the result is the same as
05's: 39/128 leading greedy tokens on "Explain KV cache.", with the same first-step top-1 and top-5.
