# 05 · Speculative decoding + layer-0 table in the megakernel

[← all sub-projects](../README.md)

This sub-project tests two ways to cut the bytes behind each generated token. By 04, decode runs at
96% of its floor: every token streams all 1.19 GB of weights from DRAM, and more kernel fusion
cannot change that. Without quantization and without extra memory, two options remain. The first
is to **read fewer bytes per token** by precomputing what depends only on the token id (a
**layer-0 QKV table**). The second is to **make more tokens per weight read**: prompt-lookup
**speculative decoding** inside the megakernel, verifying up to 3 tokens with one weight stream.

The reference point is 04. `qwen_inference.cu` keeps 04's loader, batched prefill, megakernel and
numerics: fp32 activations, bf16 weights and KV cache. (bs=1, greedy decoding, RTX 5080)

| decode tok/s, chat prompts, stop at EOS (≤ 512 tokens) | 04 | **05** |
|---|---|---|
| copying tasks: code edit, JSON extraction, summary, grounded QA | 712–736 | **980–1262 (1.34–1.77×)** |
| writing tasks: story, explanation, math, translation | 735–750 | **755–955 (1.01–1.30×)** |
| 5-token benchmark prompt, 128 / 1024 tokens (speculation off) | 758 / 722 | 756 / 719 |
| same, + layer-0 table in host memory (2.5 GB outside VRAM, read over PCIe) | – | 751 / 714 (−0.4%) |

Greedy output matches 04 token for token with every knob on or off: same md5 over 512 tokens, and
identical tokens on all 8 benchmark prompts. The speedup follows how much of the output already
exists in the context, because prompt lookup can only draft tokens it has seen.

![speedup per prompt](docs/spec_speedup.png)

One decode step with speculation (every block runs the bookkeeping itself; no host round trip):

```mermaid
flowchart LR
  A["grid barrier<br/>(end of step g-1)"] --> B["accept drafts of step g-1<br/>draft == argmax ?<br/>→ emit 1..3 tokens"]
  B --> C["prompt lookup<br/>longest suffix n-gram (n ≤ 3),<br/>most recent hit<br/>→ draft min(2, n) tokens"]
  C --> D["28 layers × M tokens<br/>weights streamed once<br/>(producer does not know M)"]
  D --> E["lm_head<br/>M argmaxes"] --> A
```

## Optimization techniques

| # | Technique | 04 | 05 |
|---|---|---|---|
| 1 | **Layer-0 QKV table** | Layer 0 streams its 8 MB QKV matrix every step | `T[v] = Wqkv0 · RMSNorm(embed[v])` for all 151,936 tokens (2.49 GB fp32), built with the megakernel's own `load_xs` and dot order, so the entries are bit-identical. Each SM reads its 49 table entries instead of streaming the weights. In pinned host memory over PCIe (VRAM unchanged) or in VRAM (`QWEN_L0_TABLE=1/2`, default off) |
| 2 | **Multi-token steps** | 1 token per step | A step carries M ≤ 3 tokens: the current token plus drafts. The weight stream is unchanged. QKV, gate/up and lm_head dot each weight row with all M input vectors (3 × 4 KB fill the 12 KB xs buffer). o_proj and down_proj take one token per pass and keep their chunks in the ring until the last pass. LL tags, argmax keys and the step barrier are indexed by step, not position |
| 3 | **Exact multi-query attention** | 10 splits per kv head, ranges from T = pos + 1 | Query m keeps the split ranges of its own T, so its result does not depend on M. Queries with the same split length share one KV tile walk. The step's new K/V rows come from smem, not the cache |
| 4 | **Drafting and acceptance on the GPU** | – | Prompt lookup: the most recent earlier occurrence of the longest suffix n-gram (224 threads scan the history). A draft is accepted while it equals the argmax. Every block computes both from identical inputs, so the megakernel still runs 16 steps per launch with no host involvement |
| 5 | **Draft length min(k, n)** | – | A 1-token n-gram match drafts 1 token; a longer match drafts 2 (`QWEN_SPEC_POLICY=1`, default) |
| 6 | **Early stop** | A launch runs all 16 steps; steps after EOS are discarded | The launch ends at EOS / max_new: consumers stop at the step boundary, and the producer and toucher exit through an smem flag |

## Per-technique impact (ablation)

**Layer-0 table.** Decode time per token, spec off, median of 5 interleaved runs
(`scripts/l0_bench.sh`):

| `QWEN_L0_TABLE` | Where the table lives | Extra VRAM | 128 tokens | 1024 tokens |
|---|---|---|---|---|
| 0 (04) | – | – | 1326 µs | 1396 µs |
| 1 | pinned host memory, read over PCIe (zero-copy) | 0 | 1332 µs (+0.4%) | 1401 µs (+0.4%) |
| 2 | VRAM | +2.5 GB | 1317 µs (−0.7%) | 1387 µs (−0.7%) |

**Speculative decoding.** Decode tok/s per prompt, median of 3 runs, chat template with thinking
off, stop at EOS, ≤ 512 tokens (`scripts/spec_bench.py`). "copied" = output tokens whose 4-gram
occurs in the prompt:

| Prompt | Copied | Out tokens | No speculation | 1 draft | 2 drafts | **min(2, n)** (default) | Tokens / step | Acceptance |
|---|---|---|---|---|---|---|---|---|
| code_edit | 61% | 201 | 736 | 1.46× | 1.50× | **1.57×** | 1.94 | 66% |
| json_extract | 48% | 488 | 712 | 1.55× | 1.83× | **1.77×** | 2.24 | 75% |
| summarize | 23% | 102 | 732 | 1.29× | 1.28× | **1.34×** | 1.55 | 53% |
| grounded_qa | 28% | 169 | 731 | 1.32× | 1.30× | **1.39×** | 1.63 | 55% |
| story | 2% | 120 | 750 | 1.03× | 0.95× | **1.02×** | 1.08 | 16% |
| explain | 0% | 512 | 738 | 1.20× | 1.17× | **1.23×** | 1.39 | 44% |
| math | 6% | 512 | 735 | 1.30× | 1.26× | **1.30×** | 1.54 | 46% |
| translate | 1% | 78 | 745 | 1.01× | 0.95× | **1.01×** | 1.07 | 18% |

**Multi-token kernel work.** Decode tok/s at k = 2 on the 5-token prompt, 1024 tokens. Each row
adds one change to the row above. This prompt's output repeats one sentence, so the numbers measure
step cost, not a realistic speedup (see takeaways):

| Technique | What it reduces | tok/s |
|---|---|---|
| First working version | | 998 |
| M as a template argument | Register arrays in local memory with a runtime M (1.4 KB spills; lm_head with M = 3: 511 → 297 µs) | 1385 |
| All rows of a chunk dotted before the stores | Row dot chains could not overlap across the LL stores | 1405 |
| `warp_sum8`: 8 scores in one butterfly | Attention shuffles: 17 instead of 40 per 8 scores | 1434 |
| 32-bit `unit_range` | A 64-bit division (software routine) at every GEMV stage | 1454 |
| Early stop at EOS / max_new | Wasted steps at the end of a launch | **1506** |

Takeaways:

- **The layer-0 table removes the bytes as predicted, but zero-copy loses more on latency than it
  saves.** In VRAM it saves 9 µs per token, exactly 8 MB at 910 GB/s. Over PCIe the row arrives
  after ~3.5 µs instead of 0.2 µs. Attention waits for the slowest of the 84 SMs, so layer 0
  finishes 5 µs later. The read sits on the critical path, because the token is only known after
  the previous step's argmax. No other part of the model depends only on the token id: lm_head
  shares its matrix with the embedding (`tie_word_embeddings`), and RMSNorm weights folded into the
  next matrix save 0.1 MB per token.
- **Seen from the other side, host memory costs only +0.4% for token-indexed data.** A 2.5 GB table
  lives outside VRAM, and each token fetches its 16 KB row over PCIe for about 5 µs of extra
  critical-path time per token. This works because a lookup needs one row per token, whereas a
  weight matrix is streamed in full every token. Streaming 1.19 GB of weights over PCIe (~64 GB/s)
  would take ~19 ms per token, 14× the whole step. So when VRAM is the limit, data that is read by
  token id can move to pinned host memory at almost no cost. Examples are an untied input embedding
  (`[vocab, hidden]`, unlike this model's tied one) or precomputed per-token tables like this one.
  Here the VRAM it frees is small: only layer 0's QKV weights (8 MB) become unnecessary on the GPU.
  The zero-copy read latency is the number to budget for: ~3.5 µs per dependent read, which grows
  with the slowest of the 84 SMs.
- **Without a draft model, the speedup follows the copied share of the output.** Copying tasks gain
  1.34–1.77×. Free writing gains 1.01–1.30×, and most of that comes from the model repeating its own
  phrases (26–28% of the explain and math outputs repeat an earlier 4-gram of the output). None of
  the 8 outputs ends in a repetition loop. The 5-token prompt of 01–04 does loop ("I'm interested in
  the culture and history of the country." over and over): 2.7 tokens per step and 1506 tok/s, not a
  representative number.
- **Verifying a token costs 11–34% of a step, not 0%.** The weight bytes are shared, but o_proj,
  down_proj and attention do per-token work on the critical path: M = 2 costs +11%, M = 3 +34%. A
  1-token n-gram match is accepted only ~30% of the time. Drafting 2 tokens on it makes the story
  and translation prompts slower than no speculation (0.95×); min(2, n) keeps every prompt ≥ 1.0×.
- **The output stays exact because of one rule:** a token's arithmetic must not depend on how many
  tokens share its step (same reduction orders, same split ranges). The `warp_sum8` butterfly and
  the row reordering keep 04's pairing of every addition, so even the M = 1 path stays bit-identical
  to 04.

<details>
<summary>Step cost per M, and draft acceptance by n-gram length</summary>

Average step time on the 5-token prompt (1024 tokens, `QWEN_SPEC_POLICY=0`), fitted per M:

| M | Step time | vs M = 1 |
|---|---|---|
| 1 | 1.40 ms | – |
| 2 | ~1.55 ms | +11% |
| 3 | ~1.88 ms | +34% |

Acceptance over the 8 prompts with 2 drafts at every n-gram match (`QWEN_SPEC_LOG`, `QWEN_SPEC_NMAX=4`):

| Prompts | n | Steps | P(1st draft accepted) | P(2nd \| 1st) |
|---|---|---|---|---|
| copying | 1 | 149 | 0.38 | 0.66 |
| copying | 2 | 45 | 0.71 | 0.75 |
| copying | 4 | 216 | 0.85 | 0.92 |
| writing | 1 | 314 | 0.27 | 0.58 |
| writing | 2 | 80 | 0.49 | 0.44 |
| writing | 3 | 32 | 0.81 | 0.50 |
| writing | 4 | 123 | 0.67 | 0.72 |

Greedy output does not depend on the policy, so policies can be compared offline from the generated
tokens and the step costs above (`scripts/policy_sim.py`). min(2, n) was best or within 0.05× of
the best policy on every prompt, and never below 1.02× in the simulation.

</details>

<details>
<summary>Per-stage timeline of one layer, M = 1 vs M = 3 (QWEN_TRACE, step 305, median over blocks, µs)</summary>

| | M = 1 | M = 3 |
|---|---|---|
| QKV in → done | 2.1 | 3.3 |
| QKV done → attention in | 1.0 | 1.5 |
| attention (80 attention blocks) | 4.6 | 13.1 |
| attention in → o_proj in | 12.1 | 19.3 |
| o_proj in → done (M passes) | 1.2 | 4.6 |
| o_proj done → gate/up in | 1.7 | 4.0 |
| gate/up in → done | 5.0 | 7.9 |
| gate/up done → down in | 2.6 | 2.3 |
| down in → done (M passes) | 2.7 | 9.9 |
| down done → next QKV in | 8.1 | 5.1 |
| **layer period** | **37.8** | **58.1** |
| lm_head | 292 | 296 |

Inside attention at M = 3, the q loads take 3.3 µs, the KV walk 3.4 µs and the three per-query warp
merges 5.5 µs (M = 1: 1.7 / 1.1 / 0.6). Each o_proj / down pass costs about as much as the whole
M = 1 stage (1.2 / 1.9 µs); restaging the next token's input takes 0.6–0.8 µs of that.

</details>

## Reproducing

| | |
|---|---|
| GPU | RTX 5080 16 GB, sm_120 (84 SMs, 64 MB L2, 99 KB smem per block) |
| CUDA | nvcc 13.5 |
| Python | 3.12 (uv), torch 2.15.0+cu132, transformers 5.24.0 (tokenizer, HF comparison) |
| Model | `Qwen/Qwen3-0.6B` bf16 (`~/.cache/huggingface`) |

Run from this folder:

```bash
cd 05-spec-decode-l0-table
nvcc -O3 -std=c++17 -arch=sm_120 qwen_inference.cu -o build/qwen_inference

# Benchmark (token ids in; stats on stderr). Speculation is on by default (QWEN_SPEC_K=2)
./build/qwen_inference --max-new 1024 --ignore-eos 9707 11 847 829 374
QWEN_SPEC_K=0 ./build/qwen_inference --max-new 1024 --ignore-eos 9707 11 847 829 374

# Prompt set: speed of each variant, and a check that every variant gives the same tokens
uv run python scripts/spec_bench.py --out docs/spec_bench.md --json docs/spec_bench.json
uv run python scripts/plot_spec.py           # writes docs/spec_speedup.png
uv run python scripts/policy_sim.py          # drafting policies, offline

# Layer-0 table modes
bash scripts/l0_bench.sh

# Timeline of one step (step index g, not position)
QWEN_TRACE=305 ./build/qwen_inference --max-new 1024 --ignore-eos 9707 11 847 829 374
uv run python scripts/stage_trace.py mega_trace.bin

# Accuracy against HF
uv run python ../compare_hf.py "Explain KV cache." --chat --max-new 128 --bin build/qwen_inference
```

Knobs:
- `QWEN_SPEC_K`: max drafted tokens per step, `0` (off, 04 behavior) to `2` (default).
- `QWEN_SPEC_POLICY`: `0` = always k drafts, `1` = min(k, n) (default).
  `QWEN_SPEC_NMIN` / `QWEN_SPEC_NMAX`: n-gram lengths searched (1 / 3).
- `QWEN_L0_TABLE`: `0` off (default), `1` pinned host memory, `2` VRAM.
- `QWEN_SPEC_LOG=<file>`: per decode step `pos M n accepted`.
- Compile-time: `-DQWEN_ROW_ILP=0`, `-DQWEN_SUM8=0` (bit-identical either way).
- 04's knobs (`QWEN_PF_ATT`, ...), 03's (`QWEN_XS`, `QWEN_KV_LAYOUT`, `QWEN_ATT_TILE`) and 02's work
  as before.

Constraints:
- Speculation needs `QWEN_XS=2` and at most 14 o_proj / down rows per SM (≥ 74 SMs): those stages
  keep all of an SM's chunks in the 7-slot ring across the token passes.
- M ≤ 3 is fixed by smem: three 4 KB input vectors fill the 12 KB xs buffer.
- Specialized for Qwen3-0.6B shapes, like 02–04.

**Accuracy**: Greedy output is identical to 04 under every combination of `QWEN_SPEC_K`,
`QWEN_SPEC_POLICY`, `QWEN_L0_TABLE`, `QWEN_ATT_TILE` and `--prefill mega|mma` (same md5 over 512
tokens). All 8 benchmark prompts give identical tokens across the spec variants (checked by
`scripts/spec_bench.py`). Against HF bf16, the first-step logits and leading greedy tokens are the
same as 04's: 39/128 on "Explain KV cache." and 2/12 on "Write a haiku about GPUs.", where 04 also
diverges because HF rounds activations to bf16.
