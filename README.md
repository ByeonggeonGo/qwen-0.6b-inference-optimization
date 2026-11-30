# qwen-0.6b-inference-optimization

Experiments in speeding up **Qwen3-0.6B** inference with hand-written kernels and model-level changes,
one technique family per sub-project. Every sub-project uses the same model, the same GPU, and the same
correctness check against Hugging Face transformers, so the results can be compared directly.
(no vLLM; the reference is plain transformers on PyTorch)

## Sub-projects

| # | Sub-project | Techniques | decode tok/s (128 / 1024 new tokens) |
|---|---|---|---|
| – | HF transformers (eager, bf16) | reference | 132 / – |
| 01 | [cuda-graph-fusion-flashdecode](01-cuda-graph-fusion-flashdecode/) | plain CUDA C++ baseline → CUDA Graph, kernel fusion, GEMV specialization, flash-decoding attention, PDL | baseline 468 / 289<br>**optimized 606 / 588** |
| 02 | [l2-persist-megakernel](02-l2-persist-megakernel/) | one persistent kernel (TMA weight ring, LL-protocol dependencies), DRAM in-flight cap, L2 tail/KV touch, L2-pinned weights | **759 / 719** |
| 03 | [tiled-prefill-smem-layout](03-tiled-prefill-smem-layout/) | batched prefill with smem/register-tiled and tensor-core GEMMs + tiled flash-attention (2048-token prefill 2338 → 85 ms, 27×); conflict-free smem / KV layouts for decode | 759 / 720 |
| 04 | [tensorcore-flash-attention](04-tensorcore-flash-attention/) | tensor-core flash-attention (mma.sync, FA2 dataflow, bf16 hi+lo) for the batched prefill, compared with PyTorch SDPA flash / cuDNN (2048-token prefill 85 → 68 ms; 36 ms with bf16 activations + attention) | 759 / 720 |
| 05 | [spec-decode-l0-table](05-spec-decode-l0-table/) | prompt-lookup speculative decoding inside the megakernel (up to 3 tokens per weight stream, drafting/acceptance on the GPU, output bit-identical); layer-0 QKV table precomputed per token id (+0.7% in VRAM, −0.4% over PCIe) | 757 / 717 spec off<br>**chat prompts: 1.34–1.77× on copying tasks, 1.01–1.30× on free writing** |
| 06 | [multitoken-ksplit-gemv](06-multitoken-ksplit-gemv/) | cheaper multi-token steps, output still bit-identical: one-pass K-split o_proj/down for all M tokens, batched LL polling, attention handoffs off the critical path (idle blocks write K/V rows, split merges spread, q polled once per block). Extra cost of M = 2 / 3 over M = 1: +10% / +30% → +4% / +14%. M ≤ 6 as an opt-in (+3–4% on copying tasks) | 765 / 730 spec off<br>**chat prompts: 1.44–2.00× on copying tasks, 1.04–1.43× on free writing** |

bs=1, greedy decoding, 5-token prompt, RTX 5080. Each sub-project's README has the details and profiling results.

## Layout

```
compare_hf.py                        # shared: run a CUDA binary and HF on the same prompt, compare logits + tokens
pyproject.toml, uv.lock              # shared Python environment (torch, transformers)
01-cuda-graph-fusion-flashdecode/    # sources, build/, scripts/, docs/, README per sub-project
02-l2-persist-megakernel/            # + bench/ (micro-benchmarks)
03-tiled-prefill-smem-layout/        # batched prefill (naive / simt / mma GEMMs)
04-tensorcore-flash-attention/       # tensor-core prefill attention + bench/ (PyTorch SDPA comparison)
05-spec-decode-l0-table/             # speculative decoding + layer-0 table in the megakernel
06-multitoken-ksplit-gemv/           # cheaper multi-token (speculative) decode steps
```

## Environment

| | |
|---|---|
| GPU | RTX 5080 16 GB, sm_120 |
| CUDA | nvcc 13.5 (`/usr/local/cuda`) |
| Python | 3.12 (uv, `.venv`) |
| torch / transformers | 2.15.0+cu132 (bundles triton 3.9.0) / 5.24.0 |
| Model | `Qwen/Qwen3-0.6B` bf16 (`~/.cache/huggingface`) |

```bash
uv sync
export TORCH_CUDA_ARCH_LIST=12.0   # build torch CUDA extensions for sm_120 only (faster)

# compare any sub-project's binary against HF
uv run python compare_hf.py "The capital of France is" --bin 01-cuda-graph-fusion-flashdecode/build/optimized_qwen_inference
uv run python compare_hf.py "Explain KV cache." --chat --max-new 128 --bin <binary>
```

`compare_hf.py` checks the logits of the first generated step (max abs diff, top-1/top-5 agreement) and
how many leading greedy tokens match HF.
