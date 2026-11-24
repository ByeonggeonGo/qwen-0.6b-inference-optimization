# qwen-0.6b-inference-optimization

Qwen3-0.6B inference optimization with hand-written kernels (Triton / CUDA C++) and model-structure
changes. No vLLM: the baseline is plain transformers on PyTorch.

## Environment

| | |
|---|---|
| GPU | RTX 5080 16 GB, sm_120 |
| Python | 3.12 (uv, `.venv`) |
| torch | 2.15.0+cu132 (bundles triton 3.9.0) |
| transformers | 5.24.0 |
| nvcc (system) | 13.5 (`/usr/local/cuda`) |
| model | `Qwen/Qwen3-0.6B` bf16, already in `~/.cache/huggingface` |

```
uv sync                                    # install (dev group included)
export TORCH_CUDA_ARCH_LIST=12.0           # build CUDA extensions for sm_120 only (faster)
uv run python your_script.py
```

Checked at setup: Triton JIT kernel, `torch.utils.cpp_extension.load_inline` CUDA kernel, and
`model.generate()` all run. HF eager baseline, bs=1, greedy, 128 new tokens: ~132 tok/s.

## CUDA baseline (`basic_qwen_inference.cu`)

Standalone CUDA C++ (no torch at runtime): safetensors mmap loader + simple kernels
(warp-per-row GEMV, RMSNorm, q/k-norm+RoPE, naive decode attention, argmax). bs=1 greedy,
fp32 activations, bf16 weights / KV cache. Prefill is token-by-token through the decode path.

```
nvcc -O3 -std=c++17 -arch=sm_120 basic_qwen_inference.cu -o build/basic_qwen_inference
./build/basic_qwen_inference --max-new 64 9707 11 847 829 374        # token ids in/out
uv run python compare_hf.py "The capital of France is" --max-new 64   # text + HF check
```

Correctness: greedy output matches HF **fp32** token-for-token (checked on 3 prompts, up to 128
tokens). vs HF bf16 it diverges after a few dozen tokens because HF rounds activations to bf16.

| config (128 new tokens, 5-token prompt) | decode tok/s |
|---|---|
| HF eager bf16 | ~132 |
| CUDA baseline | ~468 |
| CUDA baseline, 1024 new tokens | ~289 (naive attention scales badly with length) |

## CUDA optimized (`optimized_qwen_inference.cu`)

Same loader and numerics as the baseline; the forward pass is rewritten:

1. **CUDA Graph**: one token step (~200 kernels) is captured once and replayed. pos/token/prompt
   live on the device, so one graph serves every step; the host syncs every 16 tokens to check EOS.
2. **Fusion**: RMSNorm→QKV (one fused `[Q+2KV, H]` matrix), RMSNorm→gate/up→SiLU·up,
   RMSNorm→lm_head→argmax, residual add inside o_proj/down_proj. 12 → 7 kernels per layer.
3. **GEMV**: K is a template constant (fully unrolled), x staged in shared memory, grid capped at 3×SMs.
4. **Flash-decoding attention**: the sequence is split into ≤32 chunks, one block per (kv head, chunk)
   covering both GQA q heads, and each warp runs an online softmax in registers.
5. **PDL** (Programmatic Dependent Launch): each kernel starts while the previous one drains and
   prefetches its weights before waiting on its inputs (`QWEN_NO_PDL=1` disables it for profiling).

```
nvcc -O3 -std=c++17 -arch=sm_120 optimized_qwen_inference.cu -o build/optimized_qwen_inference
uv run python compare_hf.py "The capital of France is" --bin build/optimized_qwen_inference
```

Correctness: matches HF fp32 token-for-token on the same 3 prompts. Over 2000 tokens it first
differs from the baseline at a near-tie (top-2 logit gap 0.002, where HF fp32 picks the optimized
version's token).

| decode tok/s (5-token prompt, RTX 5080) | 128 new | 1024 new |
|---|---|---|
| HF eager bf16 | ~132 | |
| CUDA baseline | ~468 | ~289 |
| **CUDA optimized** | **~606** | **~586** |

DRAM read peak is ~910 GB/s, so the floor is 1.19 GB of weights / 910 GB/s ≈ 1.31 ms/token
(~765 tok/s). The optimized version is at ~1.65 ms. Most of the remaining gap is ~2 µs at each of
the ~200 kernel boundaries. Prefill is still token-by-token (500 tokens: 752 tok/s vs 439 baseline).
