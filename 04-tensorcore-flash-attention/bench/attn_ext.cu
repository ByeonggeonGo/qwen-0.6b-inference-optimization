// PyTorch extension exposing the prefill attention kernels of prefill_attention.cuh, so that
// bench/attn_bench.py can time and check them next to torch SDPA (flash / cuDNN / efficient / math)
// on identical inputs.  Built on the fly by torch.utils.cpp_extension.load.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include "../prefill_attention.cuh"

// q   : fp32 [P, 16*128] (pre-scaled by 1/sqrt(128))
// k, v: bf16 [8, P_cap, 128] (head-major KV cache, as in qwen_inference QWEN_KV_LAYOUT=1)
// out : fp32 [P, 16*128]
void attention(int64_t mode, torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor out) {
    TORCH_CHECK(q.is_cuda() && q.dtype() == torch::kFloat32 && q.is_contiguous() && q.size(1) == pfa::kQ);
    TORCH_CHECK(k.dtype() == torch::kBFloat16 && k.is_contiguous() && k.size(0) == pfa::kNKV && k.size(2) == pfa::kD);
    TORCH_CHECK(v.sizes() == k.sizes() && v.dtype() == k.dtype() && v.is_contiguous());
    TORCH_CHECK(out.sizes() == q.sizes() && out.dtype() == torch::kFloat32 && out.is_contiguous());
    const int P = (int)q.size(0);
    TORCH_CHECK(k.size(1) >= P);
    static bool init = false;
    if (!init) { pfa::pf_attention_setup(); init = true; }
    const size_t kv_tok = pfa::kD, kv_head = (size_t)k.size(1) * pfa::kD;
    pfa::pf_attention_launch((int)mode, q.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
                             reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()), kv_tok, kv_head, P,
                             out.data_ptr<float>(), at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("attention", &attention); }
