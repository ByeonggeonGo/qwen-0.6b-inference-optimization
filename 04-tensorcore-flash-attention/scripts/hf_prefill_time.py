"""End-to-end prefill time of HF transformers (PyTorch) on the same prompt lengths as prefill_bench.sh,
for context next to the 04 binary: bf16 weights, SDPA attention (flash / cuDNN / mem-efficient,
chosen by PyTorch), logits only for the last position (logits_to_keep=1).

    uv run python scripts/hf_prefill_time.py [--lens 16 64 256 1024 2048 4096]

Eager mode: the times include Python dispatch, which is the ~7 ms floor at short prompts. (Under CUDA
Graph capture HF builds an explicit attn_mask instead of is_causal, which rules out the flash / cuDNN
kernels, so graph replay would not measure the same attention path.)
"""

import argparse
import random
import statistics

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM


def timed(fn, reps=10):
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lens", type=int, nargs="+", default=[16, 64, 256, 1024, 2048, 4096])
    args = ap.parse_args()
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").cuda().eval()
    backends = {"auto": None, "flash": SDPBackend.FLASH_ATTENTION, "cuDNN": SDPBackend.CUDNN_ATTENTION}
    print("HF transformers prefill ms (bf16, SDPA, logits_to_keep=1, median of 10), RTX 5080\n")
    print("| SDPA backend |" + "".join(f" {P} |" for P in args.lens))
    print("|---|" + "---|" * len(args.lens))
    for bname, be in backends.items():
        eager = []
        for P in args.lens:
            random.seed(0)
            ids = torch.tensor([[random.randint(1000, 60000) for _ in range(P)]], device="cuda")
            ctx = sdpa_kernel(be) if be is not None else torch.autocast("cuda", enabled=False)
            with torch.no_grad(), ctx:
                f = lambda: model(ids, logits_to_keep=1, use_cache=False)
                for _ in range(3):
                    f()
                torch.cuda.synchronize()
                eager.append(timed(f))
        print(f"| {bname} |" + "".join(f" {t:.1f} |" for t in eager))


if __name__ == "__main__":
    main()
