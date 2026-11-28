"""Greedy-token agreement of CUDA binaries with HF transformers in fp32 (and bf16).

    uv run python scripts/check_vs_hf.py --max-new 128 \
        --bin ../01-cuda-graph-fusion-flashdecode/build/optimized_qwen_inference \
        --bin build/megakernel_qwen_inference

For each prompt: number of leading generated tokens equal to HF fp32 / HF bf16, and for the
first divergence from HF fp32, the fp32 top-2 logit gap at that step (a near-tie means the
difference is rounding, not a bug).
"""

import argparse
import re
import subprocess

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"
PROMPTS = [
    ("The capital of France is", False),
    ("Explain KV cache.", True),
    ("Write a short poem about the ocean.", True),
]


def run_bin(path, ids, max_new):
    r = subprocess.run([path, "--max-new", str(max_new), *map(str, ids)], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"{path} failed:\n{r.stderr}")
    return [int(x) for x in re.search(r"generated:(.*)", r.stdout).group(1).split()]


def lead(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", action="append", required=True)
    ap.add_argument("--max-new", type=int, default=128)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL)
    m32 = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).cuda().eval()
    m16 = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda().eval()
    for prompt, chat in PROMPTS:
        text = (tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False)
                if chat else prompt)
        ids = tok(text)["input_ids"]
        inp = torch.tensor([ids], device="cuda")
        gen = dict(max_new_tokens=args.max_new, do_sample=False, temperature=None, top_p=None, top_k=None)
        with torch.no_grad():
            r32 = m32.generate(inp, **gen)[0, len(ids):].tolist()
            r16 = m16.generate(inp, **gen)[0, len(ids):].tolist()
        print(f"\nprompt {prompt!r} ({len(ids)} tokens, chat={chat}); HF fp32 generated {len(r32)}")
        for b in args.bin:
            ours = run_bin(b, ids, args.max_new)
            n32 = lead(ours, r32)
            line = f"  {b:60s} fp32 {n32:4d}/{min(len(ours), len(r32))}  bf16 {lead(ours, r16):4d}"
            if n32 < min(len(ours), len(r32)):
                with torch.no_grad():
                    logits = m32(torch.tensor([ids + r32[:n32]], device="cuda")).logits[0, -1]
                top = logits.topk(2)
                line += f"  (diverges at {n32}: fp32 top-2 gap {float(top.values[0] - top.values[1]):.4f})"
            print(line)


if __name__ == "__main__":
    main()
