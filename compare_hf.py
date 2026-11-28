"""Run the CUDA binary and HF transformers on the same prompt and compare.

    uv run python compare_hf.py "The capital of France is" --max-new 64
    uv run python compare_hf.py "Explain KV cache." --chat --max-new 128

Checks:
  1. logits of the first generated step (max abs diff, top-1 / top-5 agreement)
  2. greedy token sequence: number of leading tokens that match HF
"""

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"
BIN = Path(__file__).parent / "01-cuda-graph-fusion-flashdecode" / "build" / "basic_qwen_inference"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--chat", action="store_true", help="apply chat template (thinking off)")
    ap.add_argument("--bin", default=str(BIN))
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL)
    if args.chat:
        text = tok.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
    else:
        text = args.prompt
    ids = tok(text)["input_ids"]
    print(f"prompt tokens: {len(ids)}")

    # --- CUDA binary ---
    with tempfile.NamedTemporaryFile(suffix=".f32") as lf:
        r = subprocess.run(
            [args.bin, "--max-new", str(args.max_new), "--dump-logits", lf.name, *map(str, ids)],
            capture_output=True, text=True,
        )
        sys.stderr.write(r.stderr)
        if r.returncode != 0:
            sys.exit(f"binary failed ({r.returncode})")
        ours_logits = torch.from_numpy(np.fromfile(lf.name, dtype=np.float32))
    ours = [int(x) for x in re.search(r"generated:(.*)", r.stdout).group(1).split()]

    # --- HF reference (bf16, greedy) ---
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda().eval()
    inp = torch.tensor([ids], device="cuda")
    with torch.no_grad():
        ref_logits = model(inp).logits[0, -1].float().cpu()
        gen = model.generate(
            inp, max_new_tokens=args.max_new, do_sample=False,
            temperature=None, top_p=None, top_k=None,
        )
    ref = gen[0, len(ids):].tolist()

    # --- compare ---
    diff = (ours_logits - ref_logits).abs()
    top5_o = ours_logits.topk(5).indices.tolist()
    top5_r = ref_logits.topk(5).indices.tolist()
    print(f"\nlogits  : max|diff|={diff.max():.4f} mean|diff|={diff.mean():.4f} "
          f"(ref range {ref_logits.min():.1f}..{ref_logits.max():.1f})")
    print(f"top-1   : ours={top5_o[0]} hf={top5_r[0]} {'OK' if top5_o[0] == top5_r[0] else 'DIFF'}")
    print(f"top-5   : overlap {len(set(top5_o) & set(top5_r))}/5")

    n = 0
    while n < min(len(ours), len(ref)) and ours[n] == ref[n]:
        n += 1
    print(f"greedy  : {n}/{min(len(ours), len(ref))} leading tokens match "
          f"(ours {len(ours)}, hf {len(ref)})")
    print(f"\n[ours] {tok.decode(ours)!r}")
    if n < len(ref):
        print(f"[hf  ] {tok.decode(ref)!r}")


if __name__ == "__main__":
    main()
