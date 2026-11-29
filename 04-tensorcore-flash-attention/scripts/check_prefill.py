"""Accuracy of each prefill mode against HF transformers fp32, on long natural-text prompts.

    uv run python scripts/check_prefill.py [--bin build/qwen_inference] [--lens 512 1900] [--max-new 64]

The prompt is the first N tokens of ../02-l2-persist-megakernel/README.md (real text, code and tables).
For every prefill mode (GEMM mode x prefill attention QWEN_PF_ATT: 1 = 03 SIMT fp32 register tile,
2 = 04 tensor cores bf16, 3 = 04 tensor cores bf16 hi+lo): first-step logits vs HF fp32 (max |diff|, top-1, top-5 overlap), and the number
of leading greedy tokens equal to HF fp32 and to the `mega` mode (= 02's token-by-token prefill).
A divergence is printed with the HF fp32 top-2 logit gap at that step (near-tie = rounding, not a bug).
"""

import argparse
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"
HERE = Path(__file__).resolve().parent.parent
MODES = [  # (label, --prefill, QWEN_PF_ATT)
    ("mega", "mega", 3),
    ("mma+att03", "mma", 1),
    ("mma+tc_hilo", "mma", 3),
    ("mma+tc_bf16", "mma", 2),
    ("mma1+att03", "mma1", 1),
    ("mma1+tc_hilo", "mma1", 3),
    ("mma1+tc_bf16", "mma1", 2),
]


def run_bin(path, ids, max_new, mode, att, logits_path):
    r = subprocess.run([path, "--prefill", mode, "--max-new", str(max_new), "--ignore-eos",
                        "--dump-logits", logits_path, *map(str, ids)], capture_output=True, text=True,
                       env={**os.environ, "QWEN_PF_ATT": str(att)})
    if r.returncode != 0:
        raise SystemExit(f"{path} --prefill {mode} failed:\n{r.stderr}")
    toks = [int(x) for x in re.search(r"generated:(.*)", r.stdout).group(1).split()]
    return toks, np.fromfile(logits_path, dtype=np.float32)


def lead(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=str(HERE / "build/qwen_inference"))
    ap.add_argument("--lens", type=int, nargs="+", default=[512, 1900])
    ap.add_argument("--max-new", type=int, default=64)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL)
    m32 = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).cuda().eval()
    text = (HERE.parent / "02-l2-persist-megakernel/README.md").read_text()
    all_ids = tok(text)["input_ids"]
    tmp = tempfile.mkdtemp()
    for n in args.lens:
        ids = all_ids[:n]
        inp = torch.tensor([ids], device="cuda")
        with torch.no_grad():
            ref_logits = m32(inp).logits[0, -1].float().cpu().numpy()
            gen = m32.generate(inp, max_new_tokens=args.max_new, do_sample=False, temperature=None,
                               top_p=None, top_k=None, min_new_tokens=args.max_new)[0, n:].tolist()
        ref_top5 = set(np.argsort(-ref_logits)[:5])
        print(f"\nprompt: first {n} tokens of 02/README.md; HF fp32 next token {gen[0]}")
        print(f"  {'mode':12s} {'max|dlogit|':>11s} {'top1':>5s} {'top5':>5s} {'=HF fp32':>9s} {'=mega':>6s}")
        mega = None
        for mode, pf, att in MODES:
            toks, lg = run_bin(args.bin, ids, args.max_new, pf, att, os.path.join(tmp, f"{mode}.bin"))
            if mode == "mega":
                mega = toks
            n32 = lead(toks, gen)
            line = (f"  {mode:12s} {np.abs(lg - ref_logits).max():11.4f} {str(lg.argmax() == ref_logits.argmax()):>5s}"
                    f" {len(ref_top5 & set(np.argsort(-lg)[:5])):5d} {n32:5d}/{len(gen)} {lead(toks, mega):3d}/{len(toks)}")
            if n32 < min(len(toks), len(gen)):
                with torch.no_grad():
                    l = m32(torch.tensor([ids + gen[:n32]], device="cuda")).logits[0, -1]
                top = l.topk(2)
                line += f"  (diverges from HF at {n32}: fp32 top-2 gap {float(top.values[0] - top.values[1]):.4f})"
            print(line)


if __name__ == "__main__":
    main()
