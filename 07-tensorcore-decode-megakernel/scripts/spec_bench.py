"""Decode speed of speculative decoding (prompt lookup) on prompts of different character.

    uv run python scripts/spec_bench.py [--max-new 512] [--runs 3] [--variants base,k1,k2] [--out docs/spec_bench.md]

For every prompt (chat template, thinking off, greedy, stop at EOS) each variant runs `--runs` times
(median tok/s). The generated tokens of all variants must be identical -- speculation must not change
the greedy output -- and the script fails if they are not.

Columns that explain where a speedup comes from:
  copy%  : output tokens whose 4-gram (ending at the token) occurs in the prompt
  self%  : output tokens whose 4-gram occurred earlier in the output (but not in the prompt)
  loop   : trailing output tokens inside a repeating cycle (period <= 64, >= 3 repeats): greedy
           decoding of a small model can fall into a loop, which makes drafting trivially easy
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from prompts import PROMPTS  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
BIN = HERE / "build" / "qwen_inference"

VARIANTS = {
    "k7n8": {"QWEN_SPEC_K": "7", "QWEN_SPEC_POLICY": "2", "QWEN_SPEC_NMAX": "8", "QWEN_SPEC_NBIG": "4"},
    "k15n8": {"QWEN_SPEC_K": "15", "QWEN_SPEC_POLICY": "2", "QWEN_SPEC_NMAX": "8", "QWEN_SPEC_NBIG": "4"},
    "k7a": {"QWEN_SPEC_K": "7", "QWEN_SPEC_POLICY": "1", "QWEN_SPEC_NMAX": "8"},
    "base": {"QWEN_SPEC_K": "0"},
    "k1": {"QWEN_SPEC_K": "1"},
    "k2fixed": {"QWEN_SPEC_K": "2", "QWEN_SPEC_POLICY": "0"},
    "k2": {"QWEN_SPEC_K": "2"},                       # default: min(k, n) drafts
    "k2n2": {"QWEN_SPEC_K": "2", "QWEN_SPEC_NMIN": "2"},
    "k2n3": {"QWEN_SPEC_K": "2", "QWEN_SPEC_NMIN": "3"},
    # 06: up to k drafts on a >= 4-token n-gram match, min(2, n) otherwise
    "k3p2": {"QWEN_SPEC_K": "3", "QWEN_SPEC_POLICY": "2", "QWEN_SPEC_NMAX": "4"},
    "k4p2": {"QWEN_SPEC_K": "4", "QWEN_SPEC_POLICY": "2", "QWEN_SPEC_NMAX": "4"},
    "k5p2": {"QWEN_SPEC_K": "5", "QWEN_SPEC_POLICY": "2", "QWEN_SPEC_NMAX": "4"},
    "k5n8": {"QWEN_SPEC_K": "5", "QWEN_SPEC_POLICY": "2", "QWEN_SPEC_NMAX": "8", "QWEN_SPEC_NBIG": "8"},
    "k5n6": {"QWEN_SPEC_K": "5", "QWEN_SPEC_POLICY": "2", "QWEN_SPEC_NMAX": "8", "QWEN_SPEC_NBIG": "6"},
}


def run(ids, env_extra, max_new, binary):
    env = dict(os.environ, **env_extra)
    r = subprocess.run([str(binary), "--max-new", str(max_new)], input=" ".join(map(str, ids)),
                       capture_output=True, text=True, env=env)
    if r.returncode != 0:
        sys.exit(f"binary failed: {r.stderr[-2000:]}")
    out = [int(x) for x in re.search(r"generated:(.*)", r.stdout).group(1).split()]
    m = re.search(r"decode   : (\d+) tokens in ([\d.]+) ms \(([\d.]+) tok/s\)", r.stderr)
    s = re.search(r"spec     : k=(\d+)\s+(\d+) steps, ([\d.]+) tokens/step, drafted (\d+), accepted (\d+)", r.stderr)
    return out, float(m.group(3)) if m else 0.0, (s.groups() if s else None)


def ngram_stats(prompt, out, n=4):
    pset = {tuple(prompt[i:i + n]) for i in range(len(prompt) - n + 1)}
    seq = prompt + out
    seen, copy, selfr = set(), 0, 0
    for i in range(len(out)):
        j = len(prompt) + i
        if j - n + 1 < len(prompt):
            continue
        g = tuple(seq[j - n + 1:j + 1])
        if g in pset:
            copy += 1
        elif g in seen:
            selfr += 1
        seen.add(g)
    return 100.0 * copy / max(1, len(out)), 100.0 * selfr / max(1, len(out))


def loop_tail(out):
    best = 0
    for p in range(1, 65):
        k = 0
        while k + p < len(out) and out[len(out) - 1 - k] == out[len(out) - 1 - k - p]:
            k += 1
        if k + p >= 3 * p:  # at least 3 periods
            best = max(best, k + p)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--variants", default="base,k1,k2fixed,k2")
    ap.add_argument("--bin", default=str(BIN))
    ap.add_argument("--out", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    variants = args.variants.split(",")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")

    rows, data = [], []
    for name, kind, msg in PROMPTS:
        text = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        ids = tok(text)["input_ids"]
        res = {}
        ref = None
        for v in variants:
            speeds, stats = [], None
            for _ in range(args.runs):
                out, tps, st = run(ids, VARIANTS[v], args.max_new, args.bin)
                speeds.append(tps)
                stats = st
                if ref is None:
                    ref = out
                elif out != ref:
                    n = next((i for i, (a, b) in enumerate(zip(out, ref)) if a != b), min(len(out), len(ref)))
                    sys.exit(f"{name}/{v}: output differs from the first variant at token {n}")
            res[v] = (statistics.median(speeds), stats)
        copy, selfr = ngram_stats(ids, ref)
        loop = loop_tail(ref)
        base = res[variants[0]][0]
        cells = []
        for v in variants:
            tps, st = res[v]
            if v == variants[0]:
                cells.append(f"{tps:.0f}")
            else:
                tpsx = f"{tps:.0f} ({tps / base:.2f}x)"
                if st:
                    k, steps, tpstep, dr, ac = st
                    tpsx += f", {float(tpstep):.2f} tok/step, acc {100 * int(ac) / max(1, int(dr)):.0f}%"
                cells.append(tpsx)
        rows.append(f"| {name} | {kind} | {len(ids)} | {len(ref)} | {copy:.0f} | {selfr:.0f} | {loop} | " + " | ".join(cells) + " |")
        data.append({"name": name, "kind": kind, "prompt": len(ids), "out": len(ref), "copy": copy,
                     "self": selfr, "loop": loop,
                     "res": {v: {"tps": res[v][0], "stats": res[v][1]} for v in variants},
                     "text": tok.decode(ref)})
        print(rows[-1], flush=True)

    head = ("| prompt | kind | prompt tok | out tok | copy% | self% | loop | " + " | ".join(variants) + " |\n"
            "|---|---|---|---|---|---|---|" + "---|" * len(variants))
    table = head + "\n" + "\n".join(rows)
    print("\n" + table)
    if args.out:
        Path(args.out).write_text(table + "\n")
    if args.json:
        Path(args.json).write_text(json.dumps(data, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
