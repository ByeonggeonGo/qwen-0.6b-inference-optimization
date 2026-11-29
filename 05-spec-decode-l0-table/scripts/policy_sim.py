"""Offline simulation of drafting policies. Greedy output does not depend on the policy, so for a
fixed (prompt, output) the steps a policy takes -- and with a per-M step cost model, its time -- can
be computed exactly without the GPU. Drafting rule = the kernel's spec_draft (longest suffix n-gram,
most recent occurrence).
    uv run python scripts/policy_sim.py"""
import os, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from prompts import PROMPTS
from transformers import AutoTokenizer

COST = {1: 1.0, 2: 1.115, 3: 1.35}   # measured step time / M=1 step time (05, 1024-token run)
BIN = Path(__file__).resolve().parent.parent / "build" / "qwen_inference"

def draft(seq, L, nmin, nmax):
    best = None
    for e in range(L - 2, -1, -1):          # most recent first
        n = 0
        while n < nmax and e - n >= 0 and seq[e - n] == seq[L - 1 - n]: n += 1
        if n >= nmin and (best is None or n > best[0]): best = (n, e)
        if best and best[0] == nmax: break
    return best

def simulate(seq, P, policy):
    pos, steps, t, ema = P - 1, 0, 0.0, 1.0   # pos: last known token's position (prefill gives seq[P])
    pos = P                                  # first decode step input = seq[P]
    end = len(seq) - 1
    while pos < end:
        m = 1
        hit = draft(seq, pos + 1, 1, 4)
        d = policy(hit, ema) if hit else 0
        d = min(d, pos + 1 - 1 - hit[1]) if hit else 0
        acc = 0
        if d:
            e = hit[1]
            while acc < d and pos + 1 + acc <= end and seq[e + 1 + acc] == seq[pos + 1 + acc]: acc += 1
            if hit[0] == 1: ema = 0.8 * ema + 0.2 * (acc > 0)
        m = 1 + d
        t += COST[m]; steps += 1
        pos += acc + 1
    return steps, t

POLICIES = {
    "k1":            lambda h, ema: 1,
    "k2":            lambda h, ema: 2,
    "k2 nmin2":      lambda h, ema: 2 if h[0] >= 2 else 0,
    "d=min(2,n)":    lambda h, ema: min(2, h[0]),
    "n1->1, n>=3->2, n2->1": lambda h, ema: 2 if h[0] >= 3 else 1,
    "min(2,n)+ema":  lambda h, ema: min(2, h[0]) if h[0] >= 2 else (1 if ema > 0.2 else 0),
}

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
print(f"{'prompt':13s} " + " ".join(f"{k:>22s}" for k in POLICIES))
for name, kind, msg in PROMPTS:
    ids = tok(tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True, enable_thinking=False))["input_ids"]
    r = subprocess.run([str(BIN), "--max-new", "512"], input=" ".join(map(str, ids)), capture_output=True, text=True, env=dict(os.environ, QWEN_SPEC_K="0"))
    out = [int(x) for x in r.stdout.split("generated:")[1].split()]
    seq = ids + out
    base = len(out) - 1
    cells = []
    for pname, pol in POLICIES.items():
        steps, t = simulate(seq, len(ids), pol)
        cells.append(f"{base / t:5.2f}x ({base / steps:4.2f} t/s)")
    print(f"{name:13s} " + " ".join(f"{c:>22s}" for c in cells))
