"""Offline estimate of tree speculation at bs=1: tokens accepted per step vs. tree size, for drafts
that need no extra weights. Question: if one decode step could verify M = B + 1 tokens at ~the
cost of one (tensor-core decode, memory-bound up to M ~ 40), how many tokens per step would a
training-free draft tree give on these prompts?

Data: the 8 benchmark prompts and their greedy outputs from our kernel (cached by policy_sim-style
runs in --cache), plus the top-K next-token candidates at every position from HF Qwen3-0.6B in fp32
(bf16 weights upcast, fp32 activations ~ our numerics), teacher-forced on prompt + output.

Draft sources at a step (only what is known before the step runs):
  PL  prompt lookup: every earlier occurrence of the context suffix (n = 1..8, longest first,
      most recent first) proposes the tokens that followed it.
  TR  token recycling: A[t] = top-K of the logits at the most recent processed position whose input
      token was t (prompt positions too if --prompt-logits: prefill runs lm_head on all of them).
The tree grows best-first by path score: PL tokens score p_pl[n] each, TR rank r scores q[r]
(both measured on the data). Verification is greedy: the step emits the longest tree path equal to
the true continuation, plus one bonus token.

    uv run python scripts/tree_sim.py [--budgets 0,2,4,8,16,32,64]
"""
import argparse
import heapq
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from prompts import PROMPTS  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
K = 8


def outputs(cache, binary, tok):
    if cache.exists():
        return json.loads(cache.read_text())
    data = {}
    for name, kind, msg in PROMPTS:
        ids = tok(tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                          add_generation_prompt=True, enable_thinking=False))["input_ids"]
        r = subprocess.run([str(binary), "--max-new", "512"], input=" ".join(map(str, ids)), capture_output=True,
                           text=True, env=dict(os.environ, QWEN_SPEC_K="0"))
        data[name] = (ids, [int(x) for x in r.stdout.split("generated:")[1].split()])
    cache.write_text(json.dumps(data))
    return data


@torch.no_grad()
def topk_all(model, seq):
    x = torch.tensor([seq], device="cuda")
    logits = model(x).logits[0].float()  # [L, V]: position j predicts token j + 1
    return logits.topk(K, dim=-1).indices.cpu().tolist()


def pl_matches(seq, L, nmax=8):
    """earlier occurrences e (< L - 1) of the suffix of seq[:L]: list of (n, e), longest n first, then most recent"""
    out = []
    for e in range(L - 2, -1, -1):
        n = 0
        while n < nmax and e - n >= 0 and seq[e - n] == seq[L - 1 - n]:
            n += 1
        if n >= 1:
            out.append((n, e))
    out.sort(key=lambda a: (-a[0], -a[1]))
    return out


def build_tree(seq, L, A, budget, p_pl, q, max_pl=4):
    """trie of <= budget draft nodes under the root (the last known token seq[L-1]).
    nodes: dict id -> (parent, token); children: dict (parent, token) -> id"""
    if budget == 0:
        return {}
    children, nodes = {}, {}
    heap, cnt = [], 0

    def push(score, parent, token, pl):  # pl = (branch tokens, index) or None
        nonlocal cnt
        heapq.heappush(heap, (-score, cnt, parent, token, pl))
        cnt += 1

    root_tok = seq[L - 1]
    seen_branch = set()
    for n, e in pl_matches(seq, L):
        br = tuple(seq[e + 1:min(L, e + 1 + 16)])
        if not br or br in seen_branch:
            continue
        seen_branch.add(br)
        push(p_pl[min(n, len(p_pl) - 1)], -1, br[0], (br, 0, n))
        if len(seen_branch) >= max_pl:
            break
    for r, t in enumerate(A.get(root_tok, [])):
        push(q[r], -1, t, None)
    while heap and len(nodes) < budget:
        negs, _, parent, token, pl = heapq.heappop(heap)
        s = -negs
        key = (parent, token)
        if key in children:
            nid = children[key]  # already there (other source): still extend along this source
        else:
            nid = len(nodes)
            nodes[nid] = (parent, token)
            children[key] = nid
            for r, t in enumerate(A.get(token, [])):
                push(s * q[r], nid, t, None)
        if pl is not None:
            br, i, n = pl
            if i + 1 < len(br):
                push(s * p_pl[min(n, len(p_pl) - 1)], nid, br[i + 1], (br, i + 1, n))
    return children


def accepted(children, truth):
    """longest prefix of truth that is a path from the root"""
    parent, a = -1, 0
    for t in truth:
        nid = children.get((parent, t))
        if nid is None:
            break
        parent, a = nid, a + 1
    return a


def simulate(seq, P, tops, budget, p_pl, q, prompt_logits):
    """steps to generate seq[P:] when each step verifies a tree of `budget` drafts"""
    A = {}
    if prompt_logits:
        for j in range(P - 1):
            A[seq[j]] = tops[j]
    pos = P  # seq[P] = first generated token (from prefill); the step's input = seq[pos]
    end = len(seq) - 1
    steps = 0
    done = P - 1  # positions whose logits are known (processed)
    while pos < end:
        L = pos + 1
        tree = build_tree(seq, L, A, budget, p_pl, q)
        a = accepted(tree, seq[L:L + 64])
        a = min(a, end - pos)
        steps += 1
        # the step processed positions pos..pos+a (accepted path): their logits are now known
        for j in range(max(done + 1, 0), pos + a + 1):
            if j <= end:
                A[seq[j]] = tops[j]
        done = pos + a
        pos += a + 1
    return steps


def calibrate(data, tops_all):
    """P(next token == A[t][r]) and P(PL token correct | n), measured over all generated positions"""
    rank_hit = [0] * K
    n_tr = 0
    pl_hit, pl_n = [0] * 9, [0] * 9
    for name, (ids, out) in data.items():
        seq = ids + out
        tops = tops_all[name]
        A = {}
        for j in range(len(ids) - 1):
            A[seq[j]] = tops[j]
        for pos in range(len(ids), len(seq) - 1):
            nxt = seq[pos + 1]
            cand = A.get(seq[pos])
            if cand:
                n_tr += 1
                if nxt in cand:
                    rank_hit[cand.index(nxt)] += 1
            m = pl_matches(seq, pos + 1)
            if m:
                n, e = m[0]
                if e + 1 <= pos:
                    pl_n[n] += 1
                    pl_hit[n] += seq[e + 1] == nxt
            A[seq[pos]] = tops[pos]
    q = [max(h / max(1, n_tr), 1e-3) for h in rank_hit]
    p_pl = [0.0] + [pl_hit[n] / pl_n[n] if pl_n[n] >= 10 else 0.5 for n in range(1, 9)]
    return q, p_pl, pl_n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", default="0,1,2,4,8,16,32,64")
    ap.add_argument("--cache", default="/tmp/sim06/out.json")
    ap.add_argument("--bin", default=str(HERE / "build" / "qwen_inference"))
    args = ap.parse_args()
    budgets = [int(b) for b in args.budgets.split(",")]
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    data = outputs(Path(args.cache), args.bin, tok)
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", torch_dtype=torch.bfloat16).float().cuda().eval()

    tops_all, agree, total = {}, 0, 0
    for name, (ids, out) in data.items():
        seq = ids + out
        tops = topk_all(model, seq)
        tops_all[name] = tops
        for j in range(len(ids) - 1, len(seq) - 1):
            total += 1
            agree += tops[j][0] == seq[j + 1]
    print(f"HF fp32 top-1 == our greedy token on {100 * agree / total:.2f}% of generated positions")

    q, p_pl, pl_n = calibrate(data, tops_all)
    print("TR  P(hit at rank r):", " ".join(f"{x:.3f}" for x in q), f" (any rank: {sum(q):.3f})")
    print("PL  P(next correct | n):", " ".join(f"n{n}={p_pl[n]:.2f}({pl_n[n]})" for n in range(1, 9)))

    for prompt_logits in (False, True):
        print(f"\ntokens per step (prompt logits for TR: {'yes' if prompt_logits else 'no'}), drafts B -> M = B + 1")
        print(f"{'prompt':13s}" + "".join(f"{'B=' + str(b):>8s}" for b in budgets))
        for name, (ids, out) in data.items():
            seq = ids + out
            row = []
            for b in budgets:
                steps = simulate(seq, len(ids), tops_all[name], b, p_pl, q, prompt_logits)
                row.append((len(out) - 1) / steps)
            print(f"{name:13s}" + "".join(f"{x:8.2f}" for x in row))


if __name__ == "__main__":
    main()
