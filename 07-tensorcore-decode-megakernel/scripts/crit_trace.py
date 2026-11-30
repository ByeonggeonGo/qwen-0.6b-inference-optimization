"""Critical-path view of one traced step (QWEN_TRACE=<step>): for every event of a layer, when the
median block and the LAST block reach it, relative to the layer's first QKV-in (us, median over
layers 1..26). Stage durations per block hide stragglers; the next stage starts after the last one.
    uv run python scripts/crit_trace.py mega_trace.bin [mega_trace_b.bin]"""
import sys
import numpy as np

NAMES = ["QKV in", "QKV done", "attn in", "attn done", "O in", "O done", "GU in", "GU done", "down in", "down done"]

def load(f):
    t = np.fromfile(f, dtype=np.uint64).astype(np.int64).reshape(-1, 1024)
    return t[t[:, 0] > 0]

def table(t):
    rows = []
    for e in range(11):
        med, mx = [], []
        for l in range(1, 27):
            ee = l * 10 + e
            c = t[:80] if e in (2, 3) else t  # attention events: attention blocks
            t0 = t[:, l * 10].min()
            med.append(np.median(c[:, ee]) - t0)
            mx.append(c[:, ee].max() - t0)
        rows.append((NAMES[e] if e < 10 else "next QKV in", np.median(med) / 1e3, np.median(mx) / 1e3))
    return rows

ts = [load(f) for f in sys.argv[1:]]
tabs = [table(t) for t in ts]
hdr = "".join(f"  {'median':>7s} {'last':>7s}" for _ in ts)
print(f"{'event':14s}{hdr}")
for i in range(11):
    print(f"{tabs[0][i][0]:14s}" + "".join(f"  {tb[i][1]:7.2f} {tb[i][2]:7.2f}" for tb in tabs))
for t in ts:
    print(f"step {(t[:, 281].max() - t[:, 0].min()) / 1e3:.1f} us, lm_head {np.median(t[:, 281] - t[:, 280]) / 1e3:.1f}")
