"""Per-stage timeline of one traced step (QWEN_TRACE=<step>), median over blocks, in us.
    uv run python scripts/stage_trace.py mega_trace.bin"""
import sys
import numpy as np

t = np.fromfile(sys.argv[1], dtype=np.uint64).astype(np.int64)
t = t.reshape(-1, 512)
def med(a, b, ls=range(1, 28)):
    return np.median([np.median((t[:, l * 10 + b] - t[:, l * 10 + a])) for l in ls]) / 1e3
att_blocks = t[:80]
rows = [
    ("QKV in -> done", med(0, 1)),
    ("QKV done -> attn in", med(1, 2)),
    ("attn in -> done (80 attn blocks)", np.median([np.median(att_blocks[:, l * 10 + 3] - att_blocks[:, l * 10 + 2]) for l in range(1, 28)]) / 1e3),
    ("attn in -> O in", med(2, 4)),
    ("O in -> done", med(4, 5)),
    ("O done -> GU in", med(5, 6)),
    ("GU in -> done", med(6, 7)),
    ("GU done -> down in", med(7, 8)),
    ("down in -> done", med(8, 9)),
    ("down done -> next QKV in", np.median([np.median(t[:, (l + 1) * 10] - t[:, l * 10 + 9]) for l in range(1, 27)]) / 1e3),
]
period = np.median([np.median(t[:, (l + 1) * 10] - t[:, l * 10]) for l in range(1, 27)]) / 1e3
for k, v in rows:
    print(f"  {k:34s} {v:7.2f}")
print(f"  {'layer period':34s} {period:7.2f}")
print(f"  {'lm_head (LM in -> done)':34s} {np.median(t[:, 281] - t[:, 280]) / 1e3:7.2f}")
print(f"  {'step (first L0 in -> last LM done)':34s} {(t[:, 281].max() - t[:, 0].min()) / 1e3:7.1f}")
