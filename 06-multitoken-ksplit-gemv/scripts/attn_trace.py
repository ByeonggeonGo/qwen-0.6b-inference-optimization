"""Attention sub-stages of one traced step (06 stamps 300 + 4l + {0 q staged, 1 KV walk done,
2 warp merges done}), attention blocks only, us relative to the layer's first attn-in; median over
layers 1..26 of (median block, last block).  uv run python scripts/attn_trace.py a.bin [b.bin ...]"""
import sys
import numpy as np
ev = [("attn in", lambda l: l * 10 + 2), ("q staged", lambda l: 300 + 4 * l), ("KV walk done", lambda l: 301 + 4 * l),
      ("warp merges done", lambda l: 302 + 4 * l), ("attn done (split 0: + merge)", lambda l: l * 10 + 3)]
ts = [np.fromfile(f, dtype=np.uint64).astype(np.int64).reshape(-1, 512)[:80] for f in sys.argv[1:]]
for name, f in ev:
    cells = []
    for t in ts:
        md = [np.median(t[:, f(l)] - t[:, l * 10 + 2].min()) for l in range(1, 27)]
        mx = [t[:, f(l)].max() - t[:, l * 10 + 2].min() for l in range(1, 27)]
        cells.append(f"{np.median(md) / 1e3:7.2f} {np.median(mx) / 1e3:7.2f}")
    print(f"{name:30s}  " + "  ".join(cells))
