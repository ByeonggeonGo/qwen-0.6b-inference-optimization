"""Decode speedup per prompt (docs/spec_bench.json -> docs/spec_speedup.png).
    uv run python scripts/plot_spec.py"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent.parent
data = json.loads((HERE / "docs" / "spec_bench.json").read_text())
series = [("k1", "1 draft token", "#257de0"), ("k2fixed", "2 draft tokens", "#f47230"),
          ("k2", "min(2, n-gram length)  (default)", "#00b894"),
          ("k5n8", "5 drafts on an 8-token match, else min(2, n)  (M <= 6)", "#8e5bd6")]
TXT, TXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
fig, ax = plt.subplots(figsize=(9.6, 6.4), dpi=150)
n = len(data)
h = 0.2
for i, (key, label, col) in enumerate(series):
    ys = [r + (i - 1.5) * h for r in range(n)]
    vals = [d["res"][key]["tps"] / d["res"]["base"]["tps"] for d in data]
    ax.barh(ys, [v - 1 for v in vals], left=1, height=h - 0.03, color=col, label=label, zorder=2)
    for y, v in zip(ys, vals):
        ax.text(max(v, 1) + 0.01, y, f"{v:.2f}x", va="center", fontsize=7, color=TXT2)
ax.axvline(1, color=TXT2, lw=1, zorder=3)
ax.set_yticks(range(n))
ax.set_yticklabels([f"{d['name']}  ({d['copy']:.0f}% of output copied)" for d in data], color=TXT, fontsize=9)
ax.invert_yaxis()
ax.set_xlim(0.85, 2.2)
ax.set_xlabel("decode speedup vs. no speculation (same greedy tokens)", color=TXT, fontsize=9)
ax.grid(axis="x", color=GRID, zorder=0)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.tick_params(colors=TXT2, labelsize=8, length=0)
ax.set_title("06: speculative decoding with cheaper multi-token steps (Qwen3-0.6B, bs=1, RTX 5080)",
             color=TXT, fontsize=10, loc="left")
ax.legend(loc="lower right", frameon=False, fontsize=8, labelcolor=TXT)
fig.tight_layout()
fig.savefig(HERE / "docs" / "spec_speedup.png")
