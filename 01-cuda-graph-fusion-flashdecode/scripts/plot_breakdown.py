"""Render docs/step_breakdown.png: per-decode-step time, baseline vs optimized.

Numbers are from scripts/profile_breakdown.py (nsys, RTX 5080, 5-token prompt, --ignore-eos).
    uv run python scripts/plot_breakdown.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

# us per decode step: gemv (28 layers incl. norm/SiLU), attention (incl. qk-norm/RoPE),
# lm_head (+argmax), GPU idle.  "PDL" row: kernels overlap, so only wall time is meaningful.
DATA = {
    "128 new tokens": {
        "baseline": (1356, 299, 388, 94),
        "optimized, PDL off": (1252, 147, 346, 38),
        "optimized": 1649,
    },
    "1024 new tokens": {
        "baseline": (1358, 1625, 388, 93),
        "optimized, PDL off": (1255, 219, 346, 38),
        "optimized": 1700,
    },
}
SEGMENTS = ["GEMV (28 layers)", "Attention", "lm_head + argmax", "GPU idle"]
COLORS = ["#257de0", "#f47230", "#00b894", "#c8c8c8"]  # validated: scripts in dataviz skill
TEXT, TEXT2, SURFACE = "#191919", "#666666", "#ffffff"

for f in ("NanumGothic", "Noto Sans CJK KR"):
    if any(f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break

fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), sharex=True)
rows = ["baseline", "optimized, PDL off", "optimized"]
for ax, (title, d) in zip(axes, DATA.items()):
    for y, row in enumerate(rows):
        v = d[row]
        if isinstance(v, tuple):
            left = 0
            for val, col in zip(v, COLORS):
                ax.barh(y, val, left=left, color=col, height=0.55, edgecolor=SURFACE, linewidth=2)
                left += val
            total = sum(v)
        else:
            ax.barh(y, v, color="#ffffff", hatch="////", edgecolor="#9a9a9a", height=0.55, linewidth=1)
            ax.text(v / 2, y, "all kernels overlapped (PDL)", va="center", ha="center",
                    fontsize=8.5, color=TEXT2, backgroundcolor=SURFACE)
            total = v
        ax.text(total + 40, y, f"{total / 1000:.2f} ms  ({1e6 / total:.0f} tok/s)",
                va="center", fontsize=9, color=TEXT)
    ax.set_yticks(range(len(rows)), rows, fontsize=9.5, color=TEXT)
    ax.invert_yaxis()
    ax.set_title(title, fontsize=11, color=TEXT, loc="left")
    ax.set_xlim(0, 4700)
    ax.set_xlabel("time per decode step (μs)", fontsize=9, color=TEXT2)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(axis="x", colors=TEXT2, labelsize=8.5)
    ax.tick_params(axis="y", length=0)
axes[1].tick_params(labelleft=False)

handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS]
fig.legend(handles, SEGMENTS, loc="upper center", ncol=4, frameon=False, fontsize=9,
           bbox_to_anchor=(0.5, 1.02), labelcolor=TEXT)
fig.tight_layout(rect=(0, 0, 1, 0.92))
out = Path(__file__).resolve().parent.parent / "docs" / "step_breakdown.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=160, facecolor=SURFACE)
print(out)
