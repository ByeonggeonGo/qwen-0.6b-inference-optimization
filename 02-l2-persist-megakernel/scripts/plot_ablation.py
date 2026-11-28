"""Render docs/step_ablation.png: per-decode-step time, 01 optimized vs megakernel variants.

Step time = 1e6 / decode tok/s from scripts/ablation.sh (median of 3); the lm_head part is from
the QWEN_TRACE timeline (scripts/analyze_trace.py) of each variant. RTX 5080, 5-token prompt.
    uv run python scripts/plot_ablation.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

# (decode tok/s, lm_head us per step); 01 optimized: kernels overlap (PDL), wall time only
DATA = {
    "128 new tokens": {
        "01 optimized": (605.4, None),
        "megakernel": (606.5, 337.6),
        "+ in-flight cap 1": (684.1, 343.0),
        "+ L2 tail touch": (723.8, 344.1),
        "+ KV-row touch": (735.6, 342.9),
        "+ L2 pin 40 MB": (759.0, 297.8),
    },
    "1024 new tokens": {
        "01 optimized": (586.7, None),
        "megakernel": (590.2, 340.3),
        "+ in-flight cap 1": (645.9, 342.4),
        "+ L2 tail touch": (657.0, 340.8),
        "+ KV-row touch": (702.4, 344.3),
        "+ L2 pin 40 MB": (719.2, 301.6),
    },
}
# DRAM floor without L2 pinning: 1192 MB of weights (+ mean KV read for 1024 tokens) at 910 GB/s
FLOOR = {"128 new tokens": 1192 / 910 * 1e3, "1024 new tokens": (1192 + 57) / 910 * 1e3}
SEGMENTS = ["28 layers (incl. attention, step barrier)", "lm_head + argmax"]
COLORS = ["#257de0", "#00b894"]  # same validated pair as 01's chart
TEXT, TEXT2, SURFACE = "#191919", "#666666", "#ffffff"

for f in ("NanumGothic", "Noto Sans CJK KR"):
    if any(f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break

fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharex=True)
for ax, (title, d) in zip(axes, DATA.items()):
    rows = list(d)
    for y, row in enumerate(rows):
        tps, lm = d[row]
        total = 1e6 / tps
        if lm is None:
            ax.barh(y, total, color="#ffffff", hatch="////", edgecolor="#9a9a9a", height=0.55, linewidth=1)
            ax.text(total / 2, y, "199 kernels, overlapped (PDL)", va="center", ha="center",
                    fontsize=8.5, color=TEXT2, backgroundcolor=SURFACE)
        else:
            left = 0
            for val, col in zip((total - lm, lm), COLORS):
                ax.barh(y, val, left=left, color=col, height=0.55, edgecolor=SURFACE, linewidth=2)
                left += val
        ax.text(total + 30, y, f"{total / 1000:.2f} ms  ({tps:.0f} tok/s)", va="center", fontsize=9, color=TEXT)
    ax.axvline(FLOOR[title], color="#9a9a9a", linestyle="--", linewidth=1)
    ax.text(FLOOR[title] + 15, -0.62, "DRAM floor, no L2 pin", fontsize=8, color=TEXT2, va="bottom")
    ax.set_yticks(range(len(rows)), rows, fontsize=9.5, color=TEXT)
    ax.set_ylim(len(rows) - 0.5, -0.9)
    ax.set_title(title, fontsize=11, color=TEXT, loc="left")
    ax.set_xlim(0, 2400)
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
fig.legend(handles, SEGMENTS, loc="upper center", ncol=2, frameon=False, fontsize=9,
           bbox_to_anchor=(0.5, 1.02), labelcolor=TEXT)
fig.tight_layout(rect=(0, 0, 1, 0.93))
out = Path(__file__).resolve().parent.parent / "docs" / "step_ablation.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=160, facecolor=SURFACE)
print(out)
