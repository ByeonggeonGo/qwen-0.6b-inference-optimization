"""Render docs/prefill.png: prefill time vs prompt length per mode, and the GPU breakdown at P=2048.

Numbers are from scripts/prefill_bench.sh (docs/prefill_bench.md), RTX 5080.
    uv run python scripts/plot_prefill.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

LENS = [16, 64, 256, 1024, 2048]
MS = {  # prefill ms, median of 3
    "mega (02: token by token)": [16.4, 64.8, 259.3, 1087.3, 2337.8],
    "naive (batched, no tiling)": [40.1, 144.8, 520.3, 2025.7, 4058.0],
    "simt (smem + register tiles)": [4.1, 4.4, 13.3, 52.4, 110.6],
    "mma (tensor core, hi+lo)": [3.1, 3.5, 9.6, 38.4, 85.5],
    "mma1 (tensor core, hi only)": [2.4, 2.6, 5.9, 24.4, 59.0],
}
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # validated, fixed order
# GPU ms at P=2048 (QWEN_PF_PROFILE=1)
BREAK = {
    "simt": {"GEMM": 76.75, "attention": 30.27, "other": 0.67 + 3.12 + 0.37},
    "mma": {"GEMM": 50.95, "attention": 30.13, "other": 1.66 + 3.09 + 0.36},
    "mma1": {"GEMM": 24.80, "attention": 30.11, "other": 1.36 + 3.04 + 0.36},
    "mma, row-at-a-time\nattention": {"GEMM": 51.01, "attention": 63.89, "other": 1.65 + 3.09 + 0.36},
}
SEG_COLORS = ["#257de0", "#00b894", "#f2a600"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
FLOOR_MS = 1192 / 910  # all weights once from DRAM

for f in ("NanumGothic", "Noto Sans CJK KR"):
    if any(f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
plt.rcParams.update({"axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "text.color": TEXT})

fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})

# left: time vs P (log-log)
for (name, ys), c in zip(MS.items(), COLORS):
    ax.plot(LENS, ys, color=c, lw=2, marker="o", ms=6, mec="white", mew=1.5, label=name)
    ax.annotate(f"{ys[-1]:.0f} ms", (LENS[-1], ys[-1]), xytext=(8, 0), textcoords="offset points",
                va="center", fontsize=9, color=TEXT)
ax.axhline(FLOOR_MS, color=TEXT2, lw=1, ls=(0, (4, 3)))
ax.annotate("DRAM floor: weights read once (1.3 ms)", (16, FLOOR_MS), xytext=(0, -12),
            textcoords="offset points", fontsize=8.5, color=TEXT2)
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xticks(LENS, [str(x) for x in LENS])
ax.set_xlim(12, 4200)
ax.set_ylim(0.8, 8000)
ax.set_xlabel("prompt tokens")
ax.set_ylabel("prefill time (ms, log)")
ax.grid(True, which="major", color=GRID, lw=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.set_title("Prefill time vs prompt length", loc="left", fontsize=12, color=TEXT)

# right: breakdown at P=2048 (stacked horizontal bars, 2px surface gaps)
names = list(BREAK)
for i, n in enumerate(names):
    left = 0.0
    for (seg, v), c in zip(BREAK[n].items(), SEG_COLORS):
        bx.barh(i, v, left=left, height=0.55, color=c, edgecolor="white", linewidth=2,
                label=seg if i == 0 else None)
        if v > 8:
            bx.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=9, color="white")
        left += v
    bx.text(left + 2, i, f"{left:.0f} ms", va="center", fontsize=9, color=TEXT)
bx.set_yticks(range(len(names)), names)
bx.set_ylim(len(names) - 0.5, -1.1)  # inverted, with room for the legend on top
bx.set_xlim(0, 135)
bx.set_xlabel("GPU time at P = 2048 (ms)")
bx.grid(True, axis="x", color=GRID, lw=0.8)
bx.set_axisbelow(True)
for s in ("top", "right", "left"):
    bx.spines[s].set_visible(False)
bx.tick_params(axis="y", length=0)
bx.legend(frameon=False, fontsize=9, loc="upper right", ncol=3)
bx.set_title("Where the batched prefill time goes (P = 2048)", loc="left", fontsize=12, color=TEXT)

fig.tight_layout()
out = Path(__file__).resolve().parent.parent / "docs/prefill.png"
fig.savefig(out, dpi=150, facecolor="white")
print(out)
