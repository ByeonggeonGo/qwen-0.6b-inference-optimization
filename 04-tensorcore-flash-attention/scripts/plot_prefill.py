"""Render docs/prefill.png: (left) prefill attention time vs prompt length, 03 / 04 / PyTorch SDPA;
(right) where the 2048-token prefill time goes, 03 vs 04.

Numbers are from bench/attn_bench.py (docs/attn_bench.md) and scripts/prefill_bench.sh
(docs/prefill_bench.md), RTX 5080.
    uv run python scripts/plot_prefill.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

LENS = [256, 512, 1024, 2048, 4096]
ATT_MS = {  # ms for 28 layers of causal attention (docs/attn_bench.md)
    "03 SIMT fp32 (register tile)": [1.09, 3.04, 9.07, 30.41, 110.42],
    "04 tensor core, bf16 hi+lo": [0.81, 1.54, 4.14, 12.09, 40.46],
    "04 tensor core, bf16": [0.50, 0.90, 2.36, 6.75, 22.44],
    "torch SDPA flash": [0.46, 0.84, 2.40, 7.04, 23.11],
    "torch SDPA cuDNN": [0.44, 0.81, 2.34, 6.71, 22.04],
}
# validated categorical palette, fixed order (validate_palette.js: all checks pass; contrast WARN ->
# every series is direct-labeled and the numbers are in the README tables)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
STYLES = ["-", "-", "-", (0, (4, 2)), (0, (4, 2))]  # dashed = PyTorch (secondary encoding)
BREAK = {  # GPU ms at P=2048 (QWEN_PF_PROFILE=1, docs/prefill_bench.md)
    "03 mma": {"GEMM": 50.95, "attention": 30.16, "other": 1.74 + 3.11 + 0.37},
    "04 mma + TC hi+lo": {"GEMM": 51.33, "attention": 12.11, "other": 1.70 + 3.11 + 0.36},
    "03 mma1": {"GEMM": 24.77, "attention": 30.12, "other": 1.35 + 3.08 + 0.36},
    "04 mma1 + TC bf16": {"GEMM": 24.73, "attention": 6.78, "other": 1.38 + 3.08 + 0.36},
}
SEG_COLORS = ["#257de0", "#00b894", "#f2a600"]
HF_MS = 35.1  # HF transformers bf16 + SDPA, end to end (docs/hf_prefill.md)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

for f in ("NanumGothic", "Noto Sans CJK KR"):
    if any(f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
plt.rcParams.update({"axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "text.color": TEXT})

fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.1, 1]})

# left: attention time vs P (log-log)
for (name, ys), c, ls in zip(ATT_MS.items(), COLORS, STYLES):
    ax.plot(LENS, ys, color=c, lw=2, ls=ls, marker="o", ms=6, mec="white", mew=1.5, label=name)
ax.annotate(f"{ATT_MS['03 SIMT fp32 (register tile)'][-1]:.0f} ms", (LENS[-1], 110.42), xytext=(8, 0),
            textcoords="offset points", va="center", fontsize=9, color=TEXT)
ax.annotate(f"{ATT_MS['04 tensor core, bf16 hi+lo'][-1]:.0f} ms", (LENS[-1], 40.46), xytext=(8, 0),
            textcoords="offset points", va="center", fontsize=9, color=TEXT)
ax.annotate("22-23 ms\n(04 bf16 ≈ flash ≈ cuDNN)", (LENS[-1], 22.5), xytext=(8, -4),
            textcoords="offset points", va="top", fontsize=9, color=TEXT)
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xticks(LENS, [str(x) for x in LENS])
ax.set_xlim(200, 9000)
ax.set_ylim(0.3, 200)
ax.set_xlabel("prompt tokens")
ax.set_ylabel("attention time, 28 layers (ms, log)")
ax.grid(True, which="major", color=GRID, lw=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.set_title("Prefill attention: 03 SIMT vs 04 tensor cores vs PyTorch", loc="left", fontsize=12, color=TEXT)

# right: breakdown at P=2048 (stacked horizontal bars, 2px surface gaps)
names = list(BREAK)
for i, n in enumerate(names):
    left = 0.0
    for (seg, v), c in zip(BREAK[n].items(), SEG_COLORS):
        bx.barh(i, v, left=left, height=0.55, color=c, edgecolor="white", linewidth=2,
                label=seg if i == 0 else None)
        if v > 6:
            bx.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=9, color="white")
        left += v
    bx.text(left + 1.5, i, f"{left:.0f} ms", va="center", fontsize=9, color=TEXT)
bx.axvline(HF_MS, color=TEXT2, lw=1, ls=(0, (4, 3)))
bx.annotate(f"HF transformers bf16 + SDPA: {HF_MS:.0f} ms", (HF_MS, len(names) - 0.55), xytext=(4, 0),
            textcoords="offset points", fontsize=8.5, color=TEXT2, va="bottom")
bx.set_yticks(range(len(names)), names)
bx.set_ylim(len(names) - 0.4, -1.1)
bx.set_xlim(0, 100)
bx.set_xlabel("GPU time at P = 2048 (ms)")
bx.grid(True, axis="x", color=GRID, lw=0.8)
bx.set_axisbelow(True)
for s in ("top", "right", "left"):
    bx.spines[s].set_visible(False)
bx.tick_params(axis="y", length=0)
bx.legend(frameon=False, fontsize=9, loc="upper right", ncol=3)
bx.set_title("Where the 2048-token prefill time goes", loc="left", fontsize=12, color=TEXT)

fig.tight_layout()
out = Path(__file__).resolve().parent.parent / "docs/prefill.png"
fig.savefig(out, dpi=150, facecolor="white")
print(out)
