"""Per-decode-step GPU time breakdown from an nsys profile of the CUDA binaries.

    nsys profile -t cuda --cuda-graph-trace=node -o /tmp/opt \
        ./build/optimized_qwen_inference --max-new 1024 --ignore-eos 9707 11 847 829 374
    nsys export -t sqlite -o /tmp/opt.sqlite /tmp/opt.nsys-rep
    python scripts/profile_breakdown.py /tmp/opt.sqlite --steps 1023

Use QWEN_NO_PDL=1 for the optimized binary: with PDL, kernels overlap, so per-kernel durations
include time spent waiting in griddepcontrol.wait, and only wall time stays meaningful.
Only the last --steps steps (the decode phase) are counted. A step boundary is an embed_kernel launch.
"""

import argparse
import sqlite3


def category(name: str, demangled: str, grid_x: int) -> str:
    if name in ("attention_kernel", "attn_split_kernel", "attn_combine_kernel", "qk_norm_rope_kernel"):
        return "attention"
    if name == "argmax_kernel" or "(int)3>" in demangled or (name == "gemv_kernel" and grid_x > 2000):
        return "lm_head"  # basic: big-grid gemv + argmax;  optimized: gemv<..., kArgmax>
    if name in ("gemv_kernel", "rmsnorm_kernel", "silu_mul_kernel"):
        return "gemv"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sqlite")
    ap.add_argument("--steps", type=int, required=True, help="number of decode steps (max_new - 1)")
    args = ap.parse_args()

    db = sqlite3.connect(args.sqlite)
    rows = db.execute(
        "select s.value, d.value, k.start, k.end, k.gridX from CUPTI_ACTIVITY_KIND_KERNEL k "
        "join StringIds s on s.id = k.shortName join StringIds d on d.id = k.demangledName "
        "order by k.start"
    ).fetchall()
    steps = [i for i, r in enumerate(rows) if r[0] == "embed_kernel"]
    seg = rows[steps[-args.steps]:]
    n = args.steps

    per_cat: dict[str, int] = {}
    for name, dem, s, e, gx in seg:
        c = category(name, dem, gx)
        per_cat[c] = per_cat.get(c, 0) + (e - s)

    busy, cs, ce = 0, seg[0][2], seg[0][3]  # union of kernel intervals
    for _, _, s, e, _ in seg[1:]:
        if s > ce:
            busy, cs, ce = busy + ce - cs, s, e
        else:
            ce = max(ce, e)
    busy += ce - cs
    wall = seg[-1][3] - seg[0][2]

    print(f"kernels/step : {len(seg) / n:.1f}")
    for c in ("gemv", "attention", "lm_head", "other"):
        print(f"{c:13s}: {per_cat.get(c, 0) / n / 1e3:8.1f} us/step")
    print(f"{'GPU idle':13s}: {(wall - busy) / n / 1e3:8.1f} us/step")
    print(f"{'wall':13s}: {wall / n / 1e3:8.1f} us/step  ({n / wall * 1e9:.0f} tok/s)")


if __name__ == "__main__":
    main()
