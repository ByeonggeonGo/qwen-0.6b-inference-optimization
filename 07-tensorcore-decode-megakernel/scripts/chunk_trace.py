"""07 chunk timeline of layer 10 (QWEN_TRACE=<step>), us relative to the layer's first QKV-in, median over SMs:
consumer warp 0 sees each weight chunk ready / the stage's first activation slot / its loop end, and the
producer's issue (and observed landing) time of each chunk.
    uv run python scripts/chunk_trace.py mega_trace.bin"""
import sys
import numpy as np
L = 10
t = np.fromfile(sys.argv[1], dtype=np.uint64).astype(np.int64).reshape(-1, 1024)
t = t[t[:, 0] > 0]
t0 = t[:, L * 10].min()
rel = lambda c: (t[:, c] - t0) / 1e3
med = lambda c: np.median(rel(c)) if t[:, c].min() > 0 else float("nan")
# (name, consumer stamp offset, chunks, producer index offset, stage-in event)
stages = [("QKV", 0, 8, 0, 0), ("O", 16, 4, 8, 4), ("GU", 20, 16, 12, 6), ("down", 36, 6, 28, 8)]
for k, (name, c0, n, p0, ev) in enumerate(stages):
    print(f"{name}: stage in {med(L*10+ev):6.2f}  first B {med(342 + k):6.2f}  loop end {med(346 + k):6.2f}")
    print("   A ready :", " ".join(f"{med(300 + c0 + i):5.1f}" for i in range(n)))
    print("   issued  :", " ".join(f"{med(400 + p0 + i):5.1f}" for i in range(n)))
    print("   landed  :", " ".join(f"{med(456 + p0 + i):5.1f}" for i in range(n)))
print("loader (stage start / slot 0 landed / slot 0 valid):")
for k, (name, *_ ) in enumerate(stages):
    print(f"   {name:5s}: " + "  ".join(f"{med(760 + 3 * k + e):6.2f}" for e in range(3)))
print("toucher: after-QKV touch start/end, after-GU touch start/end, on_time A/B fraction:",
      " ".join(f"{med(780 + e):6.2f}" for e in range(4)), f"{np.mean(t[:, 784] > 0):.2f} {np.mean(t[:, 785] > 0):.2f}")
