"""Per-stage timeline of one decode step of the megakernel (QWEN_TRACE=<pos> -> mega_trace.bin).

    QWEN_TRACE=69 ./build/megakernel_qwen_inference --max-new 128 --ignore-eos 9707 11 847 829 374
    uv run python scripts/analyze_trace.py mega_trace.bin

Events per block (thread 32, globaltimer): for each layer, "in" = the stage's inputs are staged in
smem (all dependencies resolved), "done" = that warp finished its rows. Printed per stage, averaged
over layers 1..27, relative to the layer's first "QKV in": min / median / max over the blocks.
The layer period is the critical-path time per layer; DRAM time per layer is ~33 us at 910 GB/s.
"""

import sys

import numpy as np

N = 512
EVENTS = ["QKV in", "QKV done", "attn in", "attn done", "o_proj in", "o_proj done",
          "gate/up in", "gate/up done", "down in", "down done"]


def main():
    raw = np.fromfile(sys.argv[1], dtype=np.uint64).astype(np.int64)
    G = raw.size // N
    t = raw[: G * N].reshape(G, N)
    rel = (t - t[:, 0].min()) / 1e3  # us

    acc = np.zeros((len(EVENTS), 3))
    for l in range(1, 28):
        ref = rel[:, l * 10].min()
        for i in range(len(EVENTS)):
            v = rel[:, l * 10 + i] - ref
            if EVENTS[i].startswith("attn"):
                v = v[:80]  # only 80 blocks run attention
            acc[i] += (v.min(), np.median(v), v.max())
    acc /= 27
    print(f"{G} blocks; per stage (us, mean over layers 1..27, relative to layer start):")
    print(f"  {'event':14s} {'min':>7s} {'median':>7s} {'max':>7s}")
    for name, (a, b, c) in zip(EVENTS, acc):
        print(f"  {name:14s} {a:7.2f} {b:7.2f} {c:7.2f}")
    period = np.mean([rel[:, (l + 1) * 10].max() - rel[:, l * 10].max() for l in range(27)])
    lm = rel[:, 281].max() - rel[:, 280].max()
    print(f"layer period : {period:6.2f} us  (x28 = {period * 28:.0f} us)")
    print(f"lm_head      : {lm:6.1f} us")
    print(f"step         : {rel[:, 281].max():6.0f} us  (layer 0 QKV in -> lm_head done)")


if __name__ == "__main__":
    main()
