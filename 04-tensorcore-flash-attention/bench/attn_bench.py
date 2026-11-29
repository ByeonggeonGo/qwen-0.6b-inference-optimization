"""Prefill attention: 03 SIMT kernels vs 04 tensor-core kernels vs PyTorch SDPA (flash / cuDNN /
memory-efficient / math), Qwen3-0.6B shapes (16 q heads, 8 kv heads, head_dim 128, causal).

    uv run python bench/attn_bench.py [--lens 256 512 1024 2048 4096] [--acc-len 1900] [--no-acc]

Speed:    each kernel is run 28 times back to back (= one prefill's 28 layers), captured into a CUDA
          Graph so Python launch overhead is excluded for every contender; median of --reps replays.
          Each kernel gets its native layout (our kernels: Q fp32 [P][2048] + head-major bf16 KV cache;
          SDPA: bf16 [1, H, P, 128]), so layout conversions are not timed.
Accuracy: real Q/K/V of all 28 layers, captured from HF transformers (fp32) on the first --acc-len
          tokens of ../02-l2-persist-megakernel/README.md. K/V are rounded to bf16 (= our KV cache).
          Reference: fp64 attention of exactly what our kernels get (fp32 Q, bf16 K/V). SDPA's fused
          backends only take bf16 inputs, so their Q is bf16 as well (inherent to the backend).
"""

import argparse
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.cpp_extension import load

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NH, NKV, D, L = 16, 8, 128, 28
SCALE = D ** -0.5

OURS = {  # label -> QWEN_PF_ATT mode
    "03 SIMT fp32, row at a time": 0,
    "03 SIMT fp32, 8-row reg tile": 1,
    "04 TC bf16 (Q,P bf16)": 2,
    "04 TC bf16 hi+lo": 3,
}
SDPA = {
    "torch SDPA flash (bf16)": SDPBackend.FLASH_ATTENTION,
    "torch SDPA cuDNN (bf16)": SDPBackend.CUDNN_ATTENTION,
    "torch SDPA mem-efficient (bf16)": SDPBackend.EFFICIENT_ATTENTION,
}


def build_ext():
    bdir = ROOT / ".torch_extensions"
    bdir.mkdir(exist_ok=True)
    return load(name="pfa_ext", sources=[str(HERE / "attn_ext.cu")], build_directory=str(bdir),
                extra_cflags=["-O3", "-std=c++20"],
                extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_120,code=sm_120"],
                verbose=False)


# ---- layouts ----
def ours_inputs(q, k, v):
    """q [NH,P,D] (unscaled), k/v [NKV,P,D] -> (Q fp32 [P, NH*D] pre-scaled, K bf16 [NKV,P,D], V)"""
    P = q.shape[1]
    Q = (q.float() * SCALE).transpose(0, 1).reshape(P, NH * D).contiguous()
    return Q, k.to(torch.bfloat16).contiguous(), v.to(torch.bfloat16).contiguous()


def ours_out_to_heads(o):  # [P, NH*D] -> [NH, P, D]
    return o.view(o.shape[0], NH, D).transpose(0, 1)


def sdpa_inputs(Q, K, V):
    """from our layout: Q pre-scaled fp32 -> bf16 [1,NH,P,D] (scale=1); K/V [1,NKV,P,D]"""
    P = Q.shape[0]
    q = Q.view(P, NH, D).transpose(0, 1).unsqueeze(0).to(torch.bfloat16).contiguous()
    return q, K.unsqueeze(0), V.unsqueeze(0)


def reference(Q, K, V):  # fp64 causal GQA attention of exactly (fp32 Q, bf16 K/V) -> [NH, P, D]
    P = Q.shape[0]
    q = Q.double().view(P, NH, D).transpose(0, 1)
    k = K.double().repeat_interleave(NH // NKV, 0)
    v = V.double().repeat_interleave(NH // NKV, 0)
    s = q @ k.transpose(1, 2)
    s.masked_fill_(torch.ones(P, P, dtype=torch.bool, device=s.device).triu(1), float("-inf"))
    return torch.softmax(s, -1) @ v


# ---- contenders: fn() runs one layer's attention; returns output as [NH, P, D] ----
def make_ours(ext, mode, Q, K, V):
    out = torch.empty_like(Q)
    return (lambda: ext.attention(mode, Q, K, V, out)), (lambda: ours_out_to_heads(out))


def make_sdpa(backend, Q, K, V):
    q, k, v = sdpa_inputs(Q, K, V)
    box = {}

    def fn():
        with sdpa_kernel(backend):
            box["o"] = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1.0, enable_gqa=True)

    return fn, (lambda: box["o"][0].float())


def make_math32(Q, K, V):  # fp32 math backend (materializes the P x P scores)
    P = Q.shape[0]
    q = Q.view(P, NH, D).transpose(0, 1).unsqueeze(0).contiguous()
    k, v = K.float().unsqueeze(0), V.float().unsqueeze(0)
    box = {}

    def fn():
        with sdpa_kernel(SDPBackend.MATH):
            box["o"] = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1.0, enable_gqa=True)

    return fn, (lambda: box["o"][0])


def time_28(fn, reps):
    """ms for 28 back-to-back calls, CUDA Graph replay, median of reps"""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()  # warm-up on the capture stream (lazy init, workspace allocation)
        with torch.cuda.graph(g, stream=s):
            for _ in range(L):
                fn()
    torch.cuda.current_stream().wait_stream(s)
    g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def contenders(ext, Q, K, V, with_math):
    c = {name: make_ours(ext, m, Q, K, V) for name, m in OURS.items()}
    c.update({name: make_sdpa(be, Q, K, V) for name, be in SDPA.items()})
    if with_math:
        c["torch SDPA math (fp32)"] = make_math32(Q, K, V)
    return c


def speed(ext, lens, reps, math_max):
    torch.manual_seed(0)
    rows = {}
    for P in lens:
        q = torch.randn(NH, P, D, device="cuda")
        k = torch.randn(NKV, P, D, device="cuda")
        v = torch.randn(NKV, P, D, device="cuda")
        Q, K, V = ours_inputs(q, k, v)
        for name, (fn, _) in contenders(ext, Q, K, V, P <= math_max).items():
            try:
                rows.setdefault(name, {})[P] = time_28(fn, reps)
            except Exception as e:  # backend not available for this shape / GPU
                rows.setdefault(name, {})[P] = None
                print(f"  ({name} @ P={P}: {type(e).__name__}: {str(e).splitlines()[0][:90]})")
    w = max(map(len, rows)) + 2
    print(f"\n### Speed: ms for 28 layers of causal prefill attention (CUDA Graph, median of {reps})\n")
    print(f"| {'kernel':{w}s} |" + "".join(f" P={P:<6d}|" for P in lens))
    print("|---|" + "---|" * len(lens))
    for name, r in rows.items():
        print(f"| {name:{w}s} |" + "".join(f" {r[P]:7.2f} |" if r.get(P) else "      – |" for P in lens))
    print("\nTFLOPS (causal: 4 * P^2/2 * 128 * 16 heads * 28 layers):\n")
    print(f"| {'kernel':{w}s} |" + "".join(f" P={P:<6d}|" for P in lens))
    print("|---|" + "---|" * len(lens))
    for name, r in rows.items():
        cells = ""
        for P in lens:
            fl = 4 * P * P / 2 * D * NH * L
            cells += f" {fl / r[P] / 1e9:7.1f} |" if r.get(P) else "      – |"
        print(f"| {name:{w}s} |" + cells)
    return rows


def capture_qkv(n_tokens):
    """real per-layer (q [NH,P,D] unscaled post-RoPE, k [NKV,P,D] post-RoPE, v) from HF fp32"""
    from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer

    cap = []

    def capture(module, query, key, value, attention_mask, scaling=None, **kw):
        cap.append((query[0].detach(), key[0].detach(), value[0].detach()))
        o = F.scaled_dot_product_attention(query, key, value, is_causal=True, scale=scaling, enable_gqa=True)
        return o.transpose(1, 2).contiguous(), None

    AttentionInterface.register("capture", capture)
    name = "Qwen/Qwen3-0.6B"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, attn_implementation="capture").cuda().eval()
    ids = tok((ROOT.parent / "02-l2-persist-megakernel/README.md").read_text())["input_ids"][:n_tokens]
    with torch.no_grad():
        model(torch.tensor([ids], device="cuda"))
    del model
    torch.cuda.empty_cache()
    assert len(cap) == L
    return cap


def accuracy(ext, n_tokens):
    cap = capture_qkv(n_tokens)
    errs = {}
    for q, k, v in cap:
        Q, K, V = ours_inputs(q, k, v)
        ref = reference(Q, K, V)
        for name, (fn, get) in contenders(ext, Q, K, V, True).items():
            try:
                fn()
                o = get().double()
            except Exception:
                continue
            d = (o - ref)
            e = errs.setdefault(name, [0.0, 0.0])
            e[0] = max(e[0], d.abs().max().item())
            e[1] = max(e[1], (d.norm() / ref.norm()).item())
    print(f"\n### Accuracy vs fp64 reference, real Q/K/V of all 28 layers (P = {n_tokens}, 02/README.md)\n")
    print("max over layers of: max |error|, and relative Frobenius error ||o - ref|| / ||ref||\n")
    w = max(map(len, errs)) + 2
    print(f"| {'kernel':{w}s} | max abs err | rel err  |")
    print("|---|---|---|")
    for name, (ma, rel) in errs.items():
        print(f"| {name:{w}s} | {ma:11.2e} | {rel:8.2e} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lens", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096])
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--math-max", type=int, default=4096, help="skip the fp32 math backend above this P")
    ap.add_argument("--acc-len", type=int, default=1900)
    ap.add_argument("--no-acc", action="store_true")
    args = ap.parse_args()
    ext = build_ext()
    print(f"GPU: {torch.cuda.get_device_name()}, torch {torch.__version__}, "
          f"cuDNN {torch.backends.cudnn.version()}")
    speed(ext, args.lens, args.reps, args.math_max)
    if not args.no_acc:
        accuracy(ext, args.acc_len)


if __name__ == "__main__":
    main()
