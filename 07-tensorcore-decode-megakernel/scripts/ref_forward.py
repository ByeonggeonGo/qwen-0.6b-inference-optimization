"""HF transformers 기준값: test.cu로 짜는 포워드의 단계별 정답.

모델을 float32로 올려서(bf16 가중치 -> fp32는 정확히 변환됨) 각 단계의 출력을 잡아,
ref/<이름>.bin (float32, [토큰 수][차원]) 으로 저장하고 앞 4개 값을 출력한다.

    uv run python scripts/ref_forward.py                      # 토큰 9707 하나 ("Hello")
    uv run python scripts/ref_forward.py --tokens 9707 11 847  # 여러 토큰 (attention 단계부터)
    uv run python scripts/ref_forward.py --cmp embed out.bin   # 내 결과(float32 .bin)와 비교
"""
import argparse
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "..", "ref")


def dump(tokens):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.float32).eval()
    m, l0 = model.model, model.model.layers[0]
    out = {}

    def save(name):
        def hook(mod, inp, o):
            o = o[0] if isinstance(o, tuple) else o
            out[name] = o.detach().reshape(len(tokens), -1).float().numpy()
        return hook

    def save_input(name):  # 모듈의 입력을 잡을 때 (o_proj 입력 = attention 결과)
        def hook(mod, inp):
            out[name] = inp[0].detach().reshape(len(tokens), -1).float().numpy()
        return hook

    # 순서 = 포워드 순서. 이름은 test.cu에서 같은 단계를 비교할 때 쓴다.
    m.embed_tokens.register_forward_hook(save("embed"))                  # [P, 1024]
    l0.input_layernorm.register_forward_hook(save("l0_ln1"))             # [P, 1024]
    l0.self_attn.q_proj.register_forward_hook(save("l0_q"))              # [P, 2048]
    l0.self_attn.k_proj.register_forward_hook(save("l0_k"))              # [P, 1024]
    l0.self_attn.v_proj.register_forward_hook(save("l0_v"))              # [P, 1024]
    l0.self_attn.q_norm.register_forward_hook(save("l0_qn"))             # [P, 2048] RoPE 전
    l0.self_attn.k_norm.register_forward_hook(save("l0_kn"))             # [P, 1024] RoPE 전
    l0.self_attn.o_proj.register_forward_pre_hook(save_input("l0_att"))  # [P, 2048] attention 결과
    l0.self_attn.o_proj.register_forward_hook(save("l0_o"))              # [P, 1024]
    l0.post_attention_layernorm.register_forward_hook(save("l0_ln2"))    # [P, 1024]
    l0.mlp.down_proj.register_forward_pre_hook(save_input("l0_act"))     # [P, 3072] silu(gate) * up
    l0.mlp.register_forward_hook(save("l0_mlp"))                         # [P, 1024]
    l0.register_forward_hook(save("l0_out"))                             # [P, 1024] 층 0 출력 (= x)
    m.layers[-1].register_forward_hook(save("l27_out"))                  # [P, 1024]
    m.norm.register_forward_hook(save("final_norm"))                     # [P, 1024]

    with torch.no_grad():
        logits = model(torch.tensor([tokens])).logits[0]
    out["logits"] = logits.float().numpy()                               # [P, 151936]

    os.makedirs(REF, exist_ok=True)
    print(f"tokens = {tokens}")
    for name, a in out.items():
        a.astype(np.float32).tofile(os.path.join(REF, name + ".bin"))
        print(f"{name:11s} {str(list(a.shape)):14s} token0[:4] = {np.array2string(a[0, :4], precision=6)}")
    print("argmax(logits) per token:", out["logits"].argmax(-1).tolist())
    print(f"saved to {os.path.normpath(REF)}/")


def compare(name, path):
    ref = np.fromfile(os.path.join(REF, name + ".bin"), dtype=np.float32)
    mine = np.fromfile(path, dtype=np.float32)
    if ref.size != mine.size:
        print(f"size mismatch: ref {ref.size}, mine {mine.size}")
        return
    err = np.abs(ref - mine)
    rel = err.max() / (np.abs(ref).max() + 1e-30)
    i = int(err.argmax())
    print(f"{name}: max abs err {err.max():.3e} at [{i}] (ref {ref[i]:.6f}, mine {mine[i]:.6f}), "
          f"relative {rel:.3e} -> {'OK' if rel < 1e-4 else 'CHECK'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, nargs="+", default=[9707])
    ap.add_argument("--cmp", nargs=2, metavar=("NAME", "FILE"))
    a = ap.parse_args()
    if a.cmp:
        compare(*a.cmp)
    else:
        dump(a.tokens)
