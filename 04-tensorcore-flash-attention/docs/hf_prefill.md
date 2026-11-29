HF transformers prefill ms (bf16, SDPA, logits_to_keep=1, median of 10), RTX 5080

| SDPA backend | 16 | 64 | 256 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|---|
| auto | 7.1 | 7.2 | 7.3 | 18.1 | 35.1 | 78.1 |
| flash | 7.1 | 7.2 | 7.2 | 18.1 | 35.1 | 78.1 |
| cuDNN | 7.3 | 7.4 | 7.3 | 18.0 | 34.5 | 76.9 |
