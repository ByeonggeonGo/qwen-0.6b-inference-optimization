prefill ms (median of 3), random token ids, RTX 5080

| GEMM + attention \ prompt tokens               |       16 |       64 |      256 |     1024 |     2048 |     4096 |
|---|---|---|---|---|---|---|
| 03 binary: mma + SIMT reg-tile attention       |      3.1 |      3.5 |      9.6 |     38.5 |     85.6 |    222.2 |
| 03 binary: mma1 + SIMT reg-tile attention      |      2.4 |      2.6 |      5.9 |     24.5 |     59.1 |    168.7 |
| 04: mma + SIMT reg-tile attention (=03)        |      3.1 |      3.5 |      9.6 |     38.5 |     85.6 |    222.0 |
| 04: mma + TC attention hi+lo (default)         |      3.1 |      3.4 |      9.4 |     33.7 |     68.0 |    154.2 |
| 04: mma + TC attention bf16                    |      3.0 |      3.3 |      9.0 |     31.9 |     62.5 |    136.2 |
| 04: mma1 + TC attention hi+lo                  |      2.5 |      2.6 |      5.7 |     19.5 |     41.0 |    100.1 |
| 04: mma1 + TC attention bf16                   |      2.4 |      2.5 |      5.4 |     17.7 |     35.6 |     82.1 |

GPU time breakdown at P=2048 (QWEN_PF_PROFILE=1, ms):

```
03 mma                  attention 30.16 (35%) gemm 50.95 (59%) lm_head 0.37 (0%) norm/convert 1.74 (2%) other 3.11 (4%)
04 mma  + TC hi+lo      attention 12.11 (18%) gemm 51.33 (75%) lm_head 0.36 (1%) norm/convert 1.70 (2%) other 3.11 (5%)
04 mma  + TC bf16       attention 6.79 (11%) gemm 51.20 (81%) lm_head 0.36 (1%) norm/convert 1.69 (3%) other 3.11 (5%)
03 mma1                 attention 30.12 (50%) gemm 24.77 (42%) lm_head 0.36 (1%) norm/convert 1.35 (2%) other 3.08 (5%)
04 mma1 + TC hi+lo      attention 12.10 (29%) gemm 24.74 (59%) lm_head 0.37 (1%) norm/convert 1.36 (3%) other 3.08 (7%)
04 mma1 + TC bf16       attention 6.78 (19%) gemm 24.73 (68%) lm_head 0.36 (1%) norm/convert 1.38 (4%) other 3.08 (8%)
```

GPU time breakdown at P=4096 (QWEN_PF_PROFILE=1, ms):

```
03 mma                  attention 108.57 (49%) gemm 98.41 (44%) lm_head 0.36 (0%) norm/convert 5.72 (3%) other 9.37 (4%)
04 mma  + TC hi+lo      attention 40.07 (26%) gemm 99.35 (64%) lm_head 0.36 (0%) norm/convert 5.61 (4%) other 9.38 (6%)
04 mma  + TC bf16       attention 22.14 (16%) gemm 99.22 (73%) lm_head 0.36 (0%) norm/convert 5.62 (4%) other 9.40 (7%)
03 mma1                 attention 108.57 (64%) gemm 47.50 (28%) lm_head 0.37 (0%) norm/convert 3.42 (2%) other 9.41 (6%)
04 mma1 + TC hi+lo      attention 40.11 (40%) gemm 47.49 (47%) lm_head 0.37 (0%) norm/convert 3.41 (3%) other 9.39 (9%)
04 mma1 + TC bf16       attention 22.14 (27%) gemm 47.44 (57%) lm_head 0.37 (0%) norm/convert 3.41 (4%) other 9.41 (11%)
```

