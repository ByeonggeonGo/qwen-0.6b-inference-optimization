prefill ms (median of 3), random token ids, RTX 5080

| mode \ prompt tokens                     |       16 |       64 |      256 |     1024 |     2048 |
|---|---|---|---|---|---|
| mega (02: token by token, GEMV)          |     16.4 |     64.8 |    259.3 |   1087.3 |   2337.8 |
| naive (batched, untiled GEMM)            |     40.1 |    144.8 |    520.3 |   2025.7 |   4058.0 |
| simt (smem + register tiled, fp32)       |      4.1 |      4.4 |     13.3 |     52.4 |    110.6 |
| mma (tensor core, bf16 hi+lo)            |      3.1 |      3.5 |      9.6 |     38.4 |     85.5 |
| mma1 (tensor core, bf16 hi only)         |      2.4 |      2.6 |      5.9 |     24.4 |     59.0 |
| mma, row-at-a-time attention             |      3.2 |      3.7 |     10.8 |     48.3 |    119.3 |

GPU time breakdown at P=2048 (QWEN_PF_PROFILE=1, ms):

naive   attention 30.11 (1%) gemm 4025.14 (99%) lm_head 0.37 (0%) norm/convert 0.67 (0%) other 3.10 (0%)
simt    attention 30.27 (27%) gemm 76.75 (69%) lm_head 0.37 (0%) norm/convert 0.67 (1%) other 3.12 (3%)
mma     attention 30.13 (35%) gemm 50.95 (59%) lm_head 0.36 (0%) norm/convert 1.66 (2%) other 3.09 (4%)
mma1    attention 30.11 (50%) gemm 24.80 (42%) lm_head 0.36 (1%) norm/convert 1.36 (2%) other 3.04 (5%)
mma/rowatt  attention 63.89 (53%) gemm 51.01 (43%) lm_head 0.36 (0%) norm/convert 1.65 (1%) other 3.09 (3%)
