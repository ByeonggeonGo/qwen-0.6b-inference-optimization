GPU: NVIDIA GeForce RTX 5080, torch 2.15.0+cu132, cuDNN 92600

### Speed: ms for 28 layers of causal prefill attention (CUDA Graph, median of 20)

| kernel                            | P=256   | P=512   | P=1024  | P=2048  | P=4096  |
|---|---|---|---|---|---|
| 03 SIMT fp32, row at a time       |    2.20 |    6.27 |   18.98 |   63.85 |  232.00 |
| 03 SIMT fp32, 8-row reg tile      |    1.09 |    3.04 |    9.08 |   30.42 |  110.41 |
| 04 TC bf16 (Q,P bf16)             |    0.50 |    0.90 |    2.36 |    6.75 |   22.44 |
| 04 TC bf16 hi+lo                  |    0.81 |    1.54 |    4.14 |   12.09 |   40.46 |
| torch SDPA flash (bf16)           |    0.46 |    0.84 |    2.40 |    7.04 |   23.18 |
| torch SDPA cuDNN (bf16)           |    0.44 |    0.81 |    2.34 |    6.71 |   22.09 |
| torch SDPA mem-efficient (bf16)   |    0.64 |    1.61 |    4.48 |   14.06 |   49.25 |
| torch SDPA math (fp32)            |    1.99 |    5.78 |   31.00 |  123.55 |  519.61 |

TFLOPS (causal: 4 * P^2/2 * 128 * 16 heads * 28 layers):

| kernel                            | P=256   | P=512   | P=1024  | P=2048  | P=4096  |
|---|---|---|---|---|---|
| 03 SIMT fp32, row at a time       |     3.4 |     4.8 |     6.3 |     7.5 |     8.3 |
| 03 SIMT fp32, 8-row reg tile      |     6.9 |     9.9 |    13.2 |    15.8 |    17.4 |
| 04 TC bf16 (Q,P bf16)             |    15.2 |    33.5 |    50.9 |    71.2 |    85.7 |
| 04 TC bf16 hi+lo                  |     9.3 |    19.6 |    29.0 |    39.8 |    47.6 |
| torch SDPA flash (bf16)           |    16.3 |    36.0 |    50.0 |    68.3 |    83.0 |
| torch SDPA cuDNN (bf16)           |    17.2 |    37.1 |    51.5 |    71.7 |    87.1 |
| torch SDPA mem-efficient (bf16)   |    11.8 |    18.7 |    26.9 |    34.2 |    39.1 |
| torch SDPA math (fp32)            |     3.8 |     5.2 |     3.9 |     3.9 |     3.7 |

### Accuracy vs fp64 reference, real Q/K/V of all 28 layers (P = 1900, 02/README.md)

max over layers of: max |error|, and relative Frobenius error ||o - ref|| / ||ref||

| kernel                            | max abs err | rel err  |
|---|---|---|
| 03 SIMT fp32, row at a time       |    8.86e-05 | 6.37e-07 |
| 03 SIMT fp32, 8-row reg tile      |    3.67e-05 | 5.68e-07 |
| 04 TC bf16 (Q,P bf16)             |    4.82e-01 | 5.21e-03 |
| 04 TC bf16 hi+lo                  |    6.85e-04 | 7.85e-06 |
| torch SDPA flash (bf16)           |    5.29e-01 | 5.43e-03 |
| torch SDPA cuDNN (bf16)           |    5.29e-01 | 5.47e-03 |
| torch SDPA mem-efficient (bf16)   |    5.29e-01 | 5.47e-03 |
| torch SDPA math (fp32)            |    7.91e-05 | 1.03e-06 |
