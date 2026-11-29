prefill attention GPU ms (28 layers, QWEN_PF_PROFILE=1, median of 3), --prefill mma, RTX 5080

| attention \ prompt tokens                    |      256 |     1024 |     2048 |     4096 | prefill ms @4096 |
|---|---|---|---|---|---|
| 03 SIMT fp32, 8-row register tile            |     1.15 |     9.06 |    30.05 |   108.61 |    222.7 |
| tensor cores bf16 (1 stage, index order)     |     0.60 |     2.80 |     8.14 |    26.97 |    141.8 |
| + cp.async 2-stage ring                      |     0.57 |     2.52 |     7.28 |    23.99 |    139.1 |
| + heaviest blocks first (= 04 bf16)          |     0.57 |     2.39 |     6.79 |    22.14 |    137.0 |
| + bf16 hi+lo split of Q and P (= 04 default) |     0.87 |     4.17 |    12.10 |    40.06 |    155.0 |
| alt: + diagonal 16-key chunk skip            |     0.89 |     4.22 |    12.26 |    40.54 |    155.5 |
| alt: bf16, + diagonal 16-key chunk skip      |     0.57 |     2.41 |     6.87 |    22.42 |    137.3 |
