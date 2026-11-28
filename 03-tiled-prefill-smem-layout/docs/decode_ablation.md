| variant | 128 | 1024 | 2048 |
|---|---|---|---|
| 02 megakernel                                |  759.3 |  719.4 |  667.5 |
| 03, all knobs off (= 02)                     |  757.4 |  715.1 |  662.5 |
| + xs permuted smem layout                    |  758.1 |  717.9 |  665.6 |
| + xs in registers                            |  759.0 |  719.6 |  667.4 |
| + KV head-major layout                       |  758.8 |  719.4 |  666.7 |
| + attention token tile 8 (= default)         |  757.6 |  721.7 |  670.5 |
| token tile 8, token-major KV                 |  757.9 |  721.8 |  670.4 |
