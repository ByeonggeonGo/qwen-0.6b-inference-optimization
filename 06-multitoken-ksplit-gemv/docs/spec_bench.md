| prompt | kind | prompt tok | out tok | copy% | self% | loop | base | k1 | k2fixed | k2 | k5n8 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| code_edit | copy | 205 | 201 | 61 | 2 | 0 | 745 | 1156 (1.55x), 1.61 tok/step, acc 68% | 1278 (1.72x), 1.96 tok/step, acc 56% | 1308 (1.75x), 1.94 tok/step, acc 66% | 1349 (1.81x), 2.29 tok/step, acc 66% |
| json_extract | copy | 342 | 488 | 48 | 28 | 0 | 724 | 1190 (1.64x), 1.70 tok/step, acc 76% | 1519 (2.10x), 2.39 tok/step, acc 77% | 1447 (2.00x), 2.24 tok/step, acc 75% | 1498 (2.07x), 2.85 tok/step, acc 72% |
| summarize | copy | 258 | 102 | 23 | 1 | 0 | 742 | 1010 (1.36x), 1.40 tok/step, acc 52% | 1062 (1.43x), 1.60 tok/step, acc 40% | 1070 (1.44x), 1.55 tok/step, acc 53% | 1059 (1.43x), 1.55 tok/step, acc 51% |
| grounded_qa | copy | 281 | 169 | 28 | 2 | 0 | 740 | 1028 (1.39x), 1.44 tok/step, acc 53% | 1092 (1.47x), 1.66 tok/step, acc 41% | 1121 (1.51x), 1.63 tok/step, acc 55% | 1120 (1.51x), 1.66 tok/step, acc 54% |
| story | new | 43 | 120 | 2 | 0 | 0 | 759 | 808 (1.07x), 1.08 tok/step, acc 18% | 783 (1.03x), 1.10 tok/step, acc 12% | 804 (1.06x), 1.08 tok/step, acc 16% | 804 (1.06x), 1.08 tok/step, acc 16% |
| explain | new | 42 | 512 | 0 | 28 | 0 | 747 | 940 (1.26x), 1.29 tok/step, acc 45% | 968 (1.30x), 1.42 tok/step, acc 34% | 984 (1.32x), 1.39 tok/step, acc 44% | 969 (1.30x), 1.41 tok/step, acc 42% |
| math | new | 80 | 512 | 6 | 26 | 0 | 744 | 1018 (1.37x), 1.41 tok/step, acc 52% | 1056 (1.42x), 1.59 tok/step, acc 39% | 1062 (1.43x), 1.54 tok/step, acc 46% | 1046 (1.41x), 1.55 tok/step, acc 43% |
| translate | new | 138 | 78 | 1 | 0 | 0 | 755 | 782 (1.04x), 1.05 tok/step, acc 16% | 760 (1.01x), 1.07 tok/step, acc 11% | 786 (1.04x), 1.07 tok/step, acc 18% | 786 (1.04x), 1.07 tok/step, acc 18% |
