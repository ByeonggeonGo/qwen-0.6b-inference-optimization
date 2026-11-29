| prompt | kind | prompt tok | out tok | copy% | self% | loop | base | k1 | k2fixed | k2 |
|---|---|---|---|---|---|---|---|---|---|---|
| code_edit | copy | 205 | 201 | 61 | 2 | 0 | 736 | 1074 (1.46x), 1.61 tok/step, acc 68% | 1106 (1.50x), 1.96 tok/step, acc 56% | 1157 (1.57x), 1.94 tok/step, acc 66% |
| json_extract | copy | 342 | 488 | 48 | 28 | 0 | 712 | 1106 (1.55x), 1.70 tok/step, acc 76% | 1307 (1.83x), 2.39 tok/step, acc 77% | 1262 (1.77x), 2.24 tok/step, acc 75% |
| summarize | copy | 258 | 102 | 23 | 1 | 0 | 732 | 947 (1.29x), 1.40 tok/step, acc 52% | 934 (1.28x), 1.60 tok/step, acc 40% | 980 (1.34x), 1.55 tok/step, acc 53% |
| grounded_qa | copy | 281 | 169 | 28 | 2 | 0 | 731 | 963 (1.32x), 1.44 tok/step, acc 53% | 950 (1.30x), 1.66 tok/step, acc 41% | 1017 (1.39x), 1.63 tok/step, acc 55% |
| story | new | 43 | 120 | 2 | 0 | 0 | 750 | 773 (1.03x), 1.08 tok/step, acc 18% | 714 (0.95x), 1.10 tok/step, acc 12% | 763 (1.02x), 1.08 tok/step, acc 16% |
| explain | new | 42 | 512 | 0 | 28 | 0 | 738 | 888 (1.20x), 1.29 tok/step, acc 45% | 862 (1.17x), 1.42 tok/step, acc 34% | 907 (1.23x), 1.39 tok/step, acc 44% |
| math | new | 80 | 512 | 6 | 26 | 0 | 735 | 954 (1.30x), 1.41 tok/step, acc 52% | 923 (1.26x), 1.59 tok/step, acc 39% | 955 (1.30x), 1.54 tok/step, acc 46% |
| translate | new | 138 | 78 | 1 | 0 | 0 | 745 | 754 (1.01x), 1.05 tok/step, acc 16% | 709 (0.95x), 1.07 tok/step, acc 11% | 755 (1.01x), 1.07 tok/step, acc 18% |
