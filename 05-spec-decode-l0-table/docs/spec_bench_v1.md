| prompt | kind | prompt tok | out tok | copy% | self% | loop | base | k1 | k2fixed | k2 |
|---|---|---|---|---|---|---|---|---|---|---|
| code_edit | copy | 205 | 201 | 61 | 2 | 0 | 710 | 1051 (1.48x), 1.59 tok/step, acc 68% | 1014 (1.43x), 1.91 tok/step, acc 55% | 1074 (1.51x), 1.88 tok/step, acc 65% |
| json_extract | copy | 342 | 488 | 48 | 28 | 0 | 701 | 1099 (1.57x), 1.70 tok/step, acc 76% | 1277 (1.82x), 2.37 tok/step, acc 76% | 1224 (1.75x), 2.21 tok/step, acc 75% |
| summarize | copy | 258 | 102 | 23 | 1 | 0 | 665 | 856 (1.29x), 1.43 tok/step, acc 56% | 914 (1.37x), 1.61 tok/step, acc 41% | 788 (1.18x), 1.73 tok/step, acc 64% |
| grounded_qa | copy | 281 | 169 | 28 | 2 | 0 | 700 | 883 (1.26x), 1.46 tok/step, acc 56% | 858 (1.23x), 1.73 tok/step, acc 46% | 933 (1.33x), 1.67 tok/step, acc 58% |
| story | new | 43 | 120 | 2 | 0 | 0 | 700 | 758 (1.08x), 1.09 tok/step, acc 20% | 687 (0.98x), 1.11 tok/step, acc 12% | 747 (1.07x), 1.09 tok/step, acc 18% |
| explain | new | 42 | 512 | 0 | 28 | 0 | 738 | 880 (1.19x), 1.29 tok/step, acc 45% | 837 (1.13x), 1.44 tok/step, acc 35% | 904 (1.22x), 1.39 tok/step, acc 44% |
| math | new | 80 | 512 | 6 | 26 | 0 | 735 | 941 (1.28x), 1.40 tok/step, acc 51% | 919 (1.25x), 1.59 tok/step, acc 39% | 938 (1.28x), 1.54 tok/step, acc 45% |
| translate | new | 138 | 78 | 1 | 0 | 0 | 720 | 690 (0.96x), 1.07 tok/step, acc 21% | 637 (0.88x), 1.12 tok/step, acc 18% | 675 (0.94x), 1.12 tok/step, acc 29% |
