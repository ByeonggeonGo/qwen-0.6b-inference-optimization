#!/usr/bin/env bash
# Layer-0 QKV table: decode time per mode (5 runs each, interleaved; spec off).
#   bash scripts/l0_bench.sh      (run from 05-spec-decode-l0-table/, binary built)
set -euo pipefail
PROMPT="9707 11 847 829 374"
for n in 128 1024; do
  for r in 1 2 3 4 5; do for m in 0 1 2; do
    echo "$n $m $(QWEN_SPEC_K=0 QWEN_L0_TABLE=$m ./build/qwen_inference --max-new $n --ignore-eos $PROMPT 2>&1 >/dev/null |
                 sed -n 's/^decode   : [0-9]* tokens in \([0-9.]*\) ms.*/\1/p')"
  done; done
done | sort -k1,1n -k2,2n -k3,3n | awk '{k=$1" "$2; v[k]=v[k]" "$3; c[k]++} END {for (k in v) print k, v[k]}' | sort -k1,1n -k2,2n |
  awk '{split($0, a, " "); n=a[1]; m=a[2]; med=a[5]; printf "max-new %4d  QWEN_L0_TABLE=%d  median %8.1f ms  per step %7.1f us\n", n, m, med, med*1000/(n-1)}'
