#!/usr/bin/env bash
# Prefill time (ms, median of 3) per prompt length and prefill mode, plus the per-category GPU
# breakdown at the longest length.   bash scripts/prefill_bench.sh > docs/prefill_bench.md
set -euo pipefail
BIN=build/qwen_inference
LENS="16 64 256 1024 2048"
ids() { python3 -c "import random;random.seed(0);print(' '.join(str(random.randint(1000,60000)) for _ in range($1)))"; }
med() {  # med <P> <mode> [VAR=val...] -> median prefill ms of 3 runs
    local P=$1 mode=$2; shift 2
    local IDS; IDS=$(ids "$P")
    for _ in 1 2 3; do env "$@" $BIN --prefill "$mode" --max-new 1 $IDS </dev/null 2>&1 |
        sed -n 's/^prefill  : .* in \(.*\) ms .*/\1/p'; done | sort -n | sed -n 2p
}
row() {  # row <label> <mode> [env...]
    local label=$1 mode=$2; shift 2
    printf "| %-40s |" "$label"
    for P in $LENS; do printf " %8s |" "$(med "$P" "$mode" "$@")"; done
    echo
}
echo "prefill ms (median of 3), random token ids, RTX 5080"
echo
printf "| %-40s |" "mode \\ prompt tokens"; for P in $LENS; do printf " %8s |" "$P"; done; echo
printf "|---|"; for P in $LENS; do printf -- "---|"; done; echo
row "mega (02: token by token, GEMV)" mega
row "naive (batched, untiled GEMM)" naive
row "simt (smem + register tiled, fp32)" simt
row "mma (tensor core, bf16 hi+lo)" mma
row "mma1 (tensor core, bf16 hi only)" mma1
row "mma, row-at-a-time attention" mma QWEN_PF_ATT=0
echo
P=${LENS##* }
echo "GPU time breakdown at P=$P (QWEN_PF_PROFILE=1, ms):"
echo
IDS=$(ids "$P")
for m in naive simt mma mma1; do
    printf "%-6s " $m; QWEN_PF_PROFILE=1 $BIN --prefill $m --max-new 1 $IDS 2>&1 | sed -n 's/^prefill breakdown (GPU ms)://p'
done
printf "%-6s " "mma/rowatt"; QWEN_PF_ATT=0 QWEN_PF_PROFILE=1 $BIN --prefill mma --max-new 1 $IDS 2>&1 | sed -n 's/^prefill breakdown (GPU ms)://p'
