#!/usr/bin/env bash
# Per-technique ablation of the prefill attention: GPU ms of attention summed over the 28 layers
# (QWEN_PF_PROFILE=1, median of 3) per prompt length; each row adds one technique to the row above.
# The last column is the end-to-end prefill ms at the longest length.
#   bash scripts/attn_ablation.sh > docs/attn_ablation.md
set -euo pipefail
BIN=build/qwen_inference
LENS="256 1024 2048 4096"
ids() { python3 -c "import random;random.seed(0);print(' '.join(str(random.randint(1000,60000)) for _ in range($1)))"; }
med() {  # med <P> <sed expr> [VAR=val...] -> median of 3 runs
    local P=$1 expr=$2; shift 2
    local IDS; IDS=$(ids "$P")
    for _ in 1 2 3; do env QWEN_PF_PROFILE=1 "$@" $BIN --prefill mma --max-new 1 --max-seq 8192 $IDS </dev/null 2>&1 |
        sed -n "$expr"; done | sort -n | sed -n 2p
}
ATT='s/^prefill breakdown.* attention \([0-9.]*\) .*/\1/p'
TOT='s/^prefill  : .* in \(.*\) ms .*/\1/p'
row() {  # row <label> [env...]
    local label=$1; shift
    printf "| %-44s |" "$label"
    for P in $LENS; do printf " %8s |" "$(med "$P" "$ATT" "$@")"; done
    printf " %8s |\n" "$(med "${LENS##* }" "$TOT" "$@")"
}
echo "prefill attention GPU ms (28 layers, QWEN_PF_PROFILE=1, median of 3), --prefill mma, RTX 5080"
echo
printf "| %-44s |" "attention \\ prompt tokens"; for P in $LENS; do printf " %8s |" "$P"; done; printf " prefill ms @%s |\n" "${LENS##* }"
printf "|---|"; for P in $LENS; do printf -- "---|"; done; echo "---|"
row "03 SIMT fp32, 8-row register tile"           QWEN_PF_ATT=1
row "tensor cores bf16 (1 stage, index order)"    QWEN_PF_ATT=2 QWEN_TC_ST=1 QWEN_TC_ORDER=0
row "+ cp.async 2-stage ring"                     QWEN_PF_ATT=2 QWEN_TC_ST=2 QWEN_TC_ORDER=0
row "+ heaviest blocks first (= 04 bf16)"         QWEN_PF_ATT=2 QWEN_TC_ST=2 QWEN_TC_ORDER=1
row "+ bf16 hi+lo split of Q and P (= 04 default)" QWEN_PF_ATT=3
row "alt: + diagonal 16-key chunk skip"           QWEN_PF_ATT=3 QWEN_TC_SKIP=1
row "alt: bf16, + diagonal 16-key chunk skip"     QWEN_PF_ATT=2 QWEN_TC_SKIP=1
