#!/usr/bin/env bash
# End-to-end prefill time (ms, median of 3) per prompt length: 03's binary vs 04's attention modes,
# plus the per-category GPU breakdown at the longest length.
#   bash scripts/prefill_bench.sh > docs/prefill_bench.md        (needs ../03 built)
set -euo pipefail
BIN=build/qwen_inference
BIN03=../03-tiled-prefill-smem-layout/build/qwen_inference
LENS="16 64 256 1024 2048 4096"
ids() { python3 -c "import random;random.seed(0);print(' '.join(str(random.randint(1000,60000)) for _ in range($1)))"; }
med() {  # med <bin> <P> <mode> [VAR=val...] -> median prefill ms of 3 runs
    local bin=$1 P=$2 mode=$3; shift 3
    local IDS; IDS=$(ids "$P")
    for _ in 1 2 3; do env "$@" "$bin" --prefill "$mode" --max-new 1 --max-seq 8192 $IDS </dev/null 2>&1 |
        sed -n 's/^prefill  : .* in \(.*\) ms .*/\1/p'; done | sort -n | sed -n 2p
}
row() {  # row <label> <bin> <mode> [env...]
    local label=$1 bin=$2 mode=$3; shift 3
    printf "| %-46s |" "$label"
    for P in $LENS; do printf " %8s |" "$(med "$bin" "$P" "$mode" "$@")"; done
    echo
}
echo "prefill ms (median of 3), random token ids, RTX 5080"
echo
printf "| %-46s |" "GEMM + attention \\ prompt tokens"; for P in $LENS; do printf " %8s |" "$P"; done; echo
printf "|---|"; for P in $LENS; do printf -- "---|"; done; echo
row "03 binary: mma + SIMT reg-tile attention"      $BIN03 mma
row "03 binary: mma1 + SIMT reg-tile attention"     $BIN03 mma1
row "04: mma + SIMT reg-tile attention (=03)"       $BIN mma  QWEN_PF_ATT=1
row "04: mma + TC attention hi+lo (default)"        $BIN mma  QWEN_PF_ATT=3
row "04: mma + TC attention bf16"                   $BIN mma  QWEN_PF_ATT=2
row "04: mma1 + TC attention hi+lo"                 $BIN mma1 QWEN_PF_ATT=3
row "04: mma1 + TC attention bf16"                  $BIN mma1 QWEN_PF_ATT=2
echo
for P in 2048 4096; do
echo "GPU time breakdown at P=$P (QWEN_PF_PROFILE=1, ms):"
echo
echo '```'
IDS=$(ids "$P")
bd() { local label=$1 bin=$2 mode=$3; shift 3
    printf "%-22s " "$label"; env QWEN_PF_PROFILE=1 "$@" "$bin" --prefill "$mode" --max-new 1 --max-seq 8192 $IDS 2>&1 |
        sed -n 's/^prefill breakdown (GPU ms)://p'; }
bd "03 mma"              $BIN03 mma
bd "04 mma  + TC hi+lo"  $BIN mma  QWEN_PF_ATT=3
bd "04 mma  + TC bf16"   $BIN mma  QWEN_PF_ATT=2
bd "03 mma1"             $BIN03 mma1
bd "04 mma1 + TC hi+lo"  $BIN mma1 QWEN_PF_ATT=3
bd "04 mma1 + TC bf16"   $BIN mma1 QWEN_PF_ATT=2
echo '```'
echo
done
