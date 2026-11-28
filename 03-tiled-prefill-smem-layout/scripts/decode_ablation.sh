#!/usr/bin/env bash
# Decode tok/s of 02 and the 03 decode knobs (median of 3 runs).
#   bash scripts/decode_ablation.sh      (run from 03-tiled-prefill-smem-layout/, binaries built)
set -euo pipefail
PROMPT="9707 11 847 829 374"
BIN=build/qwen_inference
B02=../02-l2-persist-megakernel/build/megakernel_qwen_inference

med() {  # med <n_new> [VAR=val...] <binary>  -> median decode tok/s of 3 runs
    local n=$1; shift
    for _ in 1 2 3; do env "$@" --max-new "$n" --ignore-eos $PROMPT </dev/null 2>&1 | sed -n 's/^decode .*(\(.*\) tok\/s)/\1/p'; done |
        sort -n | sed -n 2p
}
row() {  # row <label> <binary> <env...>
    local label=$1 bin=$2; shift 2
    printf "| %-44s |" "$label"
    for n in 128 1024 2048; do printf " %6s |" "$(med $n "$@" $bin)"; done
    echo
}
echo "| variant | 128 | 1024 | 2048 |"
echo "|---|---|---|---|"
row "02 megakernel" $B02
row "03, all knobs off (= 02)" $BIN QWEN_XS=0 QWEN_KV_LAYOUT=0 QWEN_ATT_TILE=1
row "+ xs permuted smem layout" $BIN QWEN_XS=1 QWEN_KV_LAYOUT=0 QWEN_ATT_TILE=1
row "+ xs in registers" $BIN QWEN_XS=2 QWEN_KV_LAYOUT=0 QWEN_ATT_TILE=1
row "+ KV head-major layout" $BIN QWEN_XS=2 QWEN_KV_LAYOUT=1 QWEN_ATT_TILE=1
row "+ attention token tile 8 (= default)" $BIN QWEN_XS=2 QWEN_KV_LAYOUT=1 QWEN_ATT_TILE=8
row "token tile 8, token-major KV" $BIN QWEN_XS=2 QWEN_KV_LAYOUT=0 QWEN_ATT_TILE=8
