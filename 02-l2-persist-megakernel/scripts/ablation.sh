#!/usr/bin/env bash
# Decode tok/s for 01-optimized and megakernel variants (median of 3 runs).
#   bash scripts/ablation.sh            (run from 02-l2-persist-megakernel/, binaries built)
set -euo pipefail
PROMPT="9707 11 847 829 374"
MEGA=build/megakernel_qwen_inference
OPT=../01-cuda-graph-fusion-flashdecode/build/optimized_qwen_inference

med() {  # med <n_new> [VAR=val...] <binary>  -> median decode tok/s of 3 runs
    local n=$1; shift
    for _ in 1 2 3; do env "$@" --max-new "$n" --ignore-eos $PROMPT </dev/null 2>&1 | sed -n 's/^decode .*(\(.*\) tok\/s)/\1/p'; done |
        sort -n | sed -n 2p
}
row() {  # row <label> <env...>
    local label=$1; shift
    printf "| %-48s |" "$label"
    for n in 128 1024 2048; do printf " %6s |" "$(med $n "$@" $MEGA)"; done
    echo
}
echo "| variant | 128 | 1024 | 2048 |"
echo "|---|---|---|---|"
printf "| %-48s |" "01 optimized (CUDA Graph + fusion + PDL)"
for n in 128 1024 2048; do printf " %6s |" "$(med $n $OPT)"; done; echo
row "megakernel: 7 TMA loads in flight, no L2 tricks" QWEN_INFLIGHT=7 QWEN_L2_PIN_MB=0 QWEN_L2_TAIL=0 QWEN_KV_TOUCH=0
row "+ in-flight cap 1" QWEN_INFLIGHT=1 QWEN_L2_PIN_MB=0 QWEN_L2_TAIL=0 QWEN_KV_TOUCH=0
row "+ L2 tail touch (gate/up, QKV)" QWEN_INFLIGHT=1 QWEN_L2_PIN_MB=0 QWEN_L2_TAIL=1 QWEN_KV_TOUCH=0
row "+ KV-row touch" QWEN_INFLIGHT=1 QWEN_L2_PIN_MB=0 QWEN_L2_TAIL=1 QWEN_KV_TOUCH=1
row "+ L2 pin 40 MB (= default)" QWEN_INFLIGHT=1 QWEN_L2_PIN_MB=40 QWEN_L2_TAIL=1 QWEN_KV_TOUCH=1
row "default, in-flight 2" QWEN_INFLIGHT=2
row "default, in-flight 3" QWEN_INFLIGHT=3
row "default, pin 24 MB" QWEN_L2_PIN_MB=24
row "default, pin 48 MB" QWEN_L2_PIN_MB=48
