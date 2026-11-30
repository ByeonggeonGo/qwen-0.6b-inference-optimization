#!/usr/bin/env bash
# step time per M on the 5-token prompt (1024 tokens, always-k policy) + md5 of the generated tokens
#   bash scripts/ab.sh build/qwen_inference [ENV=val ...]
BIN=$1; shift
for k in ${KS:-0 1 2}; do
  env "$@" QWEN_SPEC_POLICY=0 QWEN_SPEC_K=$k $BIN --max-new 1024 --ignore-eos 9707 11 847 829 374 >/tmp/ab_out.txt 2>/tmp/ab_err.txt
  ms=$(sed -n 's/^decode   : [0-9]* tokens in \([0-9.]*\) ms.*/\1/p' /tmp/ab_err.txt)
  st=$(sed -n 's/^spec     : k=[0-9]*  *\([0-9]*\) steps.*/\1/p' /tmp/ab_err.txt)
  md=$(md5sum < /tmp/ab_out.txt | cut -c1-8)
  printf "k=%d  %7.1f ms  %4d steps  %6.1f us/step  md5 %s\n" $k $ms $st $(echo "$ms*1000/$st" | bc -l) $md
done
