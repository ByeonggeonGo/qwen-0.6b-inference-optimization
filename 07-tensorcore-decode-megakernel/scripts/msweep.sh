#!/usr/bin/env bash
# step time per M with forced drafting (QWEN_SPEC_POLICY=3: every step carries M = k + 1 tokens), 5-token
# prompt, 512 tokens, + md5 of the generated tokens (must be equal for every M)
#   bash scripts/msweep.sh build/qwen_inference [ENV=val ...]      KS="0 1 3 7 15 31" to choose
BIN=$1; shift
for k in ${KS:-0 1 2 3 5 7 11 15 23 31}; do
  env "$@" QWEN_SPEC_POLICY=3 QWEN_SPEC_K=$k $BIN --max-new ${NEW:-512} --ignore-eos 9707 11 847 829 374 >/tmp/ms_out.txt 2>/tmp/ms_err.txt
  ms=$(sed -n 's/^decode   : [0-9]* tokens in \([0-9.]*\) ms.*/\1/p' /tmp/ms_err.txt)
  st=$(sed -n 's/^spec     : k=[0-9]*  *\([0-9]*\) steps.*/\1/p' /tmp/ms_err.txt)
  md=$(md5sum < /tmp/ms_out.txt | cut -c1-8)
  printf "M=%-3d %7.1f ms  %4d steps  %7.1f us/step  md5 %s\n" $((k+1)) $ms $st $(echo "$ms*1000/$st" | bc -l) $md
done
