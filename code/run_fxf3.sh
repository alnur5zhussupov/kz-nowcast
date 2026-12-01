#!/bin/bash
# Remaining hypotheses from the post in the BVAR: relative rates and the bond market. Two seeds each.
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 TARGET=eom PLAN=0 NR_LAG=1
cd "$(dirname "$0")"
B=usdkzt,brent,dxy,usdrub
for S in 0 500; do
  for L in 0.05 0.2; do
    T=l${L#0.}; [ "$S" = 500 ] && T=${T}s
    echo "base19_$T $L $B 2019 $S"
    echo "spr_$T $L $B,spread_short 2019 $S"
    echo "spr10_$T $L $B,spread_long 2019 $S"
    echo "turn_$T $L $B,gs_turn 2019 $S"
    echo "stock_$T $L $B,gs_stock 2022 $S"
  done
done > ../output/fxf3_jobs.txt
while read -r a b c d e; do
  while [ "$(jobs -r | wc -l)" -ge 8 ]; do sleep 2; done
  FIRST_YEAR=$d SEED_OFFSET=$e python3 05b_fx_flows.py "$a" "$b" 3 "$c" > "../output/fxf3_$a.log" 2>&1 &
done < ../output/fxf3_jobs.txt
wait
echo finished
