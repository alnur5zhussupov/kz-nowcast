#!/bin/bash
# USD/KZT BVARs with official flows. Base = USD/KZT, Brent, DXY, USD/RUB.
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
cd "$(dirname "$0")"
B=usdkzt,brent,dxy,usdrub
run() {  # label lam vars target first_year plan nr_lag
  TARGET=$4 FIRST_YEAR=$5 PLAN=$6 NR_LAG=$7 python3 05b_fx_flows.py "$1" "$2" 3 "$3" > "../output/fxf_$1.log" 2>&1
}
{
for T in eom avg; do
  for L in 0.05 0.2; do
    [ "$T" = avg ] && [ "$L" = 0.2 ] && continue
    S=${T}_l${L#0.}
    echo "base_$S $L $B $T 2022 0 1"
    echo "nr_$S $L $B,nr_share $T 2022 0 1"
    echo "iv_$S $L $B,interv $T 2022 0 1"
    echo "nf_$S $L $B,nf_sales $T 2024 0 1"
    echo "nfp_$S $L $B,nf_sales $T 2024 1 1"
    echo "nbk_$S $L $B,nbk_sales $T 2024 0 1"
    echo "all_$S $L $B,nr_share,nbk_sales $T 2024 0 1"
  done
done
echo "nr0_eom_l05 0.05 $B,nr_share eom 2022 0 0"
} > ../output/fxf_jobs.txt
while read -r a b c d e f g; do
  while [ "$(jobs -r | wc -l)" -ge 8 ]; do sleep 2; done
  run "$a" "$b" "$c" "$d" "$e" "$f" "$g" &
done < ../output/fxf_jobs.txt
wait
echo finished
