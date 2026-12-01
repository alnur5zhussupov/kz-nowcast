#!/bin/bash
# Second seed for the variants that looked best since 2024, to see how much is sampling noise.
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 FIRST_YEAR=2024 PLAN=0 NR_LAG=1 SEED_OFFSET=500
cd "$(dirname "$0")"
B=usdkzt,brent,dxy,usdrub
TARGET=eom python3 05b_fx_flows.py base2_eom_l05 0.05 3 $B > ../output/fxf_base2_eom_l05.log 2>&1 &
TARGET=eom python3 05b_fx_flows.py nf2_eom_l05 0.05 3 $B,nf_sales > ../output/fxf_nf2_eom_l05.log 2>&1 &
TARGET=eom python3 05b_fx_flows.py nbk2_eom_l05 0.05 3 $B,nbk_sales > ../output/fxf_nbk2_eom_l05.log 2>&1 &
TARGET=eom python3 05b_fx_flows.py base2_eom_l2 0.2 3 $B > ../output/fxf_base2_eom_l2.log 2>&1 &
TARGET=eom python3 05b_fx_flows.py nf2_eom_l2 0.2 3 $B,nf_sales > ../output/fxf_nf2_eom_l2.log 2>&1 &
TARGET=avg python3 05b_fx_flows.py base2_avg_l05 0.05 3 $B > ../output/fxf_base2_avg_l05.log 2>&1 &
TARGET=avg python3 05b_fx_flows.py nf2_avg_l05 0.05 3 $B,nf_sales > ../output/fxf_nf2_avg_l05.log 2>&1 &
wait
echo finished
