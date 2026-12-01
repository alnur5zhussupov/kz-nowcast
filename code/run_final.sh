#!/bin/sh
# Higher-precision backtests of the two candidate specifications, two seeds each.
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 N_ITER=6000 N_DRAWS=300
cd "$(dirname "$0")"
OFF=ip_ru,ip_cn,brent,usdkzt
SEED_OFFSET=0 python3 02_backtest.py final_a 0.2 1 1 $OFF > ../output/bt_final_a.log 2>&1 &
SEED_OFFSET=500 python3 02_backtest.py final_b 0.2 1 1 $OFF > ../output/bt_final_b.log 2>&1 &
SEED_OFFSET=0 python3 02_backtest.py nost_a 0.2 1 1 stei,$OFF > ../output/bt_nost_a.log 2>&1 &
SEED_OFFSET=500 python3 02_backtest.py nost_b 0.2 1 1 stei,$OFF > ../output/bt_nost_b.log 2>&1 &
wait
echo finished
