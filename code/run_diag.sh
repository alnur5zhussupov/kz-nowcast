#!/bin/sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
cd "$(dirname "$0")"
python3 02_backtest.py d_stab 0.2 1 1 stei > ../output/bt_d_stab.log 2>&1 &
LAGS=3 python3 02_backtest.py d_p3 0.2 1 1 stei > ../output/bt_d_p3.log 2>&1 &
LAGS=3 python3 02_backtest.py d_p3l4 0.4 1 1 stei > ../output/bt_d_p3l4.log 2>&1 &
python3 02_backtest.py d_l4 0.4 1 1 stei > ../output/bt_d_l4.log 2>&1 &
python3 02_backtest.py d_nobrent 0.2 1 1 stei,brent > ../output/bt_d_nobrent.log 2>&1 &
python3 02_backtest.py d_noext 0.2 1 1 stei,ip_ru,ip_cn > ../output/bt_d_noext.log 2>&1 &
python3 02_backtest.py d_small 0.2 1 1 stei,ip_ru,ip_cn,brent,usdkzt > ../output/bt_d_small.log 2>&1 &
python3 02_backtest.py d_small4 0.4 1 1 stei,ip_ru,ip_cn,brent,usdkzt > ../output/bt_d_small4.log 2>&1 &
wait
echo finished
