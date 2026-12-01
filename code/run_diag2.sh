#!/bin/sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
cd "$(dirname "$0")"
V7=usdkzt,brent,cpi,dxy,vix,us10y,usdrub
V4=usdkzt,brent,dxy,usdrub
python3 05_fx.py s7l2 0.2 3 $V7 > ../output/fx_s7l2.log 2>&1 &
python3 05_fx.py s7l05 0.05 3 $V7 > ../output/fx_s7l05.log 2>&1 &
python3 05_fx.py s7l02 0.02 3 $V7 > ../output/fx_s7l02.log 2>&1 &
python3 05_fx.py s4l2 0.2 3 $V4 > ../output/fx_s4l2.log 2>&1 &
python3 05_fx.py s4l05 0.05 3 $V4 > ../output/fx_s4l05.log 2>&1 &
python3 05_fx.py s4l02 0.02 3 $V4 > ../output/fx_s4l02.log 2>&1 &
S=stei,ip_ru,ip_cn,brent,usdkzt
SEED_OFFSET=100 python3 02_backtest.py d_small_s2 0.2 1 1 $S > ../output/bt_d_small_s2.log 2>&1 &
python3 02_backtest.py d_small_st 0.2 1 1 ip_ru,ip_cn,brent,usdkzt > ../output/bt_d_small_st.log 2>&1 &
wait
echo finished
