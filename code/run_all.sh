#!/bin/sh
# Runs every backtest and the FX script in parallel, one maths thread each.
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
cd "$(dirname "$0")"
python3 05_fx.py s4l05 0.05 3 usdkzt,brent,dxy,usdrub > ../output/fx_s4l05.log 2>&1 &
python3 02_backtest.py base 0.2 1 1 stei > ../output/bt_base.log 2>&1 &
python3 02_backtest.py stei 0.2 1 1 > ../output/bt_stei.log 2>&1 &
python3 02_backtest.py lam01 0.1 1 1 stei > ../output/bt_lam01.log 2>&1 &
python3 02_backtest.py lam04 0.4 1 1 stei > ../output/bt_lam04.log 2>&1 &
python3 02_backtest.py nocovid 0.2 1 0 stei > ../output/bt_nocovid.log 2>&1 &
python3 02_backtest.py mu03 0.2 0.3 1 stei > ../output/bt_mu03.log 2>&1 &
wait
echo finished
