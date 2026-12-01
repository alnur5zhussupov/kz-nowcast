"""USD/KZT BVAR with official flow data added: non-resident bonds, National Fund sales, NBK sales.

Same design as 05_fx.py, with two additions:
  * flow series enter in levels, and a series that starts late is simply missing before that;
  * TARGET=eom models the month-end rate instead of the monthly average, which is the horizon
    of the LinkedIn post and lets the model see the last rate before the forecast.

With PLAN=1 the National Bank's announced sales for the next month (known on day 3) are
fed in as an observation of nf_sales at t+1, a conditional forecast.

Usage: python3 05b_fx_flows.py <label> <lam> <lags> <var,var,...>
Env: TARGET=avg|eom, PLAN=0|1, FIRST_YEAR (default 2022), SEED_OFFSET, NR_LAG (default 1)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import vintage as V
from mfbvar import MFBVAR

OUT = V.ROOT / "output"
label, lam, lags = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
SAT = sys.argv[4].split(",")
ASOF = pd.Timestamp("2026-11-07")
TARGET = os.environ.get("TARGET", "avg")
PLAN = os.environ.get("PLAN", "0") == "1"
FIRST_YEAR = int(os.environ.get("FIRST_YEAR", 2022))
SEED_OFFSET = int(os.environ.get("SEED_OFFSET", 0))
NR_LAG = int(os.environ.get("NR_LAG", 1))  # months the non-resident figure arrives after the month it describes
LEVEL = {"us10y", "nr_share", "nf_sales", "mirror", "interv", "nbk_sales", "nf_sales_plan", "spread_short", "spread_long"}
# Published around the 10th of the next month or later, so unknown at the start of that month.
DELAYED = {"nr_share", "gs_stock", "gs_turn"}

panel, gdp = V.load()
mk = pd.read_csv(V.PROC / "markets.csv", index_col=0)
mk.index = pd.PeriodIndex(mk.index, freq="M")
fl = pd.read_csv(V.PROC / "flows.csv", index_col=0)
fl.index = pd.PeriodIndex(fl.index, freq="M")
spot = pd.read_csv(V.ROOT / "data" / "raw" / "nbk_usdkzt.csv", index_col=0, parse_dates=True)["usdkzt"]
eom = spot.groupby(spot.index.to_period("M")).last()
fx = panel["usdkzt"].dropna() if TARGET == "avg" else eom.loc[:"2026-10"]


def sat_build(asof, end):
    last = (pd.Timestamp(asof) - pd.offsets.MonthEnd(1)).to_period("M")
    idx = pd.period_range(V.START, end, freq="M")
    out = pd.DataFrame(index=idx, columns=SAT, dtype=float)
    for v in SAT:
        if v == "usdkzt":
            s = fx
        elif v in fl:
            s = fl[v].dropna()
        elif v in panel:
            s = panel[v].dropna()
        else:
            s = mk[v].dropna()
        s = s[s.index <= (last - NR_LAG if v in DELAYED else last)]
        out[v] = (s if v in LEVEL else 100 * np.log(s)).reindex(idx)
    if PLAN and "nf_sales" in SAT and last + 1 in fl.index and end != str(last):
        p = fl.loc[last + 1, "nf_sales_plan"]
        if pd.notna(p):
            out.loc[last + 1, "nf_sales"] = p
    return out


def fit(cut, seed):
    est = sat_build(pd.Timestamp(cut) + pd.Timedelta(days=3), str(pd.Timestamp(cut).to_period("M")))
    m = MFBVAR(len(SAT), -1, p=lags, lam=lam, mu=1.0, seed=seed)
    return m.fit(est.values, V.scales(est.index), n_iter=3000, burn=1000, thin=8)


def forecast(m, asof, h=3):
    last = (pd.Timestamp(asof) - pd.offsets.MonthEnd(1)).to_period("M")
    D = sat_build(asof, str(last + h))
    i = SAT.index("usdkzt")
    P = m.nowcast_paths(D.values, V.scales(D.index), n_draws=100)
    return last, np.exp(P[:, -h:, i] / 100)


rows = []
for year in range(FIRST_YEAR, 2027):
    m = fit(f"{year - 1}-12-31", year + SEED_OFFSET)
    for mon in range(1, 13):
        asof = pd.Timestamp(f"{year}-{mon:02d}-03")
        if asof > ASOF:
            continue
        last, x = forecast(m, asof)
        for h in (1, 2, 3):
            t = last + h
            if t in fx.index:
                d = x[:, h - 1]
                rows.append(dict(origin=str(last), h=h, target=str(t), fc=np.median(d), lo=np.percentile(d, 10),
                                 hi=np.percentile(d, 90), actual=fx[t], base=fx[last], rw_eom=eom.get(last, np.nan)))
bt = pd.DataFrame(rows)
# The model's implied change, applied to the last month-end rate. With TARGET=eom this is the forecast itself.
bt["fc_anch"] = bt.rw_eom * bt.fc / bt.base
bt.to_csv(OUT / f"fxf_bt_{label}.csv", index=False)
last, x = forecast(m, ASOF)
live = {str(last + h): dict(median=float(np.median(x[:, h - 1])), lo80=float(np.percentile(x[:, h - 1], 10)),
                            hi80=float(np.percentile(x[:, h - 1], 90))) for h in (1, 2, 3)}
json.dump(live, open(OUT / f"fxf_live_{label}.json", "w"), indent=1)
print("done", label)
