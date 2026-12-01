"""USD/KZT forecasts for the average of the next 1, 2 and 3 months, from a monthly BVAR.

Scored from 2019 with parameters re-estimated every December, against two naive
forecasts: no change from last month's average and from the last month-end rate.
Tighter priors (small lam) pull the forecast toward no change.

Usage: python3 05_fx.py <label> <lam> <lags> <var,var,...> [asof]
"""
import json
import sys

import numpy as np
import pandas as pd

import vintage as V
from mfbvar import MFBVAR

OUT = V.ROOT / "output"
label, lam, lags = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
SAT = sys.argv[4].split(",")
ASOF = pd.Timestamp(sys.argv[5] if len(sys.argv) > 5 else "2026-11-07")
panel, gdp = V.load()
mk = pd.read_csv(V.PROC / "markets.csv", index_col=0)
mk.index = pd.PeriodIndex(mk.index, freq="M")
spot = pd.read_csv(V.ROOT / "data" / "raw" / "nbk_usdkzt.csv", index_col=0, parse_dates=True)["usdkzt"]
eom = spot.groupby(spot.index.to_period("M")).last()
fx = panel["usdkzt"].dropna()


def sat_build(asof, end):
    last = (pd.Timestamp(asof) - pd.offsets.MonthEnd(1)).to_period("M")
    idx = pd.period_range(V.START, end, freq="M")
    out = pd.DataFrame(index=idx, columns=SAT, dtype=float)
    for v in SAT:
        if v == "usdkzt":
            s = fx
        elif v in panel:
            s = panel[v].dropna()
        else:
            s = mk[v].dropna()
        s = s[s.index <= last]
        if v == "cpi":
            s = V.seasonally_adjust(s)
        out[v] = (s if v == "us10y" else 100 * np.log(s)).reindex(idx)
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
for year in range(2019, 2027):
    m = fit(f"{year - 1}-12-31", year)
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
                                 hi=np.percentile(d, 90), actual=fx[t], rw_avg=fx[last], rw_eom=eom.get(last, np.nan),
                                 eom_actual=eom.get(t, np.nan)))
bt = pd.DataFrame(rows)
bt["fc_anch"] = bt.rw_eom * bt.fc / bt.rw_avg  # model's implied change applied to the month-end rate
bt.to_csv(OUT / f"fx_bt_{label}.csv", index=False)
last, x = forecast(m, ASOF)
live = {str(last + h): dict(median=float(np.median(x[:, h - 1])), lo80=float(np.percentile(x[:, h - 1], 10)),
                            hi80=float(np.percentile(x[:, h - 1], 90))) for h in (1, 2, 3)}
json.dump(live, open(OUT / f"fx_live_{label}.json", "w"), indent=1)
print("done", label)
