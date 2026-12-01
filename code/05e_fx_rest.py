"""The post's remaining hypotheses: relative rates, the bond market and the calendar.

Direct regressions on month-end rates, as in 05c_fx_direct.py, with coefficients re-estimated
each month. Sample from the 2015 float, because the managed regime before it has no comparable
monthly moves. The specifications are fixed here, before looking at the results.

Output: output/fxe_oos.csv, output/fxe_insample.csv, output/fxe_seasonal.csv
"""
import warnings

import numpy as np
import pandas as pd
from scipy import stats

import vintage as V
from fxtests import dm, nw_se

warnings.filterwarnings("ignore")
OUT = V.ROOT / "output"
FIRST = pd.Period("2015-10", "M")
TAX = {2, 5, 8, 11}  # quarterly tax payments fall due around the 25th of these months
fl = pd.read_csv(V.PROC / "flows.csv", index_col=0)
fl.index = pd.PeriodIndex(fl.index, freq="M")
spot = pd.read_csv(V.ROOT / "data" / "raw" / "nbk_usdkzt.csv", index_col=0, parse_dates=True)["usdkzt"]
eom = spot.groupby(spot.index.to_period("M")).last().loc[:"2026-10"]
lfx = 100 * np.log(eom)

X = pd.DataFrame(index=lfx.index)
X["spread_short"] = fl.spread_short
X["spread_long"] = fl.spread_long
X["spread_chg3"] = fl.spread_short.diff(3)
# Bond market figures arrive around the 10th of the next month, hence the lag of one month.
X["stock_g3"] = (100 * np.log(fl.gs_stock).diff(3)).shift(1)
lt = np.log(fl.gs_turn)
X["turn_dev"] = (lt - lt.rolling(12).mean()).shift(1)
X["placed"] = (fl.gs_placed / 1000).shift(1)
mon = pd.Series(X.index.month, index=X.index)


def tax_count(h):
    """Tax-payment months among the months the forecast covers."""
    return pd.Series([sum(((m + k - 1) % 12 + 1) in TAX for k in range(1, h + 1)) for m in mon], index=X.index, dtype=float)


SPECS = {
    "spread_short": ["spread_short"], "spread_long": ["spread_long"], "spread_change": ["spread_chg3"],
    "bond_stock": ["stock_g3"], "bond_turnover": ["turn_dev"], "bond_placed": ["placed"],
    "calendar_tax": ["tax"], "calendar_months": [f"m{i}" for i in range(1, 12)],
}


def run(h, window):
    y = (lfx.shift(-h) - lfx).rename("y")
    Xh = X.copy()
    Xh["tax"] = tax_count(h)
    for i in range(1, 12):
        Xh[f"m{i}"] = (mon == i).astype(float)
    out, ins = [], []
    for name, cols in SPECS.items():
        if name == "calendar_tax" and h == 3:
            continue  # every three-month window holds exactly one such month
        D = pd.concat([y, Xh[cols]], axis=1).dropna()
        D = D[D.index >= FIRST]
        Z = np.column_stack([np.ones(len(D)), D[cols].values])
        b = np.linalg.lstsq(Z, D.y.values, rcond=None)[0]
        u = D.y.values - Z @ b
        se = nw_se(u, Z, max(h, 3))
        r2 = 1 - u @ u / ((D.y - D.y.mean()) @ (D.y - D.y.mean()))
        if len(cols) == 1:
            c = cols[0]
            ins.append(dict(h=h, spec=name, n=len(D), first=str(D.index[0]), slope=b[1], t=b[1] / se[1], effect_1sd_pct=b[1] * D[c].std(), r2=r2))
        rows = []
        min_obs = 36 if name == "calendar_months" else 24
        for t in D.index:
            if t < window:
                continue
            tr = D[D.index <= t - h]
            if len(tr) < min_obs:
                continue
            Zt = np.column_stack([np.ones(len(tr))] + [tr[c].values for c in cols])
            bt = np.linalg.lstsq(Zt, tr.y.values, rcond=None)[0]
            s = sum(bt[j + 1] * (D.loc[t, c] - tr[c].mean()) for j, c in enumerate(cols))
            f = bt[0] + sum(bt[j + 1] * D.loc[t, c] for j, c in enumerate(cols))
            rows.append(dict(origin=t, s=s, f=f, y=D.loc[t, "y"], base=eom[t]))
        if len(rows) < 12:
            continue
        r = pd.DataFrame(rows)
        act = r.base * np.exp(r.y / 100)
        e_s, e_f, e_n = r.base * np.exp(r.s / 100) - act, r.base * np.exp(r.f / 100) - act, r.base - act
        out.append(dict(h=h, spec=name, window=str(window), first=str(r.origin.iloc[0]), n=len(r), mae_slope=e_s.abs().mean(), mae_full=e_f.abs().mean(), mae_nochange=e_n.abs().mean(),
                        ratio_slope=e_s.abs().mean() / e_n.abs().mean(), dm_slope=dm(e_s.values, e_n.values, h)))
    return out, ins


oos, ins = [], []
for h in (1, 2, 3):
    for w in (pd.Period("2019-01", "M"), pd.Period("2022-01", "M")):
        a, b = run(h, w)
        oos += a
        if w == pd.Period("2019-01", "M"):
            ins += b
oos, ins = pd.DataFrame(oos), pd.DataFrame(ins)
oos.round(3).to_csv(OUT / "fxe_oos.csv", index=False)
ins.round(3).to_csv(OUT / "fxe_insample.csv", index=False)

# The short spread has the strongest full-sample link of anything tried, so test what that link rests on.
rob = []
mom3 = lfx.diff(3)
for h in (1, 2, 3):
    y = lfx.shift(-h) - lfx
    for name, a, b, ctrl in [("2016-2026", "2016-01", "2026-10", False), ("без 2016 года", "2017-01", "2026-10", False), ("2016-2021", "2016-01", "2021-12", False),
                             ("2022-2026", "2022-01", "2026-10", False), ("с прошлым изменением курса", "2016-01", "2026-10", True)]:
        D = pd.DataFrame({"y": y, "x": X.spread_short, "m": mom3}).dropna().loc[a:b]
        Z = np.column_stack([np.ones(len(D)), D.x.values] + ([D.m.values] if ctrl else []))
        c = np.linalg.lstsq(Z, D.y.values, rcond=None)[0]
        u = D.y.values - Z @ c
        se = nw_se(u, Z, max(h, 3))
        rob.append(dict(h=h, sample=name, n=len(D), slope=c[1], t=c[1] / se[1], t_mom=(c[2] / se[2] if ctrl else np.nan)))
rob = pd.DataFrame(rob)
rob.round(3).to_csv(OUT / "fxe_spread_robust.csv", index=False)
now = X.spread_short.dropna()
D3 = pd.DataFrame({"y": lfx.shift(-3) - lfx, "x": X.spread_short}).dropna()
b3 = np.polyfit(D3.x, D3.y, 1)[0]
print("Spread now", round(now.iloc[-1], 2), "mean", round(D3.x.mean(), 2), "sd", round(D3.x.std(), 2), "slope h3", round(b3, 2), "implied 3-month change %", round(b3 * (now.iloc[-1] - D3.x.mean()), 2))
print(rob.round(2).to_string(index=False))

# Seasonal profile of the monthly change since the float, with and without the 2022 shock months.
d = lfx.diff().dropna()
d = d[d.index >= FIRST]
g = d.groupby(d.index.month)
sea = pd.DataFrame({"mean": g.mean(), "median": g.median(), "n": g.size(), "up_share": g.apply(lambda s: (s > 0).mean())})
sea["t"] = g.mean() / (g.std() / np.sqrt(g.size()))
sea.index.name = "month"
sea.round(3).to_csv(OUT / "fxe_seasonal.csv")
f_stat, f_p = stats.f_oneway(*[s.values for _, s in g])
kw_stat, kw_p = stats.kruskal(*[s.values for _, s in g])
tax = d[d.index.month.isin(TAX)]
oth = d[~d.index.month.isin(TAX)]
pd.set_option("display.width", 200, "display.max_rows", 200)
print(oos.round(2).to_string(index=False))
print(ins.round(2).to_string(index=False))
print(sea.round(2).to_string())
sum_cal = dict(f_p=f_p, kw_p=kw_p, tax_mean=tax.mean(), oth_mean=oth.mean(), welch_p=stats.ttest_ind(tax, oth, equal_var=False).pvalue, n_months=len(d))
pd.DataFrame([sum_cal]).round(3).to_csv(OUT / "fxe_calendar.csv", index=False)
print("Equal months: F", round(f_stat, 2), "p", round(f_p, 3), " Kruskal p", round(kw_p, 3))
print("Tax months mean", round(tax.mean(), 2), "median", round(tax.median(), 2), "n", len(tax), " other mean", round(oth.mean(), 2), "median", round(oth.median(), 2), "n", len(oth), " Welch p", round(stats.ttest_ind(tax, oth, equal_var=False).pvalue, 3))
