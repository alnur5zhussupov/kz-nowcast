"""Do the official flow data predict USD/KZT? Direct regressions on month-end rates.

y = 100 * log(rate[t+h] / rate[t]) on data known at the start of t+1. Coefficients are
re-estimated each month on an expanding window, and the forecast is scored in tenge
against no change. The specifications are fixed here, before looking at the results.

Output: output/fxd_oos.csv (out of sample), output/fxd_insample.csv (full-sample slopes).
"""
import warnings

import numpy as np
import pandas as pd

import vintage as V

warnings.filterwarnings("ignore")
OUT = V.ROOT / "output"
MIN_OBS = 24

panel, _ = V.load()
mk = pd.read_csv(V.PROC / "markets.csv", index_col=0)
mk.index = pd.PeriodIndex(mk.index, freq="M")
fl = pd.read_csv(V.PROC / "flows.csv", index_col=0)
fl.index = pd.PeriodIndex(fl.index, freq="M")
spot = pd.read_csv(V.ROOT / "data" / "raw" / "nbk_usdkzt.csv", index_col=0, parse_dates=True)["usdkzt"]
eom = spot.groupby(spot.index.to_period("M")).last().loc[:"2026-10"]
lfx = 100 * np.log(eom)

X = pd.DataFrame(index=lfx.index)
X["nr_flow"] = fl["nr_flow_usd"]
X["nr_flow3"] = fl["nr_flow_usd"].rolling(3).sum()
# Publication dates are not on record, and on 7 Nov 2026 the latest figure was for September.
# The _l1 versions assume a one-month delay, the others assume publication within days.
X["nr_flow_l1"] = X["nr_flow"].shift(1)
X["nr_flow3_l1"] = X["nr_flow3"].shift(1)
X["interv"] = fl["interv"]
X["nr_share"] = fl["nr_share"]
X["nf"] = fl["nf_sales"]
X["nf_chg"] = fl["nf_sales"].diff()
X["nf_plan"] = fl["nf_sales_plan"].shift(-1)
X["nbk"] = fl["nbk_sales"]
X["brent"] = 100 * np.log(panel["brent"]).diff()
X["rub"] = 100 * np.log(mk["usdrub"]).diff()
X["dxy"] = 100 * np.log(mk["dxy"]).diff()
X["mom"] = lfx.diff()

SPECS = {
    "const": [],
    "nonres_flow": ["nr_flow"],
    "nonres_flow_l1": ["nr_flow_l1"],
    "nonres_flow_3m": ["nr_flow3"],
    "nonres_flow_3m_l1": ["nr_flow3_l1"],
    "nonres_share": ["nr_share"],
    "interventions": ["interv"],
    "nf_sales": ["nf"],
    "nf_change": ["nf_chg"],
    "nf_plan": ["nf_plan"],
    "nbk_total": ["nbk"],
    "nonres_and_nbk": ["nr_flow3_l1", "nbk"],
    "markets": ["brent", "rub", "dxy"],
    "markets_and_flows": ["brent", "rub", "dxy", "nr_flow3_l1", "nbk"],
}


def nw_se(u, Z, lags):
    """Newey-West standard errors of OLS coefficients."""
    n = len(u)
    S = Z * u[:, None]
    V_ = S.T @ S
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        G = S[l:].T @ S[:-l]
        V_ += w * (G + G.T)
    Bread = np.linalg.inv(Z.T @ Z)
    return np.sqrt(np.diag(Bread @ V_ @ Bread)) * np.sqrt(n / max(n - Z.shape[1], 1))


def dm(e_model, e_base, h):
    """Harvey-Leybourne-Newbold corrected DM test on absolute errors. Negative favours the model."""
    d = np.abs(e_model) - np.abs(e_base)
    n = len(d)
    u = d - d.mean()
    v = u @ u / n
    for l in range(1, h):
        v += 2 * (1 - l / h) * (u[l:] @ u[:-l]) / n
    stat = d.mean() / np.sqrt(v / n) if v > 0 else np.nan
    return stat * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)


insample, oos = [], []
for h in (1, 2, 3):
    y = (lfx.shift(-h) - lfx).rename("y")
    for name, cols in SPECS.items():
        D = pd.concat([y, X[cols]], axis=1).dropna()
        if cols:
            Z = np.column_stack([np.ones(len(D)), D[cols].values])
            b = np.linalg.lstsq(Z, D.y.values, rcond=None)[0]
            u = D.y.values - Z @ b
            se = nw_se(u, Z, max(h, 3))
            for j, c in enumerate(cols):
                sd = D[c].std()
                insample.append(dict(h=h, spec=name, var=c, n=len(D), first=str(D.index[0]), slope=b[j + 1], t=b[j + 1] / se[j + 1],
                                     effect_1sd_pct=b[j + 1] * sd, r2=1 - u @ u / ((D.y - D.y.mean()) @ (D.y - D.y.mean()))))
        rows = []
        for t in D.index:
            if t < pd.Period("2022-01", "M"):
                continue
            # Only outcomes known at t may enter the estimation.
            tr = D[D.index <= t - h]
            if len(tr) < MIN_OBS:
                continue
            Zt = np.column_stack([np.ones(len(tr))] + [tr[c].values for c in cols])
            bt = np.linalg.lstsq(Zt, tr.y.values, rcond=None)[0]
            f = bt[0] + sum(bt[j + 1] * D.loc[t, c] for j, c in enumerate(cols))
            # The slope alone: the estimated drift adds noise, so this gives the flow signal its best chance.
            s = sum(bt[j + 1] * (D.loc[t, c] - tr[c].mean()) for j, c in enumerate(cols))
            rows.append(dict(origin=t, f=f, s=s, y=D.loc[t, "y"], base=eom[t]))
        if not rows:
            continue
        r = pd.DataFrame(rows)
        e_m = r.base * np.exp(r.f / 100) - r.base * np.exp(r.y / 100)
        e_n = r.base - r.base * np.exp(r.y / 100)
        e_s = r.base * np.exp(r.s / 100) - r.base * np.exp(r.y / 100)
        oos.append(dict(h=h, spec=name, n=len(r), first=str(r.origin.iloc[0]), mae=float(e_m.abs().mean()), mae_nochange=float(e_n.abs().mean()),
                        dm=float(dm(e_m.values, e_n.values, h)), hit=float(np.mean(np.sign(r.f) == np.sign(r.y))),
                        mae_slope=float(e_s.abs().mean()), dm_slope=float(dm(e_s.values, e_n.values, h)) if cols else np.nan))
# Same-month link: does a flow explain the move in the month it happens? Not a forecast.
for name, c in [("nonres_flow", "nr_flow"), ("nf_sales", "nf"), ("nbk_total", "nbk"), ("interventions", "interv")]:
    D = pd.concat([lfx.diff().rename("y"), X[c]], axis=1).dropna()
    Z = np.column_stack([np.ones(len(D)), D[c].values])
    b = np.linalg.lstsq(Z, D.y.values, rcond=None)[0]
    u = D.y.values - Z @ b
    se = nw_se(u, Z, 3)
    insample.append(dict(h=0, spec=name, var=c, n=len(D), first=str(D.index[0]), slope=b[1], t=b[1] / se[1], effect_1sd_pct=b[1] * D[c].std(),
                         r2=1 - u @ u / ((D.y - D.y.mean()) @ (D.y - D.y.mean()))))
oos = pd.DataFrame(oos)
oos["ratio"] = oos.mae / oos.mae_nochange
oos["ratio_slope"] = oos.mae_slope / oos.mae_nochange
oos.round(3).to_csv(OUT / "fxd_oos.csv", index=False)
ins = pd.DataFrame(insample)
ins.round(3).to_csv(OUT / "fxd_insample.csv", index=False)
print(oos.round(2).to_string(index=False))
print(ins[(ins.h == 0) | ins.spec.isin(["nonres_flow", "nonres_flow_l1", "nonres_flow_3m", "nf_sales", "nf_plan", "nbk_total", "interventions"])].round(2).to_string(index=False))
