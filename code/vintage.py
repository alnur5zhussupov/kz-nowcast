"""Assemble the model's data matrix as it would have looked on a given date."""
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

# Days after the end of the reference month until release. Read off the bureau's
# file dates, the National Bank's survey date and the sources' typical lags.
# The World Bank lags are estimates, since its update dates are not archived.
RELEASE_LAG = {
    "ip_kz": 16,
    "retail": 12,
    "pipeline": 12,
    "bai": -5,
    "cpi": 2,
    "usdkzt": 1,
    "brent": 5,
    "ip_ru": 45,
    "ip_cn": 45,
    "stei": 14,
}
GDP_LAG = 100  # days after quarter end; Q2 2026 appeared in this table in Oct-Nov 2026
# The sources publish these unadjusted. The indicator is chained from y/y rates, so any
# error in a calendar month's rate stays in that month for good and builds a false
# seasonal pattern; it needs adjusting too. Same for production from 2021 (see build).
TO_ADJUST = ["retail", "pipeline", "cpi", "stei"]
CHAINED_FROM = {"ip_kz": pd.Period("2021-01", "M")}
LEVEL_VARS = ["bai"]  # used as levels, everything else as 100*log
VARS = ["gdp", "ip_kz", "retail", "pipeline", "bai", "cpi", "usdkzt", "brent", "ip_ru", "ip_cn", "stei"]
GROUPS = {
    "GDP release": ["gdp"],
    "Production and pipelines": ["ip_kz", "pipeline"],
    "Retail": ["retail"],
    "Survey": ["bai"],
    "Prices": ["cpi"],
    "Short-term indicator": ["stei"],
}
# Variables in the live GDP model. Oil price and the exchange rate sit in the separate
# USD/KZT model: real GDP follows oil volumes (pipelines, production), and both price
# series raised forecast errors here. Foreign production comes only from the World Bank
# series, whose Kazakh counterpart turned out to be unreliable in 2026.
MODEL_VARS = ["gdp", "ip_kz", "retail", "pipeline", "bai", "cpi", "stei"]
START = "2010-01"
# Pandemic months are downweighted with fixed scales, in the spirit of Lenza and Primiceri (2022).
COVID_SCALE = {"2020-03": 3, "2020-04": 6, "2020-05": 5, "2020-06": 3, "2020-07": 2, "2020-08": 1.5}


def load():
    panel = pd.read_csv(PROC / "panel_nsa.csv", index_col=0)
    panel.index = pd.PeriodIndex(panel.index, freq="M")
    gdp = pd.read_csv(PROC / "gdp_q.csv", index_col=0)
    gdp.index = pd.PeriodIndex(gdp.index, freq="Q")
    return panel, gdp


def release_date(month, var):
    return month.to_timestamp(how="end").normalize() + pd.Timedelta(days=RELEASE_LAG[var])


def gdp_release_date(q):
    return q.to_timestamp(how="end").normalize() + pd.Timedelta(days=GDP_LAG)


def seasonally_adjust(s):
    """Robust STL on the log of the data available on the vintage date."""
    ls = np.log(s.dropna())
    full = ls.reindex(pd.period_range(ls.index[0], ls.index[-1], freq="M"))
    # STL needs a contiguous series: fill interior gaps for the fit, then leave them missing.
    filled = full.interpolate()
    fit = STL(filled.values, period=12, robust=True, seasonal=13).fit()
    return np.exp(filled - fit.seasonal)[full.notna()]


def build(panel, gdp, asof, end_month, drop=None, exclude_after=None):
    """Data matrix for release date `asof`, running to `end_month`.

    drop: variables hidden from this vintage (for sensitivity checks).
    exclude_after: {var: Period} hides observations after that month, used to add
    a week's releases one group at a time in the news decomposition.
    """
    asof = pd.Timestamp(asof)
    idx = pd.period_range(START, end_month, freq="M")
    out = pd.DataFrame(index=idx, columns=VARS, dtype=float)
    for v in VARS[1:]:
        s = panel[v].dropna()
        s = s[[release_date(m, v) <= asof for m in s.index]]
        if exclude_after and v in exclude_after:
            s = s[s.index <= exclude_after[v]]
        if v in TO_ADJUST and len(s) >= 24:
            s = seasonally_adjust(s)
        elif v in CHAINED_FROM:
            cut = CHAINED_FROM[v]
            post = s[s.index >= cut]
            if len(post) >= 24:
                s = pd.concat([s[s.index < cut], seasonally_adjust(post)])
        x = s if v in LEVEL_VARS else 100 * np.log(s)
        out[v] = x.reindex(idx)
    g = gdp["gdp_sa"].dropna()
    g = g[[gdp_release_date(q) <= asof for q in g.index]]
    if exclude_after and "gdp" in exclude_after:
        g = g[g.index <= exclude_after["gdp"]]
    for q, val in g.items():
        m = q.asfreq("M", how="end")
        if m in out.index:
            out.loc[m, "gdp"] = 100 * np.log(val)
    if drop:
        out[drop] = np.nan
    return out


def scales(idx):
    s = np.ones(len(idx))
    for k, v in COVID_SCALE.items():
        p = pd.Period(k, "M")
        if p in idx:
            s[idx.get_loc(p)] = v
    return s


def to_quarters(paths, idx, q_idx=0):
    """Quarterly log GDP (x100) from monthly latent paths. Complete quarters only."""
    q = idx.asfreq("Q")
    res = {}
    for qq in q.unique():
        pos = np.where(q == qq)[0]
        if len(pos) == 3:
            res[qq] = paths[..., pos, q_idx].mean(axis=-1)
    return res
