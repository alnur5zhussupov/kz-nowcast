"""Live nowcast: estimate once, then run the fixed parameters on each Friday's data.

Usage: python3 04_nowcast.py 2026-11-07

Output (output/):
  nowcast_latest.json   headline numbers for the page
  nowcast_weekly.csv    estimate per Friday, reconstructed from estimated release lags
  news_weekly.csv       each Friday's change in the Q4 and Q3 estimates, by data group
"""
import json
import pickle
import sys

import numpy as np
import pandas as pd

import vintage as V
from mfbvar import MFBVAR

OUT = V.ROOT / "output"
ASOF = pd.Timestamp(sys.argv[1] if len(sys.argv) > 1 else pd.Timestamp.today().date())
END = "2026-12"
EST_CUT = "2025-12-31"
Q3, Q4 = pd.Period("2026Q3", "Q"), pd.Period("2026Q4", "Q")

panel, gdp = V.load()


def fitted():
    f = OUT / "params_2025.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    est = V.build(panel, gdp, EST_CUT, "2025-12")[V.MODEL_VARS]
    # Pool four chains. In the backtest a single chain's error moved by up to 0.4 pp between
    # seeds, while averaging two chains brought it near the better one.
    m = None
    for seed in (2025, 2525, 3025, 3525):
        c = MFBVAR(len(V.MODEL_VARS), 0, p=6, lam=0.2, mu=1.0, seed=seed)
        c.fit(est.values, V.scales(est.index), n_iter=6000, burn=1000, thin=8)
        if m is None:
            m = c
        else:
            m.draws += c.draws
    pickle.dump(m, open(f, "wb"))
    return m


m = fitted()


def summarise(paths, idx):
    Q = V.to_quarters(paths, idx)
    return Q


def stats(x):
    return dict(median=float(np.median(x)), lo50=float(np.percentile(x, 25)), hi50=float(np.percentile(x, 75)),
                lo80=float(np.percentile(x, 10)), hi80=float(np.percentile(x, 90)))


def run(asof):
    D = V.build(panel, gdp, asof, END)[V.MODEL_VARS]
    # Same random numbers each week, so a change in the estimate comes from the data.
    m.rng = np.random.default_rng(12345)
    P = m.nowcast_paths(D.values, V.scales(D.index), n_draws=1000)
    return D, V.to_quarters(P, D.index)


def mean_q(D):
    P = m.nowcast_paths(D.values, V.scales(D.index), n_draws=300, simulate_paths=False)
    return V.to_quarters(P, D.index)


# Weekly path of the estimates.
fridays = pd.date_range("2026-07-03", ASOF, freq="W-FRI")
weekly, news = [], []
prev_D = None
for fr in fridays:
    D, Q = run(fr)
    row = {"friday": fr.date()}
    for name, q in [("q3", Q3), ("q4", Q4)]:
        s = stats(Q[q] - Q[q - 1])
        row.update({f"{name}_{k}": v for k, v in s.items()})
        row[f"{name}_yoy"] = float(np.median(Q[q] - Q[q - 4]))
    weekly.append(row)
    if prev_D is not None:
        cur = prev_D.copy()
        base = mean_q(cur)
        for group, vs in V.GROUPS.items():
            nxt = cur.copy()
            for v in vs:
                nxt[v] = D[v]
            after = mean_q(nxt)
            news.append({
                "friday": fr.date(), "group": group,
                "q3": float(np.mean((after[Q3] - after[Q3 - 1]) - (base[Q3] - base[Q3 - 1]))),
                "q4": float(np.mean((after[Q4] - after[Q4 - 1]) - (base[Q4] - base[Q4 - 1]))),
            })
            cur, base = nxt, after
    prev_D = D

weekly = pd.DataFrame(weekly)
news = pd.DataFrame(news)
weekly.to_csv(OUT / "nowcast_weekly.csv", index=False)
news.to_csv(OUT / "news_weekly.csv", index=False)

# Headline on the requested date.
D, Q = run(ASOF)
hist = 100 * np.log(gdp["gdp_sa"])
years = {}
for y in (2025, 2026):
    qs = [pd.Period(f"{y}Q{i}", "Q") for i in range(1, 5)]
    years[y] = np.mean([np.exp(Q[q] / 100) for q in qs], axis=0)
annual = 100 * (years[2026] / years[2025] - 1)
out = {
    "asof": str(ASOF.date()),
    "q3_qoq": stats(Q[Q3] - Q[Q3 - 1]), "q4_qoq": stats(Q[Q4] - Q[Q4 - 1]),
    "q3_yoy": stats(100 * (np.exp((Q[Q3] - Q[Q3 - 4]) / 100) - 1)),
    "q4_yoy": stats(100 * (np.exp((Q[Q4] - Q[Q4 - 4]) / 100) - 1)),
    "annual_2026": stats(annual),
    "latest_data": {v: str(D[v].last_valid_index()) for v in V.MODEL_VARS},
}
json.dump(out, open(OUT / "nowcast_latest.json", "w"), indent=1)
print(json.dumps(out, indent=1))
print(weekly[["friday", "q3_median", "q3_lo80", "q3_hi80", "q4_median", "q4_lo80", "q4_hi80"]].tail(8).round(2).to_string(index=False))
print(news[news.friday == fridays[-1].date()].round(3).to_string(index=False))
sq = news.groupby("friday")[["q3", "q4"]].sum()
print("news sum vs change in mean, last week check:", sq.tail(1).round(3).to_dict("records"))
