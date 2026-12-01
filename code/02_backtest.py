"""Pseudo-real-time backtest, 2019Q1 to 2026Q2.

Parameters are re-estimated each December on what was available then and held
fixed for the next year, which mirrors how the live nowcast runs. Data are the
latest vintage cut at estimated release dates, so past revisions are NOT
reproduced: the official history was revised in the recent move to discrete
quarterly accounts, and earlier first estimates are not archived in these tables.

Usage: python3 02_backtest.py [label] [lam] [mu] [covid:0/1] [drop,vars]
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import vintage as V
from mfbvar import MFBVAR

OUT = V.ROOT / "output"
OUT.mkdir(exist_ok=True)
ORIGINS = [-60, -30, 0, 15, 30, 60, 95]  # days from quarter end

LAGS = int(os.environ.get("LAGS", 6))
label = sys.argv[1] if len(sys.argv) > 1 else "base"
lam = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2
mu = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
use_covid = bool(int(sys.argv[4])) if len(sys.argv) > 4 else True
drop = sys.argv[5].split(",") if len(sys.argv) > 5 and sys.argv[5] else None

panel, gdp = V.load()
truth = 100 * np.log(gdp["gdp_sa"])
rows = []
n = len(V.VARS)

for year in range(2019, 2027):
    cut = pd.Timestamp(f"{year - 1}-12-31")
    base_drop = list(drop or [])
    est = V.build(panel, gdp, cut, f"{year - 1}-12", drop=base_drop or None)
    # The indicator starts in 2021, so it enters once it has two years of history.
    year_drop = base_drop + (["stei"] if "stei" not in base_drop and est["stei"].notna().sum() < 24 else [])
    est = V.build(panel, gdp, cut, f"{year - 1}-12", drop=year_drop)
    est_y = est.values
    sc = V.scales(est.index) if use_covid else np.ones(len(est))
    keep = [i for i, v in enumerate(V.VARS) if v not in year_drop]
    est_y = est_y[:, keep]
    m = MFBVAR(est_y.shape[1], 0, p=LAGS, lam=lam, mu=mu, seed=year + int(os.environ.get("SEED_OFFSET", 0)))
    m.fit(est_y, sc, n_iter=int(os.environ.get("N_ITER", 3000)), burn=1000, thin=8)
    print(f"estimated through {cut.date()}, {len(m.draws)} draws", flush=True)

    for q in pd.period_range(f"{year}Q1", f"{year}Q4", freq="Q"):
        if q not in truth.index:
            continue
        qend = q.to_timestamp(how="end").normalize()
        for off in ORIGINS:
            asof = qend + pd.Timedelta(days=off)
            D = V.build(panel, gdp, asof, str(q.asfreq("M", how="end")), drop=year_drop)
            Y = D.values[:, keep]
            s = V.scales(D.index) if use_covid else np.ones(len(D))
            P = m.nowcast_paths(Y, s, n_draws=int(os.environ.get("N_DRAWS", 100)))
            Q = V.to_quarters(P, D.index)
            # Compare with the previous quarter as the model sees it on this date.
            qoq = Q[q] - Q[q - 1]
            yoy = Q[q] - Q[q - 4]
            rows.append(
                dict(
                    quarter=str(q), origin=off, asof=asof.date(),
                    qoq=np.median(qoq), qoq_lo=np.percentile(qoq, 10), qoq_hi=np.percentile(qoq, 90),
                    yoy=np.median(yoy), yoy_lo=np.percentile(yoy, 10), yoy_hi=np.percentile(yoy, 90),
                    qoq_true=truth[q] - truth[q - 1],
                    yoy_true=gdp.loc[q, "gdp_yoy"] - 100,
                )
            )
    print(f"  {year} done", flush=True)

pd.DataFrame(rows).to_csv(OUT / f"backtest_{label}.csv", index=False)
print("saved", OUT / f"backtest_{label}.csv")
