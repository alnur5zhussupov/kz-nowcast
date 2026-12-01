"""Is the rate spread's link with USD/KZT real? A persistent regressor can give a large t by chance.

Circular-shift test: slide the FX changes against the spread by every possible offset. That keeps
the persistence of both series and breaks only their alignment. Also the forecast the link implies now.
Output: output/fxe_spread_test.csv
"""
import numpy as np
import pandas as pd

import vintage as V
from fxtests import nw_se

OUT = V.ROOT / "output"
fl = pd.read_csv(V.PROC / "flows.csv", index_col=0)
fl.index = pd.PeriodIndex(fl.index, freq="M")
spot = pd.read_csv(V.ROOT / "data" / "raw" / "nbk_usdkzt.csv", index_col=0, parse_dates=True)["usdkzt"]
eom = spot.groupby(spot.index.to_period("M")).last().loc[:"2026-10"]
lfx = 100 * np.log(eom)


def tstat(y, x, h):
    Z = np.column_stack([np.ones(len(x)), x])
    b = np.linalg.lstsq(Z, y, rcond=None)[0]
    return (b[1] / nw_se(y - Z @ b, Z, max(h, 3))[1]), b


rows = []
for v in ("spread_short", "spread_long"):
    for h in (1, 2, 3):
        D = pd.DataFrame({"y": lfx.shift(-h) - lfx, "x": fl[v]}).dropna()
        D = D[D.index >= pd.Period("2016-01", "M")]
        t0, b = tstat(D.y.values, D.x.values, h)
        # Skip offsets short enough to leave the overlapping changes partly aligned.
        shifts = [s for s in range(len(D)) if min(s, len(D) - s) > max(h, 6)]
        ts = np.array([tstat(np.roll(D.y.values, s), D.x.values, h)[0] for s in shifts])
        x_now = fl[v].dropna().iloc[-1]
        rows.append(dict(var=v, h=h, n=len(D), rho=D.x.autocorr(), t=t0, p_shift=float(np.mean(np.abs(ts) >= abs(t0))), n_shifts=len(shifts), t_shift_p95=float(np.percentile(np.abs(ts), 95)),
                         slope=b[1], spread_now=x_now, spread_mean=D.x.mean(), change_slope_only=b[1] * (x_now - D.x.mean()), change_with_drift=b[0] + b[1] * x_now,
                         level_slope_only=eom.iloc[-1] * np.exp(b[1] * (x_now - D.x.mean()) / 100), level_with_drift=eom.iloc[-1] * np.exp((b[0] + b[1] * x_now) / 100)))
R = pd.DataFrame(rows)
R.round(3).to_csv(OUT / "fxe_spread_test.csv", index=False)
pd.set_option("display.width", 220)
print(R.round(2).to_string(index=False))
print("rate at 31 Oct", eom.iloc[-1], "spot", spot.iloc[-1])
