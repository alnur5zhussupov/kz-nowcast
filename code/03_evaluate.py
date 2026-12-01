"""Score the backtests against simple benchmarks and the short-term indicator."""
import re
import warnings

import numpy as np
import pandas as pd

import vintage as V

warnings.filterwarnings("ignore")
OUT = V.ROOT / "output"
RAW = V.ROOT / "data" / "raw"


def rmse(e):
    return float(np.sqrt(np.nanmean(np.square(e))))


def real_nsa_gdp():
    d = pd.read_excel(RAW / "bns_284976.bin", sheet_name="2", header=None)
    row = d[d[0].astype(str).str.contains(r"^Gross domestic product by (?:final|end use)", regex=True, case=False)
            & d.iloc[:, 2:].notna().any(axis=1)].iloc[0]
    hdr = next(i for i in range(6) if str(d.iloc[i, 1]).strip().startswith("I quarter"))
    years = d.iloc[hdr - 1].ffill()
    out = {}
    for c in d.columns[1:]:
        q = str(d.iloc[hdr, c]).strip().split(" ")[0]
        if q in ("I", "II", "III", "IV") and pd.notna(row[c]):
            y = int(re.match(r"\d{4}", str(years[c]).strip()).group())
            out[pd.Period(f"{y}Q{['I','II','III','IV'].index(q)+1}", "Q")] = float(row[c])
    return pd.Series(out).sort_index()


def stei_implied_yoy():
    """Single-quarter y/y implied by the indicator's cumulative index.

    Weights are last year's real GDP by quarter, known when the indicator is released.
    """
    s = pd.read_csv(V.PROC / "stei.csv", index_col=0)
    s.index = pd.PeriodIndex(s.index, freq="M")
    g = real_nsa_gdp()
    out = {}
    for q in pd.period_range("2021Q1", "2026Q4", freq="Q"):
        m = q.asfreq("M", how="end")
        if m not in s.index or pd.isna(s.loc[m, "ytd_yoy"]):
            continue
        k = q.quarter
        w = [g.get(pd.Period(f"{q.year - 1}Q{j}", "Q")) for j in range(1, k + 1)]
        if any(x is None for x in w):
            continue
        cum = s.loc[m, "ytd_yoy"] * sum(w)
        if k > 1:
            prev = s.loc[pd.Period(f"{q.year}-{3 * (k - 1):02d}", "M"), "ytd_yoy"]
            cum -= prev * sum(w[:-1])
        out[q] = cum / w[-1]
    return pd.Series(out)


def main():
    _, gdp = V.load()
    lq = 100 * np.log(gdp["gdp_sa"])
    dq = lq.diff().dropna()
    bench = {}
    for q in pd.period_range("2019Q1", "2026Q2", freq="Q"):
        h = dq[dq.index < q]
        x, y = h.values[:-1], h.values[1:]
        b = np.polyfit(x, y, 1)
        bench[q] = dict(mean=h.mean(), ar1=np.polyval(b, h.values[-1]), rw=h.values[-1], true=dq[q])
    bench = pd.DataFrame(bench).T

    def table(df, excl_2020=True):
        df = df.copy()
        df["q"] = pd.PeriodIndex(df["quarter"], freq="Q")
        if excl_2020:
            df = df[df["q"].dt.year != 2020]
        rows = []
        for off, g in df.groupby("origin"):
            b = bench.loc[g["q"]]
            rows.append(
                dict(origin=off, n=len(g),
                     model_qoq=rmse(g.qoq - g.qoq_true),
                     cover80_qoq=np.mean((g.qoq_true >= g.qoq_lo) & (g.qoq_true <= g.qoq_hi)),
                     model_yoy=rmse(g.yoy - 100 * np.log(1 + g.yoy_true / 100)),
                     mean=rmse(b["mean"] - b["true"]), ar1=rmse(b["ar1"] - b["true"]), rw=rmse(b["rw"] - b["true"]))
            )
        return pd.DataFrame(rows).round(2)

    print("RMSE of q/q growth (pp), excluding 2020. Benchmarks use GDP through the previous quarter.\n")
    base = pd.read_csv(OUT / "backtest_final.csv")
    t = table(base)
    print(t.to_string(index=False))
    t.to_csv(OUT / "eval_qoq.csv", index=False)

    print("\nIncluding 2020:\n", table(base, excl_2020=False).to_string(index=False))

    for label in ["nost"]:
        f = OUT / f"backtest_{label}.csv"
        if f.exists():
            print(f"\nSensitivity {label}:\n", table(pd.read_csv(f))[["origin", "model_qoq", "cover80_qoq", "model_yoy"]].to_string(index=False))

    # y/y, against the indicator, where the indicator exists.
    st = stei_implied_yoy()
    base["q"] = pd.PeriodIndex(base["quarter"], freq="Q")
    y = base[base.origin == 15].set_index("q")
    y = y[y.index.isin(st.index)]
    tru = 100 * np.log(1 + y.yoy_true / 100)
    ste = 100 * np.log(st.reindex(y.index) / 100)
    cmp = pd.DataFrame({"official": tru, "indicator": ste, "model": y.yoy}).round(2)
    print("\ny/y with the single quarter's data just released (15 days after quarter end):\n", cmp.to_string())
    print("\nRMSE y/y, indicator:", round(rmse(cmp.indicator - cmp.official), 2),
          " model:", round(rmse(cmp.model - cmp.official), 2), " n =", len(cmp))
    cmp.to_csv(OUT / "eval_stei.csv")
    st.round(2).to_csv(OUT / "stei_implied_yoy.csv", header=["implied_yoy"])
    print("\nIndicator-implied y/y, latest:", st.tail(3).round(2).to_dict())


if __name__ == "__main__":
    main()
