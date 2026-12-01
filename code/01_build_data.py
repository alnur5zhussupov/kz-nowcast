"""Build the Kazakhstan nowcast panel from the raw downloads in data/raw.

Output
  data/processed/panel_nsa.csv   monthly raw series (not seasonally adjusted where the source is NSA)
  data/processed/gdp_q.csv       quarterly real GDP (SA level, 2010 prices) and official y/y index
  data/processed/stei.csv        short-term economic indicator, cumulative y/y index

Seasonal adjustment is deliberately NOT done here: it is two-sided, so the
model script redoes it for each pseudo-vintage to avoid leaking the future.
"""
import json
import re
import subprocess
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def read_xls_via_r(path, sheet):
    """Legacy .xls files: read with R's readxl, which is already installed."""
    out = tempfile.mktemp(suffix=".csv")
    tmp = tempfile.mktemp(suffix=".xls")
    code = (
        f'library(readxl);file.copy("{path}","{tmp}");'
        f's<-excel_sheets("{tmp}");'
        f'd<-read_excel("{tmp}",sheet=s[{sheet}],col_names=FALSE,.name_repair="minimal");'
        f'names(d)<-paste0("c",seq_along(d));'
        f'write.csv(d,"{out}",row.names=FALSE)'
    )
    subprocess.run(["Rscript", "-e", code], check=True, capture_output=True)
    return pd.read_csv(out, dtype=str)


def num(x):
    try:
        # Some recent rows use spaced thousands, a decimal comma and a footnote
        # marker glued to the number, e.g. "11 905,11)" means 11905.1, footnote 1.
        t = re.sub(r"[\s\u00a0\u202f]", "", str(x))
        t = re.sub(r"\d\)$", "", t).rstrip("*")
        return float(t.replace(",", "."))
    except ValueError:
        return np.nan


def to_series(pairs, name):
    s = pd.Series(dict(pairs), name=name, dtype=float).dropna()
    s.index = pd.PeriodIndex(s.index, freq="M")
    return s.sort_index()


# ---- Quarterly GDP -----------------------------------------------------------
def gdp():
    f = RAW / "bns_284976.bin"
    sa = pd.read_excel(f, sheet_name="6", header=None)
    yoy = pd.read_excel(f, sheet_name="3", header=None)

    def parse(d):
        # Header rows differ between sheets, and so does the GDP row's label.
        is_gdp = d[0].astype(str).str.contains(r"^Gross domestic product by (?:final|end use)", case=False, regex=True)
        row = d[is_gdp & d.iloc[:, 2:].notna().any(axis=1)].iloc[0]
        hdr = next(i for i in range(6) if str(d.iloc[i, 1]).strip().startswith("I quarter"))
        years = d.iloc[hdr - 1].ffill()
        out = {}
        for c in d.columns[1:]:
            q = str(d.iloc[hdr, c]).strip().split(" ")[0]
            if q in ("I", "II", "III", "IV") and pd.notna(row[c]):
                y = int(re.match(r"\d{4}", str(years[c]).strip()).group())
                out[pd.Period(f"{y}Q{['I','II','III','IV'].index(q)+1}", "Q")] = num(row[c])
        return pd.Series(out).sort_index()

    return pd.DataFrame({"gdp_sa": parse(sa), "gdp_yoy": parse(yoy)})


# ---- Monthly series ----------------------------------------------------------
def pipeline():
    """Pipeline freight turnover. The all-transport total is unusable: road
    transport has a definitional break in 2022 and rail another from 2025
    (footnotes 1 and 3 of the source table). Pipelines carry mainly oil."""
    d = pd.read_excel(RAW / "bns_84670.bin", sheet_name="Pipeline", header=None)
    pairs = []
    for _, r in d.iterrows():
        m = re.match(r"^(20\d{2})", str(r[0]).strip())
        if m:
            for k in range(12):
                pairs.append((f"{m.group(1)}-{k+1:02d}", num(r[k + 1])))
    return to_series(pairs, "pipeline")


def retail():
    d = read_xls_via_r(RAW / "bns_38034.bin", 3)
    pairs = []
    # Rows 5-16 of the sheet (0-indexed 3..) hold m/m indices by year: chain them.
    level = 100.0
    for _, r in d.iloc[3:17].iterrows():
        y = str(r["c2"]).split(".")[0]
        if not re.fullmatch(r"20\d{2}", y):
            continue
        for k in range(12):
            v = num(r[f"c{k+3}"])
            if np.isnan(v):
                continue
            level *= v / 100
            pairs.append((f"{y}-{k+1:02d}", level))
    return to_series(pairs, "retail")


def cpi():
    x = pd.ExcelFile(RAW / "bns_53467.bin")
    pairs = []
    level = 100.0
    for s in x.sheet_names:
        m = re.search(r"(20\d{2})", s)
        if not (m and s.startswith("monthly")):
            continue
        d = x.parse(s, header=None)
        row = next(r for _, r in d.iterrows() if str(r[0]).strip().startswith("All goods"))
        for k in range(12):
            v = num(row[k + 1])
            if np.isnan(v):
                continue
            mm = v if v > 50 else 100 + v  # old sheets give % change, new sheets an index
            level *= mm / 100
            pairs.append((f"{m.group(1)}-{k+1:02d}", level))
    return to_series(pairs, "cpi")


def bai():
    d = pd.read_excel(RAW / "nbk_bai_series.bin", sheet_name="Data series", header=None)
    pairs = []
    for _, r in d.iterrows():
        m = re.fullmatch(r"(20\d{2})_(\d{1,2})", str(r[0]).strip())
        if m:
            pairs.append((f"{m.group(1)}-{int(m.group(2)):02d}", num(r[1])))
    return to_series(pairs, "bai")


def wb(file, name):
    d = json.load(open(RAW / file))[1]
    pairs = [(x["date"].replace("M", "-"), x["value"]) for x in d if x["value"] is not None]
    return to_series(pairs, name)


def brent():
    d = read_xls_via_r(RAW / "eia_brent.xls", 2)
    pairs = []
    for _, r in d.iterrows():
        serial, v = num(r["c1"]), num(r["c2"])
        if not np.isnan(serial) and not np.isnan(v) and serial > 20000:
            dt = pd.Timestamp("1899-12-30") + pd.Timedelta(days=serial)
            pairs.append((dt.strftime("%Y-%m"), v))
    return to_series(pairs, "brent")


def official_annual_ip():
    """Official annual industrial production index (previous year = 100)."""
    a = read_xls_via_r(RAW / "bns_37725.bin", 1)
    hdr = a.iloc[2].tolist()
    tot = a[a["c1"].astype(str).str.contains("Total", na=False)].iloc[0].tolist()
    out = {}
    for h, v in zip(hdr[1:], tot[1:]):
        y, x = str(h).split(".")[0], num(v)
        if re.fullmatch(r"\d{4}", y) and not np.isnan(x):
            out[int(y)] = x
    return pd.Series(out).sort_index()


def official_ytd_ip():
    """Bureau's January-to-month industry index, 2021 onward (same period of previous year = 100)."""
    d = pd.read_excel(RAW / "bns_122653.bin", sheet_name="2021-2026", header=None)
    years = d.iloc[4].ffill()
    row = d[d[1].astype(str).str.strip().str.lower().str.startswith("indus")].iloc[0]
    months = {}
    for c in d.columns[2:]:
        m = re.match(r"\d{4}", str(years[c]))
        if not m:
            continue
        y = int(m.group())
        k = sum(1 for cc in d.columns[2:c + 1] if str(years[cc]).startswith(str(y)))
        v = num(row[c])
        if k <= 12 and not np.isnan(v):
            months[(y, k)] = v
    return months


def build_ip_kz(gem):
    """Kazakh industrial production, seasonally adjusted, 2009 onward.

    The World Bank series is used only for its monthly shape up to 2020, after
    being benchmarked to the official annual growth rates. It is NOT used after
    2020: it departs from official growth from 2019 and shows a spurious rise of
    about 70% between January and June 2026. From 2021 the level is chained from
    the bureau's cumulative index, using the implied single-month y/y with equal
    month weights.
    """
    annual = official_annual_ip()
    s = gem.loc[:"2020-12"].copy()
    means = s.groupby(s.index.year).mean()
    target = {2009: means[2009]}
    for y in range(2010, 2021):
        target[y] = target[y - 1] * annual[y] / 100
    # Interpolate the log correction between mid-year anchors so that no January step appears.
    anchors = pd.Series({pd.Period(f"{y}-06", "M"): np.log(target[y] / means[y]) for y in target})
    corr = anchors.reindex(s.index).interpolate(limit_direction="both")
    s = s * np.exp(corr)

    ytd = official_ytd_ip()
    for (y, k) in sorted(ytd):
        prev = ytd.get((y, k - 1)) if k > 1 else None
        yy = ytd[(y, k)] if k == 1 else k * ytd[(y, k)] - (k - 1) * prev
        p = pd.Period(f"{y}-{k:02d}", "M")
        s.loc[p] = s.loc[p - 12] * yy / 100
    return s.sort_index()


def stei():
    d = pd.read_excel(RAW / "bns_122867.bin", sheet_name="2021-2026", header=None)
    out, y = {}, None
    for _, r in d.iterrows():
        vals = [v for v in r.tolist() if str(v) != "nan"]
        if len(vals) == 1 and re.fullmatch(r"20\d{2}", str(vals[0]).split(".")[0]):
            y = str(vals[0]).split(".")[0]
        elif y and len(vals) >= 4 and str(vals[0]).strip().lower()[:3] in MONTHS:
            k = MONTHS.index(str(vals[0]).strip().lower()[:3]) + 1
            out[f"{y}-{k:02d}"] = (num(vals[1]), num(vals[2]), num(vals[3]))
    df = pd.DataFrame(out, index=["nominal_m", "nominal_ytd", "ytd_yoy"]).T
    df.index = pd.PeriodIndex(df.index, freq="M")
    return df.sort_index()


def usdkzt():
    """World Bank monthly averages through August 2026, then averages of the
    National Bank's daily official rate for complete months."""
    s = wb("wb_DPANUSSPB.json", "usdkzt")
    d = pd.read_csv(RAW / "nbk_usdkzt.csv", index_col=0, parse_dates=True)["usdkzt"]
    daily = d["2026-08-01":]
    avg = daily.groupby(daily.index.to_period("M")).mean()
    for p, v in avg.items():
        if p > s.index[-1] and p < daily.index[-1].to_period("M"):
            s.loc[p] = v
    return s.sort_index()


def markets():
    """Month-end market series from Yahoo Finance; the unfinished month is dropped."""
    out = {}
    for name, f in {"dxy": "yh_DX-Y.NYB.json", "vix": "yh_%5EVIX.json", "us10y": "yh_%5ETNX.json", "usdrub": "yh_RUB%3DX.json"}.items():
        r = json.load(open(RAW / f))["chart"]["result"][0]
        t = pd.to_datetime(r["timestamp"], unit="s").to_period("M")
        c = pd.Series(r["indicators"]["quote"][0]["close"], index=t, dtype=float)
        out[name] = c[~c.index.duplicated(keep="first")]
    df = pd.DataFrame(out).sort_index()
    df = df[df.index < pd.Period("2026-11", "M")]
    df.index.name = "month"
    return df


def stei_level(q):
    """Monthly level of the short-term indicator, 2021 onward, seasonally adjusted by
    construction. Single-month y/y comes from the cumulative index, weighted with
    last year's nominal monthly values (equal weights in 2021). The 2020 base months
    are the quarterly adjusted GDP spread evenly, which gets the level right and the
    pattern smooth. No 2020 value is ever shown to the model."""
    st = stei()
    base = {}
    for p, v in q["gdp_sa"].items():
        if p.year == 2020:
            for m in p.asfreq("M", "start") + np.arange(3):
                base[m] = v / 3
    out = pd.Series(base, dtype=float)
    for p in st.index:
        k = p.month
        I = st.loc[p, "ytd_yoy"]
        if np.isnan(I):
            continue
        if k == 1:
            yy = I
        else:
            I0 = st.loc[p - 1, "ytd_yoy"]
            if p.year == 2021:
                yy = k * I - (k - 1) * I0
            else:
                w1, w0 = st.loc[p - 12, "nominal_ytd"], st.loc[p - 13, "nominal_ytd"]
                yy = (I * w1 - I0 * w0) / (w1 - w0)
        out.loc[p] = out.loc[p - 12] * yy / 100
    return out[out.index >= pd.Period("2021-01", "M")].rename("stei")


def main():
    markets().to_csv(OUT / "markets.csv")
    q = gdp()
    ipkz = build_ip_kz(wb("wb_ip_KZ.json", "ip_kz")).rename("ip_kz")
    panel = pd.concat(
        [
            ipkz,
            retail(),
            pipeline(),
            bai(),
            cpi(),
            usdkzt(),
            brent(),
            wb("wb_ip_RU.json", "ip_ru"),
            wb("wb_ip_CN.json", "ip_cn"),
            stei_level(q),
        ],
        axis=1,
    )
    panel = panel.sort_index().loc["2009-01":]
    panel.index.name = "month"
    panel.to_csv(OUT / "panel_nsa.csv")
    q.index.name = "quarter"
    q.to_csv(OUT / "gdp_q.csv")
    s = stei()
    s.index.name = "month"
    s.to_csv(OUT / "stei.csv")

    print("GDP:", q.index[0], "to", q.index[-1], "n =", len(q))
    print(q.tail(6).round(2).to_string())
    summary = pd.DataFrame(
        {"first": panel.apply(lambda s: s.first_valid_index()),
         "last": panel.apply(lambda s: s.last_valid_index()),
         "n": panel.notna().sum()}
    )
    print("\n", summary.to_string())
    print("\n", panel.tail(5).round(2).to_string())
    print("\nSTEI tail:\n", s.tail(4).to_string())


if __name__ == "__main__":
    main()
