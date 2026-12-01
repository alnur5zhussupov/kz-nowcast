"""Score the flow-augmented USD/KZT BVARs against no change, each on the window where its data exist."""
import json

import numpy as np
import pandas as pd

import vintage as V

OUT = V.ROOT / "output"
NAMES = {"base": "Без потоков", "nr": "Нерезиденты", "nr0": "Нерезиденты, без задержки данных", "iv": "Интервенции", "nf": "Продажи Нацфонда",
         "nfp": "Продажи Нацфонда и план на месяц", "nbk": "Весь чистый поток НБК", "all": "Нерезиденты и поток НБК"}
START = {"base": "2022-01", "nr": "2022-01", "nr0": "2022-01", "iv": "2022-01", "nf": "2024-03", "nfp": "2024-03", "nbk": "2024-03", "all": "2024-03"}


def dm(e_model, e_base, h):
    d = np.abs(e_model) - np.abs(e_base)
    n = len(d)
    u = d - d.mean()
    v = u @ u / n
    for l in range(1, h):
        v += 2 * (1 - l / h) * (u[l:] @ u[:-l]) / n
    return d.mean() / np.sqrt(v / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n) if v > 0 else np.nan


rows = []
for f in sorted(OUT.glob("fxf_bt_*.csv")):
    label = f.stem.replace("fxf_bt_", "")
    spec, target, lam = label.split("_")
    if spec.endswith("2"):  # second-seed runs are compared in the seed check below
        continue
    x = pd.read_csv(f)
    x = x[x.origin >= START[spec]].dropna(subset=["fc_anch", "rw_eom", "actual"])
    for h in (1, 2, 3):
        g = x[x.h == h]
        # A flow model scores against no change, and against the same model without flows on the same dates.
        e_m, e_n = (g.fc_anch - g.actual).values, (g.rw_eom - g.actual).values
        b = OUT / f"fxf_bt_base_{target}_{lam}.csv"
        mae_b, t_b = np.nan, np.nan
        if b.exists():
            B = pd.read_csv(b).merge(g[["origin", "h"]], on=["origin", "h"]).sort_values("origin")
            mae_b = float((B.fc_anch - B.actual).abs().mean())
            if spec != "base":
                t_b = float(dm(e_m, (B.fc_anch - B.actual).values, h))
        rows.append(dict(spec=spec, name=NAMES[spec], target=target, lam=lam, h=h, start=START[spec], n=len(g), mae=float(np.abs(e_m).mean()),
                         mae_nochange=float(np.abs(e_n).mean()), mae_base=mae_b, dm=float(dm(e_m, e_n, h)), dm_base=t_b, cover80=float(((g.actual >= g.lo * g.rw_eom / g.base) & (g.actual <= g.hi * g.rw_eom / g.base)).mean())))
R = pd.DataFrame(rows)
R["ratio"] = R.mae / R.mae_nochange
R["ratio_base"] = R.mae / R.mae_base
R.round(3).to_csv(OUT / "fxf_eval.csv", index=False)
pd.set_option("display.width", 200, "display.max_rows", 200)
print(R[R.lam == "l05"].round(2).to_string(index=False))
print("\nBase model on the 2024-03+ window, against no change:")
for target, lam in [("eom", "l05"), ("eom", "l2"), ("avg", "l05")]:
    x = pd.read_csv(OUT / f"fxf_bt_base_{target}_{lam}.csv")
    x = x[x.origin >= "2024-03"].dropna(subset=["fc_anch", "rw_eom", "actual"]).sort_values("origin")
    for h in (1, 2, 3):
        g = x[x.h == h]
        print(target, lam, h, len(g), round((g.fc_anch - g.actual).abs().mean(), 2), round((g.rw_eom - g.actual).abs().mean(), 2), "t", round(dm((g.fc_anch - g.actual).values, (g.rw_eom - g.actual).values, h), 2))
print("\nSeed check, 2024-03+:")
for target, lam in [("eom", "l05"), ("eom", "l2"), ("avg", "l05")]:
    for s in ["base", "nf", "nbk"]:
        a, b = OUT / f"fxf_bt_{s}_{target}_{lam}.csv", OUT / f"fxf_bt_{s}2_{target}_{lam}.csv"
        if not (a.exists() and b.exists()):
            continue
        for h in (1, 2, 3):
            xa, xb = [pd.read_csv(f).query("origin >= '2024-03' and h == @h").dropna(subset=["fc_anch"]) for f in (a, b)]
            print(s, target, lam, h, "seed1", round((xa.fc_anch - xa.actual).abs().mean(), 2), "seed2", round((xb.fc_anch - xb.actual).abs().mean(), 2))
live = {}
for f in sorted(OUT.glob("fxf_live_*.json")):
    live[f.stem.replace("fxf_live_", "")] = json.load(open(f))
print(json.dumps({k: {m: round(v["median"], 1) for m, v in d.items()} for k, d in live.items()}, indent=0))
