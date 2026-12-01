"""Score the BVARs with rate spreads and bond market data: two-seed average forecasts against no change and the base model."""
import json

import numpy as np
import pandas as pd

import vintage as V
from fxtests import dm

OUT = V.ROOT / "output"
NAMES = {"base19": "Без новых рядов", "spr": "Спред к векселям США", "spr10": "Спред к 10-летним США", "turn": "Оборот ГЦБ", "stock": "Объём ГЦБ в обращении"}


def load(spec, lam, h, start):
    a, b = [pd.read_csv(OUT / f"fxf_bt_{spec}_{lam}{s}.csv").query("h == @h and origin >= @start").set_index("origin") for s in ("", "s")]
    x = a[["actual", "rw_eom"]].copy()
    x["fc"] = (a.fc_anch + b.fc_anch.reindex(a.index)) / 2
    x["fc1"], x["fc2"] = a.fc_anch, b.fc_anch.reindex(a.index)
    return x.dropna().sort_index()


rows = []
for lam in ("l05", "l2"):
    for spec in NAMES:
        for start in ("2019-01", "2022-01", "2024-03"):
            if spec == "stock" and start == "2019-01":
                continue
            for h in (1, 2, 3):
                x = load(spec, lam, h, start)
                b = load("base19", lam, h, start).reindex(x.index)
                e, en, eb = (x.fc - x.actual).values, (x.rw_eom - x.actual).values, (b.fc - x.actual).values
                rows.append(dict(spec=spec, name=NAMES[spec], lam=lam, start=start, h=h, n=len(x), mae=np.abs(e).mean(), mae_nochange=np.abs(en).mean(), mae_base=np.abs(eb).mean(),
                                 ratio=np.abs(e).mean() / np.abs(en).mean(), ratio_base=np.abs(e).mean() / np.abs(eb).mean(), t=dm(e, en, h), t_base=dm(e, eb, h) if spec != "base19" else np.nan,
                                 seed_gap=abs(np.abs(x.fc1 - x.actual).mean() - np.abs(x.fc2 - x.actual).mean())))
R = pd.DataFrame(rows)
R.round(3).to_csv(OUT / "fxe_bvar_eval.csv", index=False)
pd.set_option("display.width", 220, "display.max_rows", 300)
print(R[(R.lam == "l05")].round(2).drop(columns=["name", "lam"]).to_string(index=False))
print(R[(R.lam == "l2") & (R.start == "2019-01")].round(2).drop(columns=["name", "lam"]).to_string(index=False))
print("best t vs no change:", R.t.min().round(2), " best t vs base:", R.t_base.min().round(2), " max seed gap:", R.seed_gap.max().round(2))
for k in ("spr_l05", "spr_l2", "base19_l05"):
    a = json.load(open(OUT / f"fxf_live_{k}.json")); print(k, {m: (round(v["median"], 1), round(v["lo80"], 1), round(v["hi80"], 1)) for m, v in a.items()})
