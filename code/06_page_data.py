"""Write the small tables the report page reads."""
import json
import re

import numpy as np
import pandas as pd

import vintage as V

OUT = V.ROOT / "output"
PG = OUT / "page_data"
PG.mkdir(exist_ok=True)
L = json.load(open(OUT / "nowcast_latest.json"))
names = {"q3_qoq": "III кв. 2026, кв/кв", "q4_qoq": "IV кв. 2026, кв/кв", "q3_yoy": "III кв. 2026, г/г",
         "q4_yoy": "IV кв. 2026, г/г", "annual_2026": "2026 год"}
pd.DataFrame([{"metric": k, "name": n, **{a: round(b, 2) for a, b in L[k].items()}} for k, n in names.items()]).to_csv(PG / "headline.csv", index=False)

w = pd.read_csv(OUT / "nowcast_weekly.csv")
w[["friday", "q3_median", "q3_lo50", "q3_hi50", "q3_lo80", "q3_hi80", "q3_yoy", "q4_median", "q4_lo50", "q4_hi50", "q4_lo80", "q4_hi80", "q4_yoy"]].round(2).to_csv(PG / "weekly.csv", index=False)

gr = {"GDP release": "Выпуск ВВП", "Production and pipelines": "Промышленность и трубопроводы", "Retail": "Розница",
      "Survey": "Опрос НБК", "Prices": "Цены", "Short-term indicator": "Краткосрочный индикатор"}
n = pd.read_csv(OUT / "news_weekly.csv")
n = n[n.friday >= "2026-08-07"].assign(group=lambda d: d.group.map(gr))
n[["friday", "group", "q3", "q4"]].round(3).to_csv(PG / "news.csv", index=False)

_, gdp = V.load()
h = pd.DataFrame({"qoq": 100 * (gdp.gdp_sa / gdp.gdp_sa.shift(1) - 1), "yoy": gdp.gdp_yoy - 100}).loc["2023Q1":]
h.index = h.index.astype(str)
h.index.name = "quarter"
h.round(2).reset_index().to_csv(PG / "gdp_history.csv", index=False)

b = pd.read_csv(OUT / "backtest_final.csv")
t = b[b.origin == 95].tail(6)
pd.DataFrame({"quarter": t.quarter, "nowcast": t.qoq, "lo80": t.qoq_lo, "hi80": t.qoq_hi, "actual": t.qoq_true,
              "error": t.qoq - t.qoq_true}).round(2).to_csv(PG / "track.csv", index=False)

d = pd.read_csv(OUT / "eval_qoq.csv")
bk = b.assign(q=pd.PeriodIndex(b.quarter, freq="Q"))
extra = []
dq = (100 * np.log(gdp.gdp_sa)).diff().dropna()
bm = {}
for q in pd.period_range("2019Q1", "2026Q2", freq="Q"):
    hh = dq[dq.index < q]
    c = np.polyfit(hh.values[:-1], hh.values[1:], 1)
    bm[q] = float(np.polyval(c, hh.values[-1]))
bm = pd.Series(bm)
for o, gg in bk.groupby("origin"):
    no20 = gg[gg.q.dt.year != 2020].set_index("q")
    e, a = (no20.qoq - no20.qoq_true).values, (bm[no20.index] - no20.qoq_true).values
    z = e ** 2 - a ** 2
    extra.append(dict(order=o, bias=round(float(e.mean()), 2), dm_ar1=round(float(z.mean() / np.sqrt(z.var(ddof=1) / len(z))), 2),
                      model_with2020=round(float(np.sqrt(np.mean((gg.qoq - gg.qoq_true) ** 2))), 2),
                      ar1_with2020=round(float(np.sqrt(np.mean((bm[gg.q].values - gg.qoq_true.values) ** 2))), 2)))
extra = pd.DataFrame(extra)
lab = {-60: "за 60 дней до конца квартала", -30: "за 30 дней до конца", 0: "конец квартала", 15: "+15 дней", 30: "+30 дней", 60: "+60 дней", 95: "+95 дней"}
pd.DataFrame({"when": d.origin.map(lab), "order": d.origin, "model": d.model_qoq, "ar1": d.ar1, "mean": d["mean"], "cover80": (100 * d.cover80_qoq).round(0),
              "model_yoy": d.model_yoy, "n": d.n}).merge(extra, on="order").to_csv(PG / "eval_gdp.csv", index=False)

s = pd.read_csv(OUT / "eval_stei.csv").rename(columns={"q": "quarter"})
s.to_csv(PG / "stei.csv", index=False)
rm = lambda e: float(np.sqrt(np.mean(np.square(e))))
imp = pd.read_csv(OUT / "stei_implied_yoy.csv", index_col=0)
last_impl = float(imp.loc["2026Q3", "implied_yoy"]) - 100
pd.DataFrame([{"indicator_rmse": round(rm(s.indicator - s.official), 2), "model_rmse": round(rm(s.model - s.official), 2), "n": len(s),
               "q3_indicator_yoy": round(last_impl, 2)}]).to_csv(PG / "stei_summary.csv", index=False)

# USD/KZT
spot = pd.read_csv(V.ROOT / "data" / "raw" / "nbk_usdkzt.csv", index_col=0, parse_dates=True)["usdkzt"]
eom_m = spot.groupby(spot.index.to_period("M")).last()


def fx_bt(label):
    """Backtest file with month-end rates refreshed, since July 2023 was added after those runs."""
    x = pd.read_csv(OUT / f"fx_bt_{label}.csv")
    x["rw_eom"] = pd.PeriodIndex(x.origin, freq="M").map(eom_m)
    x["eom_actual"] = pd.PeriodIndex(x.target, freq="M").map(eom_m)
    x["fc_anch"] = x.rw_eom * x.fc / x.rw_avg
    return x


fb = fx_bt("s4l05")
S = float(spot.iloc[-1])
live = json.load(open(OUT / "fx_live_s4l05.json"))
rows = []
for h_, (m, v) in enumerate(live.items(), 1):
    r = (fb[fb.h == h_].actual / fb[fb.h == h_].rw_eom).dropna()
    rows.append(dict(month=m, h=h_, nochange=round(S, 2), nc_lo=round(S * r.quantile(.1), 1), nc_hi=round(S * r.quantile(.9), 1),
                     model=round(v["median"], 1), m_lo=round(v["lo80"], 1), m_hi=round(v["hi80"], 1)))
pd.DataFrame(rows).to_csv(PG / "fx_forecast.csv", index=False)
pd.DataFrame([{"date": spot.index[-1].date(), "rate": S}]).to_csv(PG / "fx_spot.csv", index=False)

specs = {"s4l05": "4 переменные, λ = 0,05", "s4l02": "4 переменные, λ = 0,02", "s4l2": "4 переменные, λ = 0,2",
         "s7l02": "7 переменных, λ = 0,02", "s7l05": "7 переменных, λ = 0,05", "s7l2": "7 переменных, λ = 0,2"}
ev = []
for k, nm in specs.items():
    x = fx_bt(k)
    row = {"model": nm}
    for h_ in (1, 2, 3):
        g = x[x.h == h_]
        row[f"h{h_}"] = round(float(np.abs(g.fc - g.actual).mean()), 2)
    ev.append(row)
x = fx_bt("s4l05")
row = {"model": "Без изменения от курса на конец месяца"}
for h_ in (1, 2, 3):
    g = x[x.h == h_]
    row[f"h{h_}"] = round(float(np.abs(g.rw_eom - g.actual).mean()), 2)
pd.DataFrame([row] + ev).to_csv(PG / "fx_eval.csv", index=False)

panel, _ = V.load()
f = panel["usdkzt"].dropna().loc["2023-01":]
f.index = f.index.astype(str)
f.index.name = "month"
f.round(2).reset_index().to_csv(PG / "fx_history.csv", index=False)

g = x[x.h == 1].dropna(subset=["eom_actual"])
aug20, sep21 = float(spot["2026-08-20"]), float(spot["2026-09-21"])
pd.DataFrame([{"naive_mae_all": round(float(np.abs(g.rw_eom - g.eom_actual).mean()), 2),
               "naive_mae_2023": round(float(np.abs(g[g.origin >= "2023"].rw_eom - g[g.origin >= "2023"].eom_actual).mean()), 2),
               "naive_mae_2025": round(float(np.abs(g[g.origin >= "2025"].rw_eom - g[g.origin >= "2025"].eom_actual).mean()), 2),
               "post_naive_mae": 11.47, "post_model_mae": 10.84, "post_forecast": 460.99, "post_lo": 442.11, "post_hi": 479.86,
               "actual_sep21": sep21, "rate_aug20": aug20, "post_error": round(460.99 - sep21, 2), "naive_error": round(aug20 - sep21, 2)}]).to_csv(PG / "post_check.csv", index=False)

latest = L["latest_data"]
info = [("ВВП, реальный, с сезонной корректировкой", "БНС", "квартал", "gdp", "лог-уровень"),
        ("Промышленное производство", "БНС; Всемирный банк до 2020 г.", "месяц", "ip_kz", "лог-уровень, STL с 2021 г."),
        ("Розничная торговля, объём", "БНС", "месяц", "retail", "лог-уровень, STL"),
        ("Грузооборот трубопроводов", "БНС", "месяц", "pipeline", "лог-уровень, STL"),
        ("Индекс деловой активности", "Нацбанк", "месяц", "bai", "уровень"),
        ("Индекс потребительских цен", "БНС", "месяц", "cpi", "лог-уровень, STL"),
        ("Краткосрочный экономический индикатор", "БНС", "месяц", "stei", "лог-уровень, STL")]
pd.DataFrame([{"series": a, "source": b, "freq": c, "latest": latest[k], "transform": e} for a, b, c, k, e in info]).to_csv(PG / "indicators.csv", index=False)

# Non-residents and official FX flows.
fl = pd.read_csv(V.PROC / "flows.csv", index_col=0)
fl.index = pd.PeriodIndex(fl.index, freq="M")
fm = pd.DataFrame({
    "nr_flow": 1000 * fl.nr_flow_usd, "nf": 1000 * fl.nf_sales, "mirror": 1000 * fl.mirror, "interv_sold": -1000 * fl.interv,
    "enpf_buy": -1000 * fl.enpf_buy.fillna(0), "net": 1000 * fl.nbk_sales, "nr_share": fl.nr_share,
}).loc["2022-03":"2026-10"]
fm.insert(0, "month", fm.index.astype(str))
fm["fx_change"] = (100 * np.log(eom_m).diff()).reindex(fm.index)
num_cols = fm.select_dtypes("number").columns
fm[num_cols] = fm[num_cols].round(2) + 0.0  # no negative zeros
fm.to_csv(PG / "fx_flows_monthly.csv", index=False)

pct = lambda r: round(float(r), 2)
be = pd.read_csv(OUT / "fxf_eval.csv")
bd = pd.read_csv(OUT / "fxd_oos.csv")
rows = []
for o, s in enumerate(["base", "nr", "iv", "nf", "nfp", "nbk", "all"]):
    g = be[(be.spec == s) & (be.target == "eom") & (be.lam == "l05")].set_index("h")
    if s == "nf":  # the same model without flows on the shorter window, for comparison
        xb = pd.read_csv(OUT / "fxf_bt_base_eom_l05.csv").query("origin >= '2024-03'").dropna(subset=["fc_anch"])
        by = {h: xb[xb.h == h] for h in (1, 2, 3)}
        rat = {h: float((by[h].fc_anch - by[h].actual).abs().mean() / (by[h].rw_eom - by[h].actual).abs().mean()) for h in by}
        rows.append(dict(order=2.5, kind="BVAR", name="Без потоков, с марта 2024", start="2024-03", n=len(by[1]), r1=pct(rat[1]), r2=pct(rat[2]), r3=pct(rat[3]),
                         nc1=pct(g.loc[1, "mae_nochange"]), nc2=pct(g.loc[2, "mae_nochange"]), nc3=pct(g.loc[3, "mae_nochange"]), best_t=np.nan))
    rows.append(dict(order=o, kind="BVAR", name=g.loc[1, "name"], start=g.loc[1, "start"], n=int(g.loc[1, "n"]), r1=pct(g.loc[1, "ratio"]), r2=pct(g.loc[2, "ratio"]), r3=pct(g.loc[3, "ratio"]),
                     nc1=pct(g.loc[1, "mae_nochange"]), nc2=pct(g.loc[2, "mae_nochange"]), nc3=pct(g.loc[3, "mae_nochange"]), best_t=pct(g.dm.min())))
dn = {"nonres_flow_l1": "Нерезиденты, покупки за месяц", "nonres_share": "Нерезиденты, доля в ГЦБ", "interventions": "Интервенции", "nf_sales": "Продажи Нацфонда",
      "nf_plan": "План продаж Нацфонда", "nbk_total": "Весь чистый поток НБК"}
for o, (s, nm) in enumerate(dn.items(), 10):
    g = bd[bd.spec == s].set_index("h")
    rows.append(dict(order=o, kind="Регрессия", name=nm, start=g.loc[1, "first"], n=int(g.loc[1, "n"]), r1=pct(g.loc[1, "ratio_slope"]), r2=pct(g.loc[2, "ratio_slope"]), r3=pct(g.loc[3, "ratio_slope"]),
                     nc1=pct(g.loc[1, "mae_nochange"]), nc2=pct(g.loc[2, "mae_nochange"]), nc3=pct(g.loc[3, "mae_nochange"]), best_t=pct(g.dm_slope.min())))
ev = pd.DataFrame(rows).sort_values("order")
ev["order"] = range(len(ev))
ev.to_csv(PG / "fx_flows_eval.csv", index=False)

ins = pd.read_csv(OUT / "fxd_insample.csv")
ln = {"nonres_flow": "Покупки нерезидентов за месяц", "nf_sales": "Продажи Нацфонда", "nbk_total": "Весь чистый поток НБК", "interventions": "Нетто-покупки НБК (интервенции)"}
rows = []
for s, nm in ln.items():
    g = ins[ins.spec == s].set_index("h")
    row = dict(name=nm, first=g.loc[0, "first"], sd=None)
    for h in (0, 1, 2, 3):
        row[f"e{h}"], row[f"t{h}"] = pct(g.loc[h, "effect_1sd_pct"]), pct(g.loc[h, "t"])
    row["r2_0"] = pct(g.loc[0, "r2"])
    rows.append(row)
lk = pd.DataFrame(rows).drop(columns="sd")
ru = lambda v: f"{v:.2f}".replace(".", ",").replace("-", "−")
for h in (0, 1, 2, 3):
    lk[f"c{h}"] = [f"{ru(a)} ({ru(b)})" for a, b in zip(lk[f"e{h}"], lk[f"t{h}"])]
lk.to_csv(PG / "fx_flows_link.csv", index=False)

# Figures quoted in the text.
n_ = ins[ins.spec == "nonres_flow"].set_index("h")
nf_ = be[(be.spec == "nf") & (be.target == "eom") & (be.lam == "l05") & (be.h == 1)].iloc[0]
pl = (fl.nf_sales - fl.nf_sales_plan).dropna()
min_t = min(be[be.spec != "base"].dm.min(), bd[bd.spec != "const"].dm_slope.min())
last_nr = fl.nr_share.last_valid_index()


def two_seed_mae(spec, h):
    """Error of a two-seed average forecast on month-end rates, lambda 0.05, since March 2024."""
    a, b = [pd.read_csv(OUT / f"fxf_bt_{spec}{s}_eom_l05.csv").query("origin >= '2024-03' and h == @h").set_index("origin") for s in ("", "2")]
    f = (a.fc_anch + b.fc_anch.reindex(a.index)) / 2
    return round(float((f - a.actual).abs().mean()), 2)


# How far one model's error moves between the two seeds, across all pairs that were run twice.
gaps = []
for sp in ("base", "nf", "nbk"):
    for tg, lm in [("eom", "l05"), ("eom", "l2"), ("avg", "l05")]:
        fa, fb_ = OUT / f"fxf_bt_{sp}_{tg}_{lm}.csv", OUT / f"fxf_bt_{sp}2_{tg}_{lm}.csv"
        if fa.exists() and fb_.exists():
            for h in (1, 2, 3):
                xa, xb = [pd.read_csv(f).query("origin >= '2024-03' and h == @h") for f in (fa, fb_)]
                gaps.append(abs((xa.fc_anch - xa.actual).abs().mean() - (xb.fc_anch - xb.actual).abs().mean()))
pd.DataFrame([dict(
    min_t=round(float(min_t), 2), nf_mae=two_seed_mae("nf", 1), base_mae=two_seed_mae("base", 1), nf_mae3=two_seed_mae("nf", 3), base_mae3=two_seed_mae("base", 3),
    seed_gap=round(float(max(gaps)), 1), nf_n=int(nf_.n),
    nr_share=float(fl.nr_share[last_nr]), nr_trn=round(float(fl.nr_kzt[last_nr]) / 1000, 2), nr_sd=int(round(1000 * fl.nr_flow_usd.std())),
    nr_e3=round(abs(float(n_.loc[3, "effect_1sd_pct"])), 1), net_oct25=int(round(1000 * fl.nbk_sales["2025-10"])), net_sep26=int(round(1000 * fl.nbk_sales["2026-09"])),
    iv_r2=round(float(ins[(ins.spec == "interventions") & (ins.h == 0)].r2.iloc[0]), 2), plan_mae=int(round(1000 * pl.abs().mean())), plan_n=len(pl),
)]).to_csv(PG / "fx_flows_summary.csv", index=False)

# Relative rates, bond market, calendar.
de, bv = pd.read_csv(OUT / "fxe_oos.csv"), pd.read_csv(OUT / "fxe_bvar_eval.csv")
rows = []


def add_bvar(spec, start):
    g = bv[(bv.spec == spec) & (bv.lam == "l05") & (bv.start == start)].set_index("h")
    rows.append(dict(kind="BVAR", name=g.loc[1, "name"], start=start, n=int(g.loc[1, "n"]), r1=pct(g.loc[1, "ratio"]), r2=pct(g.loc[2, "ratio"]), r3=pct(g.loc[3, "ratio"])))


def add_reg(spec, name, window):
    g = de[(de.spec == spec) & (de.window == window)].set_index("h")
    rows.append(dict(kind="Регрессия", name=name, start=g.loc[1, "first"], n=int(g.loc[1, "n"]), r1=pct(g.loc[1, "ratio_slope"]), r2=pct(g.loc[2, "ratio_slope"]),
                     r3=pct(g.loc[3, "ratio_slope"]) if 3 in g.index else None))


for s, st in [("base19", "2019-01"), ("spr", "2019-01"), ("spr10", "2019-01"), ("turn", "2019-01"), ("base19", "2022-01"), ("stock", "2022-01")]:
    add_bvar(s, st)
for s, nm, w in [("spread_short", "Спред к векселям США", "2019-01"), ("spread_short", "Спред к векселям США", "2022-01"), ("spread_long", "Спред к 10-летним США", "2019-01"),
                 ("spread_change", "Изменение спреда за 3 мес.", "2019-01"), ("bond_stock", "Рост объёма ГЦБ", "2022-01"), ("bond_turnover", "Оборот ГЦБ", "2019-01"),
                 ("bond_placed", "Размещения Минфина", "2019-01"), ("calendar_tax", "Налоговые месяцы", "2019-01"), ("calendar_months", "Средние по месяцам", "2019-01")]:
    add_reg(s, nm, w)
ev3 = pd.DataFrame(rows)
ev3.insert(0, "order", range(len(ev3)))
ev3.to_csv(PG / "fx_rest_eval.csv", index=False)

sea = pd.read_csv(OUT / "fxe_seasonal.csv")
sea.round(2).to_csv(PG / "fx_rest_seasonal.csv", index=False)

le = 100 * np.log(eom_m.loc[:"2026-10"])  # November is still unfinished
scat = pd.DataFrame({"spread": fl.spread_short, "change3": le.shift(-3) - le}).dropna().loc["2016-01":]
scat.insert(0, "month", scat.index.astype(str))
scat.round(2).to_csv(PG / "fx_rest_scatter.csv", index=False)

st = pd.read_csv(OUT / "fxe_spread_test.csv")
s3 = st[(st["var"] == "spread_short") & (st.h == 3)].iloc[0]
ii = pd.read_csv(OUT / "fxe_insample.csv")
rb = pd.read_csv(OUT / "fxe_spread_robust.csv")
cal = pd.read_csv(OUT / "fxe_calendar.csv").iloc[0]
d_ = de[de.spec == "spread_short"]
s_ = bv[(bv.spec == "spr") & (bv.lam == "l05") & (bv.start == "2019-01")].set_index("h")
stk = ii[ii.spec == "bond_stock"].set_index("h")
S0 = float(spot.iloc[-1])
sd3 = float(ii[(ii.spec == "spread_short") & (ii.h == 3)].effect_1sd_pct.iloc[0])
rob3 = rb[rb.h == 3].set_index("sample")
pd.DataFrame([dict(
    sd_effect3=round(abs(sd3), 1), sd_spread=round(abs(sd3 / float(s3.slope)), 1), t3=round(float(s3.t), 1), p_shift=int(round(100 * float(st[st["var"] == "spread_short"].p_shift.max()))),
    t_2016=round(float(rob3.loc["2016-2021", "t"]), 1), t_2022=round(float(rob3.loc["2022-2026", "t"]), 1), t_ctrl=round(float(rob3.loc["с прошлым изменением курса", "t"]), 1),
    oos_r1=pct(d_[(d_.window == "2019-01") & (d_.h == 1)].ratio_slope.iloc[0]), oos_r3=pct(d_[(d_.window == "2019-01") & (d_.h == 3)].ratio_slope.iloc[0]), oos_t=pct(d_.dm_slope.min()),
    bv_gain_lo=int(round(100 * (1 - s_.ratio_base.max()))), bv_gain_hi=int(round(100 * (1 - s_.ratio_base.min()))), bv_r1=pct(s_.loc[1, "ratio"]), bv_r2=pct(s_.loc[2, "ratio"]), bv_r3=pct(s_.loc[3, "ratio"]),
    bv_best_t=pct(bv[bv.spec != "base19"].t.min()),
    spread_now=round(float(s3.spread_now), 1), spread_mean=round(float(s3.spread_mean), 1), chg_lo=round(abs(float(s3.change_with_drift)), 1), chg_hi=round(abs(float(s3.change_slope_only)), 1),
    lvl_lo=round(S0 * np.exp(float(s3.change_slope_only) / 100)), lvl_hi=round(S0 * np.exp(float(s3.change_with_drift) / 100)),
    stock_e1=pct(stk.loc[1, "effect_1sd_pct"]), stock_e2=pct(stk.loc[2, "effect_1sd_pct"]), stock_t=pct(stk.loc[1, "t"]),
    f_p=pct(cal.f_p), tax_mean=pct(cal.tax_mean), oth_mean=pct(cal.oth_mean), welch_p=pct(cal.welch_p),
    cal_r1=pct(de[(de.spec == "calendar_months") & (de.window == "2019-01") & (de.h == 1)].ratio_slope.iloc[0]), cal_t1=pct(de[(de.spec == "calendar_months") & (de.window == "2019-01") & (de.h == 1)].dm_slope.iloc[0]),
    jun_t=pct(sea.loc[sea.month == 6, "t"].iloc[0]), jul_t=pct(sea.loc[sea.month == 7, "t"].iloc[0]),
)]).to_csv(PG / "fx_rest_summary.csv", index=False)
print(sorted(p.name for p in PG.glob("*.csv")))
